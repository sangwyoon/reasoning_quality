"""Value-level tests of paper_protocol, run_paper_evaluation and human_ratings."""
import hashlib
import json
import math

import numpy as np
import pytest

import paper_protocol as pp
from analysis import human_ratings as human
from test_human_ratings import MATRIX, ratings
from test_paper_protocol import editor, item, mc_evaluator


# ---- paper_protocol -------------------------------------------------------------------------
def test_answer_distribution_summaries_are_max_and_nonnegative_entropy():
    result = mc_evaluator().measure(item(), 'Step 1: a fact.', generate=False)
    dist = result['distribution']
    assert len(set(dist.values())) == 2
    assert result['max_probability'] == max(dist.values())
    expected = -sum(p * math.log(p) for p in dist.values())
    assert expected > 0
    assert result['entropy'] == pytest.approx(expected)


def test_log_trace_len_counts_whitespace_tokens():
    reasoning = 'Step 1: a fact.\nStep 2:   its   implication.'   # 8 whitespace tokens, 43 characters
    result = pp.run_item(item(reasoning=reasoning), mc_evaluator(), seed=1, n_probes=1)
    assert result['log_trace_len'] == pytest.approx(math.log(8))


def test_structural_mask_probes_use_distinct_seeds(monkeypatch):
    calls = []
    original = pp.stable_seed

    def recording(*parts):
        calls.append(parts)
        return original(*parts)
    monkeypatch.setattr(pp, 'stable_seed', recording)
    pp.run_item(item(), mc_evaluator(), seed=1, n_probes=3)
    for name in ('sm', 'dup'):
        draws = [parts for parts in calls if name in parts and parts[-1] != 0]
        assert len(draws) == 3 and len({original(*parts) for parts in draws}) == 3


# ---- run_paper_evaluation -------------------------------------------------------------------
@pytest.fixture
def runner(tmp_path, monkeypatch):
    import run_paper_evaluation as module
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, 'create_client', lambda *a: mc_evaluator().client)
    monkeypatch.setattr(module.measures, 'openai_judge', lambda *a: None)
    return module


def _argv(source, out='run/a.jsonl'):
    return ['--items', str(source), '--model', 'toy-1b', '--vocab-size', '1000', '--seed', '7',
            '--n-probes', '1', '--n-validation-edits', '0', '--out', out]


def test_one_checkpoint_must_have_one_family_and_scale(runner, tmp_path):
    source = tmp_path / 'items.jsonl'
    source.write_text(json.dumps(item()) + '\n' + json.dumps(item(question_id='002', scale_b=2.)) + '\n')
    with pytest.raises(SystemExit):
        runner.main(_argv(source))
    assert not (tmp_path / 'run').exists() or not any((tmp_path / 'run').iterdir())
    source.write_text(json.dumps(item()) + '\n' + json.dumps(item(question_id='002', family='other')) + '\n')
    with pytest.raises(SystemExit):
        runner.main(_argv(source))


def test_resume_refuses_records_of_another_model(runner, tmp_path):
    source = tmp_path / 'items.jsonl'
    source.write_text(json.dumps(item()) + '\n')
    assert runner.main(_argv(source)) == 0
    out = tmp_path / 'run' / 'a.jsonl'
    foreign = json.loads(out.read_text().splitlines()[0])
    foreign['model'] = 'someone-else'
    out.write_text(json.dumps(foreign) + '\n')
    with pytest.raises(SystemExit):
        runner.main(_argv(source))


# ---- human_ratings --------------------------------------------------------------------------
@pytest.mark.parametrize('ddof', [0, 1])
def test_sd_denominator_applies_to_every_reported_sd(ddof):
    report = human.build_report(ratings(), icc_type='ICC3_1', ci_level=.95,
                                sd_unit='individual_ratings', sd_ddof=ddof, expected_steps=4)
    for summary in report['summaries']:
        assert summary['sd_individual_ratings'] == pytest.approx(np.std(MATRIX.ravel(), ddof=ddof))
        assert summary['sd_step_means'] == pytest.approx(np.std(MATRIX.mean(axis=1), ddof=ddof))
        assert summary['sd'] == summary['sd_individual_ratings']
        for index, rater in enumerate(summary['per_rater']):
            assert rater['sd'] == pytest.approx(np.std(MATRIX[:, index], ddof=ddof))


def test_input_sha256_is_the_hash_of_the_input_file(tmp_path):
    source, output = tmp_path / 'ratings.csv', tmp_path / 'report.json'
    ratings().to_csv(source, index=False)
    human.main(['--input', str(source), '--out', str(output), '--icc-type', 'ICC3_1', '--ci-level', '.95',
                '--sd-unit', 'individual_ratings', '--sd-ddof', '1', '--expected-steps', '4'])
    assert json.loads(output.read_text())['input_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
