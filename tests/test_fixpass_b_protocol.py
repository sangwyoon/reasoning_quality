"""Fix-pass B: leakage-audit contract, zero-mask counts, evaluation-runner resume rules and
mutation-gap tests for paper_protocol.py / run_paper_evaluation.py (fake clients, no network)."""
import json
import math

import pytest

import measures
import paper_protocol as pp
from test_paper_protocol import editor, fake_response, item, mc_evaluator


def _verdict(**updates):
    value = dict(leakage=True, category='explicit_choice', evidence=['a fact'], explanation='disclosed')
    value.update(updates)
    return value


def _audit(item_, text):
    return pp._leakage_audit(item_, lambda _: text)


# ---- 1. leakage audit contract -------------------------------------------------------------

def test_false_verdict_survives_with_verified_flag():
    record = _audit(item(), json.dumps(_verdict(leakage=False, category='none', evidence=[])))
    assert record['leakage'] is False and record['evidence_verified'] is True
    assert set(record) >= {'leakage', 'category', 'evidence', 'explanation', 'evidence_verified'}


def test_true_verdict_with_verbatim_quote_is_verified():
    record = _audit(item(), json.dumps(_verdict()))
    assert record['leakage'] is True and record['evidence_verified'] is True


def test_true_verdict_with_normalised_quote_is_kept_unverified():
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1,
                         audit=lambda _: json.dumps(_verdict(evidence=['A  FACT, invented'])))
    assert 'leakage_audit' not in result['step_errors']
    assert result['leakage_audit']['leakage'] is True
    assert result['leakage_audit']['evidence_verified'] is False
    assert result['leakage_audit']['evidence'] == ['A  FACT, invented']
    assert result['leakage_audit'].get('note')
    assert result['leakage'] is True


def test_unparseable_json_is_still_a_step_error():
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, audit=lambda _: 'not json at all')
    assert 'leakage_audit' in result['step_errors'] and 'leakage_audit' not in result


def test_single_backslash_latex_evidence_is_recovered():
    trace = 'Step 1: so x = \\frac{1}{2} holds.\nStep 2: done.'
    text = ('{"leakage": true, "category": "answer_equivalent_expression", '
            '"evidence": ["x = \\frac{1}{2}"], "explanation": "states result"}')
    assert '\\frac' in text and '\\\\' not in text  # one backslash in the JSON text
    record = _audit(item(reasoning=trace), text)
    assert record['evidence'] == ['x = \\frac{1}{2}'] and record['evidence_verified'] is True
    invalid_escape = text.replace('\\frac{1}{2}', '\\(x\\)')
    record = _audit(item(reasoning='Step 1: so x = \\(x\\) ok.'), invalid_escape.replace('x = ', 'so x = '))
    assert record['evidence_verified'] is True


def test_properly_escaped_backslashes_still_parse():
    trace = 'Step 1: a \\frac b.'
    text = json.dumps(_verdict(evidence=['a \\frac b']))
    assert _audit(item(reasoning=trace), text)['evidence_verified'] is True


# ---- 4. zero-mask probes -------------------------------------------------------------------

def test_zero_mask_probes_are_counted():
    none = pp.run_item(item(), mc_evaluator(), seed=3, n_probes=3, mask_ratio=0.0)
    assert none['n_zero_mask_probes'] == 3
    allmasked = pp.run_item(item(), mc_evaluator(), seed=3, n_probes=3, mask_ratio=1.0)
    assert allmasked['n_zero_mask_probes'] == 0
    assert none['n_zero_mask_probes'] == sum(p['n_selected'] == 0 for p in none['probes'])


# ---- 12. mutation gaps in paper_protocol -----------------------------------------------------

def test_failure_is_none_when_judge_returns_none_or_intact_is_wrong():
    evaluator = mc_evaluator()
    real = evaluator.measure

    def measure(item_, trace=None, *a, **k):
        out = real(item_, trace, *a, **k)
        if trace and 'NEG' in trace:
            out = dict(out, correct=None)
        return out

    evaluator.measure = measure
    result = pp.run_item(item(), evaluator, seed=1, n_probes=1, editor=editor, n_validation_edits=1)
    assert result['validation_edits'][0]['failure'] is None
    wrong = pp.run_item(item(ground_truth='B'), mc_evaluator(), seed=1, n_probes=1,
                        editor=editor, n_validation_edits=1)
    assert wrong['correct_intact'] is False and wrong['validation_edits'][0]['failure'] is None


def test_logp_gold_fields_are_not_swapped():
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1)
    assert result['direct']['gold_nll'] != result['intact']['gold_nll']
    assert result['logp_gold_q'] == pytest.approx(-result['direct']['gold_nll'])
    assert result['logp_gold_intact'] == pytest.approx(-result['intact']['gold_nll'])


def test_necessity_without_last_step_sign():
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1)
    expected = result['direct']['gold_nll'] - result['last_step_measurement']['gold_nll']
    assert result['necessity_without_last_step'] == pytest.approx(expected)
    assert result['necessity_without_last_step'] > 0


def test_open_tail_mass_is_mean_of_one_minus_mass(monkeypatch):
    from runner_stubs import client, serve_token_ids, token_id_response
    serve_token_ids(monkeypatch, gold_ids=(10, 11))
    replies = iter([[(10, .4), (99, .3)], [(11, .3), (99, .2)]])
    evaluator = pp.Evaluator(client(lambda **kw: fake_response('a', [('a', 1.)]),
                                    teacher_forcing=lambda **kw: token_id_response(next(replies))),
                             'toy-1b', 100)
    result = evaluator.measure(item(labels=None, ground_truth='ab'), generate=False)
    assert result['tail_mass'] == pytest.approx(((1 - .7) + (1 - .5)) / 2)


def test_structural_signed_effect_is_cot_js_minus_variant_js():
    result = pp.run_item(item(reasoning='Step 1: a.\nStep 2: b.\nStep 3: c.'), mc_evaluator(),
                         seed=2, n_probes=2)
    for name in ('dup', 'sm'):
        row = result['structural'][name]
        assert row['signed_effect'] == pytest.approx(-result['robustness'] - row['js'])
    assert 'JS(CoT)' in (pp.__doc__ or '')


# ---- evaluation runner ----------------------------------------------------------------------

BASE = ['--model', 'toy-1b', '--vocab-size', '1000', '--seed', '7', '--n-probes', '1',
        '--n-validation-edits', '0']


@pytest.fixture
def runner(monkeypatch, tmp_path):
    import run_paper_evaluation as r
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(r, 'create_client', lambda *a: mc_evaluator().client)
    monkeypatch.setattr(r.measures, 'openai_judge', lambda *a: None)
    (tmp_path / 'items.jsonl').write_text(json.dumps(item()) + '\n')
    return r


def _args(out='run/a.jsonl', items='items.jsonl'):
    return ['--items', items, '--out', out, *BASE]


def test_error_free_run_exits_zero_and_step_errors_exit_one(runner, monkeypatch):
    stub = lambda *a, **k: {'question_id': '001', 'step_errors': {}, 'step_error_kinds': {}}
    monkeypatch.setattr(runner, 'run_item', stub)
    assert runner.main(_args('run/ok.jsonl')) == 0
    stub = lambda *a, **k: {'question_id': '001', 'step_errors': {'leakage_audit': 'x'},
                            'step_error_kinds': {'leakage_audit': None}}
    monkeypatch.setattr(runner, 'run_item', stub)
    assert runner.main(_args('run/bad.jsonl')) == 1


def test_final_rejections_are_not_rerun_on_resume(runner, monkeypatch):
    def reject(*a, **k):
        raise measures.MeasureError('tail mass is zero', kind='zero_tail_mass')
    monkeypatch.setattr(runner, 'run_item', reject)
    assert runner.main(_args()) == 1

    def must_not_run(*a, **k):
        raise AssertionError('final rejection was re-run')
    monkeypatch.setattr(runner, 'run_item', must_not_run)
    assert runner.main(_args()) == 0


def test_output_and_provenance_must_exist_together(runner, tmp_path):
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run/a.jsonl').write_text('')
    with pytest.raises(SystemExit):
        runner.main(_args())
    (tmp_path / 'run/a.jsonl').unlink()
    (tmp_path / 'run/a.jsonl.provenance').mkdir()
    (tmp_path / 'run/a.jsonl.provenance/run_config.json').write_text('{}')
    with pytest.raises(SystemExit):
        runner.main(_args())


def test_duplicate_items_are_rejected(runner, tmp_path):
    line = json.dumps(item())
    (tmp_path / 'items.jsonl').write_text(line + '\n' + line + '\n')
    with pytest.raises(SystemExit):
        runner.main(_args())
    assert not (tmp_path / 'run/a.jsonl').exists()


def test_validation_edit_only_errors_are_retryable_even_if_final_kind(runner, monkeypatch, tmp_path):
    stub = lambda *a, **k: {'question_id': '001', 'step_errors': {'validation_edits': 'x'},
                            'step_error_kinds': {'validation_edits': 'zero_tail_mass'}}
    monkeypatch.setattr(runner, 'run_item', stub)
    assert runner.main(_args()) == 1
    record = json.loads((tmp_path / 'run/a.jsonl').read_text().splitlines()[0])
    assert record['error'] and record['error_kind'] is None
    assert not measures.is_completed_record(record)
    # a validation_edits error is never final, even when another step carries a final kind
    stub = lambda *a, **k: {'question_id': '001', 'step_errors': {'validation_edits': 'x', 'generation': 'y'},
                            'step_error_kinds': {'validation_edits': 'zero_tail_mass',
                                                 'generation': 'zero_tail_mass'}}
    monkeypatch.setattr(runner, 'run_item', stub)
    runner.main(_args('run/b.jsonl'))
    record = json.loads((tmp_path / 'run/b.jsonl').read_text().splitlines()[0])
    assert record['error_kind'] is None and not measures.is_completed_record(record)


def test_run_config_stores_basenames_and_resume_compares_that_form(runner, tmp_path, monkeypatch):
    sub = tmp_path / 'deep' / 'dir'
    sub.mkdir(parents=True)
    (sub / 'items.jsonl').write_text(json.dumps(item()) + '\n')
    out = str(sub / 'out' / 'a.jsonl')
    argv = _args(out, str(sub / 'items.jsonl'))
    assert runner.main(argv) == 0
    config_text = (sub / 'out' / 'a.jsonl.provenance' / 'run_config.json').read_text()
    assert str(tmp_path) not in config_text
    stored = json.loads(config_text)
    assert stored['items'] == 'items.jsonl' and stored['out'] == 'a.jsonl'
    assert runner.main(argv) == 0  # resume with the same absolute paths still works
    with pytest.raises(SystemExit):
        runner.main(['8' if a == '7' else a for a in argv])
