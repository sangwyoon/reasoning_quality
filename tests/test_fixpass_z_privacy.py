"""No output file written by a CLI contains the absolute path (home directory / user name) of its inputs."""
import json

import pytest

import paper_protocol as pp
import run_protocol_controls as R
from analysis import (assemble, evaluation_records, human_ratings, paper_diagnostics,
                      structural_proxies)
from test_assemble import _full, results  # noqa: F401  (module fixture)
from test_paper_diagnostics import record as diag_record
from test_paper_protocol import editor, item, mc_evaluator, stored


def assert_no_absolute_path(root, *directories):
    """Every file under ``directories`` is free of the string form of ``root``."""
    needle = str(root)
    files = [p for d in directories for p in ([d] if d.is_file() else d.rglob('*')) if p.is_file()]
    assert files
    for path in files:
        assert needle not in path.read_text(errors='replace'), f'{path.name} embeds {needle}'


def test_assemble_outputs_have_no_absolute_paths(results, tmp_path):  # noqa: F811
    out = tmp_path / 'out'
    assert assemble.main(_full(results, out)) == 0
    assert_no_absolute_path(results, out)
    assert_no_absolute_path(tmp_path.parent, out)


def test_protocol_controls_run_config_has_no_absolute_path(monkeypatch, tmp_path):
    import llm_client
    import measures
    monkeypatch.setattr(measures, 'MC_TOP_LOGPROBS', measures.MC_TOP_LOGPROBS)
    monkeypatch.setattr(measures, '_MAX_FINAL_REJECTION_RATE', measures._MAX_FINAL_REJECTION_RATE)
    monkeypatch.setattr(llm_client, 'create_client', lambda *a: None)
    monkeypatch.setattr(llm_client, 'check_reasoning_support', lambda *a, **k: None)
    monkeypatch.setattr(R, 'process_item', lambda client, model, it, seed, *a, **k:
                        {'question_id': it['question_id'], 'error': None, 'model': model})
    items = tmp_path / 'items.jsonl'
    items.write_text(json.dumps({'question_id': 'q', 'prompt': 'P', 'reasoning': 'R',
                                 'ground_truth': 'A'}) + '\n')
    out = tmp_path / 'sub' / 'o.jsonl'
    argv = ['--items', str(items), '--model', 'm', '--out', str(out), '--vocab_size', '100']
    R.main(argv)
    config = json.loads((tmp_path / 'sub' / 'o.jsonl.provenance' / 'run_config.json').read_text())
    assert config['items'] == 'items.jsonl'
    assert_no_absolute_path(tmp_path, tmp_path / 'sub' / 'o.jsonl.provenance')
    R.main(argv)  # resume compares the stored form and is accepted


def test_analysis_clis_have_no_absolute_paths(tmp_path):
    from test_human_ratings import ratings
    rec = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor, n_validation_edits=1))
    source = tmp_path / 'in' / 'r.jsonl'
    source.parent.mkdir()
    source.write_text(json.dumps(dict(rec, run_config=str(tmp_path / 'in' / 'cfg.json'))) + '\n')
    (tmp_path / 'in' / 'cfg.json').write_text('{"mask_ratio": 0.1}')
    evaluation_records.main(['--input', str(source), '--out', str(tmp_path / 'ev'), '--validation-draw', '0'])
    structural_proxies.main(['--input', str(source), '--out', str(tmp_path / 'sp.json')])
    diag = tmp_path / 'in' / 'd.jsonl'
    diag.write_text(json.dumps(diag_record()) + '\n')
    paper_diagnostics.main(['--input', str(diag), '--out', str(tmp_path / 'pd.json'), '--median-ties', 'low'])
    ratings_csv = tmp_path / 'in' / 'ratings.csv'
    ratings().to_csv(ratings_csv, index=False)
    human_ratings.main(['--input', str(ratings_csv), '--out', str(tmp_path / 'hr.json'),
                        '--icc-type', 'ICC3_1', '--ci-level', '.95', '--sd-unit', 'individual_ratings',
                        '--sd-ddof', '1', '--expected-steps', '4'])
    assert_no_absolute_path(tmp_path, tmp_path / 'ev', tmp_path / 'sp.json', tmp_path / 'pd.json',
                            tmp_path / 'hr.json')


def test_paper_evaluation_run_config_has_no_absolute_path(tmp_path, monkeypatch):
    import run_paper_evaluation as runner
    from test_paper_protocol import mc_evaluator as evaluator
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'create_client', lambda *a: evaluator().client)
    monkeypatch.setattr(runner.measures, 'openai_judge', lambda *a: None)
    source = tmp_path / 'in' / 'items.jsonl'
    source.parent.mkdir()
    source.write_text(json.dumps(item()) + '\n')
    assert runner.main(['--items', str(source), '--model', 'toy-1b', '--vocab-size', '1000', '--seed', '7',
                        '--n-probes', '1', '--n-validation-edits', '0', '--out', str(tmp_path / 'run' / 'a.jsonl')]) == 0
    assert_no_absolute_path(tmp_path, tmp_path / 'run' / 'a.jsonl.provenance')
