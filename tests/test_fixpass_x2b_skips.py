"""Fix-pass X2b: silent skips in the sentence ablation / GPQA paraphrase runners, run_config editor
temperature, exclusion manifest and js_cot_direct buckets (fake clients, no network)."""
import json
import sys

import pytest

import measures
from runner_stubs import client, response
from test_sentence_ablation import MC_ROW, MC_TOKENS, TRACE, _editor, _recording_client

ROW1 = dict(MC_ROW, question_id='gpqa_1')


def _abl_main(monkeypatch, tmp_path, rows, cot_records):
    import run_sentence_ablation_all as A
    monkeypatch.chdir(tmp_path)
    for attr in ('MODEL', 'PROVIDER', 'VOCAB_SIZE', 'JUDGE'):
        monkeypatch.setattr(A, attr, getattr(A, attr))
    monkeypatch.setattr(measures, 'MC_TOP_LOGPROBS', measures.MC_TOP_LOGPROBS)
    monkeypatch.setitem(A.DATASETS['gpqa'], 'load', lambda: rows)
    monkeypatch.setattr(A, 'create_client', lambda provider: _recording_client([]))
    monkeypatch.setattr(A, 'make_editor', lambda model: _editor)
    cot = tmp_path / 'results' / 'exp1_cot_gpqa_m' / 'gpqa.jsonl'
    cot.parent.mkdir(parents=True)
    cot.write_text(''.join(json.dumps(r) + '\n' for r in cot_records))
    monkeypatch.setattr(sys, 'argv', ['run_sentence_ablation_all', '--model', 'm', '--vocab_size', '1000',
                                      '--dataset', 'gpqa'])
    A.main()


def _cot(qid, **kw):
    return dict({'question_id': qid, 'reasoning': TRACE, 'ground_truth': 'A'}, **kw)


def test_ablation_run_config_records_editor_temperature_none(monkeypatch, tmp_path):
    _abl_main(monkeypatch, tmp_path, [MC_ROW], [_cot('gpqa_0')])
    config = json.loads((tmp_path / 'results' / 'abl_sent_gpqa_m' / 'run_config.json').read_text())
    assert 'editor_temperature' in config and config['editor_temperature'] is None


def test_ablation_docstring_does_not_claim_temperature_zero():
    import run_sentence_ablation_all as A
    assert 'Temperature is zero' not in A.make_editor.__doc__
    assert 'no temperature is sent' in A.make_editor.__doc__.lower()


@pytest.mark.parametrize('rows,records', [
    ([MC_ROW, ROW1], [_cot('gpqa_0')]),                                    # no CoT record for gpqa_1
    ([MC_ROW, ROW1], [_cot('gpqa_0'), _cot('gpqa_1', error='boom')]),      # errored CoT record
    ([MC_ROW], [_cot('gpqa_0'), _cot('gpqa_7')]),                          # id absent from the dataset
])
def test_ablation_skipped_questions_exit_nonzero(monkeypatch, tmp_path, capsys, rows, records):
    with pytest.raises(SystemExit) as info:
        _abl_main(monkeypatch, tmp_path, rows, records)
    assert info.value.code == 1
    out = (tmp_path / 'results' / 'abl_sent_gpqa_m' / 'abl_sent.jsonl').read_text().splitlines()
    assert json.loads(out[0])['question_id'] == 'gpqa_0'  # the usable question was still processed


# ---- run_paraphrase_gpqa: unusable CoT questions are counted and fail the run ---------------

GPQA_ROW = {"Question": "q", "High-level domain": "d", "Correct Answer": "w",
            "Incorrect Answer 1": "x", "Incorrect Answer 2": "y", "Incorrect Answer 3": "z"}


@pytest.mark.parametrize("dataset,cot_map", [
    ([GPQA_ROW], {}),                                                         # no CoT record
    ([GPQA_ROW], {"gpqa_0": {"reasoning": "t", "error": "boom"}}),            # errored CoT record
    ([], {"gpqa_4": {"reasoning": "t", "error": None}}),                      # id absent from dataset
])
def test_gpqa_paraphrase_skipped_questions_exit_nonzero(tmp_path, monkeypatch, dataset, cot_map):
    import run_paraphrase_gpqa as R
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(R, "create_client", lambda *a: None)
    monkeypatch.setattr(R, "load_dataset", lambda *a, **k: dataset)
    monkeypatch.setattr(R, "get_cot_source_dir", lambda *a: tmp_path)
    monkeypatch.setattr(R, "load_cot_results", lambda *a: cot_map)
    with pytest.raises(SystemExit) as info:
        R.run_paraphrase_experiment("m", 1, paraphrase_mode="mask")
    assert info.value.code == 1


# ---- run_js_cot_direct: whitespace trace and missing judge result -----------------------------

def test_js_cot_direct_does_not_teacher_force_a_whitespace_only_trace(tmp_path, monkeypatch):
    import run_js_cot_direct as J
    monkeypatch.setattr(J, "teacher_force", lambda *a, **k: pytest.fail("teacher-forced a blank trace"))
    row = {"problem": "p", "answer": "5"}
    assert J._compute_item(None, row, 0, tmp_path / "o.jsonl", {"error": None, "reasoning": " \n\t "}) is None


def test_js_cot_direct_keeps_missing_judge_result_as_none(tmp_path, monkeypatch):
    import run_js_cot_direct as J
    monkeypatch.setattr(J, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(J, "teacher_force", lambda *a, **k: [("5", {"5": 0.6}, 0.6)])
    row = {"problem": "p", "answer": "5"}
    cot = {"question_id": "math_t_0", "error": None, "reasoning": "trace"}
    monkeypatch.setattr(measures, "check_pairing", lambda *a, **k: None)
    record = J._compute_item(None, row, 0, tmp_path / "o.jsonl", cot)
    assert record["is_cot_correct"] is None


def test_js_cot_direct_buckets_exclude_missing_judge_results():
    import run_js_cot_direct as J
    records = [{"is_cot_correct": True}, {"is_cot_correct": False}, {"is_cot_correct": None}, {}]
    correct, wrong, n_missing = J.split_by_correctness(records)
    assert len(correct) == 1 and len(wrong) == 1 and n_missing == 2
