"""Shared helpers added for the runner fix pass: strict JSON, tolerant jsonl reads, skip counts."""
import json
import math

import pytest

import measures


def _strict_loads(text):
    def refuse(token):
        raise ValueError(f"non-standard JSON constant {token}")
    return json.loads(text, parse_constant=refuse)


def test_dumps_record_replaces_nonfinite_with_null_recursively():
    record = {"a": math.inf, "b": [1.0, math.nan, {"c": -math.inf}], "d": "é", "e": 2.5}
    text = measures.dumps_record(record)
    assert "Infinity" not in text and "NaN" not in text
    assert _strict_loads(text) == {"a": None, "b": [1.0, None, {"c": None}], "d": "é", "e": 2.5}


def test_dumps_record_keeps_finite_values_and_non_ascii():
    assert measures.dumps_record({"x": "é", "y": 1}) == '{"x": "é", "y": 1}'


def test_read_jsonl_skips_truncated_final_line_with_warning(tmp_path, capsys):
    path = tmp_path / "r.jsonl"
    path.write_text('{"question_id": "a"}\n{"question_id": "b"}\n{"question_id": "c", "x"')
    assert [r["question_id"] for r in measures.read_jsonl(path)] == ["a", "b"]
    assert "truncated" in capsys.readouterr().err


def test_read_jsonl_clean_file_has_no_warning(tmp_path, capsys):
    path = tmp_path / "r.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert measures.read_jsonl(path) == [{"a": 1}, {"a": 2}]
    assert capsys.readouterr().err == ""


def test_read_jsonl_skips_corrupt_middle_line_with_warning(tmp_path, capsys):
    # a resumed run appends after a partial line, which corrupts the next record's line
    path = tmp_path / "r.jsonl"
    path.write_text('{"a": 1}\n{"a": 2, "b\n{"a": 3}\n')
    assert [r["a"] for r in measures.read_jsonl(path)] == [1, 3]
    assert "line 2" in capsys.readouterr().err


def test_classify_cot_record():
    assert measures.classify_cot_record(None) == "cot_record_missing"
    assert measures.classify_cot_record({"error": "x", "error_kind": "zero_tail_mass"}) == "cot_error_final"
    assert measures.classify_cot_record({"error": "x", "error_kind": None}) == "cot_error_retryable"
    assert measures.classify_cot_record({"error": None, "reasoning": ""}) == "cot_empty_reasoning"
    assert measures.classify_cot_record({"error": None, "reasoning": "step"}) is None


def test_report_cot_skips_prints_counts_by_reason(capsys):
    cot_map = {"b": {"error": "x", "error_kind": None}, "c": {"reasoning": "ok"}}
    counts = measures.report_cot_skips(["a", "b", "c"], cot_map)
    assert counts == {"cot_record_missing": 1, "cot_error_retryable": 1}
    err = capsys.readouterr().err
    assert "cot_record_missing: 1" in err and "cot_error_retryable: 1" in err
    measures._COT_SKIPS.clear()


def test_missing_cot_record_makes_exit_nonzero(capsys):
    measures.report_cot_skips(["a"], {})
    with pytest.raises(SystemExit) as stop:
        measures.exit_on_failures([])
    assert stop.value.code == 1
    assert "cot_record_missing" in capsys.readouterr().err
    measures.exit_on_failures([])  # counters were reset


def test_final_error_cot_skip_is_reported_but_exits_zero(capsys):
    measures.report_cot_skips(["a"], {"a": {"error": "x", "error_kind": "zero_tail_mass"}})
    measures.exit_on_failures([])
    assert "cot_error_final: 1" in capsys.readouterr().err


def test_pairing_failure_returns_error_instead_of_raising():
    record = {"prompt_sha256": measures.prompt_sha256("other"), "ground_truth": "A"}
    err = measures.pairing_failure(record, "q1", "prompt", "A")
    assert isinstance(err, ValueError) and "different prompt" in str(err)
    ok = {"prompt_sha256": measures.prompt_sha256("prompt"), "ground_truth": "A"}
    assert measures.pairing_failure(ok, "q1", "prompt", "A") is None


def test_revision_kwargs_and_run_config(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(measures, "_DATASET_REVISION", measures._UNSET)
    assert measures.revision_kwargs(None, "d") == {}
    assert "not pinned" in capsys.readouterr().err
    config = json.loads(measures.write_run_config(tmp_path / "o.jsonl", model="m").read_text())
    assert config["dataset_revision"] is None
    assert measures.revision_kwargs("abc123", "d") == {"revision": "abc123"}
    config = json.loads(measures.write_run_config(tmp_path / "o.jsonl", model="m").read_text())
    assert config["dataset_revision"] == "abc123"


def test_write_run_config_has_no_dataset_revision_without_hf_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(measures, "_DATASET_REVISION", measures._UNSET)
    config = json.loads(measures.write_run_config(tmp_path / "o.jsonl", model="m").read_text())
    assert "dataset_revision" not in config


def test_generation_meta_reads_finish_reason_when_present():
    from types import SimpleNamespace
    assert measures.generation_meta(SimpleNamespace(finish_reason="length"), 64) == {
        "finish_reason": "length", "max_tokens": 64}
    assert measures.generation_meta(SimpleNamespace(), 64) == {"finish_reason": None, "max_tokens": 64}
    assert measures.generation_meta(None, 64) == {"finish_reason": None, "max_tokens": 64}


def test_short_topk_warns_once_when_vocabulary_is_large_enough(capsys, monkeypatch):
    monkeypatch.setattr(measures, "_TOPK_CAP_WARNED", False)
    items = [("A", math.log(0.5)), ("B", math.log(0.3))]
    measures.topk_distribution(items, 1000, requested=20)
    measures.topk_distribution(items, 1000, requested=20)
    err = capsys.readouterr().err
    assert err.count("[WARN]") == 1 and "2 of 20" in err


def test_short_topk_is_silent_when_vocabulary_is_small(capsys, monkeypatch):
    monkeypatch.setattr(measures, "_TOPK_CAP_WARNED", False)
    measures.topk_distribution([("A", math.log(0.5)), ("B", math.log(0.5))], 2, requested=20)
    assert capsys.readouterr().err == ""
