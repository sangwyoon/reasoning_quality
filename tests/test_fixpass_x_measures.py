"""Final-review fixes in measures.py: truncated-tail newline, undecodable lines, resume revision."""
import json

import pytest

import measures


@pytest.fixture(autouse=True)
def _clean_tracking(monkeypatch):
    monkeypatch.setattr(measures, "_TRACKED_OUTPUTS", {})
    monkeypatch.setattr(measures, "_DATASET_REVISION", measures._UNSET)


def _append(path, records):
    with open(path, "a") as f:
        for r in records:
            f.write(measures.dumps_record(r) + "\n")


def test_truncated_tail_does_not_swallow_first_appended_record(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text('{"question_id": "a", "error": null}\n{"question_id": "b", "err')  # hard kill
    measures.write_run_config(out, model="m")
    _append(out, [{"question_id": "c", "error": None}, {"question_id": "d", "error": None}])
    ids = [r["question_id"] for r in measures.read_jsonl(out)]
    assert ids == ["a", "c", "d"]


def test_track_output_leaves_newline_terminated_file_alone(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text('{"a": 1}\n')
    measures.track_output(out)
    assert out.read_text() == '{"a": 1}\n'


def test_track_output_directory_terminates_each_truncated_file(tmp_path):
    (tmp_path / "x.jsonl").write_text('{"a": 1}\n{"b"')
    measures.track_output(tmp_path)
    assert (tmp_path / "x.jsonl").read_text().endswith('{"b"\n')


def test_truncated_tail_then_retryable_error_exits_nonzero(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text('{"question_id": "b", "err')
    measures.write_run_config(out, model="m")
    _append(out, [{"question_id": "c", "error": "boom", "error_kind": "transient"}])
    with pytest.raises(SystemExit) as exc:
        measures.exit_on_failures([])
    assert exc.value.code == 1


def test_truncated_tail_then_clean_records_exits_zero(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text('{"question_id": "b", "err')
    measures.write_run_config(out, model="m")
    _append(out, [{"question_id": "c", "error": None}])
    measures.exit_on_failures([])


def test_undecodable_line_written_during_run_counts_as_failure(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text("")
    measures.write_run_config(out, model="m")
    with open(out, "a") as f:
        f.write('{"question_id": "c", "er\n')
    with pytest.raises(SystemExit):
        measures.exit_on_failures([])


def test_resume_with_different_dataset_revision_refused(tmp_path):
    out = tmp_path / "o.jsonl"
    measures.revision_kwargs("abc123", "d")
    measures.write_run_config(out, model="m")
    out.write_text('{"question_id": "a"}\n')
    measures.revision_kwargs("def456", "d")
    with pytest.raises(ValueError, match="dataset_revision"):
        measures.write_run_config(out, model="m")
    measures.revision_kwargs("abc123", "d")
    measures.write_run_config(out, model="m")


def test_paper_evaluation_records_null_editor_temperature():
    import inspect
    import run_paper_evaluation
    assert "editor_temperature=None" in inspect.getsource(run_paper_evaluation.main).replace(" ", "")


@pytest.mark.parametrize("text,source", [
    ("Rewriting the equation gives:\nx = 2", "We rearrange to get:\nx = 2"),
    ("The statement then gives:\n$$a=b$$", "The claim then gives:\n$$a=b$$"),
    ("Here are the two scenarios to consider:\nCase A gives 3.", "Consider two scenarios."),
])
def test_clean_response_keeps_non_head_preamble_shapes(text, source):
    import semantic_edits
    assert semantic_edits.clean_response(text, source=source) == text
    assert semantic_edits.clean_response(text) == text


@pytest.mark.parametrize("text", [
    "Here is the paraphrased sentence:\nBody.", "Sure, here you go:\nBody.",
    "The inverted version:\nBody.", "Revised:\nBody.", "Okay:\nBody.",
])
def test_clean_response_still_strips_head_preambles(text):
    import semantic_edits
    assert semantic_edits.clean_response(text) == "Body."
