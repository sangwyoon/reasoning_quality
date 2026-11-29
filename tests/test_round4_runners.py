"""Round 4: run_protocol_controls / run_paper_evaluation resume and final-rejection handling."""
import json
import math
from types import SimpleNamespace

import pytest

import measures
import run_paper_evaluation
import run_protocol_controls as R
from test_paper_protocol import item, mc_evaluator


@pytest.fixture(autouse=True)
def isolated_globals(monkeypatch):
    monkeypatch.setattr(measures, "_TRACKED_OUTPUTS", {})
    monkeypatch.setattr(measures, "_COT_SKIPS", {})
    monkeypatch.setattr(measures, "MC_TOP_LOGPROBS", measures.MC_TOP_LOGPROBS)
    monkeypatch.setattr(measures, "_MAX_FINAL_REJECTION_RATE", measures._MAX_FINAL_REJECTION_RATE)


def _client(labels=("A", "B", "C", "D"), calls=None):
    def create(**kw):
        if calls is not None:
            calls.append(kw)
        top = [SimpleNamespace(token=t, logprob=math.log(0.2)) for t in labels]
        content = [SimpleNamespace(token=labels[0], logprob=math.log(0.2), top_logprobs=top)]
        return SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture
def controls_run(monkeypatch, tmp_path):
    import llm_client
    state = {"client": _client()}
    monkeypatch.setattr(llm_client, "create_client", lambda *a: state["client"])
    monkeypatch.setattr(llm_client, "check_reasoning_support", lambda *a, **k: None)
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps(
        {"question_id": q, "prompt": "P", "reasoning": "R s", "ground_truth": "A"}) + "\n"
        for q in ("q0", "q1")))
    out = tmp_path / "o.jsonl"

    def call(*extra, vocab="100"):
        R.main(["--items", str(items), "--model", "m", "--out", str(out),
                "--vocab_size", vocab, "--workers", "1", *extra])

    return call, state, out


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{"')
            and line.endswith("}")]


def test_resume_after_truncated_line_keeps_the_next_record(controls_run):
    call, _, out = controls_run
    call()
    first, second = out.read_text().splitlines()
    out.write_text(first + "\n" + second[:30])  # hard kill mid-append
    call()
    lines = out.read_text().splitlines()
    assert lines[1] == second[:30]
    assert json.loads(lines[2])["question_id"] == json.loads(second)["question_id"]


@pytest.mark.parametrize("changed", [{"vocab": "101"}, {"extra": ("--provider", "openai")}])
def test_resume_refuses_changed_vocab_size_or_provider(controls_run, changed):
    call, _, out = controls_run
    call()
    before = out.read_bytes()
    with pytest.raises(SystemExit) as exc:
        call(*changed.get("extra", ()), vocab=changed.get("vocab", "100"))
    assert exc.value.code == 2 and out.read_bytes() == before


def test_deterministic_rejections_are_final_and_not_retried(controls_run):
    call, state, out = controls_run
    state["client"] = _client(labels=("x", "y"))  # no valid choice label in the top-k
    with pytest.raises(SystemExit) as exc:
        call()  # 100% final rejections exceeds the default rate
    assert exc.value.code == 1
    record = _records(out)[0]
    assert record["error_kind"] == "no_valid_choice_label" and measures.is_final_error(record)
    assert record["conditions"]["trace"]["error_kind"] == "no_valid_choice_label"
    calls = []
    state["client"] = _client(calls=calls)
    call()
    assert calls == [] and len(_records(out)) == 2


def test_final_rejections_within_the_rate_exit_zero(controls_run):
    call, state, out = controls_run
    state["client"] = _client(labels=("x", "y"))
    call("--max_final_rejection_rate", "1")
    assert len(_records(out)) == 2


def test_one_retryable_condition_keeps_the_record_retryable(monkeypatch):
    kinds = iter(["no_valid_choice_label", None, "no_valid_choice_label", "no_valid_choice_label"])

    def fake(*a, **k):
        return {"logp_gold": None, "error": "boom", "error_kind": next(kinds)}

    monkeypatch.setattr(R, "query_condition", fake)
    record = R.process_item(None, "m", {"question_id": "q", "prompt": "P", "reasoning": "R",
                                        "ground_truth": "A"}, 1, 5, "", 100)
    assert record["error_kind"] is None and not measures.is_completed_record(record)


# ---- run_paper_evaluation --------------------------------------------------------------------

BASE = ["--items", "items.jsonl", "--out", "run/a.jsonl", "--model", "toy-1b", "--vocab-size",
        "1000", "--seed", "7", "--n-probes", "1", "--n-validation-edits", "0"]


@pytest.fixture
def paper(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_paper_evaluation, "create_client", lambda *a: mc_evaluator().client)
    monkeypatch.setattr(run_paper_evaluation.measures, "openai_judge", lambda *a: None)
    (tmp_path / "items.jsonl").write_text(json.dumps(item()) + "\n")
    return run_paper_evaluation


def _reject(*a, **k):
    raise measures.MeasureError("tail mass is zero", kind="zero_tail_mass")


def test_paper_evaluation_applies_the_final_rejection_rate(paper, monkeypatch):
    monkeypatch.setattr(paper, "run_item", _reject)
    assert paper.main([*BASE, "--max_final_rejection_rate", "1"]) == 0


def test_paper_evaluation_final_rejections_above_the_rate_exit_one(paper, monkeypatch):
    monkeypatch.setattr(paper, "run_item", _reject)
    assert paper.main(BASE) == 1


def test_paper_evaluation_retryable_error_exits_one_at_any_rate(paper, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("transient")

    monkeypatch.setattr(paper, "run_item", fail)
    assert paper.main([*BASE, "--max_final_rejection_rate", "1"]) == 1
