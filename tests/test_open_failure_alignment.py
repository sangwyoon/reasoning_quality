"""Open-ended measurement errors retain an auditable per-item record."""
import importlib
import json
import math
from types import SimpleNamespace

import pytest

from runner_stubs import client, response


RUNNERS = ["run_math_test", "run_math_qwen3", "run_gsm8k", "run_omnimath_kl"]
ROW = {"problem": "q", "question": "q", "answer": "2", "solution": "2"}
TRACE = "Step 1: first\nStep 2: second"


def item(name):
    return {**ROW, "answer": "worked solution\n#### 2" if name == "run_gsm8k" else "2"}


@pytest.mark.parametrize("name", RUNNERS)
def test_extractor_rejects_duplicate_token_text(name, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    entry = SimpleNamespace(token="a", logprob=math.log(0.3))
    with pytest.raises(ValueError, match="duplicate returned token"):
        module.extract_distribution([SimpleNamespace(top_logprobs=[entry, entry])])


@pytest.mark.parametrize("name", RUNNERS)
@pytest.mark.parametrize("failure", ["zero", "different_prefix", "empty_condition"])
def test_kl_metric_failures_write_error_row(name, failure, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    calls = []

    def teacher_force(*args):
        calls.append(args)
        if failure == "zero":
            return [("2", {"2": 0.0, "x": 1.0}, 1.0)]
        if failure == "empty_condition" and len(calls) == 2:
            return []
        token = "x" if failure == "different_prefix" and len(calls) == 2 else "2"
        return [(token, {"2": 0.5, "x": 0.5}, 1.0)]

    monkeypatch.setattr(module, "teacher_force", teacher_force)
    output = tmp_path / "metrics.jsonl"
    result = module.process_kl(None, item(name), 0, output, {"reasoning": TRACE})
    assert result["error"]
    assert result["kl_oh_cot"] is None
    assert result["js_cot_cotm"] is None
    assert json.loads(output.read_text())["error"] == result["error"]
    # A zero reference probability is a deterministic rejection and counts as
    # completed (counted per error_kind downstream); other failures are retried.
    expected = {result["question_id"]} if result.get("error_kind") == "zero_tail_mass" else set()
    assert module.load_completed_ids(output) == expected


@pytest.mark.parametrize("failure", ["zero", "different_prefix"])
def test_gsm_necessity_metric_failure_is_recorded(failure, tmp_path, monkeypatch):
    module = importlib.import_module("run_gsm8k")
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    calls = []

    def teacher_force(*args):
        calls.append(args)
        token = "x" if failure == "different_prefix" and len(calls) == 2 else "2"
        probability = 0 if failure == "zero" else 0.5
        return [(token, {"2": probability, "x": 1-probability}, 1.0)]

    monkeypatch.setattr(module, "teacher_force", teacher_force)
    output = tmp_path / "necessity.jsonl"
    result = module.process_kldiv(None, item("run_gsm8k"), 0, output, {"reasoning": TRACE})
    assert result["error"]
    assert result["kl_onehot_cot"] is None
    assert json.loads(output.read_text())["error"] == result["error"]


@pytest.mark.parametrize("name", RUNNERS)
def test_single_step_removal_is_undefined_not_measured(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    monkeypatch.setattr(module, "remove_one_step", lambda reasoning, seed: (None, -1))
    seen = []

    def teacher_force(_client, messages, _gold):
        seen.append(messages[1]["content"])
        return [("2", {"2": 0.5, "x": 0.5}, 1.0)]

    monkeypatch.setattr(module, "teacher_force", teacher_force)
    result = module.process_kl(None, item(name), 0, tmp_path / "metrics.jsonl", {"reasoning": "one step"})
    assert "" not in seen and len(seen) == 4  # no empty trace; cot, cot_m, dup, dup_m
    assert result.get("error") is None
    assert result["sm_defined"] is False and result["js_sm_smm"] is None


@pytest.mark.parametrize("name", ["run_math_test", "run_math_qwen3", "run_omnimath_kl"])
@pytest.mark.parametrize("answer", ["2", "", "3"])
def test_direct_phase_generates_answer_and_judges_same_prompt(name, answer, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    monkeypatch.setattr(module, "teacher_force", lambda *args: [("2", {"2": 0.5}, 0.5)])
    judgments, requests = [], []
    monkeypatch.setattr(module, "JUDGE", lambda gold, pred: judgments.append((gold, pred)) or pred == gold)

    def generate(**kwargs):
        requests.append(kwargs)
        return response(answer)

    output = tmp_path / "direct.jsonl"
    result = module.process_direct(client(generate), item(name), 0, output)
    assert requests[0]["messages"] == [{"role": "user", "content": module.DIRECT_TEMPLATE.format(problem="q")}]
    assert requests[0]["temperature"] == 0 and requests[0]["max_tokens"] == 100
    assert result["predicted"] == answer
    assert result["error"] is None
    assert result["kl_oh_direct"] is not None
    assert result["is_correct"] is (answer == "2")
    assert judgments == ([("2", answer)] if answer else [])
    assert json.loads(output.read_text())["error"] is None


@pytest.mark.parametrize("name", ["run_math_test", "run_math_qwen3", "run_omnimath_kl"])
def test_direct_answer_at_token_limit_is_judged(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    monkeypatch.setattr(module, "teacher_force", lambda *args: [("2", {"2": 0.5}, 0.5)])
    monkeypatch.setattr(module, "JUDGE", lambda gold, pred: pred == gold)

    def generate(**kwargs):
        result = response("2")
        result.choices[0].finish_reason = "length"
        return result

    result = module.process_direct(client(generate), item(name), 0, tmp_path / "direct.jsonl")
    assert result["error"] is None
    assert result["is_correct"] is True and result["kl_oh_direct"] is not None


@pytest.mark.parametrize("name", RUNNERS)
def test_empty_cot_answer_is_incorrect_and_keeps_trace(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    monkeypatch.setattr(module, "teacher_force", lambda *args: [("2", {"2": 0.5}, 0.5)])
    monkeypatch.setattr(module, "JUDGE", lambda gold, pred: pred == gold)
    replies = iter([response(TRACE), response("")])

    def generate(**kwargs):
        result = next(replies)
        if kwargs.get("logprobs"):
            result.choices[0].logprobs.content = []
        return result

    result = module.process_cot(client(generate), item(name), 0, tmp_path / "cot.jsonl")
    assert result["error"] is None
    assert result["is_correct"] is False and result["generated_prob"] is None
    assert result["reasoning"] == TRACE
