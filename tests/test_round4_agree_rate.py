"""Round 4: agree_rate of the multiple-choice mask-10% runners compares probes with the intact-trace
prediction, not with the gold label (the fake client keeps the two different)."""
import math
from types import SimpleNamespace

import pytest

import runner_stubs  # noqa: F401  (runner directories on sys.path)
import run_agieval
import run_kl_mask10_gpqa
import run_mmlu_full
import run_mmlu_pro
import run_mmlu_qwen3

REASONING = "first paragraph of reasoning\n\nsecond paragraph"
INTACT = "B"
PROBES = ["B", "A", "C", "B"]  # gold is A
CHOICES = ["a", "b", "c", "d"]


def _client():
    def create(**kw):
        trace = kw["messages"][1]["content"]
        text, sep, probe = trace.partition("|probe")
        label = PROBES[int(probe)] if sep else INTACT
        probs = {t: 0.7 if t == label else 0.1 for t in "ABCD"}
        top = [SimpleNamespace(token=t, logprob=math.log(p)) for t, p in probs.items()]
        content = [SimpleNamespace(token=label, logprob=math.log(0.7), top_logprobs=top)]
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=label), logprobs=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _gpqa(runner, client, out, cot):
    return runner.process_kl(client, {"Question": "q"}, 0, out, cot, CHOICES, "A")


def _mmlu(runner, client, out, cot):
    row = {"subject": "x", "question": "q", "choices": CHOICES, "answer": 0}
    return runner.process_kl(client, row, 0, out, cot)


def _mmlu_pro(runner, client, out, cot):
    row = {"category": "x", "question": "q", "options": CHOICES, "answer": "A"}
    return runner.process_kl(client, row, 0, out, cot)


def _agie(runner, client, out, cot):
    row = {"question_id": "agie_0", "task": "x", "question": "q", "choices": CHOICES, "answer": 0}
    return runner.process_kl(client, row, out, cot)


@pytest.mark.parametrize("runner,call", [
    (run_kl_mask10_gpqa, _gpqa), (run_mmlu_full, _mmlu), (run_mmlu_qwen3, _mmlu),
    (run_mmlu_pro, _mmlu_pro), (run_agieval, _agie),
], ids=["gpqa", "mmlu", "mmlu_qwen3", "mmlu_pro", "agieval"])
def test_agree_rate_is_measured_against_the_intact_prediction(monkeypatch, tmp_path, runner, call):
    monkeypatch.setattr(runner, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(runner, "N_PROBES", len(PROBES))
    monkeypatch.setattr(runner, "apply_mask10",
                        lambda text, seed, probe=0: f"{text}|probe{probe}")
    # The CoT record's own prediction differs too: the KL run's intact distribution is what counts.
    cot = {"reasoning": REASONING, "predicted": "C", "ground_truth": "A"}
    record = call(runner, _client(), tmp_path / "kl.jsonl", cot)
    assert record.get("error") is None
    assert record["predicted_intact"] == INTACT
    assert record["predicted_probes"] == PROBES
    assert record["n_probes"] == len(PROBES)
    assert record["agree_rate"] == pytest.approx(0.5)
