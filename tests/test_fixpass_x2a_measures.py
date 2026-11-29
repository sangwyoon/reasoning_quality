"""Fix pass X2a: line-clean jsonl, ghost tail, final-rejection accounting, new final kinds."""
import json
import math
import random
import sys

import pytest

import measures
from runner_stubs import client, response  # noqa: F401  (also puts the runner dirs on sys.path)

LINE_BREAKERS = [" ", " ", "\u0085"]


@pytest.fixture(autouse=True)
def _clean_tracking():
    measures._TRACKED_OUTPUTS.clear()
    measures._COT_SKIPS.clear()
    yield
    measures._TRACKED_OUTPUTS.clear()
    measures._COT_SKIPS.clear()


# ---- 1. unicode line separators ----

@pytest.mark.parametrize("char", LINE_BREAKERS)
def test_dumps_record_escapes_unicode_line_separators(char):
    line = measures.dumps_record({"question_id": "q", "reasoning": f"a{char}b"})
    assert char not in line
    assert len(line.splitlines()) == 1
    assert json.loads(line)["reasoning"] == f"a{char}b"


def _record(char, **extra):
    return {"question_id": "q0", "error": None, "reasoning": f"step one{char}step two", **extra}


@pytest.mark.parametrize("char", LINE_BREAKERS)
def test_record_with_separator_survives_write_read_complete_retryable(char, tmp_path):
    out = tmp_path / "o.jsonl"
    measures.write_run_config(out, model="m")
    out.write_text("")
    # a file written by an older version holds the raw character
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(_record(char), ensure_ascii=False) + "\n")
    records = measures.read_jsonl(out)
    assert [r["question_id"] for r in records] == ["q0"]
    assert records[0]["reasoning"] == f"step one{char}step two"
    assert measures.count_retryable_errors(out) == 0
    # and a retryable error record with the raw character counts once, not as undecodable pieces
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps({"question_id": "q1", "error": f"boom{char}x", "error_kind": None},
                           ensure_ascii=False) + "\n")
    assert measures.count_retryable_errors(out) == 1


@pytest.mark.parametrize("char", LINE_BREAKERS)
def test_kl_phase_finds_cot_record_with_separator(char, tmp_path, monkeypatch):
    import run_mmlu_pro
    out = tmp_path / "cot.jsonl"
    measures.write_run_config(out, model="m")
    out.write_text("")
    with open(out, "a", encoding="utf-8") as f:
        f.write(measures.dumps_record(_record(char)) + "\n")
    assert run_mmlu_pro.load_completed_ids(out) == {"q0"}
    cot_map = {r["question_id"]: r for r in measures.read_jsonl(out)}
    assert measures.report_cot_skips(["q0"], cot_map) == {}
    measures.exit_on_failures([])  # does not exit


# ---- 2. ghost tail ----

def _random_topk(rng, k=20):
    weights = [rng.random() ** 3 + 1e-9 for _ in range(k)]
    scale = (1 + rng.choice([1e-16, 3e-16, 1e-15, 1e-13, 1e-9, 1e-6])) / sum(weights)
    return [(f"t{i}", math.log(w * scale)) for i, w in enumerate(weights)]


def test_gold_outside_topk_never_gets_a_finite_nll_when_mass_rounds_to_one():
    rng = random.Random(7)
    vocab, checked = 150_000, 0
    for _ in range(40_000):
        items = _random_topk(rng, rng.choice([5, 20, 200]))
        raw = math.fsum(math.exp(lp) for _, lp in items)
        if not 1.0 < raw <= 1 + 1e-5:
            continue
        dist, mass = measures.topk_distribution(items, vocab)
        checked += 1
        assert measures.completed_token_prob(dist, mass, "gold_outside", vocab) == 0.0
        with pytest.raises(measures.MeasureError) as info:
            measures.kl_onehot_choice({"gold_outside": measures.completed_token_prob(
                dist, mass, "gold_outside", vocab)}, "gold_outside")
        assert info.value.kind == measures.KIND_ZERO_TAIL_MASS
    assert checked >= 10_000


def test_mass_clearly_below_one_keeps_its_tail():
    dist = {"a": 0.5, "b": 0.3}
    assert measures.completed_token_prob(dist, 0.8, "z", 10) == pytest.approx(0.2 / 8)
    dist = {"a": 0.5, "b": 0.5 - 1e-9}
    assert measures.completed_token_prob(dist, 1 - 1e-9, "z", 100) == pytest.approx(1e-9 / 98)


# ---- 3. final-rejection accounting ----

def _write_run(out, kinds, errors=None):
    measures.write_run_config(out, model="m", top_logprobs=5, vocab_size=10)
    with open(out, "a") as f:
        for i, kind in enumerate(kinds):
            rec = {"question_id": f"q{i}", "error": None if kind is None else "x",
                   "error_kind": kind}
            f.write(json.dumps(rec) + "\n")


def test_all_final_run_exits_nonzero_and_reports_counts(tmp_path, capsys):
    out = tmp_path / "phase.jsonl"
    _write_run(out, ["zero_tail_mass"] * 4)
    with pytest.raises(SystemExit) as info:
        measures.exit_on_failures([])
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert "zero_tail_mass: 4" in err and "4 item" in err


def test_one_final_in_a_hundred_exits_zero(tmp_path):
    out = tmp_path / "phase.jsonl"
    _write_run(out, ["zero_tail_mass"] + [None] * 99)
    measures.exit_on_failures([])


def test_threshold_is_configurable(tmp_path):
    out = tmp_path / "phase.jsonl"
    _write_run(out, ["duplicate_token_text"] * 2 + [None] * 8)
    with pytest.raises(SystemExit):
        measures.exit_on_failures([], max_final_rejection_rate=0.1)
    _write_run(tmp_path / "again.jsonl", ["duplicate_token_text"] * 2 + [None] * 8)
    measures.exit_on_failures([], max_final_rejection_rate=0.25)


def test_final_rejections_before_this_run_do_not_count(tmp_path):
    out = tmp_path / "phase.jsonl"
    out.write_text(json.dumps({"question_id": "old", "error": "x",
                               "error_kind": "zero_tail_mass"}) + "\n")
    measures.write_run_config(out, model="m")
    with open(out, "a") as f:
        f.write(json.dumps({"question_id": "new", "error": None, "error_kind": None}) + "\n")
    measures.exit_on_failures([])


def test_rate_argument_is_parsed_and_recorded_in_run_config(tmp_path):
    import argparse
    parser = argparse.ArgumentParser()
    measures.add_final_rejection_argument(parser)
    args = parser.parse_args([])
    assert args.max_final_rejection_rate == measures.DEFAULT_MAX_FINAL_REJECTION_RATE == 0.05
    args = parser.parse_args(["--max_final_rejection_rate", "0.5"])
    measures.set_max_final_rejection_rate(args.max_final_rejection_rate)
    try:
        out = tmp_path / "o.jsonl"
        config = json.loads(measures.write_run_config(out, model="m").read_text())
        assert config["max_final_rejection_rate"] == 0.5
        _write_run(tmp_path / "p.jsonl", ["zero_tail_mass"] * 2 + [None] * 2)
        measures.exit_on_failures([])  # 0.5 allowed by the configured threshold
    finally:
        measures.set_max_final_rejection_rate(measures.DEFAULT_MAX_FINAL_REJECTION_RATE)
    with pytest.raises(ValueError):
        measures.set_max_final_rejection_rate(1.5)


@pytest.mark.parametrize("name", ["run_mmlu_full", "run_gpqa", "run_mmlu_qwen3", "run_kl_mask10_gpqa",
                                  "run_math_test", "run_math_qwen3", "run_agieval", "run_gsm8k",
                                  "run_mmlu_pro", "run_omnimath", "run_omnimath_kl"])
def test_every_runner_has_the_rate_argument(name):
    import importlib
    import inspect
    source = inspect.getsource(importlib.import_module(name))
    assert "add_final_rejection_argument" in source
    assert "set_max_final_rejection_rate" in source


# ---- 4. new final kinds ----

def test_trace_truncated_and_no_valid_choice_label_are_final():
    assert {"trace_truncated", "no_valid_choice_label"} <= measures.FINAL_ERROR_KINDS
    for kind in ("trace_truncated", "no_valid_choice_label"):
        assert measures.is_completed_record({"error": "x", "error_kind": kind})
    assert not measures.is_completed_record({"error": "x", "error_kind": None})


def test_no_valid_choice_label_has_a_kind():
    items = [("zzz", math.log(0.5)), ("yyy", math.log(0.3))]
    with pytest.raises(measures.MeasureError) as info:
        measures.choice_distribution(items, ["A", "B"], 100)
    assert info.value.kind == "no_valid_choice_label"
    assert isinstance(info.value, ValueError)


def _choice(content, finish="stop", **message):
    from types import SimpleNamespace
    return SimpleNamespace(message=SimpleNamespace(content=content, **message), finish_reason=finish)


def test_truncated_think_block_is_trace_truncated():
    import llm_client
    for call in (lambda: llm_client.extract_think_block("<think>cut off"),
                 lambda: llm_client.thinking_trace(_choice("<think>cut off", "length")),
                 lambda: llm_client.thinking_trace(_choice(None, "length", reasoning_content="cut off"))):
        with pytest.raises(measures.MeasureError) as info:
            call()
        assert info.value.kind == "trace_truncated"


def test_empty_think_block_and_empty_parsed_trace_stay_retryable():
    import llm_client
    for call in (lambda: llm_client.extract_think_block("<think></think>x"),
                 lambda: llm_client.thinking_trace(_choice("x", "stop", reasoning_content="  "))):
        with pytest.raises(ValueError) as info:
            call()
        assert measures.error_kind(info.value) is None


def test_whitespace_only_reasoning_is_empty_for_the_kl_phase():
    for text in ("   ", "\n\t \n", ""):
        assert measures.classify_cot_record({"error": None, "reasoning": text}) == "cot_empty_reasoning"
    assert measures.classify_cot_record({"error": None, "reasoning": " a "}) is None


# ---- 6. pinned dataset revision ----

def test_write_run_config_refuses_to_drop_a_pinned_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(measures, "_DATASET_REVISION", measures._UNSET)
    out = tmp_path / "o.jsonl"
    measures.revision_kwargs("abc123", "d")
    measures.write_run_config(out, model="m")
    monkeypatch.setattr(measures, "_DATASET_REVISION", measures._UNSET)  # a fresh process
    with pytest.raises(ValueError, match="dataset_revision"):
        measures.write_run_config(out, model="m")
    measures.revision_kwargs("abc123", "d")
    assert json.loads(measures.write_run_config(out, model="m").read_text())["dataset_revision"] == "abc123"


# ---- 5. zero_tail_mass MC records keep predicted / top_probs / reasoning ----

MC_RUNNERS = ["run_mmlu_full", "run_gpqa", "run_mmlu_qwen3", "run_kl_mask10_gpqa", "run_agieval",
              "run_mmlu_pro"]
# gold label "A" is outside the top-k whose mass is one: a deterministic zero_tail_mass rejection
ZERO_TAIL_TOKENS = (("B", 0.5), ("C", 0.3), ("D", 0.2))
GPQA_ROW = {"Question": "q", "High-level domain": "d"}
REASONING = "the real chain of thought"


def _mc_call(name, module, phase, fake, out):
    fn = getattr(module, f"process_{phase}")
    if name in ("run_gpqa", "run_kl_mask10_gpqa"):
        return fn(fake, GPQA_ROW, 0, out, list("abcd"), "A")
    if name == "run_agieval":
        return fn(fake, {"question_id": "a0", "task": "t", "question": "q",
                         "choices": list("abcd"), "answer": 0}, out)
    if name == "run_mmlu_pro":
        return fn(fake, {"question": "q", "options": list("abcd"), "answer": "A", "category": "c"}, 0, out)
    return fn(fake, {"subject": "x", "question": "q", "choices": list("abcd"), "answer": 0}, 0, out)


@pytest.mark.parametrize("phase", ["cot", "direct"])
@pytest.mark.parametrize("name", MC_RUNNERS)
def test_zero_tail_mc_error_record_keeps_prediction_and_reasoning(name, phase, tmp_path, monkeypatch):
    import importlib
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000, raising=False)
    fake = client(lambda **kw: response(REASONING, ZERO_TAIL_TOKENS))
    rec = _mc_call(name, module, phase, fake, tmp_path / "o.jsonl")
    assert rec["error_kind"] == "zero_tail_mass" and rec["error"]
    assert rec["predicted"] == "B"
    assert set(rec["top_probs"]) == set("ABCD") and rec["top_probs"]["A"] == 0
    if phase == "cot":
        assert rec["reasoning"] == REASONING
    assert "ERROR" not in json.dumps({k: v for k, v in rec.items() if k not in ("error",)})
    stored = json.loads((tmp_path / "o.jsonl").read_text())
    assert stored["predicted"] == "B" and stored["error_kind"] == "zero_tail_mass"


@pytest.mark.parametrize("name", MC_RUNNERS)
def test_other_errors_do_not_write_error_text_into_reasoning(name, tmp_path, monkeypatch):
    import importlib
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000, raising=False)

    def down(**kw):
        raise RuntimeError("server down")

    rec = _mc_call(name, module, "cot", client(down), tmp_path / "o.jsonl")
    assert rec["error"] and rec["predicted"] is None and rec["top_probs"] is None
    assert not (rec["reasoning"] or "").startswith("ERROR")


# ---- 6. gsm8k infinite KL is flagged ----

def test_gsm8k_infinite_kl_cot_direct_is_flagged(tmp_path, monkeypatch):
    import importlib
    module = importlib.import_module("run_gsm8k")
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(module, "teacher_force", lambda *a, **k: [("5", {"5": 0.9}, 0.9)])
    monkeypatch.setattr(module, "kl_dist_vs_dist", lambda *a: math.inf)
    row = {"question": "q", "answer": "work\n#### 5"}
    cot = {"reasoning": "a\n\nb",
           "prompt_sha256": measures.prompt_sha256(module.COT_TEMPLATE.format(problem="q")),
           "ground_truth": "5"}
    out = tmp_path / "k.jsonl"
    module.process_kldiv(client(lambda **kw: None), row, 0, out, cot)
    stored = json.loads(out.read_text())
    assert stored["kl_cot_direct"] is None and stored["kl_cot_direct_infinite"] is True
    assert stored["kl_direct_cot_infinite"] is True


def test_gsm8k_finite_kl_is_not_flagged(tmp_path, monkeypatch):
    import importlib
    module = importlib.import_module("run_gsm8k")
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(module, "teacher_force", lambda *a, **k: [("5", {"5": 0.9}, 0.9)])
    monkeypatch.setattr(module, "kl_dist_vs_dist", lambda *a: 0.25)
    row = {"question": "q", "answer": "work\n#### 5"}
    cot = {"reasoning": "a\n\nb",
           "prompt_sha256": measures.prompt_sha256(module.COT_TEMPLATE.format(problem="q")),
           "ground_truth": "5"}
    out = tmp_path / "k.jsonl"
    module.process_kldiv(client(lambda **kw: None), row, 0, out, cot)
    stored = json.loads(out.read_text())
    assert stored["kl_cot_direct"] == 0.25 and stored["kl_cot_direct_infinite"] is False
