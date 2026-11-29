"""Runner fix pass: MC gold-outside-top-k, KL pairing, strict JSON, generation metadata, KL skips."""
import importlib
import json
import math
import sys
from types import SimpleNamespace

import pytest

import measures
from runner_stubs import ROOT, client, response  # noqa: F401  (adds runner directories to sys.path)

TRACE = "para one\n\npara two\n\npara three"
# Only "A" is returned and it holds all mass, so every other label gets zero completed probability.
ONLY_A = (("A", 1.0),)
MC_TOKENS = (("A", 0.7), ("B", 0.1), ("C", 0.1), ("D", 0.1))
SIMPLE_ROW = {"subject": "x", "question": "q", "choices": list("abcd"), "answer": 1}
GPQA_ROW = {"Question": "q", "High-level domain": "d"}
AGI_ROW = {"question_id": "a0", "task": "t", "question": "q", "choices": list("abcd"), "answer": 1}
PRO_ROW = {"question": "q", "options": list("abcd"), "answer": "B", "category": "c"}


def _gold_b(module, phase, fake, out):
    """Run ``process_cot`` / ``process_direct`` of ``module`` on an item whose gold letter is B."""
    name = module.__name__
    fn = getattr(module, f"process_{phase}")
    if name in ("run_gpqa", "run_kl_mask10_gpqa"):
        return fn(fake, GPQA_ROW, 0, out, list("abcd"), "B")
    if name == "run_agieval":
        return fn(fake, AGI_ROW, out)
    if name == "run_mmlu_pro":
        return fn(fake, PRO_ROW, 0, out)
    return fn(fake, SIMPLE_ROW, 0, out)


MC_RUNNERS = ["run_mmlu_full", "run_mmlu_qwen3", "run_gpqa", "run_kl_mask10_gpqa",
              "run_agieval", "run_mmlu_pro"]


def _load(name, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    return module


@pytest.mark.parametrize("phase", ["cot", "direct"])
@pytest.mark.parametrize("name", MC_RUNNERS)
def test_gold_outside_topk_with_full_mass_is_a_counted_error_record(tmp_path, monkeypatch, name, phase):
    module = _load(name, monkeypatch)
    out = tmp_path / "o.jsonl"
    rec = _gold_b(module, phase, client(lambda **kw: response("reasoning", ONLY_A)), out)
    assert rec["error_kind"] == measures.KIND_ZERO_TAIL_MASS
    assert rec["error"] and rec["correct_token_prob"] is None
    assert rec["predicted"] == "A" and rec["top_probs"]["B"] == 0  # kept for accuracy / JS
    assert json.loads(out.read_text())["error_kind"] == "zero_tail_mass"
    assert measures.is_final_error(rec)


@pytest.mark.parametrize("name", ["run_mmlu_full", "run_gpqa", "run_agieval"])
def test_gold_inside_topk_stays_error_free(tmp_path, monkeypatch, name):
    module = _load(name, monkeypatch)
    rec = _gold_b(module, "cot", client(lambda **kw: response("reasoning", MC_TOKENS)),
                  tmp_path / "o.jsonl")
    assert rec["error"] is None and rec["correct_token_prob"] == pytest.approx(0.1 / 1.0)


# ---- generation metadata (finish_reason, max_tokens) ----

def _with_finish(resp, reason):
    resp.choices[0].finish_reason = reason
    return resp


@pytest.mark.parametrize("name", MC_RUNNERS)
def test_mc_cot_record_has_finish_reason_and_max_tokens(tmp_path, monkeypatch, name):
    module = _load(name, monkeypatch)
    seen = []

    def create(**kw):
        seen.append(kw["max_tokens"])
        return _with_finish(response("reasoning", MC_TOKENS), "length")

    rec = _gold_b(module, "cot", client(create), tmp_path / "o.jsonl")
    assert rec["finish_reason"] == "length" and rec["max_tokens"] == seen[0] > 1


def test_open_cot_record_has_finish_reason_and_max_tokens(tmp_path, monkeypatch):
    module = importlib.import_module("run_math_test")
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(module, "JUDGE", None)
    monkeypatch.setattr(module, "teacher_force", lambda *a, **k: [])
    rec = module.process_cot(client(lambda **kw: _with_finish(response("5", (("5", 0.9),)), "stop")),
                             {"problem": "p", "answer": "5"}, 0, tmp_path / "o.jsonl")
    assert rec["finish_reason"] == "stop" and rec["max_tokens"] == 2048


# ---- trace-to-question pairing in the KL phase ----

def _mismatched(gold):
    return {"reasoning": TRACE, "prompt_sha256": measures.prompt_sha256("another question"),
            "ground_truth": gold}


def _no_call(**kw):
    raise AssertionError("a mismatched trace must not be sent to the model")


def _kl_mc(module, fake, out, cot):
    name = module.__name__
    if name == "run_kl_mask10_gpqa":
        return module.process_kl(fake, GPQA_ROW, 0, out, cot, list("abcd"), "B")
    if name == "run_agieval":
        return module.process_kl(fake, AGI_ROW, out, cot)
    if name == "run_mmlu_pro":
        return module.process_kl(fake, PRO_ROW, 0, out, cot)
    return module.process_kl(fake, SIMPLE_ROW, 0, out, cot)


@pytest.mark.parametrize("name", ["run_mmlu_full", "run_mmlu_qwen3", "run_kl_mask10_gpqa",
                                  "run_agieval", "run_mmlu_pro"])
def test_mc_kl_rejects_trace_generated_for_another_prompt(tmp_path, monkeypatch, name):
    module = _load(name, monkeypatch)
    out = tmp_path / "kl.jsonl"
    rec = _kl_mc(module, client(_no_call), out, _mismatched("B"))
    assert "different prompt" in rec["error"] and rec["kl_oh_cot"] is None
    assert json.loads(out.read_text())["error"] == rec["error"]


OPEN_ROWS = {
    "run_math_test": {"problem": "p", "answer": "5", "solution": ""},
    "run_math_qwen3": {"problem": "p", "answer": "5", "solution": ""},
    "run_omnimath_kl": {"problem": "p", "answer": "5", "solution": ""},
    "run_gsm8k": {"question": "p", "answer": "steps #### 5"},
}


@pytest.mark.parametrize("name", list(OPEN_ROWS))
def test_open_kl_rejects_trace_generated_for_another_prompt(tmp_path, monkeypatch, name):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    out = tmp_path / "kl.jsonl"
    rec = module.process_kl(client(_no_call), OPEN_ROWS[name], 0, out, _mismatched("5"))
    assert "different prompt" in rec["error"] and rec["kl_oh_cot"] is None


def test_gsm8k_kldiv_rejects_trace_generated_for_another_prompt(tmp_path, monkeypatch):
    module = importlib.import_module("run_gsm8k")
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    rec = module.process_kldiv(client(_no_call), OPEN_ROWS["run_gsm8k"], 0, tmp_path / "k.jsonl",
                               _mismatched("5"))
    assert "different prompt" in rec["error"]


# ---- strict JSON: no Infinity in any record ----

def test_gsm8k_kldiv_writes_null_for_infinite_kl(tmp_path, monkeypatch):
    module = importlib.import_module("run_gsm8k")
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    dist = {"5": 0.9}
    monkeypatch.setattr(module, "teacher_force", lambda *a, **k: [("5", dist, 0.9)])
    monkeypatch.setattr(module, "kl_dist_vs_dist", lambda *a: math.inf)
    row = OPEN_ROWS["run_gsm8k"]
    cot = {"reasoning": TRACE,
           "prompt_sha256": measures.prompt_sha256(module.COT_TEMPLATE.format(problem=row["question"])),
           "ground_truth": "5"}
    out = tmp_path / "k.jsonl"
    rec = module.process_kldiv(client(_no_call), row, 0, out, cot)
    assert rec["error"] is None if "error" in rec else True
    text = out.read_text()
    assert "Infinity" not in text and "NaN" not in text
    assert json.loads(text, parse_constant=lambda c: pytest.fail(c))["kl_cot_direct"] is None


# ---- KL phase run on its own: skipped items are counted and make the exit nonzero ----

def _kl_only_setup(monkeypatch, tmp_path, cot_lines):
    module = importlib.import_module("run_mmlu_full")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "mmlu_full.jsonl").write_text(json.dumps(SIMPLE_ROW) + "\n")
    cot_dir = tmp_path / "results" / "exp1_cot_mmlu_model"
    cot_dir.mkdir(parents=True)
    (cot_dir / "mmlu.jsonl").write_text(cot_lines)
    monkeypatch.setattr(module, "create_client", lambda *a: client(_no_call))
    monkeypatch.setattr(sys, "argv", ["run_mmlu_full", "--model", "fake/model", "--vocab_size", "1000",
                                      "--phase", "kl", "--provider", "vllm"])
    measures._COT_SKIPS.clear()
    return module


def test_kl_phase_exits_nonzero_when_cot_record_is_missing(monkeypatch, tmp_path, capsys):
    other = json.dumps({"question_id": "mmlu_9", "error": None, "reasoning": "x"})
    module = _kl_only_setup(monkeypatch, tmp_path, other + "\n")
    with pytest.raises(SystemExit) as stop:
        module.main()
    assert stop.value.code == 1
    assert "cot_record_missing: 1" in capsys.readouterr().err


def test_kl_phase_exits_zero_for_final_cot_error_but_prints_it(monkeypatch, tmp_path, capsys):
    final = json.dumps({"question_id": "mmlu_0", "error": "tail", "error_kind": "zero_tail_mass"})
    module = _kl_only_setup(monkeypatch, tmp_path, final + "\n")
    module.main()
    assert "cot_error_final: 1" in capsys.readouterr().err


def test_kl_phase_tolerates_truncated_last_cot_line(monkeypatch, tmp_path, capsys):
    final = json.dumps({"question_id": "mmlu_0", "error": "tail", "error_kind": "zero_tail_mass"})
    module = _kl_only_setup(monkeypatch, tmp_path, final + '\n{"question_id": "mmlu_1", "rea')
    module.main()
    assert "truncated" in capsys.readouterr().err


# ---- --dataset-revision ----

class _Stop(Exception):
    pass


@pytest.mark.parametrize("name,argv,extra", [
    ("run_gsm8k", ["--phase", "cot"], []),
    ("run_omnimath_kl", ["--phase", "cot"], []),
    ("run_mmlu_pro", ["--phase", "cot"], []),
    ("run_kl_mask10_gpqa", ["--phase", "cot"], []),
    ("run_omnimath", [], []),
    ("run_gpqa", ["--exp", "cot"], []),
])
def test_dataset_revision_is_passed_to_load_dataset(monkeypatch, tmp_path, name, argv, extra):
    module = importlib.import_module(name)
    seen = {}

    def fake_load(*a, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "load_dataset", fake_load)
    monkeypatch.setattr(module, "create_client", lambda *a: None)
    monkeypatch.setattr(sys, "argv", [name, "--model", "acme/x", "--vocab_size", "999", "--provider",
                                      "vllm", "--dataset-revision", "rev123", *argv])
    for attr in ("MODEL", "PROVIDER", "VOCAB_SIZE"):
        monkeypatch.setattr(module, attr, getattr(module, attr), raising=False)
    with pytest.raises(_Stop):
        module.main()
    assert seen.get("revision") == "rev123"
    monkeypatch.setattr(measures, "_DATASET_REVISION", measures._UNSET)
