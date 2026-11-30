"""Step edits, think blocks, probes, trace/question pairing and disabled off-protocol paths."""
import importlib
import json
import math
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

import llm_client
import measures
import paraphrase
import vllm_server
from runner_stubs import ROOT, client, response

TRACE = "  Step 1: alpha  beta.\nStep 2: gamma.\n\n\nStep 3: delta.\n"
STEPS = ["Step 1: alpha  beta.", "Step 2: gamma.", "Step 3: delta."]


# ---- step duplication / removal edit the raw trace ----

def test_step_spans_point_into_the_raw_trace():
    assert [TRACE[a:b] for a, b in paraphrase.step_spans(TRACE)] == STEPS


@pytest.mark.parametrize("idx,expected", [
    (0, "  Step 1: alpha  beta.\nStep 1: alpha  beta.\nStep 2: gamma.\n\n\nStep 3: delta.\n"),
    (1, "  Step 1: alpha  beta.\nStep 2: gamma.\n\n\nStep 2: gamma.\n\n\nStep 3: delta.\n"),
    (2, "  Step 1: alpha  beta.\nStep 2: gamma.\n\n\nStep 3: delta.\n\n\nStep 3: delta.\n"),
])
def test_duplicate_leaves_every_other_byte(monkeypatch, idx, expected):
    monkeypatch.setattr(paraphrase.random.Random, "randint", lambda self, a, b: idx)
    assert paraphrase.duplicate_one_step(TRACE, "k") == (expected, idx)


@pytest.mark.parametrize("idx,expected", [
    (0, "  Step 2: gamma.\n\n\nStep 3: delta.\n"),
    (1, "  Step 1: alpha  beta.\nStep 3: delta.\n"),
    (2, "  Step 1: alpha  beta.\nStep 2: gamma.\n"),
])
def test_removal_leaves_every_other_byte(monkeypatch, idx, expected):
    monkeypatch.setattr(paraphrase.random.Random, "randint", lambda self, a, b: idx)
    assert paraphrase.remove_one_step(TRACE, "k") == (expected, idx)


def test_single_step_is_duplicated_and_blank_trace_is_undefined():
    assert paraphrase.duplicate_one_step("only step\n", "k") == ("only step\n\nonly step\n", 0)
    assert paraphrase.duplicate_one_step("  \n ", "k") == (None, -1)
    assert paraphrase.remove_one_step("only step", "k") == ("", 0)


DUP_RUNNERS = ["run_kl_mask10_gpqa", "run_mmlu_full", "run_mmlu_qwen3",
               "run_math_test", "run_math_qwen3", "run_agieval", "run_mmlu_pro", "run_gsm8k",
               "run_omnimath_kl", "run_kl_dup_para", "run_kl_duplicate_step"]


@pytest.mark.parametrize("name", DUP_RUNNERS)
def test_runner_duplicates_a_single_step(name):
    out = importlib.import_module(name).duplicate_step("only step", "k")
    assert out[:2] == ("only step\n\nonly step", 0)


def test_mask_mode_only_replaces_tokens(monkeypatch, tmp_path):
    import run_paraphrase as R

    class NoParaphrase:
        def paraphrase(self, text):
            raise AssertionError("mask mode must not paraphrase any step")
    monkeypatch.setattr(R, "paraphraser", NoParaphrase())
    monkeypatch.setattr(R, "VOCAB_SIZE", 1000)
    import trace_masking
    monkeypatch.setattr(R, "MASK_SPEC", trace_masking.MaskSpec("word"))  # --mask_unit word
    trace = "Step 1: alpha  beta.\n\nStep 2: gamma delta.\n\nStep 3: eps."
    prompts = []

    def create(**kw):
        prompts.append(kw["messages"])
        return response("A", (("A", 0.9), ("B", 0.05), ("C", 0.03), ("D", 0.02)))
    row = {"question": "q", "subject": "s", "choices": ["w", "x", "y", "z"], "answer": 0}
    record = R.process_paraphrase(client(create), "m", row, 0, tmp_path / "o.jsonl", "s",
                                  {"reasoning": trace, "error": None}, 0, 1, "mask", mask_ratio=1.0)
    masked = record["paraphrased_reasoning"]
    assert prompts[0][1]["content"] == masked
    # every token replaced, every whitespace run (incl. the double space) kept byte for byte
    assert masked == re.sub(r"\S+", "<redacted_UNK>", trace)
    n_tokens = len(trace.split())
    assert record["transformations_applied"]["trace"] == f"{n_tokens}/{n_tokens} tokens masked"
    assert record["num_steps"] == 3


# ---- editor token limit ----

def test_editor_limit_does_not_cut_a_sentence():
    import run_sentence_ablation_all as R
    assert R.EDITOR_MAX_TOKENS >= 4096


# ---- thinking output ----

def _choice(content, **fields):
    return SimpleNamespace(message=SimpleNamespace(content=content, **fields))


def test_think_block_needs_a_closing_tag():
    assert llm_client.extract_think_block("<think>\n a \n</think>\n\nb") == "a"
    assert llm_client.extract_think_block("a\n</think>\nb") == "a"
    for text in ("<think> a", "plain", "<think></think>b"):
        with pytest.raises(ValueError, match="think"):
            llm_client.extract_think_block(text)


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_thinking_trace_reads_the_reasoning_parser_field(field):
    assert llm_client.thinking_trace(_choice("after", **{field: " trace "})) == "trace"
    with pytest.raises(ValueError, match="think"):
        llm_client.thinking_trace(_choice(None, **{field: "cut off"}))
    assert llm_client.thinking_trace(_choice("<think>t</think>x", **{field: None})) == "t"


def test_unclosed_think_block_is_an_error_record(monkeypatch, tmp_path):
    import run_gsm8k as R
    monkeypatch.setattr(R, "THINKING_MODEL", True)
    out = tmp_path / "cot.jsonl"
    record = R.process_cot(client(lambda **kw: response("<think> never closed")),
                           {"question": "q", "answer": "#### 4"}, 0, out)
    assert "think" in record["error"] and record["error_kind"] == "trace_truncated"
    assert R.load_completed_ids(out) == {"gsm_0"}  # deterministic: not retried


@pytest.mark.parametrize("model,provider,thinking,ok", [
    ("Qwen/Qwen2.5-7B-Instruct", "vllm", False, True),
    ("Qwen/Qwen3-8B", "vllm", True, True),
    ("Qwen/Qwen3-8B", "vllm", False, False),
    ("Qwen/Qwen3-8B", "openai", True, False),
    ("Qwen/Qwen2.5-7B-Instruct", "vllm", True, False),
    ("mistralai/Ministral-3-8B-Instruct-2512", "vllm", False, True),
    ("mistralai/Ministral-3-8B-Reasoning-2512", "vllm", False, False),
    ("mistralai/Ministral-3-8B-Reasoning-2512", "vllm", True, True),
])
def test_reasoning_support(model, provider, thinking, ok):
    if ok:
        llm_client.check_reasoning_support(model, provider, thinking)
    else:
        with pytest.raises(ValueError):
            llm_client.check_reasoning_support(model, provider, thinking)


def test_answer_only_use_of_qwen3_is_allowed():
    llm_client.check_reasoning_support("Qwen/Qwen3-8B", "vllm", generates_trace=False)


def _stop_at_client(monkeypatch, module, argv):
    """Run ``module.main`` up to client creation (``_Stop``) with heavy collaborators stubbed."""
    for name in ("MODEL", "PROVIDER", "TOP_LOGPROBS", "VOCAB_SIZE", "JUDGE", "MAX_WORKERS", "MASK_RATIO",
                 "N_PROBES", "THINKING_MODEL", "DATASET_KWARGS"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(module.measures, "resolve_vocab_size", lambda model, size: size or 1000)
    monkeypatch.setattr(module.measures, "openai_judge", lambda *a, **k: None)
    for name in ("create_client", "load_dataset"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, _raise_stop)
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


class _Stop(Exception):
    pass


def _raise_stop(*args, **kwargs):
    raise _Stop


EXTRA_ARGS = {"run_paraphrase": ["--mode", "mask"], "run_paraphrase_gpqa": ["--mode", "mask"],
              "run_sentence_ablation_all": ["--dataset", "mmlu"]}
# run_protocol_controls and run_js_cot_direct never generate a trace (no thinking switch to check).
RUNNERS_WITH_MAIN = [
    "run_gpqa", "run_kl_mask10_gpqa", "run_math_qwen3", "run_math_test", "run_mmlu_full",
    "run_mmlu_qwen3", "run_agieval", "run_gsm8k", "run_mmlu_pro", "run_omnimath_kl",
    "run_sentence_ablation_all", "run_paraphrase", "run_paraphrase_gpqa"]


@pytest.mark.parametrize("name", RUNNERS_WITH_MAIN)
def test_runners_reject_a_thinking_model_run_without_the_switch(monkeypatch, name):
    """check_reasoning_support runs before any client is created."""
    module = importlib.import_module(name)
    with pytest.raises(ValueError, match="thinking"):
        _stop_at_client(monkeypatch, module, ["--model", "Qwen/Qwen3-8B", *EXTRA_ARGS.get(name, [])])


# ---- teacher forcing conditions on the gold prefix ----

def test_teacher_forcing_needs_prefix_continuation():
    llm_client.require_prefix_continuation("vllm")
    for provider in ("openai", "litellm"):
        with pytest.raises(ValueError, match="vllm"):
            llm_client.require_prefix_continuation(provider)


def test_partial_utf8_token_is_not_a_prefix(monkeypatch):
    monkeypatch.setattr(vllm_server, "_post", lambda endpoint, payload: {"prompt": "�"})
    with pytest.raises(ValueError, match="token"):
        vllm_server.detokenize("m", [1])


def test_litellm_does_not_drop_parameters(monkeypatch):
    seen = SimpleNamespace(drop_params=None, completion=lambda **kw: SimpleNamespace(choices=[]))
    monkeypatch.setitem(sys.modules, "litellm", seen)
    llm_client.create_client("litellm").chat.completions.create(model="m")
    assert seen.drop_params is False


# ---- mask probes ----

MC_KL = ["run_kl_mask10_gpqa", "run_mmlu_full", "run_mmlu_qwen3", "run_agieval", "run_mmlu_pro"]


def _kl_item(monkeypatch, tmp_path, name, n_probes, reasoning=TRACE):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(module, "MASK_RATIO", 0.5)
    monkeypatch.setattr(module, "N_PROBES", n_probes)
    seen = []

    def create(**kw):
        trace = kw["messages"][1]["content"]
        seen.append(trace)
        top = "B" if "<redacted_UNK>" in trace and len(seen) % 2 == 0 else "A"
        other = "A" if top == "B" else "B"
        return response(top, ((top, 0.8), (other, 0.1), ("C", 0.05), ("D", 0.05)))

    cot = {"reasoning": reasoning, "predicted": "A", "ground_truth": "A", "error": None}
    out = tmp_path / f"{n_probes}.jsonl"
    fake = client(create)
    if name == "run_kl_mask10_gpqa":
        row = {"Question": "q", "High-level domain": "d"}
        record = module.process_kl(fake, row, 0, out, cot, ["w", "x", "y", "z"], "A")
    elif name == "run_agieval":
        row = {"question_id": "agie_0", "task": "t", "question": "q",
               "choices": ["w", "x", "y", "z"], "answer": 0}
        record = module.process_kl(fake, row, out, cot)
    elif name == "run_mmlu_pro":
        row = {"question": "q", "options": ["w", "x", "y", "z"], "answer": "A", "category": "c"}
        record = module.process_kl(fake, row, 0, out, cot)
    else:
        row = {"question": "q", "subject": "s", "choices": ["w", "x", "y", "z"], "answer": 0}
        record = module.process_kl(fake, row, 0, out, cot)
    return record, seen


@pytest.mark.parametrize("name", MC_KL)
def test_probes_average_js_and_record_agreement(monkeypatch, tmp_path, name):
    one, first = _kl_item(monkeypatch, tmp_path, name, 1)
    three, calls = _kl_item(monkeypatch, tmp_path, name, 3)
    assert len(first) == 6 and len(calls) == 12 and calls[:6] == first
    assert one["predicted_intact"] == "A" and len(one["predicted_probes"]) == 1
    assert len(three["predicted_probes"]) == 3
    assert three["agree_rate"] == pytest.approx(three["predicted_probes"].count("A") / 3)
    assert three["kl_oh_cot"] == one["kl_oh_cot"]
    same = measures.js_choice(*[measures.choice_distribution(
        [(t, math.log(p)) for t, p in
         ((top, 0.8), (o, 0.1), ("C", 0.05), ("D", 0.05))], "ABCD", 1000)[0]
        for top, o in (("A", "B"), ("B", "A"))], "ABCD")
    flipped = three["predicted_probes"].count("B")
    assert three["js_cot_cotm"] == pytest.approx(same * flipped / 3)


@pytest.mark.parametrize("name", MC_KL)
def test_blank_trace_has_no_dup_condition(monkeypatch, tmp_path, name):
    record, _ = _kl_item(monkeypatch, tmp_path, name, 1, reasoning=" \n ")
    assert record["js_dup_dupm"] is None and record["js_sm_smm"] is None


def test_check_n_probes(tmp_path):
    measures.write_run_config(tmp_path, mask_ratio=0.1, n_probes=1)
    (tmp_path / "out.jsonl").write_text("{}\n")
    measures.check_mask_ratio(tmp_path, 0.1, 1)
    with pytest.raises(ValueError, match="n_probes"):
        measures.check_mask_ratio(tmp_path, 0.1, 5)


@pytest.mark.parametrize("name", MC_KL)
def test_runner_n_probes_flag_reaches_the_module(monkeypatch, name):
    module = importlib.import_module(name)
    with pytest.raises(_Stop):
        _stop_at_client(monkeypatch, module, ["--model", "acme/m", "--n_probes", "3"])
    assert module.N_PROBES == 3
    with pytest.raises(SystemExit):
        _stop_at_client(monkeypatch, module, ["--model", "acme/m", "--n_probes", "0"])


# ---- traces pair with the question they were generated for ----

def test_check_pairing():
    record = {"prompt_sha256": measures.prompt_sha256("p"), "ground_truth": "A"}
    measures.check_pairing(record, "q", "p", "A")
    measures.check_pairing({"ground_truth": "A"}, "q", "p", "A")
    for args in (("other", "A"), ("p", "B")):
        with pytest.raises(ValueError, match="q"):
            measures.check_pairing(record, "q", *args)
    with pytest.raises(ValueError, match="prompt_sha256"):
        measures.check_pairing({"ground_truth": "A"}, "q", "p", require_prompt=True)


def test_mmlu_pro_cot_prompt_matches_the_ablation_prompt(monkeypatch, tmp_path):
    import run_mmlu_pro
    import run_sentence_ablation_all as ablation
    row = {"question": "q", "options": ["w", "x", "y"], "answer": "A", "category": "c"}
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "mmlu_pro.jsonl").write_text(json.dumps(row) + "\n")
    assert ablation.load_mmlupro()[0]["prompt"] == run_mmlu_pro.build_cot_prompt(row)


def test_ablation_refuses_a_trace_of_another_question(monkeypatch, tmp_path):
    import run_sentence_ablation_all as R
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(R, "VOCAB_SIZE", 1000)
    tag = R.make_model_tag(R.MODEL)
    cot = tmp_path / "results" / f"exp1_cot_mmlupro_{tag}" / "mmlu_pro.jsonl"
    cot.parent.mkdir(parents=True)
    cot.write_text(json.dumps({"question_id": "mmlupro_0", "reasoning": "r", "ground_truth": "A",
                               "prompt_sha256": measures.prompt_sha256("another")}) + "\n")
    monkeypatch.setitem(R.DATASETS["mmlupro"], "load", lambda: [
        {"question_id": "mmlupro_0", "mode": "mcq", "prompt": "this"}])
    monkeypatch.setattr(R, "make_editor", lambda model: pytest.fail("must stop before editing"))
    with pytest.raises(ValueError, match="mmlupro_0"):
        R.run(None, "mmlupro", SimpleNamespace(draw=0, editor_model="e"))


def test_math_paraphrase_reads_the_cot_runner_questions(monkeypatch, tmp_path):
    import run_paraphrase_math as R
    assert R.DATA_PATH == importlib.import_module("run_math_qwen3").DATA_PATH
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "math_test.jsonl").write_text(
        json.dumps({"problem": "p", "answer": "7"}) + "\n")
    cot = tmp_path / "results" / "exp1_cot_math_m" / "math.jsonl"
    cot.parent.mkdir(parents=True)
    cot.write_text(json.dumps({"question_id": "math_0", "reasoning": "r",
                               "ground_truth": "8"}) + "\n")
    monkeypatch.setattr(R, "create_client", lambda *a: None)
    monkeypatch.setattr(R, "VOCAB_SIZE", 1000)
    with pytest.raises(ValueError, match="math_0"):
        R.run_paraphrase_experiment("m", 1, paraphrase_mode="mask")


# ---- paths that differ from the published protocol are disabled ----

def _cli(script, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, str(ROOT / "additional_experiments" / script), *args],
                          capture_output=True, text=True, env=env)


@pytest.mark.parametrize("script", [
    "benchmarks/run_omnimath.py",
    "semantic_and_structural/run_full_paraphrase_gpqa.py",
    "semantic_and_structural/run_kl_paraphrase.py",
    "semantic_and_structural/run_kl_dup_para.py",
    "semantic_and_structural/run_kl_stepmask_para.py",
    "semantic_and_structural/run_kl_duplicate_step.py",
    "semantic_and_structural/run_paraphrase_math.py",
    "semantic_and_structural/run_paraphrase_omnimath.py",
    "semantic_and_structural/run_paraphrase.py",
])
def test_off_protocol_script_fails_clearly(script):
    result = _cli(script)
    assert result.returncode != 0 and "published protocol" in result.stderr


@pytest.mark.parametrize("script", ["semantic_and_structural/run_paraphrase.py",
                                    "semantic_and_structural/run_paraphrase_gpqa.py"])
@pytest.mark.parametrize("mode", ["rule", "llm"])
def test_off_protocol_paraphrase_mode_fails_clearly(script, mode):
    result = _cli(script, "--mode", mode)
    assert result.returncode != 0 and "published protocol" in result.stderr
