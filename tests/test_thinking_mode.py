"""--thinking-model and --mask_ratio on the benchmark and ablation runners."""
import importlib
import math
import sys
import types

import pytest

import llm_client
import vllm_server

BENCH = ["run_gsm8k", "run_omnimath_kl", "run_agieval", "run_mmlu_pro"]
OPEN = ["run_gsm8k", "run_omnimath_kl", "run_sentence_ablation_all"]


def _load(name):
    return importlib.import_module(name)


class _Stop(Exception):
    pass


def _stop(*args, **kwargs):
    raise _Stop


def _run_main_until_client(monkeypatch, module, argv):
    """Run ``module.main`` with ``argv`` up to client creation; globals are restored afterwards."""
    for name, value in (("THINKING_MODEL", False), ("MASK_RATIO", 0.1)):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
    for name in ("MODEL", "PROVIDER", "TOP_LOGPROBS", "VOCAB_SIZE", "JUDGE", "MAX_WORKERS", "DATASET_KWARGS"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(module.measures, "resolve_vocab_size", lambda model, size: size or 1000)
    monkeypatch.setattr(module.measures, "openai_judge", lambda *a, **k: None)
    monkeypatch.setattr(module, "check_reasoning_support", lambda *a, **k: None)
    if hasattr(module, "require_prefix_continuation"):
        monkeypatch.setattr(module, "require_prefix_continuation", lambda *a, **k: None)
    monkeypatch.setattr(module, "create_client", _stop)
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    with pytest.raises(_Stop):
        module.main()


@pytest.mark.parametrize("name", BENCH)
def test_benchmark_runner_switch_sets_thinking_model(monkeypatch, name):
    module = _load(name)
    _run_main_until_client(monkeypatch, module, ["--model", "acme/m", "--thinking-model"])
    assert module.THINKING_MODEL is True
    _run_main_until_client(monkeypatch, module, ["--model", "acme/m"])
    assert module.THINKING_MODEL is False


@pytest.mark.parametrize("name", ["run_gsm8k", "run_omnimath_kl", "run_agieval"])
def test_runner_mask_ratio_flag_reaches_the_module(monkeypatch, name):
    module = _load(name)
    _run_main_until_client(monkeypatch, module, ["--model", "acme/m", "--mask_ratio", "0.3"])
    assert module.MASK_RATIO == pytest.approx(0.3)


def test_ablation_runner_switch_sets_thinking_model(monkeypatch):
    import argparse
    module = _load("run_sentence_ablation_all")
    for name in ("THINKING_MODEL", "MODEL", "PROVIDER", "TOP_LOGPROBS", "VOCAB_SIZE", "MAX_WORKERS"):
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(module.measures, "MC_TOP_LOGPROBS", module.measures.MC_TOP_LOGPROBS)
    monkeypatch.setattr(module.measures, "resolve_vocab_size", lambda model, size: size or 1000)
    monkeypatch.setattr(module, "check_reasoning_support", lambda *a, **k: None)
    parser = argparse.ArgumentParser()
    module.add_arguments(parser)
    module.configure(parser.parse_args(["--thinking-model"]))
    assert module.THINKING_MODEL is True
    module.configure(parser.parse_args([]))
    assert module.THINKING_MODEL is False


def test_thinking_kwargs_and_block():
    assert llm_client.thinking_kwargs(False, True) == {}
    assert llm_client.thinking_kwargs(True, True) == {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
    assert llm_client.extract_think_block("<think> a </think> b") == "a"
    with pytest.raises(ValueError):
        llm_client.extract_think_block("plain")


@pytest.mark.parametrize("name", OPEN)
def test_thinking_teacher_forcing_uses_raw_prompt(monkeypatch, name):
    module = _load(name)
    monkeypatch.setattr(module, "THINKING_MODEL", True)
    monkeypatch.setattr(module, "PROVIDER", "vllm")
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    texts = []

    def tokenize(model, text, add_special_tokens=False):
        texts.append((text, add_special_tokens))
        return [9, 9] if add_special_tokens else [4, 2]

    monkeypatch.setattr(vllm_server, "tokenize", tokenize)
    monkeypatch.setattr(vllm_server, "tokenize_chat", lambda *a, **k: pytest.fail("chat template used"))
    prompts = []

    def create(**kw):
        prompts.append(kw["prompt"])
        logprobs = types.SimpleNamespace(top_logprobs=[{"token_id:4": math.log(0.5)}])
        return types.SimpleNamespace(choices=[types.SimpleNamespace(logprobs=logprobs)])

    fake = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    result = module.teacher_force(fake, [{"role": "user", "content": "q"}], "42")
    assert [tok for tok, _, _ in result] == ["token_id:4", "token_id:2"]
    raw = [text for text, special in texts if special]
    assert raw == ["<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"]
    assert prompts == [[9, 9], [9, 9, 4]]
    assert result[0][1] == {"token_id:4": pytest.approx(0.5)} and result[0][2] == pytest.approx(0.5)
