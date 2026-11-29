"""Exit status of the runners: missing CoT results and retryable-error-only runs (no network)."""
import importlib
import json
import sys

import pytest

import measures
from runner_stubs import client, response  # noqa: F401  (also puts the runner dirs on sys.path)

# (module, phase argument that reaches the CoT lookup)
KL_PHASE_RUNNERS = [
    ("run_mmlu_full", "kl"), ("run_mmlu_qwen3", "kl"), ("run_math_qwen3", "kl"),
    ("run_kl_mask10_gpqa", "kl"), ("run_math_test", "kl"), ("run_mmlu_pro", "kl"),
    ("run_agieval", "kl"), ("run_gsm8k", "kl"), ("run_gsm8k", "kldiv"),
    ("run_omnimath_kl", "kl"),
]


def _stub_main_environment(module, monkeypatch, tmp_path):
    empty = tmp_path / "data.jsonl"
    empty.write_text("")
    monkeypatch.setattr(module, "create_client", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(module, "load_data", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(module, "load_dataset", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(module, "check_reasoning_support", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(module, "require_prefix_continuation", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(measures, "openai_judge", lambda *a, **k: None)
    monkeypatch.setattr(module, "DATA_PATH", empty, raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("name,phase", KL_PHASE_RUNNERS)
def test_kl_phase_without_cot_results_exits_nonzero(tmp_path, monkeypatch, name, phase):
    module = importlib.import_module(name)
    _stub_main_environment(module, monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [name, "--phase", phase, "--vocab_size", "1000",
                                      "--outdir", str(tmp_path / "out")]
                        if name in ("run_mmlu_pro", "run_omnimath_kl")
                        else [name, "--phase", phase, "--vocab_size", "1000"])
    with pytest.raises(SystemExit) as info:
        module.main()
    assert info.value.code not in (0, None)
    assert "CoT results not found" in str(info.value.code) and "--phase cot" in str(info.value.code)


@pytest.mark.parametrize("error_kind,expected", [(None, 1), ("zero_tail_mass", 0)])
def test_run_that_writes_only_error_records_exit_status(tmp_path, error_kind, expected, capsys):
    out = tmp_path / "phase.jsonl"
    measures.write_run_config(out, model="m", top_logprobs=5, vocab_size=10)

    def process(question_id):  # stands in for a runner's process_*: records the error, returns
        with open(out, "a") as f:
            f.write(json.dumps({"question_id": question_id, "error": "boom",
                                "error_kind": error_kind}) + "\n")

    for i in range(3):
        process(f"q{i}")
    if not expected:  # final rejections among many usable records stay below the rate threshold
        with open(out, "a") as f:
            f.writelines(json.dumps({"question_id": f"ok{i}", "error": None, "error_kind": None}) + "\n"
                         for i in range(97))
    if expected:
        with pytest.raises(SystemExit) as info:
            measures.exit_on_failures([])
        assert info.value.code == 1
        assert "3 retryable error record" in capsys.readouterr().err
    else:
        measures.exit_on_failures([])


@pytest.mark.parametrize("error_kind,expected", [(None, 1), ("zero_tail_mass", 0)])
def test_runner_main_exit_status_follows_written_error_records(
        tmp_path, monkeypatch, error_kind, expected):
    module = importlib.import_module("run_mmlu_pro")
    _stub_main_environment(module, monkeypatch, tmp_path)
    monkeypatch.setattr(module, "load_data", lambda: [
        {"question": "q", "options": list("abcd"), "answer": "A", "category": "c"}] * 60)

    def process_cot(client_, row, idx, output_path):
        usable = error_kind is not None and idx > 0  # one final rejection among usable records
        with open(output_path, "a") as f:
            f.write(json.dumps({"question_id": f"mmlupro_{idx}", "error": None if usable else "boom",
                                "error_kind": None if usable else error_kind}) + "\n")

    monkeypatch.setattr(module, "process_cot", process_cot)
    monkeypatch.setattr(sys, "argv", ["run_mmlu_pro", "--phase", "cot", "--vocab_size", "1000",
                                      "--outdir", str(tmp_path / "out")])
    if expected:
        with pytest.raises(SystemExit) as info:
            module.main()
        assert info.value.code == 1
    else:
        module.main()


def test_mmlu_pro_invalid_gold_is_an_error_record_without_requests(tmp_path):
    module = importlib.import_module("run_mmlu_pro")
    calls = []

    def create(**kw):
        calls.append(kw)
        raise AssertionError("no request may be sent")

    row = {"question": "q", "options": list("abcd"), "answer": "Z", "category": "c"}
    for runner in (lambda out: module.process_cot(client(create), row, 0, out),
                   lambda out: module.process_direct(client(create), row, 0, out)):
        out = tmp_path / "o.jsonl"
        out.unlink(missing_ok=True)
        record = runner(out)
        assert record["error"] and "ground_truth" in record["error"]
        assert record["error_kind"] is None and record["correct_token_prob"] is None
    kl = module.process_kl(client(create), row, 0, tmp_path / "kl.jsonl", {"reasoning": "a\n\nb"})
    assert kl["error"] and kl["error_kind"] is None
    assert calls == []


def test_sentence_ablation_mc_invalid_gold_raises_before_any_request():
    module = importlib.import_module("run_sentence_ablation_all")
    row = {"question_id": "q", "mode": "mcq", "letters": list("ABCD"), "prompt": "p",
           "followup": "f"}
    cot = {"reasoning": "step one. step two.", "ground_truth": "Z"}
    with pytest.raises(ValueError, match="label set"):
        module._compute_item(None, None, row, cot, 0)
