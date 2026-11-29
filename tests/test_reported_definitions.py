"""Robustness sign, missing-choice fill, mask-ratio resume, boxed parsing, B* columns."""
import importlib
import inspect
import json
import math
import sys

import pytest

import measures
from analysis import assemble, predictive_value
from runner_stubs import ROOT  # noqa: F401  (adds runner directories to sys.path)

LABELS = ("A", "B", "C", "D")


# ---- R = -JS ----

@pytest.mark.parametrize("robustness,draw", [("mask10", None), ("para", 0)])
def test_robustness_is_negative_js(tmp_path, robustness, draw):
    folder = (tmp_path / "kl_mask10_mmlu_t" if robustness == "mask10"
              else tmp_path / "abl_sent_mmlu_t")
    folder.mkdir()
    key = "js_cot_cotm" if robustness == "mask10" else "js_para"
    records = [{"question_id": "q", key: 0.25, "sel_indices": [0]},
               {"question_id": "missing", key: None, "sel_indices": [0]}]
    (folder / "x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    args = type("Args", (), {"robustness": robustness, "robustness_draw": draw})
    values = assemble.robustness_values(tmp_path, "mmlu", "t", args)
    assert values["q"][0] == -0.25
    assert values["missing"][0] is None


# ---- missing choice = tail mass spread over the unreturned vocabulary ----

def test_missing_choice_gets_uniform_share_of_unreturned_vocabulary():
    items = [("A", math.log(0.5)), ("B", math.log(0.2)), ("x", math.log(0.1))]
    dist, _ = measures.choice_distribution(items, LABELS, 1003)
    fill = 0.2 / 1000
    total = 0.7 + 2 * fill
    assert dist["C"] == dist["D"] == pytest.approx(fill / total)
    assert dist["A"] == pytest.approx(0.5 / total)


MC_RUNNERS = [
    "run_gpqa", "run_kl_mask10_gpqa", "run_mmlu_full", "run_mmlu_qwen3",
    "run_agieval", "run_mmlu_pro", "run_sentence_ablation", "run_sentence_ablation_all",
    "run_paraphrase", "run_paraphrase_gpqa", "run_full_paraphrase_gpqa",
    "run_protocol_controls",
]
UNKNOWN = "acme/unknown-7b"


class _Stop(Exception):
    pass


def _stop(*args, **kwargs):
    raise _Stop


def _main_config(monkeypatch, tmp_path, name, argv):
    """Run ``main()`` up to the first ``run_config.json`` write; return its fields."""
    module = importlib.import_module(name)
    seen = {}

    def capture(path, **fields):
        seen.update(fields)
        raise _Stop

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(measures, "write_run_config", capture)
    monkeypatch.setattr(measures, "MC_TOP_LOGPROBS", measures.MC_TOP_LOGPROBS)
    stubs = {"create_client": lambda *a: None, "load_dataset": lambda *a, **k: [],
             "load_data": lambda: [], "load_cot_results": lambda *a: {},
             "get_cot_source_dir": lambda *a: tmp_path, "DATA_PATH": str(tmp_path / "d.jsonl")}
    for attr, value in stubs.items():
        if hasattr(module, attr):
            monkeypatch.setattr(module, attr, value)
    for target in (module, getattr(module, "ablation", None)):
        for attr in ("MODEL", "PROVIDER", "VOCAB_SIZE", "HF_TOKEN", "JUDGE"):
            if target is not None and hasattr(target, attr):
                monkeypatch.setattr(target, attr, getattr(target, attr))
    (tmp_path / "d.jsonl").write_text("")
    args = [name, "--provider", "vllm", "--model", argv[0]] + argv[1:]
    if name in ("run_paraphrase", "run_paraphrase_gpqa"):
        args[2] = "openai"
    if name.startswith("run_sentence_ablation"):
        import run_sentence_ablation_all as ablation
        tag = ablation.make_model_tag(argv[0])
        cot = tmp_path / "results" / f"exp1_cot_gpqa_{tag}" / "gpqa.jsonl"
        cot.parent.mkdir(parents=True)
        cot.write_text("")
        monkeypatch.setitem(ablation.DATASETS["gpqa"], "load", lambda: [])
        monkeypatch.setattr(ablation, "create_client", lambda *a: None)
        if name == "run_sentence_ablation_all":
            args += ["--dataset", "gpqa"]
    if name == "run_full_paraphrase_gpqa":
        (tmp_path / "results" / f"exp1_cot_gpqa_{module.make_model_tag(argv[0])}").mkdir(parents=True)
        monkeypatch.setattr(module, "OpenAI", lambda: None)
    if name == "run_protocol_controls":
        import llm_client
        monkeypatch.setattr(llm_client, "create_client", lambda *a: None)
        args += ["--items", str(tmp_path / "d.jsonl"), "--out", str(tmp_path / "o.jsonl")]
    if name in ("run_paraphrase", "run_paraphrase_gpqa"):
        args += ["--mode", "mask"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(_Stop):
        module.main()
    return seen


@pytest.mark.parametrize("name", MC_RUNNERS)
def test_mc_runner_records_vocab_size(monkeypatch, tmp_path, name):
    cfg = _main_config(monkeypatch, tmp_path, name, [UNKNOWN, "--vocab_size", "999"])
    assert cfg["vocab_size"] == 999


@pytest.mark.parametrize("name", MC_RUNNERS)
def test_mc_runner_rejects_unknown_model_at_startup(monkeypatch, name):
    module = importlib.import_module(name)
    import llm_client
    for target in (module, llm_client, getattr(module, "ablation", None)):
        for attr in ("create_client", "load_dataset", "load_data",
                     "run_paraphrase_experiment", "run_experiment"):
            if target is not None and hasattr(target, attr):
                monkeypatch.setattr(target, attr, _stop)
        for attr in ("MODEL", "PROVIDER", "VOCAB_SIZE"):
            if target is not None and hasattr(target, attr):
                monkeypatch.setattr(target, attr, getattr(target, attr))
    monkeypatch.setattr(measures, "MC_TOP_LOGPROBS", measures.MC_TOP_LOGPROBS)
    args = [name, "--model", UNKNOWN]
    if name == "run_sentence_ablation_all":
        args += ["--dataset", "gpqa"]
    if name == "run_protocol_controls":
        args += ["--items", "missing.jsonl", "--out", "missing_out.jsonl"]
    if name in ("run_paraphrase", "run_paraphrase_gpqa"):
        args += ["--mode", "mask"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="--vocab_size"):
        module.main()


# ---- mask ratio and resume ----

def _existing(directory, ratio, body='{"question_id": "q"}\n'):
    directory.mkdir(parents=True, exist_ok=True)
    measures.write_run_config(directory, mask_ratio=ratio)
    (directory / "out.jsonl").write_text(body)


def test_check_mask_ratio(tmp_path):
    measures.check_mask_ratio(tmp_path / "absent", 0.05)
    _existing(tmp_path / "empty", 0.1, body="")
    measures.check_mask_ratio(tmp_path / "empty", 0.05)
    _existing(tmp_path / "used", 0.1)
    measures.check_mask_ratio(tmp_path / "used", 0.1)
    with pytest.raises(ValueError, match="mask_ratio"):
        measures.check_mask_ratio(tmp_path / "used", 0.05)


KL_RUNNERS = {
    "run_kl_mask10_gpqa": ("results", "gpqa"),
    "run_mmlu_full": ("results", "mmlu"),
    "run_mmlu_qwen3": ("results", "mmlu"),
    "run_math_test": ("results", "math_t"),
    "run_math_qwen3": ("results", "math_t"),
    "run_gsm8k": ("results", "gsm8k"),
    "run_omnimath_kl": ("ablation_0524", "omni"),
    "run_agieval": ("results", "agie"),
    "run_mmlu_pro": ("ablation_0524", "mmlupro"),
}
FIXED_RATIO = ("run_mmlu_qwen3", "run_math_qwen3")


@pytest.mark.parametrize('name',['run_kl_mask10_gpqa','run_mmlu_qwen3','run_math_qwen3'])
@pytest.mark.parametrize('phase',['cot','direct'])
def test_reasoning_run_config_records_actual_phase_and_mode(monkeypatch,tmp_path,name,phase):
    module=_prepare_main(monkeypatch,tmp_path,name)
    monkeypatch.setattr(sys,'argv',[name,'--model','Qwen/Qwen3-8B','--vocab_size','999',
                                   '--phase',phase,'--thinking-model'])
    module.main()
    configs=list(tmp_path.rglob('run_config.json'))
    assert len(configs)==1
    config=json.loads(configs[0].read_text())
    assert config['phase']==phase and config['thinking_model'] is True
    assert config['reasoning_protocol']=='qwen_enable_thinking'


def _prepare_main(monkeypatch, tmp_path, name):
    module = importlib.import_module(name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(measures, "MC_TOP_LOGPROBS", measures.MC_TOP_LOGPROBS)
    stubs = {"create_client": lambda *a: None, "load_dataset": lambda *a, **k: [],
             "load_data": lambda: [], "load_cot_results": lambda *a: {},
             "get_cot_source_dir": lambda *a: tmp_path, "DATA_PATH": str(tmp_path / "d.jsonl")}
    for attr, value in stubs.items():
        if hasattr(module, attr):
            monkeypatch.setattr(module, attr, value)
    for attr in ("MODEL", "PROVIDER", "VOCAB_SIZE", "HF_TOKEN", "JUDGE", "OUTDIR",
                 "MASK_RATIO", "THINKING_MODEL", "TOP_LOGPROBS"):
        if hasattr(module, attr):
            monkeypatch.setattr(module, attr, getattr(module, attr))
    (tmp_path / "d.jsonl").write_text("")
    return module


COT_FILES = {"gpqa": "gpqa.jsonl", "mmlu": "mmlu.jsonl", "math_t": "math_test.jsonl",
             "gsm8k": "gsm8k.jsonl", "omni": "omni.jsonl", "agie": "agieval.jsonl",
             "mmlupro": "mmlu_pro.jsonl", "math": "math.jsonl"}


@pytest.mark.parametrize("name", KL_RUNNERS)
def test_kl_phase_refuses_other_mask_ratio(monkeypatch, tmp_path, name):
    module = _prepare_main(monkeypatch, tmp_path, name)
    base, bench = KL_RUNNERS[name]
    tag = module.make_model_tag(UNKNOWN)
    cot = tmp_path / base / f"exp1_cot_{bench}_{tag}" / COT_FILES[bench]
    cot.parent.mkdir(parents=True)
    cot.write_text("")
    kl_dir = tmp_path / base / f"kl_mask10_{bench}_{tag}"
    _existing(kl_dir, 0.2)
    before = (kl_dir / "run_config.json").read_text()
    argv = [name, "--model", UNKNOWN, "--vocab_size", "999", "--phase", "kl"]
    if name not in FIXED_RATIO:
        argv += ["--mask_ratio", "0.05"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="mask_ratio"):
        module.main()
    assert (kl_dir / "run_config.json").read_text() == before


def test_all_phases_reuse_cot_and_direct_outputs(monkeypatch, tmp_path):
    module = _prepare_main(monkeypatch, tmp_path, "run_mmlu_full")
    tag = module.make_model_tag(UNKNOWN)
    for folder in ("exp1_cot", "exp2_direct"):
        d = tmp_path / "results" / f"{folder}_mmlu_{tag}"
        _existing(d, 0.1, body="")
        (d / "mmlu.jsonl").write_text('{"question_id": "mmlu_0", "error": null}\n')
    kl_dir = tmp_path / "results" / f"kl_mask10_mmlu_{tag}"
    _existing(kl_dir, 0.1, body="")
    (kl_dir / "kl_mask10.jsonl").write_text("")
    monkeypatch.setattr(sys, "argv", ["run_mmlu_full", "--model", UNKNOWN, "--vocab_size",
                                      "999", "--phase", "all", "--mask_ratio", "0.05"])
    module.main()
    config = kl_dir / "run_config.json"
    assert json.loads(config.read_text())["mask_ratio"] == 0.05


PARAPHRASE_RUNNERS = {
    "run_paraphrase": "exp3_mask_k10_{tag}",
    "run_paraphrase_gpqa": "exp3_mask_k10_gpqa_{tag}",
    "run_paraphrase_math": "exp3_mask_k10_math_{tag}",
    "run_paraphrase_omnimath": "exp3_mask_k10_omnimath_{tag}",
}


@pytest.mark.parametrize("name", PARAPHRASE_RUNNERS)
def test_paraphrase_mask_mode_refuses_other_mask_ratio(monkeypatch, tmp_path, name):
    module = _prepare_main(monkeypatch, tmp_path, name)
    out_dir = tmp_path / "results" / PARAPHRASE_RUNNERS[name].format(
        tag=module.make_model_tag(UNKNOWN))
    _existing(out_dir, 0.1)
    before = (out_dir / "run_config.json").read_text()
    argv = [name, "--model", UNKNOWN, "--vocab_size", "999", "--mode", "mask",
            "--mask_ratio", "0.105"]
    if name in ("run_paraphrase_math", "run_paraphrase_omnimath"):
        argv += ["--provider", "vllm"]  # token-id teacher forcing needs vLLM
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="mask_ratio"):
        module.main()
    assert (out_dir / "run_config.json").read_text() == before


# ---- \boxed ----

BOXED_RUNNERS = [
    "run_math_test", "run_math_qwen3", "run_js_cot_direct", "run_kl_dup_para",
    "run_kl_paraphrase", "run_kl_stepmask_para", "run_kl_duplicate_step", "run_paraphrase_math",
]


@pytest.mark.parametrize("name", BOXED_RUNNERS)
@pytest.mark.parametrize("solution,expected", [
    (r"so \boxed{\frac{1}{2}}.", r"\frac{1}{2}"),
    (r"\boxed{1} then \boxed{\sqrt{x^{2}}}", r"\sqrt{x^{2}}"),
    (r"\\boxed{\\frac{1}{2}}", r"\\frac{1}{2}"),
    (r"\\boxed{7} and \boxed{8}", "7"),
    (r"\boxed{3} then \boxed{4", "3"),
    ("no box here", ""),
])
def test_runner_boxed_parsing(name, solution, expected):
    assert importlib.import_module(name).extract_boxed_answer(solution) == expected


def test_ablation_math_loader_keeps_nested_braces(monkeypatch, tmp_path):
    import run_sentence_ablation_all as ablation
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "math_test.jsonl").write_text(
        json.dumps({"problem": "p", "solution": r"\boxed{\frac{1}{2}}"}) + "\n")
    assert ablation.load_math_t()[0]["answer_text"] == r"\frac{1}{2}"


# ---- B* ----

def test_b_star_does_not_duplicate_necessity():
    spec = predictive_value.model_specs()
    columns = {c for block in spec["B*"] for c in block}
    assert {"logp_gold_intact", "logp_gold_q", "logp_gold_product"} <= columns
    assert "N" not in columns, "N is only added by the +N models, never part of the B* baseline"
    assert not any("diff" in c for c in columns)
    assert "N" in {c for block in spec["B*+N"] for c in block}
