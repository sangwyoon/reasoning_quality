"""Runner fixes: distinct Dup/SM seeds, undefined SM, null gold answers, error_kind (no network)."""
import importlib
import json

import pytest

from runner_stubs import client, response
from test_failure_records import MC_KL_RUNNERS, MC_TOKENS, TRACE, _kl

OPEN_KL_RUNNERS = ["run_math_test", "run_math_qwen3", "run_gsm8k", "run_omnimath_kl"]
ALL_KL_RUNNERS = MC_KL_RUNNERS + OPEN_KL_RUNNERS
SEED_TRACE = "para one\n\npara two\n\npara three"


def _mc_client():
    return client(lambda **kw: response("x", MC_TOKENS))


def _open_row(name):
    answer = "worked solution\n#### 2" if name == "run_gsm8k" else "2"
    return {"problem": "q", "question": "q", "answer": answer, "solution": "2"}


def _stub_open_teacher_force(module, monkeypatch, seen=None):
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)

    def teacher_force(_client, messages, _gold):
        if seen is not None:
            seen.append(messages[1]["content"])
        return [("2", {"2": 0.5, "x": 0.5}, 1.0)]

    monkeypatch.setattr(module, "teacher_force", teacher_force)


def _run_kl(name, module, tmp_path, monkeypatch, trace=SEED_TRACE, seen=None):
    out = tmp_path / "kl.jsonl"
    if name in OPEN_KL_RUNNERS:
        _stub_open_teacher_force(module, monkeypatch, seen)
        return module.process_kl(None, _open_row(name), 0, out, {"reasoning": trace})
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    return _kl(module, _mc_client(), out, {"reasoning": trace})


@pytest.mark.parametrize("name", ALL_KL_RUNNERS)
def test_dup_and_sm_use_distinct_seeds(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    seeds = {}
    real_dup, real_sm = module.duplicate_step, module.remove_one_step

    def spy(label, real):
        def wrapped(reasoning, seed):
            seeds[label] = seed
            return real(reasoning, seed)
        return wrapped

    monkeypatch.setattr(module, "duplicate_step", spy("dup", real_dup))
    monkeypatch.setattr(module, "remove_one_step", spy("sm", real_sm))
    _run_kl(name, module, tmp_path, monkeypatch)
    assert seeds["dup"] != seeds["sm"]
    assert seeds["dup"].endswith("_dup") and seeds["sm"].endswith("_sm")
    assert seeds["dup"][:-4] == seeds["sm"][:-3]  # same item base, different stream


def test_distinct_seeds_do_not_force_equal_indices():
    import paraphrase
    trace = "\n\n".join(f"step {i}" for i in range(12))
    pairs = [(paraphrase.duplicate_one_step(trace, f"{b}_dup")[1],
              paraphrase.remove_one_step(trace, f"{b}_sm")[1]) for b in range(60)]
    assert any(d != s for d, s in pairs)


@pytest.mark.parametrize("name", ALL_KL_RUNNERS)
def test_undefined_sm_is_recorded_not_sent(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "remove_one_step", lambda reasoning, seed: (None, -1))
    seen = []
    rec = _run_kl(name, module, tmp_path, monkeypatch, seen=seen)
    assert rec.get("error") is None
    assert rec["sm_defined"] is False and rec["dup_defined"] is True
    assert rec["kl_oh_sm"] is None and rec["js_sm_smm"] is None
    assert "" not in seen and None not in seen


@pytest.mark.parametrize("name", ["run_math_test", "run_math_qwen3", "run_gsm8k", "run_omnimath_kl"])
def test_null_gold_answer_is_error_record(name, tmp_path):
    module = importlib.import_module(name)
    row = {**_open_row(name), "answer": None}
    rec = module.process_kl(client(lambda **kw: None), row, 0, tmp_path / "kl.jsonl",
                            {"reasoning": SEED_TRACE})
    assert "answer" in rec["error"] and rec["kl_oh_cot"] is None


@pytest.mark.parametrize("answer", [None, 7, -1, True, "A"])
def test_agieval_invalid_gold_index_is_error_record(tmp_path, answer):
    module = importlib.import_module("run_agieval")
    row = {"question_id": "a0", "task": "t", "question": "q", "choices": list("abcd"),
           "answer": answer}
    rec = module.process_kl(_mc_client(), row, tmp_path / "kl.jsonl", {"reasoning": SEED_TRACE})
    assert "gold answer" in rec["error"] and rec["kl_oh_cot"] is None


def _duplicate_text_client():
    dup = response("x", (("A", 0.5), ("A", 0.3), ("B", 0.1)))
    return client(lambda **kw: dup)


@pytest.mark.parametrize("name", MC_KL_RUNNERS)
def test_duplicate_token_text_error_record_has_kind(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    rec = _kl(module, _duplicate_text_client(), tmp_path / "kl.jsonl", {"reasoning": SEED_TRACE})
    assert rec["error"] and "duplicate returned token text" in rec["error"]
    assert rec["error_kind"] == "duplicate_token_text"
    assert json.loads((tmp_path / "kl.jsonl").read_text())["error_kind"] == "duplicate_token_text"


@pytest.mark.parametrize("name", OPEN_KL_RUNNERS)
def test_zero_reference_probability_error_record_has_kind(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 10)
    monkeypatch.setattr(module, "teacher_force",
                        lambda *a: [("2", {"2": 0.0, "x": 1.0}, 1.0)])
    rec = module.process_kl(None, _open_row(name), 0, tmp_path / "kl.jsonl", {"reasoning": SEED_TRACE})
    assert "reference probability must be positive" in rec["error"]
    assert rec["error_kind"] == "zero_tail_mass"


@pytest.mark.parametrize("name", MC_KL_RUNNERS)
def test_empty_message_exception_is_still_recorded(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)

    def blank(**kw):
        raise KeyError()

    rec = _kl(module, client(blank), tmp_path / "kl.jsonl", {"reasoning": TRACE})
    assert rec["error"] and "KeyError" in rec["error"]
    assert rec["error_kind"] is None


def test_main_exits_nonzero_and_logs_item_when_worker_raises(monkeypatch, tmp_path, capsys):
    import sys
    from test_reported_definitions import _prepare_main
    module = _prepare_main(monkeypatch, tmp_path, "run_mmlu_full")
    row = {"subject": "x", "question": "q", "choices": list("abcd"), "answer": 0}
    monkeypatch.setattr(module, "load_data", lambda: [row])

    def boom(*args):
        raise KeyError()

    monkeypatch.setattr(module, "process_cot", boom)
    monkeypatch.setattr(sys, "argv", ["run_mmlu_full", "--model", "acme/unknown-7b",
                                      "--vocab_size", "999", "--phase", "cot"])
    with pytest.raises(SystemExit) as info:
        module.main()
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert "mmlu_0" in err and "KeyError()" in err


@pytest.mark.parametrize("name", ["run_mmlu_full", "run_mmlu_qwen3"])
def test_direct_phase_duplicate_token_text_record_has_kind(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    row = {"subject": "x", "question": "q", "choices": list("abcd"), "answer": 0}
    rec = module.process_direct(_duplicate_text_client(), row, 0, tmp_path / "direct.jsonl")
    assert rec["error_kind"] == "duplicate_token_text"


# ---- round 2: every early return of main() still exits nonzero after worker crashes ----

PHASE_ALL_RUNNERS = ["run_mmlu_full", "run_mmlu_qwen3", "run_math_test", "run_math_qwen3",
                     "run_kl_mask10_gpqa", "run_agieval", "run_gsm8k", "run_mmlu_pro", "run_omnimath_kl"]


@pytest.mark.parametrize("name", PHASE_ALL_RUNNERS)
def test_phase_all_exits_nonzero_when_every_worker_crashes(name, monkeypatch, tmp_path, capsys):
    import sys
    import measures
    from test_reported_definitions import _prepare_main
    module = _prepare_main(monkeypatch, tmp_path, name)
    row = {"subject": "x", "question": "q", "choices": list("abcd"), "answer": 0,
           "problem": "p", "solution": "2", "question_id": "q0", "options": list("abcd"),
           "Question": "q", "Correct Answer": "a", "Incorrect Answer 1": "b",
           "Incorrect Answer 2": "c", "Incorrect Answer 3": "d", "category": "x", "src": "x"}
    (tmp_path / "d.jsonl").write_text(json.dumps(row) + "\n")
    for attr in ("load_data",):
        if hasattr(module, attr):
            monkeypatch.setattr(module, attr, lambda: [row])
    if hasattr(module, "load_dataset"):
        monkeypatch.setattr(module, "load_dataset", lambda *a, **k: [row])
    for attr in ("check_reasoning_support", "require_prefix_continuation"):
        if hasattr(module, attr):
            monkeypatch.setattr(module, attr, lambda *a, **k: None)
    monkeypatch.setattr(measures, "resolve_vocab_size", lambda *a, **k: 999)

    def boom(*args, **kwargs):
        raise KeyError()

    for attr in ("process_cot", "process_direct", "process_kl", "process_kldiv"):
        if hasattr(module, attr):
            monkeypatch.setattr(module, attr, boom)
    monkeypatch.setattr(sys, "argv", [name, "--model", "acme/unknown-7b", "--vocab_size", "999",
                                      "--phase", "all"])
    with pytest.raises(SystemExit) as info:
        module.main()
    assert info.value.code == 1


# ---- round 2: resume treats deterministic rejections as completed ----

def _all_runner_modules():
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    dirs = [root, root / "additional_experiments" / "benchmarks",
            root / "additional_experiments" / "semantic_and_structural"]
    return sorted(p.stem for d in dirs for p in d.glob("run_*.py")
                  if "def load_completed_ids" in p.read_text())


@pytest.mark.parametrize("name", _all_runner_modules())
def test_load_completed_ids_counts_final_rejections(name, tmp_path):
    module = importlib.import_module(name)
    out = tmp_path / "r.jsonl"
    rows = [
        {"question_id": "ok", "error": None, "is_correct_orig": True},
        {"question_id": "zero", "error": "MeasureError: z", "error_kind": "zero_tail_mass"},
        {"question_id": "dup", "error": "MeasureError: d", "error_kind": "duplicate_token_text"},
        {"question_id": "net", "error": "RuntimeError: down", "error_kind": None},
        {"question_id": "inv", "error": "MeasureError: i", "error_kind": "invalid_reference_probability"},
    ]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert module.load_completed_ids(out) == {"ok", "zero", "dup"}


# ---- round 2: null gold answers ----

def test_omnimath_kl_null_gold_writes_error_record_in_every_phase(tmp_path):
    module = importlib.import_module("run_omnimath_kl")
    row = {"problem": "q", "answer": None}
    calls = []
    for phase, call in (("cot", lambda p: module.process_cot(None, row, 0, p)),
                        ("direct", lambda p: module.process_direct(None, row, 0, p)),
                        ("kl", lambda p: module.process_kl(None, row, 0, p, {"reasoning": SEED_TRACE}))):
        path = tmp_path / f"{phase}.jsonl"
        rec = call(path)
        stored = json.loads(path.read_text().splitlines()[0])
        assert rec["error"] and stored["error"] and stored["error_kind"] is None
        assert stored.get("ground_truth") in (None, "")
        assert stored["ground_truth"] != "None"
        calls.append(phase)
    assert calls == ["cot", "direct", "kl"]


@pytest.mark.parametrize("answer", [None, 7, -1, "A"])
def test_agieval_invalid_gold_writes_error_record_in_every_phase(tmp_path, answer):
    module = importlib.import_module("run_agieval")
    row = {"question_id": "a0", "task": "t", "question": "q", "choices": list("abcd"), "answer": answer}
    for phase, call in (("cot", lambda p: module.process_cot(None, row, p)),
                        ("direct", lambda p: module.process_direct(None, row, p)),
                        ("kl", lambda p: module.process_kl(None, row, p, {"reasoning": SEED_TRACE}))):
        path = tmp_path / f"{phase}.jsonl"
        call(path)
        stored = json.loads(path.read_text().splitlines()[0])
        assert stored["error"] and stored["error_kind"] is None and stored["ground_truth"] is None


# ---- round 2: live semantic_and_structural runners surface worker failures ----

def test_sentence_ablation_all_main_exits_nonzero_and_records_kind(monkeypatch, tmp_path):
    import sys
    import measures
    import run_sentence_ablation_all as A
    from test_sentence_ablation import MC_ROW, TRACE as ABL_TRACE
    monkeypatch.chdir(tmp_path)
    for attr in ("MODEL", "PROVIDER", "VOCAB_SIZE", "JUDGE"):
        monkeypatch.setattr(A, attr, getattr(A, attr))
    monkeypatch.setattr(measures, "MC_TOP_LOGPROBS", measures.MC_TOP_LOGPROBS)
    monkeypatch.setitem(A.DATASETS["gpqa"], "load", lambda: [MC_ROW])
    monkeypatch.setattr(A, "create_client", lambda provider: None)
    monkeypatch.setattr(A, "make_editor", lambda model: None)
    cot = tmp_path / "results" / "exp1_cot_gpqa_m" / "gpqa.jsonl"
    cot.parent.mkdir(parents=True)
    cot.write_text(json.dumps({"question_id": "gpqa_0", "reasoning": ABL_TRACE,
                               "ground_truth": "A"}) + "\n")

    def boom(*args, **kwargs):
        raise KeyError()

    monkeypatch.setattr(A, "process_item", boom)
    monkeypatch.setattr(sys, "argv", ["run_sentence_ablation_all", "--dataset", "gpqa", "--model", "m",
                                      "--vocab_size", "1000"])
    with pytest.raises(SystemExit) as info:
        A.main()
    assert info.value.code == 1


@pytest.mark.parametrize("name,call", [
    ("run_sentence_ablation_all",
     lambda m, p: m.process_item(None, None, {"question_id": "q"}, {"ground_truth": "A"}, p)),
    ("run_js_cot_direct", lambda m, p: m.process_item(None, {"type": "t"}, 0, p, {})),
])
def test_live_semantic_runner_error_records_carry_kind(name, call, tmp_path, monkeypatch):
    import measures
    module = importlib.import_module(name)

    def reject(*args, **kwargs):
        raise measures.MeasureError("tail mass is zero", kind="zero_tail_mass")

    monkeypatch.setattr(module, "_compute_item", reject)
    path = tmp_path / "r.jsonl"
    rec = call(module, path)
    assert rec["error_kind"] == "zero_tail_mass" and rec["error"].startswith("MeasureError: ")
    assert json.loads(path.read_text().splitlines()[0])["error_kind"] == "zero_tail_mass"
