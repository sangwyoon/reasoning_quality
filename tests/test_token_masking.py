"""Masking in units of model-tokenizer tokens (trace_masking)."""
import glob
import json
import random
import re
import tempfile
from pathlib import Path

import pytest

import measures
import paraphrase
import trace_masking as TM
from conftest import fake_trace_tokenizer

UNK = TM.UNK
ROOT = Path(__file__).resolve().parent.parent
HUB = Path.home() / ".cache" / "huggingface" / "hub"


def spans_tokenizer(spans_of, name="spans"):
    def encode(text):
        spans = spans_of(text)
        return list(range(len(spans))), spans
    return TM.TraceTokenizer(kind="fake", name=name, sha256="1" * 64, encode=encode)


def replay(text, selected):
    """``text`` with each selected span replaced by UNK."""
    out, pos = [], 0
    for s, e in selected:
        out += [text[pos:s], UNK]
        pos = e
    return "".join(out + [text[pos:]])


def check_preserved(masker, text):
    masked, selected, total = masker.mask_spans(text)
    assert masked == replay(text, selected)
    for s, e in selected:
        core = text[s:e]
        assert core and core == core.strip()
    assert len(selected) <= total
    return masked, selected, total


# ---- unit construction -----------------------------------------------------------------

def test_leading_space_tokens_keep_their_space():
    masker = TM.ModelTokenMasker(1.0, random.Random(0), fake_trace_tokenizer())
    assert masker.mask("Hell worl  ok\n\nnext") == (
        f"{UNK} {UNK}  {UNK}\n\n{UNK}", 4, 4)


def test_long_words_are_split_into_tokens_not_words():
    masker = TM.ModelTokenMasker(1.0, random.Random(0), fake_trace_tokenizer())
    masked, n, total = masker.mask("abcdefgh x")
    assert masked == f"{UNK}{UNK} {UNK}" and (n, total) == (3, 3)


def test_whitespace_only_tokens_are_not_eligible_and_draw_nothing():
    tok = spans_tokenizer(lambda t: [(0, 1), (1, 3), (3, 4)])  # "a", "  ", "b"
    rng = random.Random(5)
    masked, n, total = TM.ModelTokenMasker(1.0, rng, tok).mask("a  b")
    assert (masked, n, total) == (f"{UNK}  {UNK}", 2, 2)
    reference = random.Random(5)
    reference.random(); reference.random()
    assert rng.random() == reference.random()


def test_overlapping_byte_spans_form_one_unit_and_zero_width_spans_are_dropped():
    # three byte-fallback pieces of one character share the span (1, 2)
    tok = spans_tokenizer(lambda t: [(0, 1), (1, 2), (1, 2), (1, 2), (2, 2), (2, 3)])
    masked, n, total = TM.ModelTokenMasker(1.0, random.Random(0), tok).mask("a㉿b")
    assert (masked, n, total) == (UNK * 3, 3, 3)
    assert TM.merge_spans("a㉿b", [(1, 2), (0, 2), (2, 3)]) == [(0, 2), (2, 3)]


def test_uncovered_characters_are_kept():
    tok = spans_tokenizer(lambda t: [(0, 1), (2, 3)])
    assert TM.ModelTokenMasker(1.0, random.Random(0), tok).mask("a\x00b") == (f"{UNK}\x00{UNK}", 2, 2)


def test_offsets_outside_the_text_raise():
    tok = spans_tokenizer(lambda t: [(0, 9)])
    with pytest.raises(TM.MaskTokenizerError):
        TM.ModelTokenMasker(0.5, random.Random(0), tok).mask("abc")


def test_empty_or_blank_text_needs_no_tokenizer_call():
    def boom(text):
        raise AssertionError("tokenizer called")
    tok = TM.TraceTokenizer(kind="fake", name="x", sha256="2" * 64, encode=boom)
    for text in ("", "  \n"):
        assert TM.ModelTokenMasker(0.5, random.Random(0), tok).mask(text) == (text, 0, 0)


def test_ratio_zero_is_identity_and_seed_is_deterministic():
    text = "Step 1: compute 12345 + 6789 =  19134.\n\nStep 2: done"
    tok = fake_trace_tokenizer()
    assert TM.ModelTokenMasker(0.0, random.Random(1), tok).mask(text)[0] == text
    a = TM.ModelTokenMasker(0.3, random.Random(7), tok).mask(text)
    assert a == TM.ModelTokenMasker(0.3, random.Random(7), tok).mask(text)
    assert any(TM.ModelTokenMasker(0.3, random.Random(s), tok).mask(text) != a for s in range(8))


def test_invalid_ratio_and_missing_tokenizer_raise():
    with pytest.raises(ValueError):
        TM.ModelTokenMasker(1.5, random.Random(0), fake_trace_tokenizer())
    with pytest.raises(TM.MaskTokenizerError):
        TM.ModelTokenMasker(0.1, random.Random(0), None)


def test_server_check_mismatch_raises_and_match_is_cached():
    calls = []

    def served(text):
        calls.append(text)
        return [0, 1]
    good = spans_tokenizer(lambda t: [(0, 1), (1, 2)])
    good._server_check, good.server_check_name = served, "vllm /tokenize ids"
    masker = TM.ModelTokenMasker(0.5, random.Random(0), good)
    masker.mask("ab"); masker.mask("ab")
    assert calls == ["ab"]
    bad = spans_tokenizer(lambda t: [(0, 2)])
    bad._server_check = served
    with pytest.raises(TM.MaskTokenizerError, match="disagrees"):
        TM.ModelTokenMasker(0.5, random.Random(0), bad).mask("ab")


# ---- MaskSpec / loading -------------------------------------------------------------------

@pytest.mark.real_mask_tokenizer
def test_require_spec_without_a_spec_fails():
    with pytest.raises(TM.MaskTokenizerError):
        TM.require_spec(None)


def test_mask_spec_word_matches_previous_masker_and_records_unit():
    text = "alpha beta  gamma\ndelta"
    word = TM.MaskSpec("word")
    assert word.mask(text, 0.4, random.Random(3)) == paraphrase.TokenMasker(0.4, random.Random(3)).mask(text)
    assert word.config() == {"mask_unit": "word", "mask_tokenizer": None}
    token = TM.MaskSpec("token", fake_trace_tokenizer())
    assert token.config()["mask_tokenizer"]["kind"] == "fake"
    assert token.record_fields() == {"mask_unit": "token", "mask_tokenizer": "fake:fake-chunk4@sha256:" + "0" * 16}
    with pytest.raises(TM.MaskTokenizerError):
        TM.MaskSpec("token")
    with pytest.raises(ValueError):
        TM.MaskSpec("char")


def test_default_unit_is_token_and_cli_accepts_both_spellings():
    import argparse
    p = argparse.ArgumentParser()
    TM.add_mask_arguments(p)
    assert p.parse_args([]).mask_unit == "token"
    assert p.parse_args(["--mask_unit", "word"]).mask_unit == "word"
    assert p.parse_args(["--mask-unit", "word"]).mask_unit == "word"


@pytest.mark.real_mask_tokenizer
def test_unknown_openai_model_fails_instead_of_word_masking():
    with pytest.raises(TM.MaskTokenizerError, match="--mask_unit word"):
        TM.build_mask_spec("token", model="acme/unknown-7b", provider="litellm")
    with pytest.raises(TM.MaskTokenizerError):
        TM.build_mask_spec("token", model="m", provider="anthropic")
    with pytest.raises(TM.MaskTokenizerError):
        TM.build_mask_spec("word", model="m", provider="vllm", tokenizer_source="x")


@pytest.mark.real_mask_tokenizer
def test_missing_tokenizers_package_fails_loudly(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tokenizers":
            raise ImportError("no tokenizers")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(TM.MaskTokenizerError, match="tokenizers"):
        TM.build_mask_spec("token", model="Qwen/Qwen3-8B", provider="vllm")


@pytest.mark.real_mask_tokenizer
def test_unloadable_tokenizer_fails_loudly(tmp_path):
    pytest.importorskip("tokenizers")
    with pytest.raises(TM.MaskTokenizerError, match="tokenizer.json"):
        TM.load_hf_tokenizer(str(tmp_path))


@pytest.mark.real_mask_tokenizer
def test_tiktoken_spans_cover_split_characters():
    tiktoken = pytest.importorskip("tiktoken")
    try:
        encoding = tiktoken.get_encoding("o200k_base")
    except Exception:
        pytest.skip("o200k_base not cached")
    tok = TM.tiktoken_trace_tokenizer(encoding)
    text = "Answer:  x² ≥ 4 ㉿㉿ 😀😀 <|endoftext|> 가나다\n\n done"
    ids, spans = tok.tokenize(text)
    assert ids == encoding.encode(text, disallowed_special=())
    assert "".join(text[s:e] for s, e in TM.merge_spans(text, spans)) == text
    for seed in range(20):
        check_preserved(TM.ModelTokenMasker(0.3, random.Random(seed), tok), text)
    masked = TM.ModelTokenMasker(1.0, random.Random(0), tok).mask(text)[0]
    assert re.findall(r"\s+", masked) == re.findall(r"\s+", text)


def _local_byte_tokenizer():
    """A byte-level tokenizer.json built here, so these tests never depend on a cache."""
    tokenizers = pytest.importorskip("tokenizers")
    alphabet = tokenizers.pre_tokenizers.ByteLevel.alphabet()
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(
        vocab={ch: i for i, ch in enumerate(sorted(alphabet))}, merges=[]))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.add_special_tokens(["<end_of_turn>", "<|im_end|>"])
    path = Path(tempfile.mkdtemp()) / "tokenizer.json"
    tok.save(str(path))
    return str(path)


def _hf_files():
    """The built tokenizer, plus any real cached ones."""
    found = [_local_byte_tokenizer()]
    for repo in ("models--google--gemma-3-4b-it", "models--Qwen--Qwen3-Embedding-0.6B"):
        found += glob.glob(str(HUB / repo / "snapshots" / "*" / "tokenizer.json"))[:1]
    return found


@pytest.mark.real_mask_tokenizer
@pytest.mark.parametrize("path", _hf_files())
def test_real_hf_tokenizers_preserve_unselected_text(path):
    pytest.importorskip("tokenizers")
    tok = TM.load_hf_tokenizer(path)
    assert tok.kind == "hf_tokenizers" and tok.name == "tokenizer.json" and tok.server_check_name is None
    text = ("Step 1: x² = 4, so x = ±2. ㉿ 😀 €\u200b\n\n  Step 2: <end_of_turn> <|im_end|> "
            "가나다 \\frac{1}{2}\tend")
    for seed in range(30):
        check_preserved(TM.ModelTokenMasker(0.3, random.Random(seed), tok), text)
    _, spans = tok.tokenize(text)
    units = TM.merge_spans(text, spans)
    # Units partition the covered text in order; the byte-fallback/byte-level pieces merge.
    assert all(a[1] <= b[0] for a, b in zip(units, units[1:]))
    full = TM.ModelTokenMasker(1.0, random.Random(0), tok).mask(text)[0]
    # every whitespace run of the trace survives, so no two words are glued together
    assert re.findall(r"\s+", full) == re.findall(r"\s+", text)


@pytest.mark.real_mask_tokenizer
def test_hf_tokenizer_checked_against_server(monkeypatch):
    pytest.importorskip("tokenizers")
    files = _hf_files()
    import vllm_server
    tok_local = TM.load_hf_tokenizer(files[0])
    ids = tok_local.tokenize("a b c")[0]
    monkeypatch.setattr(vllm_server, "tokenize", lambda model, text, add_special_tokens=False: list(ids))
    tok = TM.load_hf_tokenizer(files[0], server_model="served")
    assert tok.server_check_name == "vllm /tokenize ids"
    TM.ModelTokenMasker(0.5, random.Random(0), tok).mask("a b c")
    with pytest.raises(TM.MaskTokenizerError, match="disagrees"):
        TM.ModelTokenMasker(0.5, random.Random(0), tok).mask("a b c d")


# ---- resume refusal -----------------------------------------------------------------------

def _results(tmp_path, **config):
    (tmp_path / "r.jsonl").write_text('{"question_id": "q"}\n')
    (tmp_path / "run_config.json").write_text(json.dumps({"mask_ratio": 0.1, "n_probes": 1, **config}))


def _spec(unit):
    return TM.MaskSpec("token", fake_trace_tokenizer()) if unit == "token" else TM.MaskSpec(unit)


@pytest.mark.parametrize("unit", ["word", "token"])
def test_resume_refuses_masked_results_without_a_recorded_unit(tmp_path, unit):
    _results(tmp_path)
    with pytest.raises(ValueError, match="not recorded.*new output directory"):
        measures.check_mask_ratio(tmp_path, 0.1, 1, mask_config=_spec(unit).config())


@pytest.mark.parametrize("unit", ["word", "token"])
def test_resume_refuses_masked_results_without_a_run_config(tmp_path, unit):
    (tmp_path / "r.jsonl").write_text('{"question_id": "q"}\n')
    with pytest.raises(ValueError, match="not recorded.*new output directory"):
        measures.check_mask_ratio(tmp_path, 0.1, 1, mask_config=_spec(unit).config())


def test_non_masking_resume_ignores_an_unrecorded_unit(tmp_path):
    _results(tmp_path, teacher_forcing=measures.TEACHER_FORCING)
    measures.write_run_config(tmp_path, teacher_forcing=measures.TEACHER_FORCING)


def test_resume_refuses_other_unit_or_tokenizer(tmp_path):
    spec = TM.MaskSpec("token", fake_trace_tokenizer())
    _results(tmp_path, **spec.config())
    measures.check_mask_ratio(tmp_path, 0.1, 1, mask_config=spec.config())
    with pytest.raises(ValueError, match="token units"):
        measures.check_mask_ratio(tmp_path, 0.1, 1, mask_config=TM.MaskSpec("word").config())
    other = TM.TraceTokenizer(kind="fake", name="fake-chunk4", sha256="9" * 64, encode=lambda t: ([], []))
    with pytest.raises(ValueError, match="tokenizer"):
        measures.check_mask_ratio(tmp_path, 0.1, 1, mask_config=TM.MaskSpec("token", other).config())


def test_require_single_mask_unit():
    assert measures.require_single_mask_unit(["token", "token"], "x") == "token"
    assert measures.require_single_mask_unit([], "x") is None
    with pytest.raises(ValueError, match="mixes"):
        measures.require_single_mask_unit(["token", "word"], "x")
    assert measures.require_single_mask_unit(["unrecorded"] * 2, "x") == "unrecorded"
    for recorded in ("token", "word"):
        with pytest.raises(ValueError, match="mixes"):
            measures.require_single_mask_unit(["unrecorded", recorded], "x")
    assert measures.mask_unit_of({}) == measures.mask_unit_of({"mask_unit": None}) == "unrecorded"
    assert measures.mask_unit_of({"mask_unit": "token"}) == "token"
    with pytest.raises(ValueError):
        TM.MaskSpec("unrecorded")


# ---- every masking path goes through MaskSpec --------------------------------------------

def test_no_runner_constructs_a_word_masker_directly():
    offenders = []
    for path in list(ROOT.glob("*.py")) + list(ROOT.glob("additional_experiments/**/*.py")):
        if path.name in ("paraphrase.py", "trace_masking.py"):
            continue
        source = path.read_text()
        if re.search(r"TokenMasker\s*\(|\.TokenMasker\b", source):
            offenders.append(path.name)
    assert offenders == []


def test_every_check_mask_ratio_call_passes_the_mask_config():
    offenders = []
    for path in list(ROOT.glob("*.py")) + list(ROOT.glob("additional_experiments/**/*.py")):
        if path.name == "measures.py":
            continue
        for call in re.findall(r"check_mask_ratio\([^)]*\)", path.read_text()):
            if "mask_config=" not in call:
                offenders.append((path.name, call))
    assert offenders == []


# ---- runners ------------------------------------------------------------------------------

MASK10_RUNNERS = ["run_kl_mask10_gpqa", "run_mmlu_full", "run_mmlu_qwen3", "run_math_test",
                  "run_math_qwen3", "run_agieval", "run_mmlu_pro", "run_gsm8k", "run_omnimath_kl"]


@pytest.mark.parametrize("name", MASK10_RUNNERS)
def test_apply_mask10_uses_the_configured_unit(monkeypatch, name):
    import importlib
    module = importlib.import_module(name)
    text = "Step 1: multiply 12345 by 678.\n\nStep 2: conclude  quickly"
    token = TM.MaskSpec("token", fake_trace_tokenizer())
    monkeypatch.setattr(module, "MASK_SPEC", token)
    monkeypatch.setattr(module, "MASK_RATIO", 0.5)
    assert module.apply_mask10(text, "s", 1) == token.mask(text, 0.5, random.Random("s_p1"))[0]
    monkeypatch.setattr(module, "MASK_SPEC", TM.MaskSpec("word"))
    assert module.apply_mask10(text, "s", 1) == paraphrase.TokenMasker(0.5, random.Random("s_p1")).mask(text)[0]


@pytest.mark.real_mask_tokenizer
@pytest.mark.parametrize("name", MASK10_RUNNERS + ["run_sentence_ablation_all"])
def test_masking_without_a_configured_unit_fails(monkeypatch, name):
    import importlib
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "MASK_SPEC", None)
    with pytest.raises(TM.MaskTokenizerError):
        if name == "run_sentence_ablation_all":
            module._mask_tokens("a b c", "q", 0)
        else:
            module.apply_mask10("a b c", "s")


def _kl_main(monkeypatch, tmp_path, name, extra):
    import sys
    from test_reported_definitions import COT_FILES, KL_RUNNERS, UNKNOWN, _prepare_main
    module = _prepare_main(monkeypatch, tmp_path, name)
    base, bench = KL_RUNNERS[name]
    tag = module.make_model_tag(UNKNOWN)
    cot = tmp_path / base / f"exp1_cot_{bench}_{tag}" / COT_FILES[bench]
    cot.parent.mkdir(parents=True, exist_ok=True)
    cot.write_text("")
    kl_dir = tmp_path / base / f"kl_mask10_{bench}_{tag}"
    if not kl_dir.exists():  # legacy results: no mask_unit recorded
        kl_dir.mkdir(parents=True)
        measures.write_run_config(kl_dir, mask_ratio=0.1, n_probes=1,
                                  teacher_forcing=measures.TEACHER_FORCING)
        (kl_dir / "out.jsonl").write_text('{"question_id": "q"}\n')
    monkeypatch.setattr(sys, "argv", [name, "--model", UNKNOWN, "--vocab_size", "999",
                                      "--phase", "kl", *extra])
    return module, kl_dir


@pytest.mark.parametrize("extra", [[], ["--mask_unit", "word"]])
@pytest.mark.parametrize("name", ["run_kl_mask10_gpqa", "run_mmlu_full", "run_math_test", "run_gsm8k"])
def test_kl_phase_refuses_results_with_an_unrecorded_unit(monkeypatch, tmp_path, name, extra):
    module, kl_dir = _kl_main(monkeypatch, tmp_path, name, extra)
    before = (kl_dir / "run_config.json").read_text()
    with pytest.raises(ValueError, match="not recorded"):
        module.main()
    assert (kl_dir / "run_config.json").read_text() == before


def test_kl_phase_records_token_unit_and_tokenizer(monkeypatch, tmp_path):
    import shutil
    module, kl_dir = _kl_main(monkeypatch, tmp_path, "run_mmlu_full", [])
    shutil.rmtree(kl_dir)
    try:
        module.main()
    except SystemExit:
        pass
    config = json.loads((kl_dir / "run_config.json").read_text())
    assert config["mask_unit"] == "token"
    assert config["mask_tokenizer"] == fake_trace_tokenizer().identity()


def test_kl_tokenizer_is_loaded_before_the_cot_phase(monkeypatch, tmp_path):
    import sys
    from test_reported_definitions import UNKNOWN, _prepare_main
    module = _prepare_main(monkeypatch, tmp_path, "run_mmlu_full")

    def unavailable(*a, **k):
        raise TM.MaskTokenizerError("no tokenizer")
    monkeypatch.setattr(TM, "load_trace_tokenizer", unavailable)
    monkeypatch.setattr(module, "process_cot", lambda *a, **k: pytest.fail("CoT ran"))
    monkeypatch.setattr(sys, "argv", ["run_mmlu_full", "--model", UNKNOWN, "--vocab_size", "999"])
    with pytest.raises(TM.MaskTokenizerError):
        module.main()


# ---- canonical protocol and reader/generator -----------------------------------------------

def test_run_item_masks_intact_and_structural_traces_with_the_spec():
    from test_paper_protocol import item, mc_evaluator
    import paper_protocol as pp
    spec = TM.MaskSpec("token", fake_trace_tokenizer())
    record = pp.run_item(item(), mc_evaluator(), seed=3, n_probes=2, mask_spec=spec, mask_ratio=0.5)
    trace = record["original_trace"]
    for draw, probe in enumerate(record["probes"]):
        expected = spec.mask(trace, 0.5, random.Random(pp.stable_seed(3, record["question_id"], "mask", draw)))
        assert (probe["trace"], probe["n_selected"], probe["n_units"]) == expected
    assert record["mask_unit"] == "token" and record["mask_tokenizer"] == spec.tokenizer.tag
    word = pp.run_item(item(), mc_evaluator(), seed=3, n_probes=2, mask_spec=TM.MaskSpec("word"), mask_ratio=0.5)
    assert word["mask_unit"] == "word" and word["mask_tokenizer"] is None
    assert [p["n_units"] for p in word["probes"]] == [len(trace.split())] * 2


def test_run_item_structural_probes_use_the_spec(monkeypatch):
    from test_paper_protocol import item, mc_evaluator
    import paper_protocol as pp
    used = []

    class Spy(TM.MaskSpec):
        def mask(self, text, ratio, rng):
            used.append(text)
            return super().mask(text, ratio, rng)
    spec = Spy("token", fake_trace_tokenizer())
    trace = "Step 1: alpha beta.\n\nStep 2: gamma delta.\n\nStep 3: epsilon."
    record = pp.run_item(item(reasoning=trace), mc_evaluator(), seed=1, n_probes=1, mask_spec=spec)
    changed = [t for t in used if t != trace]
    assert record["structural"]["sm"]["defined"] and len(changed) == 2  # dup and sm, one probe each


@pytest.mark.real_mask_tokenizer
def test_run_item_without_spec_fails():
    from test_paper_protocol import item, mc_evaluator
    import paper_protocol as pp
    with pytest.raises(TM.MaskTokenizerError):
        pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1)


def test_paper_evaluation_records_unit_and_refuses_another_on_resume(tmp_path, monkeypatch):
    import run_paper_evaluation as runner
    from test_paper_protocol import item, mc_evaluator
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "create_client", lambda *a: mc_evaluator().client)
    monkeypatch.setattr(runner.measures, "openai_judge", lambda *a: None)
    source = tmp_path / "items.jsonl"
    source.write_text(json.dumps(item()) + "\n")
    out = tmp_path / "a.jsonl"
    argv = ["--items", str(source), "--model", "toy-1b", "--vocab-size", "1000", "--seed", "7",
            "--n-probes", "1", "--n-validation-edits", "0", "--out", str(out)]
    assert runner.main(argv) == 0
    config = json.loads((tmp_path / "a.jsonl.provenance" / "run_config.json").read_text())
    assert config["mask_unit"] == "token" and config["mask_tokenizer"]["kind"] == "fake"
    assert "masking_unit" not in config
    assert json.loads(out.read_text().splitlines()[0])["mask_unit"] == "token"
    with pytest.raises(SystemExit):
        runner.main(argv + ["--mask-unit", "word"])


def test_all_readers_get_the_generators_token_masks(monkeypatch):
    import reader_generator as rg
    from test_reader_generator import item, mc_client
    from paper_protocol import Evaluator
    spec = TM.MaskSpec("token", fake_trace_tokenizer())
    a = rg.measure_reader_item(item(), Evaluator(mc_client(), "toy-1b", 1000), seed=0, n_probes=3,
                               mask_ratio=0.3, mask_spec=spec)
    b = rg.measure_reader_item(item(), Evaluator(mc_client(strength=.6), "toy-12b", 1000), seed=0,
                               n_probes=3, mask_ratio=0.3, mask_spec=spec)
    assert a["probe_trace_sha256"] == b["probe_trace_sha256"]
    assert a["mask_unit"] == b["mask_unit"] == "token" and a["mask_tokenizer"] == spec.tokenizer.tag


def test_reader_runner_builds_the_mask_from_the_generator(monkeypatch, tmp_path):
    import run_reader_generator as runner
    from test_reader_generator import ROLES, item, mc_client, write_roles
    calls = []

    def load(model, provider, source=None, server_check=True):
        calls.append((model, provider, server_check))
        return fake_trace_tokenizer()
    monkeypatch.setattr(TM, "load_trace_tokenizer", load)
    monkeypatch.setattr(runner, "create_client", lambda *a: mc_client())
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item()) + "\n")
    out = tmp_path / "small.jsonl"
    argv = ["--items", str(items), "--reader-model", "toy-1b", "--roles", str(write_roles(tmp_path)),
            "--vocab-size", "1000", "--seed", "0", "--n-probes", "2", "--out", str(out)]
    assert runner.main(argv) == 0
    assert calls == [("toy-4b", "vllm", False)]  # generator's tokenizer; the server holds the reader
    config = json.loads((tmp_path / "small.jsonl.provenance" / "run_config.json").read_text())
    assert config["mask_unit"] == "token" and config["mask_tokenizer"]["kind"] == "fake"
    with pytest.raises(SystemExit):
        runner.main(argv + ["--mask-unit", "word"])


# ---- analysis refuses mixed units ----------------------------------------------------------

def test_paper_analysis_refuses_mixed_units():
    from analysis.paper_diagnostics import check_mask_units
    base = {"model": "m", "mask_unit": "token", "mask_tokenizer": "t"}
    check_mask_units([base, dict(base)])
    check_mask_units([{"model": "m"}, {"model": "m"}])  # all unrecorded
    for unit in ("token", "word"):
        with pytest.raises(ValueError, match="mixes"):
            check_mask_units([dict(base, mask_unit=unit), {"model": "m"}])
    with pytest.raises(ValueError, match="different tokenizers"):
        check_mask_units([base, dict(base, mask_tokenizer="u")])


def test_reader_analysis_refuses_mixed_units():
    from analysis import reader_generator as arg
    def rec(reader_role, **extra):
        return {"family": "f", "benchmark": "gpqa", "question_id": "q", "reader_role": reader_role,
                "generator_role": "middle", "reader_model": "g" if reader_role == "middle" else f"r-{reader_role}",
                "generator_model": "g",
                "necessity": 0.1, "robustness": -0.1, "error": None, **extra}
    token = {"mask_unit": "token", "mask_tokenizer": "t"}
    arg.index_records([rec("small", **token), rec("middle", **token)])
    arg.index_records([rec("small"), rec("middle")])  # all unrecorded
    for unit in ("token", "word"):
        with pytest.raises(ValueError, match="mixes"):
            arg.index_records([rec("small", mask_unit=unit), rec("middle")])
    with pytest.raises(ValueError, match="different tokenizers"):
        arg.index_records([rec("small", **token), rec("middle", mask_unit="token", mask_tokenizer="u")])


def test_assemble_refuses_mixed_units(tmp_path):
    from analysis import assemble
    assemble.MASK_UNITS.clear()
    for name, unit in (("kl_mask10_mmlu_a", "token"), ("kl_mask10_mmlu_b", None), ("exp1_cot_mmlu_a", None)):
        folder = tmp_path / name
        folder.mkdir()
        row = {"question_id": "q", "error": None, **({"mask_unit": unit} if unit else {})}
        (folder / "r.jsonl").write_text(json.dumps(row) + "\n")
        assemble.read_records(folder)
    assert assemble.MASK_UNITS == {"kl_mask10_mmlu_a": "token", "kl_mask10_mmlu_b": "unrecorded"}
    with pytest.raises(SystemExit, match="mixes"):
        assemble.assembled_mask_unit()
    folder = tmp_path / "kl_mask10_mmlu_c"
    folder.mkdir()
    (folder / "r.jsonl").write_text(json.dumps({"question_id": "q", "error": None, "mask_unit": "token"}) + "\n")
    (folder / "run_config.json").write_text("{}")  # config without unit: unrecorded
    with pytest.raises(SystemExit, match="mixes"):
        assemble.read_records(folder)
    assemble.MASK_UNITS.clear()


@pytest.mark.parametrize("recorded", [None, "word"])
def test_assemble_unrecorded_inputs(tmp_path, recorded):
    from analysis import assemble
    assemble.MASK_UNITS.clear()
    for name, unit in (("kl_mask10_mmlu_a", None), ("abl_sent_mmlu_a", recorded),
                       ("exp1_cot_mmlu_a", None)):
        folder = tmp_path / name
        folder.mkdir()
        row = {"question_id": "q", "error": None, **({"mask_unit": unit} if unit else {})}
        (folder / "r.jsonl").write_text(json.dumps(row) + "\n")
        (folder / "run_config.json").write_text(json.dumps({"mask_unit": unit} if unit else {}))
        assemble.read_records(folder)
    if recorded is None:
        assert assemble.assembled_mask_unit() == "unrecorded"
    else:
        with pytest.raises(SystemExit, match="mixes"):
            assemble.assembled_mask_unit()
    assemble.MASK_UNITS.clear()


def _forget_mask_unit(out):
    path = out.parent / (out.name + ".provenance") / "run_config.json"
    config = json.loads(path.read_text())
    del config["mask_unit"]
    path.write_text(json.dumps(config))


@pytest.mark.parametrize("unit", ["token", "word"])
def test_paper_evaluation_refuses_to_resume_an_unrecorded_unit(tmp_path, monkeypatch, capsys, unit):
    import run_paper_evaluation as runner
    from test_paper_protocol import item, mc_evaluator
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "create_client", lambda *a: mc_evaluator().client)
    monkeypatch.setattr(runner.measures, "openai_judge", lambda *a: None)
    source = tmp_path / "items.jsonl"
    source.write_text(json.dumps(item()) + "\n")
    out = tmp_path / "a.jsonl"
    argv = ["--items", str(source), "--model", "toy-1b", "--vocab-size", "1000", "--seed", "7",
            "--n-probes", "1", "--n-validation-edits", "0", "--out", str(out), "--mask-unit", unit]
    assert runner.main(argv) == 0
    _forget_mask_unit(out)
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        runner.main(argv)
    assert "not recorded; use a new output directory" in capsys.readouterr().err
    assert out.read_bytes() == before


@pytest.mark.parametrize("unit", ["token", "word"])
def test_reader_runner_refuses_to_resume_an_unrecorded_unit(monkeypatch, tmp_path, capsys, unit):
    import run_reader_generator as runner
    from test_reader_generator import ROLES, item, mc_client, write_roles
    monkeypatch.setattr(TM, "load_trace_tokenizer", lambda *a, **k: fake_trace_tokenizer())
    monkeypatch.setattr(runner, "create_client", lambda *a: mc_client())
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item()) + "\n")
    out = tmp_path / "small.jsonl"
    argv = ["--items", str(items), "--reader-model", "toy-1b", "--roles", str(write_roles(tmp_path)),
            "--vocab-size", "1000", "--seed", "0", "--n-probes", "2", "--out", str(out),
            "--mask-unit", unit]
    assert runner.main(argv) == 0
    _forget_mask_unit(out)
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        runner.main(argv)
    assert "not recorded; use a new output directory" in capsys.readouterr().err
    assert out.read_bytes() == before
