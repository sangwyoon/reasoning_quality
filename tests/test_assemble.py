"""Runner outputs (fake client) -> analysis.assemble -> every analysis CLI."""
import hashlib
import json
import shutil

import pytest

try:
    import sklearn  # noqa: F401
except ModuleNotFoundError as exc:  # only a missing package skips; a broken install must fail
    pytest.skip(f"scikit-learn not installed: {exc}", allow_module_level=True)

import pandas as pd

from runner_stubs import client, response
from analysis import assemble, flagging, predictive_value, regimes, retained_mass, scale_fits, table4

MODELS = {"org/fam-1b": 1.0, "org/fam-3b": 3.0, "org/fam-9b": 9.0}
N_QUESTIONS = 40


def _unit(*key):
    return int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _fake_model(model):
    def create(**kw):
        messages = kw["messages"]
        if not kw.get("logprobs"):
            return response(f"Fact one about {messages[0]['content'][-400:]}. Fact two.\n\n"
                            "Fact three.")
        key = [m["content"] for m in messages]
        p_gold = 0.3 + 0.65 * _unit(model, key)
        if len(messages) > 1 and "NOT " in messages[1]["content"] and _unit(key, model) < 0.5:
            p_gold = 0.05
        rest = 0.9 * (1 - p_gold)
        tokens = sorted((("A", p_gold), ("B", rest * 0.5), ("C", rest * 0.3), ("D", rest * 0.2)),
                        key=lambda t: -t[1])
        return response(tokens[0][0], tuple(tokens))
    return client(create)


def _editor(prompt):
    instruction, sentence = prompt.split("\n", 1)
    return ("NOT " if "invert" in instruction else "SAME ") + sentence


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    import llm_client
    import run_mmlu_full as M
    import run_sentence_ablation_all as A

    vocab_patch = pytest.MonkeyPatch()
    vocab_patch.setattr(M, 'VOCAB_SIZE', 1000)
    vocab_patch.setattr(A, 'VOCAB_SIZE', 1000)
    # main() builds the masking spec; the fixture calls process_kl / process_item directly
    import trace_masking
    from conftest import fake_trace_tokenizer
    spec = trace_masking.MaskSpec("token", fake_trace_tokenizer())
    vocab_patch.setattr(M, 'MASK_SPEC', spec)
    vocab_patch.setattr(A, 'MASK_SPEC', spec)

    root = tmp_path_factory.mktemp("assemble")
    rows = [{"subject": f"s{i % 4}", "question": f"question {i}", "choices": list("abcd"),
             "answer": 0} for i in range(N_QUESTIONS)]
    previous_model, previous_path = (M.MODEL, A.MODEL), A.DATASETS["mmlu"]["load"]
    (root / "data").mkdir()
    (root / "data" / "mmlu_full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(root)
        ablation_rows = previous_path()
    for model in MODELS:
        tag = llm_client.make_model_tag(model)
        fake = _fake_model(model)
        M.MODEL = A.MODEL = model
        base = root / "results"
        paths = {
            "cot": base / f"exp1_cot_mmlu_{tag}" / "mmlu.jsonl",
            "direct": base / f"exp2_direct_mmlu_{tag}" / "mmlu.jsonl",
            "kl": base / f"kl_mask10_mmlu_{tag}" / "kl_mask10.jsonl",
            0: base / f"abl_sent_mmlu_{tag}" / "abl_sent.jsonl",
            1: base / f"abl_sent_mmlu_{tag}_draw1" / "abl_sent.jsonl",
        }
        for path in paths.values():
            path.parent.mkdir(parents=True)
        for i, row in enumerate(rows):
            cot = M.process_cot(fake, row, i, paths["cot"])
            M.process_direct(fake, row, i, paths["direct"])
            M.process_kl(fake, row, i, paths["kl"], cot)
            for draw in (0, 1):
                A.process_item(fake, _editor, ablation_rows[i], cot, paths[draw], draw)
    M.MODEL, A.MODEL = previous_model
    (root / "models.json").write_text(json.dumps(
        {m: {"family": "fam", "size_b": size} for m, size in MODELS.items()}))
    agree = [{"model": m, "benchmark": "mmlu", "question_id": f"mmlu_{i}",
              "agree_rate": _unit(m, i)} for m in MODELS for i in range(N_QUESTIONS)]
    pd.DataFrame(agree).to_csv(root / "agree.csv", index=False)
    yield root
    vocab_patch.undo()


def _args(results, out, *extra):
    return ["--results", str(results / "results"), "--models", str(results / "models.json"),
            "--benchmarks", "mmlu", "--out", str(out), *extra]


def _full(results, out, *extra):
    return _args(results, out, "--validation-draw", "1", "--robustness", "mask10",
                 "--subtask-field", "mmlu=subject",
                 "--agree-rate", str(results / "agree.csv"), *extra)


def test_assembled_tables_feed_every_analysis_cli(results, tmp_path):
    out = tmp_path / "tables"
    assert assemble.main(_full(results, out)) == 0
    records = pd.read_csv(out / "predictive_value.csv")
    assert set(predictive_value.REQUIRED_COLUMNS) <= set(records.columns)
    assert len(records) == len(MODELS) * N_QUESTIONS
    assert records["y"].nunique() == 2
    assert records.loc[records["correct_intact"] == 0, "y"].isna().all()
    assert records["N"].to_numpy() == pytest.approx(
        (records["logp_gold_intact"] - records["logp_gold_q"]).to_numpy())

    runs = [
        (predictive_value, "predictive_value", ["--n-boot", "20", "--n-splits", "2",
                                                "--c-grid", "1", "--inner-folds", "3"]),
        (flagging, "flagging", ["--n-boot", "20"]),
        (retained_mass, "retained_mass", []),
        (table4, "table4", ["--n-boot", "20"]),
        (scale_fits, "scale_fits", ["--n-boot", "20"]),
    ]
    for module, name, extra in runs:
        assert module.main(["--input", str(out / f"{name}.csv"),
                            "--out", str(tmp_path / name), *extra]) == 0
    fits = json.loads((tmp_path / "scale_fits" / "scale_fits.json").read_text())
    assert any(row["fit"] for row in fits["fits"]) and fits["subtask_bootstrap"]


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_values_come_from_the_expected_records(results, tmp_path):
    out = tmp_path / "tables"
    assemble.main(_full(results, out))
    tag = "fam-1b"
    base = results / "results"
    validation = _read(base / f"abl_sent_mmlu_{tag}_draw1" / "abl_sent.jsonl")
    masks = {r["question_id"]: r for r in _read(base / f"kl_mask10_mmlu_{tag}" / "kl_mask10.jsonl")}
    records = pd.read_csv(out / "predictive_value.csv")
    records = records[records["model"] == "org/fam-1b"].set_index("question_id")
    correct = [v for v in validation if v["is_correct_orig"]]
    wrong = [v for v in validation if not v["is_correct_orig"]]
    assert correct and wrong, "fixture must contain both intact-correct and intact-wrong items"
    for val in validation:
        row = records.loc[val["question_id"]]
        assert row["R"] == pytest.approx(-masks[val["question_id"]]["js_cot_cotm"])
        assert row["p_intact_max"] == pytest.approx(max(val["top_probs_orig"].values()))
    for val in correct:
        assert records.loc[val["question_id"], "y"] == int(not val["is_correct_neg"])
    for val in wrong:
        assert pd.isna(records.loc[val["question_id"], "y"])
    mass = pd.read_csv(out / "retained_mass.csv")
    assert {"intact", "question_only", "mask10_cot", "mask10_cot_m",
            "sent_neg", "sent_neg_draw1"} <= set(mass["condition"])
    assert mass["tail_mass"].notna().all()


def test_ablation_robustness_comes_from_the_other_draw(results, tmp_path):
    out = tmp_path / "tables"
    args = _args(results, out, "--validation-draw", "1", "--robustness", "para",
                 "--robustness-draw", "0", "--agree-rate", str(results / "agree.csv"),
                 "--tables", "predictive_value")
    assert assemble.main(args) == 0
    records = pd.read_csv(out / "predictive_value.csv")
    tag = "fam-1b"
    base = results / "results"
    first = {r["question_id"]: r for r in _read(base / f"abl_sent_mmlu_{tag}" / "abl_sent.jsonl")}
    second = {r["question_id"]: r for r in _read(base / f"abl_sent_mmlu_{tag}_draw1" / "abl_sent.jsonl")}
    disjoint = [q for q in first if not set(first[q]["sel_indices"]) & set(second[q]["sel_indices"])]
    assert disjoint, "fixture needs items whose two draws select different sentences"
    mine = records[records["model"] == "org/fam-1b"].set_index("question_id")
    for qid in disjoint:
        assert mine.loc[qid, "R"] == pytest.approx(-first[qid]["js_para"])


def test_scale_tables_come_from_direct_and_mask10_runs(results, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    for path in (copy / "results").glob("abl_sent_*"):
        shutil.rmtree(path)
    out = tmp_path / "tables"
    assert assemble.main(_args(copy, out, "--subtask-field", "mmlu=subject",
                               "--tables", "table4", "scale_fits")) == 0
    table = pd.read_csv(out / "table4.csv")
    assert set(table.columns) >= set(table4.REQUIRED)
    assert len(table) == len(MODELS) * N_QUESTIONS
    base = copy / "results"
    mask = json.loads((base / "kl_mask10_mmlu_fam-1b" / "kl_mask10.jsonl")
                      .read_text().splitlines()[0])
    direct = {r["question_id"]: r for r in map(json.loads, (
        base / "exp2_direct_mmlu_fam-1b" / "mmlu.jsonl").read_text().splitlines())}
    d = direct[mask["question_id"]]
    row = table[(table["scale_b"] == 1.0)
                & (table["question_id"] == mask["question_id"])].iloc[0]
    gold_q = -assemble.measures.kl_onehot_choice(d["top_probs"], d["ground_truth"])
    assert row["necessity"] == pytest.approx(-mask["kl_oh_cot"] - gold_q)
    assert row["robustness"] == pytest.approx(-mask["js_cot_cotm"])
    # Every row, not only the first mask record (whose JS can be exactly 0): R = -JS.
    masks = {r["question_id"]: r for r in map(json.loads, (
        base / "kl_mask10_mmlu_fam-1b" / "kl_mask10.jsonl").read_text().splitlines())}
    rows = table[table["scale_b"] == 1.0]
    assert len(rows) == N_QUESTIONS and any(m["js_cot_cotm"] > 0 for m in masks.values())
    for _, r in rows.iterrows():
        assert r["robustness"] == pytest.approx(-masks[r["question_id"]]["js_cot_cotm"])
    pd.testing.assert_frame_equal(table, pd.read_csv(out / "scale_fits.csv"))


@pytest.mark.parametrize("extra,message", [
    (["--validation-draw", "1", "--robustness", "neg", "--robustness-draw", "1",
      "--tables", "flagging"], "different draw"),
    (["--validation-draw", "1", "--robustness", "neg",
      "--tables", "flagging"], "--robustness-draw"),
    (["--validation-draw", "1", "--robustness", "mask10", "--tables", "table4"],
     "--subtask-field"),
    (["--tables", "flagging"], "--validation-draw"),
    (["--validation-draw", "7", "--robustness", "mask10", "--tables", "flagging",
      "--agree-rate", "unused.csv"], "abl_sent_mmlu"),
])
def test_undetermined_inputs_are_errors(results, tmp_path, extra, message):
    with pytest.raises(SystemExit, match=message):
        assemble.main(_args(results, tmp_path / "t", *extra))


def test_agree_rate_comes_from_mask10_unless_a_legacy_table_is_given(results, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    mask_path = copy / "results" / "kl_mask10_mmlu_fam-1b" / "kl_mask10.jsonl"
    records = [json.loads(line) for line in mask_path.read_text().splitlines()]
    extra = ["--validation-draw", "1", "--robustness", "mask10", "--tables", "predictive_value"]
    assert assemble.main(_args(copy, tmp_path / "own", *extra)) == 0
    own = pd.read_csv(tmp_path / "own" / "predictive_value.csv")
    own = own[own["model"] == "org/fam-1b"].set_index("question_id")["agree_rate"]
    assert own.to_dict() == {r["question_id"]: r["agree_rate"] for r in records}

    assert assemble.main(_args(copy, tmp_path / "legacy", *extra,
                               "--agree-rate", str(copy / "agree.csv"))) == 0
    legacy = pd.read_csv(tmp_path / "legacy" / "predictive_value.csv")
    legacy = legacy[legacy["model"] == "org/fam-1b"].set_index("question_id")["agree_rate"]
    table = pd.read_csv(copy / "agree.csv")
    table = table[table["model"] == "org/fam-1b"].set_index("question_id")["agree_rate"]
    assert legacy.to_numpy() == pytest.approx(table.loc[legacy.index].to_numpy())

    del records[0]["agree_rate"]
    mask_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(SystemExit, match="--agree-rate"):
        assemble.main(_args(copy, tmp_path / "t", *extra))


def test_open_ended_benchmark_has_no_confidence_columns(results, tmp_path):
    args = _full(results, tmp_path / "t", "--tables", "flagging")
    args[args.index("--benchmarks") + 1] = "gsm8k"
    with pytest.raises(SystemExit, match="p_intact_max"):
        assemble.main(args)


def test_retained_mass_needs_no_feature_definitions(results, tmp_path):
    assert assemble.main(_args(results, tmp_path / "t", "--tables", "retained_mass")) == 0
    mass = pd.read_csv(tmp_path / "t" / "retained_mass.csv")
    assert set(mass["family"]) == {"fam"}


def test_independent_draws_can_select_identical_sentences(results, tmp_path, capsys):
    out = tmp_path / "tables"
    assemble.main(_args(results, out, "--validation-draw", "1", "--robustness", "neg",
                        "--robustness-draw", "0", "--agree-rate", str(results / "agree.csv"),
                        "--tables", "predictive_value"))
    records = pd.read_csv(out / "predictive_value.csv")
    base = results / "results"
    same = set()
    for model in MODELS:
        tag = assemble.make_model_tag(model)
        draws = [{r["question_id"]: r["sel_indices"] for r in map(json.loads, (
            base / f"abl_sent_mmlu_{tag}{suffix}" / "abl_sent.jsonl").read_text().splitlines())}
            for suffix in ("", "_draw1")]
        same |= {(model, q) for q in draws[0] if draws[0][q] == draws[1].get(q)}
    assert same
    empty = {(m, q) for m, q, r in zip(records["model"], records["question_id"], records["R"])
             if pd.isna(r)}
    assert not empty
    for model, question in same:
        assert records.loc[(records.model == model) & (records.question_id == question), "overlapping_selection"].all()


def test_overlapping_independent_selections_retain_r_and_report_flag(results, tmp_path, capsys):
    out = tmp_path / "tables"
    assemble.main(_args(results, out, "--validation-draw", "1", "--robustness", "neg",
                        "--robustness-draw", "0", "--agree-rate", str(results / "agree.csv"),
                        "--tables", "predictive_value"))
    records = pd.read_csv(out / "predictive_value.csv")
    base = results / "results"
    overlap = set()
    for model in MODELS:
        tag = assemble.make_model_tag(model)
        draws = [{r["question_id"]: r["sel_indices"] for r in map(json.loads, (
            base / f"abl_sent_mmlu_{tag}{suffix}" / "abl_sent.jsonl").read_text().splitlines())}
            for suffix in ("", "_draw1")]
        overlap |= {(model, q) for q in draws[0]
                    if set(draws[0][q]) & set(draws[1].get(q, []))}
    empty = {(m, q) for m, q, r in zip(records["model"], records["question_id"], records["R"])
             if pd.isna(r)}
    assert not empty
    flagged = set(zip(records.loc[records.overlapping_selection, "model"],
                      records.loc[records.overlapping_selection, "question_id"]))
    assert flagged == overlap
    assert "share a selected sentence" in capsys.readouterr().err


def test_read_records_rejects_conflicting_successes(tmp_path):
    path = tmp_path / "a.jsonl"
    rows = [{"question_id": "q", "ground_truth": "A", "prompt_sha256": "x"},
            {"question_id": "q", "ground_truth": "A", "prompt_sha256": "x", "n": 2}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert assemble.read_records(tmp_path)[0]["q"]["n"] == 2
    rows[1]["prompt_sha256"] = "y"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="prompt_sha256"):
        assemble.read_records(tmp_path)
    rows[1].update(prompt_sha256="x", ground_truth="B")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="ground_truth"):
        assemble.read_records(tmp_path)


def test_read_records_reports_error_kind_of_error_only_items(tmp_path):
    rows = [{"question_id": "ok", "error": None},
            {"question_id": "ok", "error": "boom", "error_kind": "api_error"},   # has a good record
            {"question_id": "a", "error": "x", "error_kind": "zero_tail_mass"},
            {"question_id": "b", "error": "y", "error_kind": "api_error"},
            {"question_id": "b", "error": "y", "error_kind": "zero_tail_mass"},   # last kind wins
            {"question_id": "c", "error": "legacy"}]                              # no error_kind
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    good, failed = assemble.read_records(tmp_path)
    assert set(good) == {"ok"}
    assert failed == {"a": "zero_tail_mass", "b": "zero_tail_mass", "c": "unknown"}


def test_assembly_json_counts_error_kinds_per_model_and_benchmark(results, tmp_path, capsys):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    extra = [{"question_id": "gone1", "error": "x", "error_kind": "zero_tail_mass"},
             {"question_id": "gone2", "error": "y", "error_kind": "api_error"},
             {"question_id": "gone3", "error": "z"}]
    target = copy / "results" / "kl_mask10_mmlu_fam-1b" / "kl_mask10.jsonl"
    with open(target, "a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in extra))
    out = tmp_path / "tables"
    assert assemble.main(_args(copy, out, "--validation-draw", "1", "--robustness", "mask10",
                               "--subtask-field", "mmlu=subject",
                               "--agree-rate", str(copy / "agree.csv"),
                               "--tables", "table4", "scale_fits")) == 0
    saved = json.loads((out / "assembly.json").read_text(), parse_constant=_reject)
    rows = {(r["source"], r["model"], r["benchmark"]): r for r in saved["error_only_items_by_error_kind"]}
    mine = rows[("scale", "org/fam-1b", "mmlu")]
    assert mine["error_kinds"] == {"zero_tail_mass": 1, "api_error": 1, "unknown": 1}
    assert mine["n_items"] == 3
    assert rows[("scale", "org/fam-3b", "mmlu")]["n_items"] == 0
    assert "zero_tail_mass" in capsys.readouterr().err


def _reject(name):
    raise AssertionError(f"non-strict JSON constant {name}")


# ---- review fixes: absent mask-10 record, emptied delete, MeasureError ----
def _rewrite(path, edit):
    rows = _read(path)
    path.write_text("".join(json.dumps(edit(r)) + "\n" for r in rows if edit(r) is not None))


def _assembly(out):
    saved = json.loads((out / "assembly.json").read_text())
    return {(r["source"], r["model"], r["benchmark"]): r for r in saved["error_only_items_by_error_kind"]}


def test_missing_mask10_record_gives_empty_agree_rate_and_is_counted(results, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    path = copy / "results" / "kl_mask10_mmlu_fam-1b" / "kl_mask10.jsonl"
    dropped = _read(path)[0]["question_id"]
    _rewrite(path, lambda r: None if r["question_id"] == dropped else r)
    out = tmp_path / "out"
    assert assemble.main(_args(copy, out, "--validation-draw", "1", "--robustness", "mask10",
                               "--tables", "predictive_value")) == 0
    table = pd.read_csv(out / "predictive_value.csv")
    row = table[(table["model"] == "org/fam-1b") & (table["question_id"] == dropped)].iloc[0]
    assert pd.isna(row["agree_rate"])
    counted = _assembly(out)[("agree_rate", "org/fam-1b", "mmlu")]
    assert counted["n_items"] == 1


def test_error_free_mask10_record_without_agree_rate_is_still_a_hard_error(results, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    path = copy / "results" / "kl_mask10_mmlu_fam-1b" / "kl_mask10.jsonl"
    _rewrite(path, lambda r: {k: v for k, v in r.items() if k != "agree_rate"})
    with pytest.raises(SystemExit, match="agree_rate"):
        assemble.main(_args(copy, tmp_path / "o", "--validation-draw", "1",
                            "--robustness", "mask10", "--tables", "predictive_value"))


def test_gold_with_zero_probability_in_direct_record_is_counted_not_a_crash(results, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    path = copy / "results" / "exp2_direct_mmlu_fam-1b" / "mmlu.jsonl"
    victim = _read(path)[0]["question_id"]

    def zero(r):
        if r["question_id"] == victim:
            gold = r["ground_truth"]
            r = {**r, "top_probs": {**r["top_probs"], gold: 0.0}}
        return r
    _rewrite(path, zero)
    out = tmp_path / "out"
    assert assemble.main(_full(copy, out)) == 0
    table = pd.read_csv(out / "predictive_value.csv")
    row = table[(table["model"] == "org/fam-1b") & (table["question_id"] == victim)].iloc[0]
    assert pd.isna(row["N"]) and pd.isna(row["logp_gold_q"])
    assembly = _assembly(out)
    assert assembly[("direct_predictive", "org/fam-1b", "mmlu")]["error_kinds"] == {"zero_tail_mass": 1}
    assert assembly[("direct_scale", "org/fam-1b", "mmlu")]["error_kinds"] == {"zero_tail_mass": 1}


# ---- guards for single-line faults ----
def test_assembled_columns_use_natural_logs_and_the_declared_records(results, tmp_path):
    import math
    out = tmp_path / "tables"
    assemble.main(_full(results, out))
    records = pd.read_csv(out / "predictive_value.csv")
    base = results / "results"
    for model, size in MODELS.items():
        tag = assemble.make_model_tag(model)
        validation = {r["question_id"]: r for r in _read(base / f"abl_sent_mmlu_{tag}_draw1" / "abl_sent.jsonl")}
        mine = records[records["model"] == model].set_index("question_id")
        assert mine["log_size"].tolist() == pytest.approx([math.log(size)] * len(mine))
        for qid, val in validation.items():
            assert mine.loc[qid, "log_trace_len"] == pytest.approx(math.log(val["n_trace_tokens"]))
            probs = [p for p in val["top_probs_orig"].values() if p > 0]
            assert mine.loc[qid, "entropy_intact"] == pytest.approx(-sum(p * math.log(p) for p in probs))


@pytest.mark.parametrize("tables,folder,file", [
    (["predictive_value"], "exp2_direct_mmlu_fam-1b", "mmlu.jsonl"),
    (["table4"], "exp2_direct_mmlu_fam-1b", "mmlu.jsonl"),
])
def test_direct_run_with_another_ground_truth_is_rejected(results, tmp_path, tables, folder, file):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    path = copy / "results" / folder / file
    other = {"A": "B", "B": "A"}
    _rewrite(path, lambda r: {**r, "ground_truth": other[r["ground_truth"]]})
    extra = (["--validation-draw", "1", "--robustness", "mask10", "--agree-rate", str(copy / "agree.csv")]
             if tables == ["predictive_value"] else ["--subtask-field", "mmlu=subject"])
    with pytest.raises(SystemExit, match="different ground truth"):
        assemble.main(_args(copy, tmp_path / "o", "--tables", *tables, *extra))


def _para_tables(results, tmp_path, *extra):
    out = tmp_path / "tables"
    args = _args(results, out, "--validation-draw", "1", "--robustness", "para",
                 "--robustness-draw", "0", "--agree-rate", str(results / "agree.csv"),
                 "--tables", "predictive_value", *extra)
    assert assemble.main(args) == 0
    return out


def test_robustness_definition_is_recorded_in_assembly_json_and_records(results, tmp_path):
    out = _para_tables(results, tmp_path)
    arguments = json.loads((out / "assembly.json").read_text())["arguments"]
    assert arguments["robustness_kind"] == "para"
    assert arguments["robustness_draw"] == 0 and arguments["validation_draw"] == 1
    assert arguments["agree_rate_source"] == "agree.csv"
    assert arguments["benchmarks"] == ["mmlu"]
    records = pd.read_csv(out / "predictive_value.csv")
    assert set(records["robustness_kind"]) == {"para"}
    assert set(records["robustness_draw"]) == {0} and set(records["validation_draw"]) == {1}


def test_mask10_definition_and_default_agree_rate_source(results, tmp_path):
    out = tmp_path / "tables"
    args = _args(results, out, "--validation-draw", "1", "--robustness", "mask10",
                 "--tables", "predictive_value")
    assert assemble.main(args) == 0
    arguments = json.loads((out / "assembly.json").read_text())["arguments"]
    assert arguments["robustness_kind"] == "mask10" and arguments["robustness_draw"] is None
    assert arguments["agree_rate_source"] == "mask10_run_record"
    records = pd.read_csv(out / "predictive_value.csv")
    assert set(records["robustness_kind"]) == {"mask10"} and records["robustness_draw"].isna().all()


def test_consumer_clis_echo_the_robustness_definition(results, tmp_path):
    out = _para_tables(results, tmp_path)
    csv = str(out / "predictive_value.csv")
    expected = {"robustness_kind": "para", "robustness_draw": 0, "validation_draw": 1}
    predictive_value.main(["--input", csv, "--out", str(tmp_path / "pv"), "--n-boot", "20",
                           "--skip-refit", "--c-grid", "1", "--inner-folds", "3"])
    report = json.loads((tmp_path / "pv" / "report.json").read_text())
    assert report["data"]["robustness_definition"] == expected
    assert report["settings"]["robustness_definition"] == expected
    flagging.main(["--input", csv, "--out", str(tmp_path / "fl"), "--n-boot", "20"])
    report = json.loads((tmp_path / "fl" / "flagging.json").read_text())
    assert report["data"]["robustness_definition"] == expected
    assert "robustness_kind=para" in (tmp_path / "fl" / "flagging.md").read_text()
    regimes.main(["--input", csv, "--out", str(tmp_path / "rg"), "--n-boot", "20",
                  "--c-grid", "1", "--inner-folds", "3"])
    report = json.loads((tmp_path / "rg" / "report.json").read_text())
    assert report["preparation"]["robustness_definition"] == expected


# ---- error-only items of the direct and robustness runs are reported, not discarded ----
def _error_only(path, victim, kind):
    _rewrite(path, lambda r: ({"question_id": victim, "error": "boom", "error_kind": kind}
                              if r["question_id"] == victim else r))


def test_error_only_direct_record_is_counted_per_error_kind(results, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    path = copy / "results" / "exp2_direct_mmlu_fam-1b" / "mmlu.jsonl"
    _error_only(path, _read(path)[0]["question_id"], "zero_tail_mass")
    out = tmp_path / "out"
    assert assemble.main(_full(copy, out)) == 0
    counted = _assembly(out)
    assert counted[("direct_run", "org/fam-1b", "mmlu")]["error_kinds"] == {"zero_tail_mass": 1}
    assert counted[("without_direct_run", "org/fam-1b", "mmlu")]["error_kinds"] == {"zero_tail_mass": 1}
    assert counted[("without_direct_run", "org/fam-3b", "mmlu")]["n_items"] == 0
    assert counted[("direct_run_scale", "org/fam-1b", "mmlu")]["error_kinds"] == {"zero_tail_mass": 1}


def test_error_only_mask10_record_is_counted_as_missing_r(results, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(results, copy)
    path = copy / "results" / "kl_mask10_mmlu_fam-1b" / "kl_mask10.jsonl"
    _error_only(path, _read(path)[0]["question_id"], "api_error")
    out = tmp_path / "out"
    assert assemble.main(_full(copy, out)) == 0
    counted = _assembly(out)
    assert counted[("robustness_run", "org/fam-1b", "mmlu")]["error_kinds"] == {"api_error": 1}
    assert counted[("without_r", "org/fam-1b", "mmlu")]["error_kinds"] == {"api_error": 1}


def test_assembly_note_names_every_permanent_error_kind(results, tmp_path):
    out = tmp_path / "out"
    assert assemble.main(_full(results, out, "--tables", "predictive_value")) == 0
    note = json.loads((out / "assembly.json").read_text())["note"]
    for kind in assemble.measures.FINAL_ERROR_KINDS:
        assert kind in note


def test_scale_table_coverage_feeds_the_sensitivity_refit(results, tmp_path):
    from analysis import inference
    out = tmp_path / "tables"
    assert assemble.main(_args(results, out, "--subtask-field", "mmlu=subject",
                               "--tables", "scale_fits", "retained_mass")) == 0
    table = pd.read_csv(out / "scale_fits.csv")
    assert table["complete_coverage"].eq(True).all()  # the fake model returns every label
    assert inference.main(["--input", str(out / "scale_fits.csv"), "--out", str(tmp_path / "inf"),
                           "--complete-coverage"]) == 0
    report = json.loads((tmp_path / "inf" / "inference.json").read_text())
    sensitivity = report["complete_coverage_sensitivity"]
    assert sensitivity["counts"]["n_complete"] == len(table)
    assert all(row["abs_change_beta2"] == pytest.approx(0) for row in sensitivity["mixed_effects"]
               if row["full_beta2"] is not None)
    mass = retained_mass.build_report(pd.read_csv(out / "retained_mass.csv"))
    assert all(g["n_gold_coverage_unknown"] == 0 for g in mass["groups"])
