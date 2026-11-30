"""Judge failures keep scores; gold-token / label coverage is stored, reported and refitted."""
import importlib
import json
import math

import numpy as np
import pandas as pd
import pytest

import measures
from analysis import assemble, evaluation_records, flagging, inference, retained_mass, table4
from runner_stubs import client, response, serve_token_ids, token_id_response

GOLD = "1/2"


def _down(gold, pred):
    raise RuntimeError("judge down")


def _row(name):
    return {"run_gsm8k": {"question": "p", "answer": f"#### {GOLD}"}}.get(
        name, {"problem": "p", "answer": GOLD})


def _setup(monkeypatch, name, judge, gold_ids=(7,)):
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "JUDGE", judge, raising=False)
    monkeypatch.setattr(module, "PROVIDER", "vllm")
    monkeypatch.setattr(module, "VOCAB_SIZE", 1000, raising=False)
    monkeypatch.setattr(module, "THINKING_MODEL", False, raising=False)
    serve_token_ids(monkeypatch, gold_ids=gold_ids)
    return module


SCORED = ["run_math_test", "run_math_qwen3", "run_omnimath_kl"]
COT_RUNNERS = SCORED + ["run_gsm8k", "run_omnimath"]


def _assert_judge_error(record):
    assert record["is_correct"] is None
    assert "judge down" in record["error"] and record["error_stage"] == "judge"
    assert not measures.is_completed_record(record)  # resume retries it


@pytest.mark.parametrize("name", COT_RUNNERS)
@pytest.mark.parametrize("phase", ["process_cot", "process_direct"])
def test_judge_failure_keeps_scores_and_reasoning(monkeypatch, tmp_path, name, phase):
    module = _setup(monkeypatch, name, _down)
    ok_module_judge = lambda gold, pred: True
    out = tmp_path / "r.jsonl"
    fake = client(lambda **kw: response("one half"))
    record = getattr(module, phase)(fake, _row(name), 0, out)
    _assert_judge_error(record)
    assert record["generated_answer"] == "one half"
    if phase == "process_cot":
        assert record["reasoning"] == "one half"
    monkeypatch.setattr(module, "JUDGE", ok_module_judge)
    good = getattr(module, phase)(fake, _row(name), 0, out)
    assert good["error"] is None and "error_stage" not in good
    score_keys = [k for k in ("correct_tail_mass", "kl_oh_direct", "generated_prob", "gold_covered")
                  if good.get(k) is not None]
    assert score_keys
    for key in score_keys:
        assert record[key] == good[key]
    if name in SCORED and phase == "process_cot":
        assert record["correct_prob"] == good["correct_prob"] is not None
        assert record.get("is_correct_method") is None
    if name in ("run_gsm8k", "run_omnimath"):
        assert record["correct_prob"] is None  # depends on the unknown verdict


@pytest.mark.parametrize("name", ["run_paraphrase_math", "run_paraphrase_omnimath"])
def test_paraphrase_judge_failure_keeps_generation(monkeypatch, tmp_path, name):
    module = _setup(monkeypatch, name, _down)
    monkeypatch.setattr(module, "paraphraser", None)
    row = {"problem": "p", "solution": f"\\boxed{{{GOLD}}}", "answer": GOLD}
    record = module.process_paraphrase(
        client(lambda **kw: response("one half")), "m", row, 0, tmp_path / "p.jsonl",
        {"reasoning": "a\n\nb"}, 1, 42, "mask", mask_ratio=0.1)
    _assert_judge_error(record)
    assert record["generated_prob"] == pytest.approx(0.9)


def test_ablation_judge_failure_keeps_every_condition(monkeypatch, tmp_path):
    A = _setup(monkeypatch, "run_sentence_ablation_all", _down)
    row = {"question_id": "math_t_0", "mode": "open", "prompt": "p", "followup": "f",
           "answer_text": GOLD, "gen_max_tokens": 10}
    record = A.process_item(client(lambda **kw: response("one half")), lambda p: "edited.", row,
                            {"reasoning": "One. Two.", "ground_truth": GOLD},
                            tmp_path / "a.jsonl")
    assert "judge down" in record["error"] and record["error_stage"] == "judge"
    for name in A.CONDITIONS:
        assert record[f"is_correct_{name}"] is None
        assert record[f"kl_oh_{name}"] > 0
        assert record[f"gold_covered_{name}"] == [True]
    assert record["js_del"] is not None
    assert json.loads((tmp_path / "a.jsonl").read_text())["error_stage"] == "judge"


def test_gold_coverage_is_per_position():
    results = [("token_id:7", {"token_id:7": 0.5}, 0.5), ("token_id:9", {"token_id:7": 0.5}, 0.5)]
    assert measures.gold_coverage(results) == [True, False]
    assert measures.gold_coverage([]) is None
    assert measures.combine_coverage([True, True]) is True
    assert measures.combine_coverage([True, None, False]) is False
    assert measures.combine_coverage([True, None]) is None
    assert measures.combine_coverage([]) is None


@pytest.mark.parametrize("name", SCORED + ["run_gsm8k"])
def test_kl_phase_stores_gold_coverage(monkeypatch, tmp_path, name):
    module = _setup(monkeypatch, name, None, gold_ids=(7, 99))
    cot = {"reasoning": "Step 1: a\n\nStep 2: b", "ground_truth": GOLD}
    record = module.process_kl(client(lambda **kw: response("x")), _row(name), 0,
                               tmp_path / "k.jsonl", cot)
    assert record["gold_covered"]["cot"] == [True, False]
    assert record["gold_covered"]["cot_m"] == [True, False]


def test_gsm8k_kldiv_and_js_cot_direct_store_coverage(monkeypatch, tmp_path):
    cot = {"reasoning": "Step 1: a", "ground_truth": GOLD}
    for name, phase in [("run_gsm8k", "process_kldiv"), ("run_js_cot_direct", "process_item")]:
        module = _setup(monkeypatch, name, None, gold_ids=(7, 99))
        record = getattr(module, phase)(client(lambda **kw: response("x")), _row(name), 0,
                                        tmp_path / f"{name}.jsonl", cot)
        assert record["gold_covered"] == {"cot": [True, False], "direct": [True, False]}


def _write(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _open_results(root, tag="fam-1b", old=False):
    covered = {} if old else {"gold_covered": [True, False]}
    _write(root / f"kl_direct_math_t_{tag}" / "d.jsonl",
           {"question_id": "q0", "ground_truth": "1", "kl_oh_direct": 2.0, "correct_tail_mass": 0.1,
            "is_correct": None, "error": "judge down", "error_stage": "judge", **covered})
    kl = {} if old else {"gold_covered": {"cot": [True, True], "cot_m": [True, True]}}
    _write(root / f"kl_mask10_math_t_{tag}" / "k.jsonl",
           {"question_id": "q0", "ground_truth": "1", "kl_oh_cot": 1.0, "js_cot_cotm": 0.1,
            "tail_mass": {"cot": 0.1, "cot_m": 0.2}, **kl})


def test_assembly_uses_scores_of_judge_failed_records(tmp_path):
    _open_results(tmp_path)
    assemble.SKIPPED_LINES.clear()
    rows = assemble.scale_rows(tmp_path, "fam-1b", {"family": "fam", "size_b": 1}, "math_t")
    assert rows[0]["necessity"] == pytest.approx(1.0)
    assert rows[0]["complete_coverage"] is False  # direct position 2 not returned
    table = assemble.mass_table(tmp_path, {"fam-1b": {"family": "fam"}}, ["math_t"])
    by = table.set_index("condition")
    assert (by.loc["question_only", "n_gold_positions"], by.loc["question_only", "n_gold_covered"]) == (2, 1)
    assert by.loc["mask10_cot_m", "n_gold_covered"] == 2
    # error-free-only readers still ignore judge failures
    good, failed = assemble.read_records(tmp_path / "kl_direct_math_t_fam-1b")
    assert not good and set(failed) == {"q0"}


def test_old_records_have_unknown_not_fabricated_coverage(tmp_path):
    _open_results(tmp_path, old=True)
    rows = assemble.scale_rows(tmp_path, "fam-1b", {"family": "fam", "size_b": 1}, "math_t")
    assert rows[0]["complete_coverage"] is None
    table = assemble.mass_table(tmp_path, {"fam-1b": {"family": "fam"}}, ["math_t"])
    report = retained_mass.build_report(table)
    for group in report["groups"]:
        assert group["pct_gold_positions_covered"] is None
        assert group["n_gold_coverage_unknown"] == group["n_rows"]
    assert report["families"][0]["min_pct_gold_positions_covered"] is None


def test_retained_mass_reports_gold_coverage_and_family_minimum():
    frame = pd.DataFrame({
        "model": ["a", "a", "b"], "family": ["f"] * 3, "benchmark": ["math_t"] * 3,
        "condition": ["intact"] * 3, "tail_mass": [0.1] * 3,
        "n_gold_positions": [3, 1, 4], "n_gold_covered": [3, 0, 4]})
    report = retained_mass.build_report(frame)
    a = [g for g in report["groups"] if g["model"] == "a"][0]
    assert a["pct_gold_positions_covered"] == pytest.approx(75.0)
    assert (a["n_gold_positions"], a["n_gold_covered"], a["n_gold_coverage_unknown"]) == (4, 3, 0)
    assert report["families"][0]["min_pct_gold_positions_covered"] == pytest.approx(75.0)
    text = retained_mass.render_markdown(report)
    assert "gold positions covered" in text and "75.0" in text


def _measurement(missing):
    return {"distribution": {"A": 1.0}, "n_missing": missing}


def test_evaluation_record_coverage():
    open_ok = {"positions": [{"gold_token": "token_id:1", "distribution": {"token_id:1": 1.0}}]}
    open_no = {"positions": [{"gold_token": "token_id:2", "distribution": {"token_id:1": 1.0}}]}
    cover = evaluation_records.record_coverage
    full = {"direct": _measurement(0), "intact": _measurement(0),
            "probes": [{"measurement": _measurement(0)}]}
    assert cover(full) is True
    assert cover(dict(full, probes=[{"measurement": _measurement(1)}])) is False
    assert cover(dict(full, direct={"distribution": {"A": 1.0}})) is None
    assert cover({"direct": open_ok, "intact": open_ok, "probes": [{"measurement": open_no}]}) is False
    assert cover({"direct": open_ok, "intact": open_ok, "probes": [{"measurement": open_ok}]}) is True
    assert cover({}) is None


def _inference_frame():
    rng = np.random.default_rng(0)
    rows = []
    # Non-zero subtask effects: at zero variance MixedLM convergence depends on the BLAS build.
    for subtask, effect in (("s1", -0.2), ("s2", 0.0), ("s3", 0.2)):
        for scale in (1.0, 3.0, 9.0, 27.0):
            for q in range(12):
                x = math.log(scale)
                flag = True if q < 8 else (False if q < 10 else None)
                bump = 0.0 if flag is True else 0.3 * x * x
                rows.append(dict(family="f", benchmark="b", subtask=subtask, question_id=f"{subtask}{q}",
                                 scale_b=scale, necessity=x - 0.2 * x * x + bump + effect + rng.normal(0, .05),
                                 robustness=-0.1 + 0.2 * effect + rng.normal(0, .01), complete_coverage=flag))
    return pd.DataFrame(rows)


def test_complete_coverage_sensitivity_refit(tmp_path):
    source = tmp_path / "items.csv"
    _inference_frame().to_csv(source, index=False)
    out = tmp_path / "o"
    assert inference.main(["--input", str(source), "--out", str(out), "--complete-coverage"]) == 0
    result = json.loads((out / "inference.json").read_text())["complete_coverage_sensitivity"]
    assert result["counts"] == {"n_rows": 144, "n_complete": 96, "n_incomplete": 24, "n_unknown": 24}
    row = [r for r in result["mixed_effects"]
           if r["benchmark"] == "pooled" and r["outcome"] == "necessity"][0]
    assert row["complete_beta2"] == pytest.approx(-0.2, abs=0.05)
    assert row["abs_change_beta2"] == pytest.approx(abs(row["complete_beta2"] - row["full_beta2"]))
    assert {"full_beta0", "full_beta1", "complete_beta0", "abs_change_beta1"} <= set(row)
    assert (out / "coverage_sensitivity.csv").exists()


def test_complete_coverage_needs_the_column():
    with pytest.raises(ValueError, match="complete_coverage"):
        inference.build_report(_inference_frame().drop(columns="complete_coverage"),
                               complete_coverage=True)
    assert "complete_coverage_sensitivity" not in inference.build_report(_inference_frame())


def test_flagging_reports_counts_and_six_decimals():
    n = 60
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"question_id": [f"q{i}" for i in range(n)], "y": [i % 3 == 0 for i in range(n)],
                         "N": rng.normal(size=n), "R": rng.normal(size=n),
                         "p_intact_max": rng.uniform(size=n)}).astype({"y": int})
    report = flagging.build_report(data, {}, budgets=(0.1, 0.5), n_boot=10)
    text = flagging.render_markdown(report)
    for row in report["budgets"]:
        assert row["n_rows"] == report["heldout_rows"]
        assert row["n_positives"] == report["heldout_positives"]
        for score in ("confidence", "logistic"):
            tp = row[f"true_positives_{score}"]
            assert isinstance(tp, int)
            assert row[f"precision_{score}"] == pytest.approx(tp / row["n_flagged"])
            assert row[f"catch_{score}"] == pytest.approx(tp / row["n_positives"])
            assert f"{row[f'precision_{score}']:.6f}" in text
            assert f"{row[f'catch_{score}']:.6f}" in text
        assert (f"| {row['n_flagged']} | {row['n_rows']} | {row['n_positives']} | "
                f"{row['true_positives_confidence']} | {row['true_positives_logistic']} |") in text


def test_table4_default_is_studentized():
    assert table4.DEFAULT_CI_METHOD == "studentized"
    assert table4.parse_args(["--input", "i", "--out", "o"]).ci_method == "studentized"
    few = table4.intervals(np.arange(2.0), np.arange(2), 99.0, 20, np.random.default_rng(0))
    assert few["ci_status"] == "too_few_clusters" and math.isnan(few["ci_lo"])
    normal = table4.intervals(np.arange(9.0), np.arange(9), 99.0, 20, np.random.default_rng(0),
                              ci_method="normal_cluster")
    assert normal["ci_status"] == "ok"
