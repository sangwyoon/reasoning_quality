import json

import numpy as np
import pandas as pd
import pytest

try:
    import sklearn  # noqa: F401
except ModuleNotFoundError as exc:  # only a missing package skips; a broken install must fail
    pytest.skip(f"scikit-learn not installed: {exc}", allow_module_level=True)

from analysis import predictive_value as pv
from analysis import regimes

FAST = pv.Config(seed=3, n_knots=4, degree=3, c_grid=(0.1, 1.0, 10.0),
                 inner_folds=3, n_boot=300, n_splits=3)


def make_records(kind, n_q=500, n_models=3, seed=0):
    """Synthetic records. kind: 'n_in_logp' (y depends on N = logp difference,
    N is a deterministic function of the raw log-probs) or 'r_indep' (y depends
    on R, independent of every baseline column)."""
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        q_eff = rng.normal(0, 0.3)
        for m in range(n_models):
            gi = rng.normal(-1.0, 1.0)
            gq = rng.normal(-2.0, 1.5)
            n_feat = gi - gq
            r_feat = rng.normal()
            logit = -0.5 + q_eff
            logit += 1.2 * n_feat if kind == "n_in_logp" else 1.2 * r_feat
            y = float(rng.random() < 1 / (1 + np.exp(-logit)))
            ci = float(rng.random() < 0.85)
            rows.append(dict(
                question_id=f"q{q}", model=f"m{m}", family=f"f{m % 2}",
                benchmark="b0", log_size=float(m), log_trace_len=rng.normal(),
                N=n_feat, R=r_feat, p_intact_max=rng.uniform(0.3, 1),
                p_q_max=rng.uniform(0.2, 1), entropy_intact=rng.uniform(0, 1.5),
                correct_intact=ci, correct_qonly=float(rng.random() < 0.5),
                logp_gold_intact=gi, logp_gold_q=gq,
                agree_rate=rng.uniform(0, 1), y=y if ci else np.nan))
    return pd.DataFrame(rows)


def test_prepare_reports_filtered_rows():
    df = make_records("r_indep", n_q=50)
    data, info = pv.prepare(df)
    assert info["rows_dropped_y_undefined"] == int(df["y"].isna().sum()) > 0
    assert info["rows_used"] == len(data) == int(df["y"].notna().sum())
    assert set(data["y"].unique()) <= {0, 1}


def test_split_is_question_grouped():
    data, _ = pv.prepare(make_records("r_indep", n_q=80))
    train, test = pv.split_questions(data["question_id"], seed=1)
    assert not set(train) & set(test)
    assert set(train) | set(test) == set(data["question_id"])
    res = pv.run_split(data, 1, FAST)
    assert not set(res["train"]["question_id"]) & set(res["test"]["question_id"])


def test_split_deterministic_with_seed():
    data, _ = pv.prepare(make_records("r_indep", n_q=80))
    assert pv.split_questions(data["question_id"], 5) == pv.split_questions(data["question_id"], 5)
    assert pv.split_questions(data["question_id"], 5) != pv.split_questions(data["question_id"], 6)
    a = pv.run_split(data, 5, FAST)
    b = pv.run_split(data, 5, FAST)
    assert a["chosen_c"] == b["chosen_c"]
    for k in a["losses"]:
        np.testing.assert_array_equal(a["losses"][k], b["losses"][k])


def test_bootstrap_resamples_whole_questions():
    qids = np.array(["a", "a", "a", "b", "c", "c"])
    vals = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 40.0])
    idx = pv.resample_question_indices(3, 50, np.random.default_rng(0))
    reps = pv.cluster_bootstrap_means(qids, vals, idx)
    sums, cnts = np.array([6.0, 10.0, 60.0]), np.array([3.0, 1.0, 2.0])
    expected = np.array([sums[i].sum() / cnts[i].sum() for i in idx])
    np.testing.assert_allclose(reps, expected)


def test_bootstrap_ci_wider_when_rows_share_question_effect():
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(100), 5)
    shared = np.repeat(rng.normal(size=100), 5)
    idx_c = pv.resample_question_indices(100, 1000, np.random.default_rng(1))
    clustered = pv.cluster_bootstrap_means(q, shared, idx_c)
    naive = np.array([shared[np.random.default_rng(i).integers(0, 500, 500)].mean()
                      for i in range(300)])
    assert clustered.std() > 1.5 * naive.std()


def test_gain_over_B_but_not_Bstar_when_N_is_encoded_in_logprobs():
    data, _ = pv.prepare(make_records("n_in_logp", n_q=700))
    split = pv.run_split(data, 3, FAST)
    g = pv.gains_with_ci(split["test"]["question_id"].to_numpy(), split["losses"],
                         300, np.random.default_rng(0))
    over_b = g["B: dN|R"]
    over_star = g["B*: dN|R"]
    assert over_b["ci95"][0] > 0 and over_b["gain_bits"] > 0.05
    assert abs(over_star["gain_bits"]) < 0.02
    assert over_star["ci95"][0] <= 0.0 <= over_star["ci95"][1]


def test_gain_for_feature_independent_of_baseline():
    data, _ = pv.prepare(make_records("r_indep", n_q=700))
    split = pv.run_split(data, 3, FAST)
    g = pv.gains_with_ci(split["test"]["question_id"].to_numpy(), split["losses"],
                         300, np.random.default_rng(0))
    for key in ("B: dR|N", "B*: dR|N"):
        assert g[key]["gain_bits"] > 0.05 and g[key]["ci95"][0] > 0


def test_report_structure_and_outputs(tmp_path):
    df = make_records("r_indep", n_q=120)
    data, info = pv.prepare(df)
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(0.1, 1.0), inner_folds=3,
                    n_boot=50, n_splits=2)
    report, split = pv.build_report(data, info, cfg)
    pv.write_outputs(report, split, tmp_path)
    saved = json.loads((tmp_path / "split.json").read_text())
    train_q, test_q = saved["train_question_ids"], saved["heldout_question_ids"]
    assert not set(train_q) & set(test_q)
    assert set(train_q) | set(test_q) == set(data["question_id"])
    assert (tmp_path / "report.md").exists()
    assert report["counts"]["train_questions"] + report["counts"]["test_questions"] == info["questions_used"]
    assert "refit_over_random_splits" in report
    assert set(report["per_family_conditional_on_fitted_predictor"]) == {"f0", "f1"}


def test_regimes_adjusted_probabilities():
    data, _ = pv.prepare(make_records("r_indep", n_q=300))
    out = regimes.adjusted_failure_by_regime(data, seed=2, n_boot=100)
    assert set(out["regimes"]) == set(regimes.REGIME_LABELS.values())
    for v in out["regimes"].values():
        assert 0 <= v["ci95"][0] <= v["adjusted_failure_prob"] <= v["ci95"][1] <= 1
    r = out["regimes"]
    assert r["low N / high R"]["adjusted_failure_prob"] > r["low N / low R"]["adjusted_failure_prob"]


def test_bstar_adds_gold_logprobs_product_and_size_interactions():
    base, star = pv.model_specs()["B"], pv.model_specs()["B*"]
    added = [c for c in star[0] + star[1] if c not in base[0] + base[1]]
    assert sorted(added) == sorted([
        "logp_gold_intact", "logp_gold_q", "logp_gold_product",
        "logp_gold_intact_x_log_size", "logp_gold_q_x_log_size"])
    assert set(added) <= set(star[0]) and star[2] == base[2]
    data, _ = pv.prepare(make_records("r_indep", n_q=20))
    a, b, size = data["logp_gold_intact"], data["logp_gold_q"], data["log_size"]
    np.testing.assert_allclose(data["logp_gold_product"], a * b)
    np.testing.assert_allclose(data["logp_gold_intact_x_log_size"], a * size)
    np.testing.assert_allclose(data["logp_gold_q_x_log_size"], b * size)


def test_split_ids_are_qualified_by_benchmark():
    df = make_records("r_indep", n_q=30)
    both = pd.concat([df, df.assign(benchmark="b1")], ignore_index=True)
    data, info = pv.prepare(both)
    assert info["questions_used"] == 2 * pv.prepare(df)[1]["questions_used"]
    assert {q.split(":")[0] for q in data["question_id"]} == {"b0", "b1"}


def test_gains_by_benchmark_and_checkpoint():
    df = make_records("r_indep", n_q=100)
    both = pd.concat([df, df.assign(benchmark="b1")], ignore_index=True)
    data, info = pv.prepare(both)
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20)
    report, split = pv.build_report(data, info, cfg, skip_refit=True)
    cells = report["per_benchmark_checkpoint_conditional_on_fitted_predictor"]
    assert [(c["benchmark"], c["model"]) for c in cells] == [
        (b, m) for b in ("b0", "b1") for m in ("m0", "m1", "m2")]
    assert sum(c["test_rows"] for c in cells) == len(split["test"])
    assert set(cells[0]["gains"]) == set(pv.gain_definitions())
    assert "## Gains by benchmark and checkpoint" in pv.render_markdown(report)


def test_regimes_use_the_same_spline_controls(monkeypatch):
    data, _ = pv.prepare(make_records("r_indep", n_q=100))
    seen = []
    original = pv._make_pipeline

    def spy(spline, linear, cat, C, cfg):
        seen.append((list(spline), list(linear), list(cat), cfg.n_knots, cfg.degree))
        return original(spline, linear, cat, C, cfg)

    monkeypatch.setattr(pv, "_make_pipeline", spy)
    regimes.adjusted_failure_by_regime(data, seed=2, n_boot=20, baseline="B")
    spline, linear, cat, knots, degree = seen[-1]
    varying = [c for c in pv.BASE_SPLINE if data[c].nunique() > 1]
    assert spline == varying and (knots, degree) == (5, 3)
    assert {"regime_1", "regime_2", "regime_3"} <= set(linear)
    assert cat == [c for c in pv.BASE_CAT if data[c].nunique() > 1]


def test_regimes_default_baseline_is_manuscript_b_and_recorded(monkeypatch):
    data, _ = pv.prepare(make_records("r_indep", n_q=100))
    seen = []
    original = pv._make_pipeline

    def spy(spline, linear, cat, C, cfg):
        seen.append(list(spline))
        return original(spline, linear, cat, C, cfg)

    monkeypatch.setattr(pv, "_make_pipeline", spy)
    out = regimes.adjusted_failure_by_regime(data, seed=2, n_boot=20)
    varying = [c for c in pv.BASE_SPLINE if data[c].nunique() > 1]
    assert seen[-1] == varying
    assert out["baseline"] == "B" and out["baseline_role"] == "manuscript_panel_d"
    assert out["model_spec"]["baseline"] == "B"
    assert out["model_spec"]["spline"] == pv.BASE_SPLINE
    extended = regimes.adjusted_failure_by_regime(data, seed=2, n_boot=20, baseline="B*")
    assert extended["baseline"] == "B*" and extended["baseline_role"] == "reviewer_requested_probability_extension"
    assert extended["model_spec"]["spline"] == pv.BASE_SPLINE + pv.STAR_SPLINE
    assert pv.HEADLINE_BASELINE == "B*"  # predictive comparison keeps its own role
    with pytest.raises(ValueError, match="baseline"):
        regimes.adjusted_failure_by_regime(data, seed=2, n_boot=20, baseline="X")


def test_regimes_csv_labels_baseline_rows(tmp_path):
    data, info = pv.prepare(make_records("r_indep", n_q=120))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20, n_splits=0)
    regimes.write_outputs(regimes.build_report(data, cfg, info), tmp_path)
    rows = pd.read_csv(tmp_path / "adjusted_regimes.csv")
    assert set(rows["baseline"]) == {"B"}
    assert set(rows["baseline_role"]) == {"manuscript_panel_d"}


def test_prepare_rejects_non_binary_y():
    df = make_records("r_indep", n_q=30)
    df.loc[df["y"].notna(), "y"] = 2.0
    with pytest.raises(ValueError, match="binary"):
        pv.prepare(df)


@pytest.mark.parametrize("col", ["N", "log_size", "logp_gold_q"])
def test_prepare_rejects_infinite_features(col):
    df = make_records("r_indep", n_q=30)
    df.loc[3, col] = np.inf
    with pytest.raises(ValueError, match=rf"non-finite.*{col}"):
        pv.prepare(df)


def test_select_c_errors_clearly_when_every_inner_fold_is_single_class():
    data, _ = pv.prepare(make_records("r_indep", n_q=40))
    data = data.assign(y=1)
    with pytest.raises(ValueError, match="both outcome classes"):
        pv.select_c(data, pv.model_specs()["B"], FAST)


def test_report_records_settings_and_grid_edge():
    data, info = pv.prepare(make_records("r_indep", n_q=150))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(0.1, 1.0, 10.0), inner_folds=3,
                    n_boot=20, n_splits=2)
    report, _ = pv.build_report(data, info, cfg)
    st = report["settings"]
    assert st["prob_eps"] == pv.PROB_EPS and st["ci_level"] == pv.CI_LEVEL
    assert st["bootstrap_seed_offset"] == 7919 and st["refit_seeds"] == [2, 3]
    assert st["spline_extrapolation"] == "constant" and st["penalty"] == "l2"
    assert st["max_iter"] == 5000 and st["spline_knots"] == "uniform"
    knots = st["fitted_knots"]["B"]["log_size"]
    assert len(knots) == cfg.n_knots and knots == sorted(knots)
    assert set(report["chosen_c_on_grid_edge"]) == set(pv.model_specs())
    for name, c in report["chosen_c"].items():
        assert report["chosen_c_on_grid_edge"][name] == (c in (0.1, 10.0))
    prev = report["prevalence"]
    assert 0 <= prev["train"] <= 1 and 0 <= prev["heldout"] <= 1


def test_gains_label_bstar_as_headline_in_report_and_markdown():
    data, info = pv.prepare(make_records("r_indep", n_q=120))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20, n_splits=0)
    report, _ = pv.build_report(data, info, cfg, skip_refit=True)
    gains = report["conditional_on_fitted_predictor"]["gains"]
    assert gains["B*: dN|R"]["baseline_role"] == "reviewer_requested_probability_extension"
    assert gains["B: dN|R"]["baseline_role"] == "secondary"
    assert "reviewer-requested B* headline" in pv.render_markdown(report)


def test_write_outputs_has_gains_csv_with_baseline_role(tmp_path):
    data, info = pv.prepare(make_records("r_indep", n_q=120))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20, n_splits=0)
    report, split = pv.build_report(data, info, cfg, skip_refit=True)
    pv.write_outputs(report, split, tmp_path)
    rows = pd.read_csv(tmp_path / "gains.csv")
    star = rows[rows["gain"].str.startswith("B*")]
    assert set(star["baseline_role"]) == {"reviewer_requested_probability_extension"}
    assert set(rows[~rows["gain"].str.startswith("B*")]["baseline_role"]) == {"secondary"}


def test_report_records_inner_folds_usable_per_model():
    data, info = pv.prepare(make_records("r_indep", n_q=120))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20, n_splits=0)
    report, _ = pv.build_report(data, info, cfg, skip_refit=True)
    usable = report["inner_folds_usable"]
    assert set(usable) == set(pv.model_specs())
    assert all(1 <= v <= cfg.inner_folds for v in usable.values())


def test_single_split_report_is_strict_json(tmp_path):
    import json
    data, info = pv.prepare(make_records("r_indep", n_q=120))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20, n_splits=1)
    report, split = pv.build_report(data, info, cfg)
    pv.write_outputs(report, split, tmp_path)
    text = (tmp_path / "report.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_regimes_note_warns_about_extrapolation_with_bstar():
    data, info = pv.prepare(make_records("r_indep", n_q=120))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20, n_splits=0)
    report = regimes.build_report(data, cfg, info)
    assert "extrapolate" not in report["panel_d_adjusted_regimes"]["ci_note"]
    extended = regimes.build_report(data, cfg, info, baseline="B*")
    assert "extrapolate" in extended["panel_d_adjusted_regimes"]["ci_note"]
