import json

import numpy as np
import pandas as pd
import pytest

from analysis import table4

SCALES = [1.0, 2.0, 4.0, 8.0, 16.0]


def make_records(n_q=40, n_sub=4, peak=4.0, seed=0, noise=0.05):
    """necessity: inverse-U in log size peaking at ``peak``; robustness: U."""
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        for sc in SCALES:
            s = np.log(sc) - np.log(peak)
            rows.append(dict(
                family="fam", scale_b=sc, benchmark="b0", subtask=f"t{q % n_sub}",
                question_id=f"q{q}",
                necessity=-s ** 2 + rng.normal(0, noise),
                robustness=s ** 2 + rng.normal(0, noise)))
    return pd.DataFrame(rows)


def test_output_has_only_studentized_intervals():
    tab = table4.build_table(make_records(), n_boot=300, seed=1)
    assert not [c for c in tab.columns if c.startswith(("pct_", "norm_"))]
    assert (tab["cluster_unit"] == "subtask").all() and (tab["n_clusters"] == 4).all()
    ok = tab[tab["ci_status"] == "ok"]
    assert len(ok) and (ok["ci_lo"] <= ok["mean"]).all() and (ok["mean"] <= ok["ci_hi"]).all()
    md = table4.render_markdown(tab, 99.0)
    assert "studentized" in md and "normal approximation" not in md and "percentile" not in md


def test_question_clusters_match_bootstrap_t_by_hand():
    values = np.array([0.0, 0.1, 0.2, 0.9, 1.0, 0.3, 0.05])
    n = len(values)
    out = table4.intervals(values, np.arange(n), 90.0, 500, np.random.default_rng(3))
    draws = values[np.random.default_rng(3).integers(0, n, size=(500, n))]
    se_star = draws.std(axis=1, ddof=1) / np.sqrt(n)
    use = se_star > 1e-12
    t_star = (draws.mean(axis=1)[use] - values.mean()) / se_star[use]
    se = values.std(ddof=1) / np.sqrt(n)
    q_lo, q_hi = np.percentile(t_star, [5, 95])
    assert out["se"] == pytest.approx(se)
    assert out["ci_lo"] == pytest.approx(values.mean() - q_hi * se)
    assert out["ci_hi"] == pytest.approx(values.mean() - q_lo * se)
    assert out["ci_status"] == "ok" and out["n_boot_zero_se"] == int((~use).sum())


def test_studentized_interval_can_leave_unit_interval_and_be_asymmetric():
    values = np.array([0.0] * 8 + [0.05, 1.0])
    out = table4.intervals(values, np.arange(10), 99.0, 4000, np.random.default_rng(0))
    assert out["ci_hi"] > 1.0
    assert out["ci_hi"] - out["mean"] > 2 * (out["mean"] - out["ci_lo"])


def test_cluster_mean_stays_the_mean_over_questions():
    values = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.5])
    clusters = np.array(["a", "a", "a", "a", "b", "c"])
    out = table4.intervals(values, clusters, 99.0, 200, np.random.default_rng(0))
    assert out["mean"] == pytest.approx(0.25)
    assert (out["n_questions"], out["n_clusters"]) == (6, 3)
    resid = np.array([0.0 - 4 * 0.25, 1.0 - 0.25, 0.5 - 0.25])
    assert out["se"] == pytest.approx(np.sqrt(1.5 * (resid ** 2).sum()) / 6)
    assert out["n_boot_zero_se"] > 0


@pytest.mark.parametrize("values,clusters,status", [
    ([0.1, 0.9, 0.4], ["a", "a", "a"], "too_few_clusters"),
    ([0.1, 0.9, 0.4], ["a", "a", "b"], "too_few_clusters"),
    ([0.5, 0.5, 0.5, 0.5], ["a", "a", "b", "c"], "zero_variance"),
])
def test_undefined_interval_is_reported(values, clusters, status):
    out = table4.intervals(np.array(values), np.array(clusters), 99.0, 50,
                           np.random.default_rng(0))
    assert out["ci_status"] == status
    assert np.isnan(out["ci_lo"]) and np.isnan(out["ci_hi"])
    assert out["mean"] == pytest.approx(np.mean(values))


def test_cluster_unit_option_keeps_point_estimates():
    df = make_records()
    by_subtask = table4.build_table(df, n_boot=100, seed=1)
    by_question = table4.build_table(df, n_boot=100, seed=1, cluster="question")
    np.testing.assert_allclose(by_subtask["mean"], by_question["mean"])
    assert (by_question["n_clusters"] == by_question["n_questions"]).all()
    with pytest.raises(ValueError, match="cluster"):
        table4.build_table(df, cluster="model")


def test_missing_subtask_is_an_error_for_subtask_clusters():
    df = make_records()
    df.loc[0, "subtask"] = None
    with pytest.raises(ValueError, match="subtask"):
        table4.build_table(df, n_boot=10)
    table4.build_table(df, n_boot=10, cluster="question")


def test_truncation_applied_before_normalization():
    df = make_records(noise=0.0)
    df.loc[0, "necessity"] = 1e6  # extreme value
    clipped = table4.truncate(df, "necessity")
    assert clipped.max() < 1e6


def test_bold_marks_peak_necessity_and_min_robustness():
    tab = table4.build_table(make_records(), n_boot=100, seed=2)
    nec = tab[tab.measure == "necessity"]
    rob = tab[tab.measure == "robustness"]
    assert nec[nec.bold].scale_b.tolist() == [4.0]
    assert rob[rob.bold].scale_b.tolist() == [4.0]


def test_bold_ties_at_displayed_precision():
    df = make_records(noise=0.0)
    tab = table4.build_table(df, n_boot=50, seed=0, decimals=0)
    nec = tab[tab.measure == "necessity"]
    assert nec.bold.sum() >= 1
    assert nec.loc[nec.bold, "mean"].round(0).nunique() == 1


def test_deterministic_given_seed():
    a = table4.build_table(make_records(), n_boot=100, seed=5)
    b = table4.build_table(make_records(), n_boot=100, seed=5)
    pd.testing.assert_frame_equal(a, b)


def test_cli(tmp_path):
    src = tmp_path / "r.csv"
    make_records(n_q=20).to_csv(src, index=False)
    out = tmp_path / "o"
    assert table4.main(["--input", str(src), "--out", str(out),
                        "--n-boot", "50"]) == 0
    payload = json.loads((out / "table4.json").read_text())
    assert payload["config"]["level"] == 99.0
    assert payload["config"]["cluster"] == "subtask"
    assert (out / "table4.md").exists()
