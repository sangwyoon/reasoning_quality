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


def test_explicit_unbounded_normal_cluster_interval():
    tab = table4.build_table(make_records(), n_boot=300, seed=1, ci_method='normal_cluster')
    assert not [c for c in tab.columns if c.startswith(("pct_", "norm_"))]
    assert (tab["cluster_unit"] == "subtask").all() and (tab["n_clusters"] == 4).all()
    assert (tab["n_subtasks"] == 4).all()
    ok = tab[tab["ci_status"] == "ok"]
    assert len(ok) and (ok["ci_method"] == "normal_cluster").all()
    assert (ok["ci_lo"] <= ok["mean"]).all() and (ok["mean"] <= ok["ci_hi"]).all()
    assert not ok['clipped'].any()
    md = table4.render_markdown(tab, 99.0)
    assert "studentized" in md and "t_cluster" in md and "percentile" not in md


def test_many_clusters_use_studentized_interval():
    tab = table4.build_table(make_records(n_q=60, n_sub=12), n_boot=200, seed=1, ci_method='studentized')
    ok = tab[tab["ci_status"] == "ok"]
    assert len(ok) and (ok["ci_method"] == "studentized").all()


def test_few_cluster_interval_is_t_interval_of_cluster_se():
    from scipy import stats
    values = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    clusters = np.array(["a", "a", "b", "b", "c", "c"])
    out = table4.intervals(values, clusters, 90.0, 500, np.random.default_rng(3), ci_method='t_cluster')
    half = stats.t.ppf(0.95, 2) * out["se"]
    assert out["ci_method"] == "t_cluster" and out["ci_status"] == "ok"
    assert out["ci_lo"] == pytest.approx(0.5 - half)
    assert out["ci_hi"] == pytest.approx(0.5 + half)
    assert out["clipped"] is False


def test_t_cluster_coverage_at_four_clusters():
    rng = np.random.default_rng(11)
    truth, covered, reps = 0.5, 0, 400
    for _ in range(reps):
        cl = np.repeat(np.arange(4), 10)
        vals = np.clip(truth + 0.1 * rng.standard_normal(4)[cl]
                       + 0.1 * rng.standard_normal(40), 0, 1)
        out = table4.intervals(vals, cl, 95.0, 50, rng, ci_method='t_cluster')
        assert out["ci_lo"] <= out["ci_hi"]
        covered += out["ci_lo"] <= truth <= out["ci_hi"]
    assert covered / reps >= 0.90


def test_explicit_t_interval_does_not_use_bootstrap():
    rng = np.random.default_rng(1)
    cl = np.repeat(np.arange(4), 15)
    vals = np.clip(0.5 + 0.1 * rng.standard_normal(4)[cl] + 0.1 * rng.standard_normal(60), 0, 1)
    out = table4.intervals(vals, cl, 99.0, 2000, np.random.default_rng(0), ci_method='t_cluster')
    assert out["ci_method"] == "t_cluster" and out["ci_status"] == "ok"
    assert out["ci_lo"] <= out["mean"] <= out["ci_hi"]
    assert out['n_boot_used'] == 0


def test_nonfinite_values_are_rejected():
    for bad in (np.inf, np.nan):
        values = np.array([0.1, 0.2, 0.3, bad])
        with pytest.raises(ValueError, match="finite"):
            table4.intervals(values, np.arange(4), 99.0, 10, np.random.default_rng(0))
    df = make_records()
    df.loc[0, "necessity"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        table4.build_table(df, n_boot=10)


def test_question_clusters_match_bootstrap_t_by_hand():
    values = np.array([0.0, 0.1, 0.2, 0.9, 1.0, 0.3, 0.05, 0.6, 0.45, 0.15, 0.7, 0.85])
    n = len(values)
    assert n >= table4.MIN_CLUSTERS
    out = table4.intervals(values, np.arange(n), 90.0, 500, np.random.default_rng(3), ci_method='studentized')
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
    assert out["ci_method"] == "studentized"


def test_studentized_interval_is_unbounded_without_clipping():
    values = np.array([0.0] * 8 + [0.05, 1.0])
    out = table4.intervals(values, np.arange(10), 99.0, 4000, np.random.default_rng(0), ci_method='studentized')
    assert out["ci_method"] == "studentized"
    assert out["ci_hi"] > 1.0 or out["ci_lo"] < 0.0
    assert out["clipped"] is False


def test_cluster_mean_stays_the_mean_over_questions():
    values = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.5])
    clusters = np.array(["a", "a", "a", "a", "b", "c"])
    out = table4.intervals(values, clusters, 99.0, 200, np.random.default_rng(0), ci_method='normal_cluster')
    assert out["mean"] == pytest.approx(0.25)
    assert (out["n_questions"], out["n_clusters"]) == (6, 3)
    resid = np.array([0.0 - 4 * 0.25, 1.0 - 0.25, 0.5 - 0.25])
    assert out["se"] == pytest.approx(np.sqrt(1.5 * (resid ** 2).sum()) / 6)
    assert out["ci_method"] == "normal_cluster" and out["n_boot_zero_se"] == 0


@pytest.mark.parametrize("values,clusters,status", [
    ([0.1, 0.9, 0.4], ["a", "a", "a"], "too_few_clusters"),
    ([0.1, 0.9, 0.4], ["a", "a", "b"], "too_few_clusters"),
    ([0.5, 0.5, 0.5, 0.5], ["a", "a", "b", "c"], "zero_variance"),
])
def test_undefined_interval_is_reported(values, clusters, status):
    out = table4.intervals(np.array(values), np.array(clusters), 99.0, 50,
                           np.random.default_rng(0), ci_method='t_cluster')
    assert out["ci_status"] == status
    assert np.isnan(out["ci_lo"]) and np.isnan(out["ci_hi"])
    assert out["ci_method"] == "none" and out["clipped"] is False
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
    cfg = payload["config"]
    assert cfg["trunc_pct"] == [1.0, 99.0] and cfg["zero_se"] == 1e-12
    assert cfg["min_clusters_studentized"] == 3 and cfg["min_clusters_t_interval"] == 3
    row = payload["rows"][0]
    for k in ("n_clusters", "n_subtasks", "ci_method", "clipped",
              "n_questions_incomplete", "n_questions_constant"):
        assert k in row
    assert (out / "table4.md").exists()


def test_normalization_retains_questions_observed_at_available_scales():
    df = make_records(n_q=12, n_sub=4, noise=0.0)
    # q0 is missing at the largest scale; its other observed scales are retained.
    df = df[~((df.question_id == "q0") & (df.scale_b == 16.0))]
    norm = table4.normalize(df, "necessity")
    assert norm[df.question_id == "q0"].notna().all()
    assert norm[df.question_id != "q0"].notna().all()
    tab = table4.build_table(df, n_boot=20, seed=0)
    nec = tab[tab.measure == "necessity"]
    assert (nec["n_questions_incomplete"] == 1).all()
    assert nec.set_index("scale_b").loc[1.0, "n_questions"] == 12
    assert nec.set_index("scale_b").loc[16.0, "n_questions"] == 11


def test_constant_questions_are_counted_per_cell():
    df = make_records(n_q=12, n_sub=4, noise=0.0)
    df.loc[df.question_id == "q1", "necessity"] = 0.3
    tab = table4.build_table(df, n_boot=20, seed=0)
    nec = tab[tab.measure == "necessity"]
    rob = tab[tab.measure == "robustness"]
    assert (nec["n_questions_constant"] == 1).all()
    assert (rob["n_questions_constant"] == 0).all()
    assert (nec["n_questions"] == 11).all()


def test_scales_are_counted_per_benchmark_not_per_family():
    a = make_records(n_q=12, n_sub=4, noise=0.0)
    b = make_records(n_q=12, n_sub=4, noise=0.0)
    b["benchmark"] = "b1"
    b = b[b.scale_b != 16.0]
    tab = table4.build_table(pd.concat([a, b]), n_boot=20, seed=0)
    nb = tab[(tab.benchmark == "b1") & (tab.measure == "necessity")]
    assert len(nb) == 4 and (nb["n_questions"] == 12).all()
    assert (nb["n_questions_incomplete"] == 0).all()


def test_all_nan_scale_does_not_wipe_benchmark():
    df = make_records(n_q=12, n_sub=4, noise=0.0)
    df.loc[df.scale_b == 16.0, "necessity"] = np.nan
    nec = table4.build_table(df, n_boot=20, seed=0).query("measure == 'necessity'")
    assert (nec["n_questions"] == 12).all() and (nec["n_questions_incomplete"] == 0).all()


def test_benchmark_without_usable_questions_is_reported(tmp_path):
    df = make_records(n_q=12, n_sub=4, noise=0.0)
    other = df.copy()
    other["benchmark"] = "b1"
    other["necessity"] = np.nan
    tab = table4.build_table(pd.concat([df, other]), n_boot=20, seed=0)
    row = tab[(tab.benchmark == "b1") & (tab.measure == "necessity")]
    assert len(row) == 1
    r = row.iloc[0]
    assert r.n_questions == 0 and r.ci_status == "no_usable_questions"
    table4.write_outputs(tab, dict(level=99.0, decimals=2), tmp_path)
    rows = json.loads((tmp_path / "table4.json").read_text())["rows"]
    assert any(x["benchmark"] == "b1" and x["n_questions"] == 0 for x in rows)


def test_markdown_renders_nonfinite_scale_and_mean_as_na(tmp_path):
    df = make_records(n_q=12, n_sub=4, noise=0.0)
    other = df.copy()
    other["benchmark"] = "b1"
    other["necessity"] = np.nan
    tab = table4.build_table(pd.concat([df, other]), n_boot=20, seed=0)
    md = table4.render_markdown(tab, 99.0, 2)
    row = next(line for line in md.splitlines() if line.startswith("| fam | b1 |") and "no_usable" in line)
    assert "nan" not in row.lower().replace("na (no_usable_questions)", "")
    assert "| NA | NA |" in row


def test_config_key_names_t_interval_threshold():
    assert table4.MIN_CLUSTERS_T == 3 and not hasattr(table4, "MIN_CLUSTERS_PERCENTILE")


@pytest.mark.parametrize("n_clusters", [1, 2])
def test_studentized_gives_no_interval_below_three_clusters(n_clusters):
    values = np.array([0.0, 0.3, 1.0, 0.7])
    clusters = np.arange(4) % n_clusters
    out = table4.intervals(values, clusters, 99.0, 500, np.random.default_rng(0))
    assert out["ci_status"] == "too_few_clusters" and out["ci_method"] == "none"
    assert np.isnan(out["ci_lo"]) and np.isnan(out["ci_hi"])


def test_studentized_interval_at_three_clusters_has_nonzero_width():
    assert table4.MIN_CLUSTERS == 3
    out = table4.intervals(np.array([0.0, 0.3, 1.0]), np.arange(3), 99.0, 500,
                           np.random.default_rng(0))
    assert out["ci_status"] == "ok" and out["ci_method"] == "studentized"
    assert out["ci_hi"] - out["ci_lo"] > 0


@pytest.mark.parametrize("n_sub", [1, 2])
def test_studentized_clusters_by_question_when_subtasks_are_too_few(n_sub):
    df = make_records(n_q=12, n_sub=n_sub)
    tab = table4.build_table(df, n_boot=50, seed=0)
    assert (tab["cluster_unit"] == "question").all()
    assert (tab["n_clusters"] == tab["n_questions"]).all()
    assert (tab["n_subtasks"] == n_sub).all()
    # A scale where every question has the same normalized value stays zero_variance.
    assert set(tab["ci_status"]) <= {"ok", "zero_variance"} and (tab["ci_status"] == "ok").any()
    pd.testing.assert_frame_equal(
        tab, table4.build_table(df, n_boot=50, seed=0, cluster="question"))


def test_studentized_keeps_subtask_clusters_at_three_subtasks():
    tab = table4.build_table(make_records(n_q=12, n_sub=3), n_boot=50, seed=0)
    assert (tab["cluster_unit"] == "subtask").all() and (tab["n_clusters"] == 3).all()


@pytest.mark.parametrize("method", ["normal_cluster", "t_cluster"])
def test_other_methods_do_not_change_the_cluster_unit(method):
    tab = table4.build_table(make_records(n_q=12, n_sub=2), ci_method=method)
    assert (tab["cluster_unit"] == "subtask").all() and (tab["n_clusters"] == 2).all()


def test_cluster_unit_is_chosen_per_group_over_usable_questions():
    many = make_records(n_q=12, n_sub=4)
    few = make_records(n_q=12, n_sub=1)
    few["benchmark"] = "b1"
    # Only two of the four subtasks stay usable for necessity in b2.
    partial = make_records(n_q=12, n_sub=4)
    partial["benchmark"] = "b2"
    partial.loc[partial.subtask.isin(["t2", "t3"]), "necessity"] = 0.3
    tab = table4.build_table(pd.concat([many, few, partial]), n_boot=50, seed=0)
    units = tab.groupby(["benchmark", "measure"])["cluster_unit"].agg(set).to_dict()
    assert units == {("b0", "necessity"): {"subtask"}, ("b0", "robustness"): {"subtask"},
                     ("b1", "necessity"): {"question"}, ("b1", "robustness"): {"question"},
                     ("b2", "necessity"): {"question"}, ("b2", "robustness"): {"subtask"}}


def test_cluster_unit_is_the_same_at_every_scale_of_a_group():
    df = make_records(n_q=12, n_sub=4)
    # The largest scale sees two subtasks only; the group as a whole has four.
    df = df[~((df.scale_b == 16.0) & df.subtask.isin(["t2", "t3"]))]
    nec = table4.build_table(df, n_boot=50, seed=0).query("measure == 'necessity'")
    assert (nec["cluster_unit"] == "subtask").all()
    assert nec.set_index("scale_b").loc[16.0, "ci_status"] == "too_few_clusters"


def test_markdown_shows_cluster_unit_per_row_and_warns_of_instability():
    few = make_records(n_q=12, n_sub=1)
    few["benchmark"] = "b1"
    tab = table4.build_table(pd.concat([make_records(n_q=12, n_sub=4), few]), n_boot=20, seed=0)
    md = table4.render_markdown(tab, 99.0)
    assert "unstable" in md and "| cluster unit |" in md
    rows = [line.split("|") for line in md.splitlines() if line.startswith("| fam |")]
    assert {(r[2].strip(), r[11].strip()) for r in rows} == {("b0", "subtask"), ("b1", "question")}
