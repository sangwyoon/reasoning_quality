import json

import numpy as np
import pandas as pd

from analysis import scale_fits as sf
from tests.test_analysis_table4 import SCALES, make_records


def test_quadratic_recovers_planted_inverse_u():
    sizes = np.array(SCALES)
    s = np.log(sizes)
    y = 0.8 - 0.1 * (s - np.log(4.0)) ** 2
    fit = sf.fit_quadratic(sizes, y)
    assert np.isclose(fit["b2"], -0.1)
    assert np.isclose(fit["turning_point_b"], 4.0)
    assert fit["interior"]
    assert fit["slope_smallest"] > 0 > fit["slope_largest"]


def test_monotone_curve_not_interior():
    sizes = np.array(SCALES)
    fit = sf.fit_quadratic(sizes, np.log(sizes) * 0.1 + 0.01 * np.log(sizes) ** 2)
    assert not fit["interior"]


def test_fewer_than_three_scales_returns_none():
    assert sf.fit_quadratic([1.0, 2.0], [0.1, 0.2]) is None
    assert sf.fit_quadratic([1.0, 1.0, 2.0], [0.1, 0.2, 0.3]) is None


def test_fits_from_means_flags_expected_signs():
    rep = sf.build_report(_means(), n_boot=10)
    pooled = {(r["measure"], r["benchmark"]): r["fit"] for r in rep["fits"]
              if r["family"] == "fam"}
    nec = pooled[("necessity", "pooled_equal_weight")]
    rob = pooled[("robustness", "pooled_equal_weight")]
    assert nec["expected_sign"] and rob["expected_sign"]
    assert nec["b2"] < 0 < rob["b2"]
    assert rep["subtask_bootstrap"] == []


def _means():
    rows = []
    for bench in ("b0", "b1"):
        for sc in SCALES:
            s = np.log(sc) - np.log(4.0)
            rows.append(dict(family="fam", benchmark=bench, scale_b=sc,
                             measure="necessity", mean=0.9 - 0.1 * s ** 2))
            rows.append(dict(family="fam", benchmark=bench, scale_b=sc,
                             measure="robustness", mean=0.1 + 0.1 * s ** 2))
    return pd.DataFrame(rows)


def test_records_input_turning_point_and_subtask_bootstrap():
    rep = sf.build_report(make_records(n_q=60, n_sub=6), n_boot=100, seed=1)
    nec = [r for r in rep["fits"] if r["measure"] == "necessity"
           and r["benchmark"] == "b0"][0]["fit"]
    assert 3.0 < nec["turning_point_b"] < 5.5
    boot = {b["measure"]: b for b in rep["subtask_bootstrap"]}
    assert boot["necessity"]["frac_expected_curvature"] > 0.9
    assert boot["necessity"]["frac_expected_curvature_interior"] > 0.9
    assert boot["robustness"]["frac_expected_curvature"] > 0.9
    assert boot["necessity"]["n_valid"] == 100


def test_bootstrap_reproducible():
    df = make_records(n_q=30, n_sub=5)
    a = sf.subtask_bootstrap(df, 50, seed=3)
    b = sf.subtask_bootstrap(df, 50, seed=3)
    assert a == b


def test_cli(tmp_path):
    src = tmp_path / "r.csv"
    make_records(n_q=20).to_csv(src, index=False)
    out = tmp_path / "o"
    assert sf.main(["--input", str(src), "--out", str(out), "--n-boot", "20"]) == 0
    assert json.loads((out / "scale_fits.json").read_text())["fits"]
    assert "Quadratic fits" in (out / "scale_fits.md").read_text()


def test_fits_use_means_rounded_as_in_the_table():
    means = _means()
    noisy = means.assign(mean=means["mean"] + np.linspace(-0.004, 0.004, len(means)))
    rounded = noisy.assign(mean=[round(v, 2) for v in noisy["mean"]])
    assert sf.fits_from_means(noisy) == sf.fits_from_means(rounded)


def _two_benchmarks(n_q0=30, n_sub0=3, n_q1=60, n_sub1=6):
    b0 = make_records(n_q=n_q0, n_sub=n_sub0, seed=1)
    b1 = make_records(n_q=n_q1, n_sub=n_sub1, seed=2, peak=2.0).assign(benchmark="b1")
    return pd.concat([b0, b1], ignore_index=True)


def test_subtask_cells_count_questions_not_rows():
    rows = []
    for sub, n in (("full", 5), ("short", 4)):
        for sc in SCALES:
            for i in range(n):
                for _ in range(3):  # repeated edits of the same question
                    rows.append(dict(family="fam", scale_b=sc, benchmark="b0", subtask=sub,
                                     question_id=f"{sub}{i}", necessity=10.0 * sc + i,
                                     robustness=-0.001 * sc * (i + 1) + 0.01 * i))
    df = pd.DataFrame(rows)
    boot = sf.subtask_bootstrap(df, 5, seed=0)
    assert [b["n_subtasks"] for b in boot] == [1, 1]
    assert [b["n_questions_counted"] for b in boot] == [5, 5]


def test_bootstrap_uses_raw_subtask_means_on_the_full_sample():
    df = _two_benchmarks()
    arrays = sf._subtask_arrays(df[df["family"] == "fam"], "necessity")
    scales, curve = sf._replicate_curve(arrays, None)
    cells = df.groupby(['benchmark', 'subtask', 'scale_b']).necessity.mean()
    pooled = cells.groupby('scale_b').mean()
    np.testing.assert_allclose(scales, pooled.index.to_numpy())
    np.testing.assert_allclose(curve, pooled.to_numpy())


def test_bootstrap_draws_from_all_family_subtasks_in_one_call():
    df = _two_benchmarks()
    arrays = sf._subtask_arrays(df[df["family"] == "fam"], "necessity")
    assert sorted(arrays) == ["b0", "b1"]
    assert arrays["b0"]["sums"].shape[0] == 3 and arrays["b1"]["sums"].shape[0] == 6

    class Spy:
        def __init__(self):
            self.sizes = []
            self.rng = np.random.default_rng(0)

        def integers(self, low, high, size):
            self.sizes.append((high, size))
            return self.rng.integers(low, high, size=size)
    spy = Spy()
    sf._replicate_curve(arrays, spy)
    assert spy.sizes == [(9, 9)]


def test_bootstrap_output_is_labelled_and_config_recorded():
    rep = sf.build_report(_two_benchmarks(), n_boot=20, seed=1)
    cfg = rep["config"]
    assert cfg['min_valid_obs'] == 5 and cfg["decimals"] == sf.table4.DEFAULT_DECIMALS
    assert cfg["bootstrap_stratified_by"] is None
    for b in rep["subtask_bootstrap"]:
        assert b["outcome_scale"].startswith("raw")
        assert b["n_subtasks_by_benchmark"] == {"b0": 3, "b1": 6} and b["n_subtasks"] == 9


def test_bootstrap_without_any_valid_cell():
    df = make_records(n_q=4, n_sub=4).assign(necessity=0.3, robustness=0.3)
    boot = sf.subtask_bootstrap(df, 5, seed=0)
    assert all(b["n_valid"] == 0 and b["frac_expected_curvature"] is None for b in boot)


def test_small_subtasks_are_excluded_from_bootstrap_but_not_table4_descriptives():
    df = make_records(n_q=14, n_sub=4, noise=0.02)  # 3-4 questions per subtask
    arrays = sf._subtask_arrays(df, "necessity")
    scales, curve = sf._replicate_curve(arrays, None)
    means = sf.means_from_records(df)
    tab = means[means["measure"] == "necessity"].sort_values("scale_b")
    assert arrays == {} and not len(scales) and not len(curve)
    assert len(tab) == len(SCALES)


def test_pooled_fit_includes_benchmark_with_fewer_scales():
    a = make_records(n_q=12, n_sub=4, noise=0.02)
    b = make_records(n_q=12, n_sub=4, noise=0.02, seed=3).assign(benchmark="b1")
    b = b[b.scale_b != 16.0]
    means = sf.means_from_records(pd.concat([a, b]))
    nec = means[(means.measure == "necessity") & (means.benchmark == "b1")]
    assert sorted(nec["scale_b"]) == [1.0, 2.0, 4.0, 8.0]
    rep = sf.build_report(pd.concat([a, b]), n_boot=5)
    assert any(r["benchmark"] == "b1" and r["fit"] for r in rep["fits"])


def test_write_outputs_is_strict_json_with_nan(tmp_path):
    rep = {"config": {}, "fits": [], "subtask_bootstrap": [
        dict(family="f", measure="necessity", n_subtasks=1, n_boot=1, n_valid=0,
             frac_expected_curvature=float("nan"), frac_expected_curvature_interior=None)]}
    sf.write_outputs(rep, tmp_path)
    assert "NaN" not in (tmp_path / "scale_fits.json").read_text()


def _unbalanced_means():
    """Benchmark A at four scales, benchmark B at three (scale 16 missing)."""
    rows = []
    for bench, scales in (("A", [1.0, 2.0, 4.0, 8.0]), ("B", [1.0, 2.0, 4.0])):
        for sc in scales:
            for measure in sf.MEASURES:
                rows.append(dict(family="fam", benchmark=bench, scale_b=sc, measure=measure,
                                 mean=0.1 * np.log(sc) + (0.5 if bench == "A" else 0.0)))
    return pd.DataFrame(rows)


def test_pooled_fit_reports_composition_and_common_scale_sensitivity():
    rep = sf.build_report(_unbalanced_means(), n_boot=5)
    rows = [r for r in rep["fits"] if r["measure"] == "necessity"]
    pooled = next(r for r in rows if r["benchmark"] == "pooled_equal_weight")
    assert pooled["n_benchmarks_by_scale"] == {"1": 2, "2": 2, "4": 2, "8": 1}
    assert pooled["benchmarks_by_scale"]["8"] == ["A"]
    assert pooled["composition_varies"] and pooled["fit"]["composition_varies"]
    common = next(r for r in rows if r["benchmark"] == sf.COMMON_SCALE_BENCHMARK)
    assert common["sensitivity"] and common["scales_used"] == [1.0, 2.0, 4.0]
    # Both curves are linear in log size within the common scales: no curvature there.
    assert abs(common["fit"]["b2"]) < 1e-6
    assert abs(pooled["fit"]["b2"]) > 1e-3  # compositional curvature in the full pool
    md = sf.render_markdown(rep)
    assert "(*)" in md and "sensitivity: common scales" in md


def test_balanced_pool_has_no_sensitivity_row():
    rep = sf.build_report(_means(), n_boot=5)
    assert not any(r["benchmark"] == sf.COMMON_SCALE_BENCHMARK for r in rep["fits"])
    assert not any(r.get("composition_varies") for r in rep["fits"])


def test_bootstrap_rows_carry_composition_and_common_scale_fraction():
    a = make_records(n_q=20, n_sub=4, noise=0.02)
    b = make_records(n_q=20, n_sub=4, noise=0.02, seed=3).assign(benchmark="b1")
    b = b[b.scale_b != 16.0]
    rep = sf.build_report(pd.concat([a, b]), n_boot=10, seed=1)
    for row in rep["subtask_bootstrap"]:
        assert row["composition_varies"]
        assert row["n_benchmarks_by_scale"]["16"] == 1 and row["n_benchmarks_by_scale"]["1"] == 2
        assert row["n_valid_common_scales"] is not None
    json.dumps(rep["subtask_bootstrap"], default=str)


def _same_count_different_identity_means():
    comp = {1.0: ["gpqa", "mmlu"], 3.0: ["gpqa", "agie"],
            7.0: ["gpqa", "mmlu"], 14.0: ["gpqa", "agie"]}
    rows = [dict(family="fam", benchmark=b, scale_b=sc, measure=m, mean=0.3)
            for sc, names in comp.items() for b in names for m in sf.MEASURES]
    return pd.DataFrame(rows)


def test_composition_varies_when_identity_differs_but_count_does_not():
    rep = sf.build_report(_same_count_different_identity_means(), n_boot=5)
    rows = [r for r in rep["fits"] if r["measure"] == "necessity"]
    pooled = next(r for r in rows if r["benchmark"] == "pooled_equal_weight")
    assert pooled["composition_varies"] is True
    common = next(r for r in rows if r["benchmark"] == sf.COMMON_SCALE_BENCHMARK)
    assert common["sensitivity"] and common["scales_used"] == []
    assert common["fit"] is None and "fewer than 3 common scales" in common["note"]
    assert "(*)" in sf.render_markdown(rep)


def test_bootstrap_composition_uses_identity_not_count():
    arrays = {}
    scales = np.array([1.0, 3.0])
    for name, present in (("a", [1, 1]), ("b", [1, 0]), ("c", [0, 1])):
        counts = np.array([present], float)
        arrays[name] = dict(sums=counts.copy(), counts=counts, scales=scales)
    comp = sf._bootstrap_composition(arrays)
    assert comp["composition_varies"] is True
    assert list(comp["common_mask"]) == [False, False]


def test_means_input_ignores_table4_no_usable_questions_rows():
    means = _means()
    empty = dict(family="fam", benchmark="b_empty", scale_b=float("nan"),
                 measure="necessity", mean=float("nan"))
    with_empty = pd.concat([means, pd.DataFrame([empty])], ignore_index=True)
    a = sf.fits_from_means(means)
    b = sf.fits_from_means(with_empty)
    assert a == b
    pooled = [r for r in b if r["benchmark"] == "pooled_equal_weight"][0]
    assert pooled["n_benchmarks_in_family"] == 2
    assert not pooled["composition_varies"]


def test_load_input_accepts_table4_json_rows(tmp_path):
    from analysis import table4
    rows = sf.means_from_records(make_records(n_q=20))
    payload = {"config": {}, "rows": rows.to_dict(orient="records")}
    path = tmp_path / "table4.json"
    path.write_text(json.dumps(payload))
    loaded = sf.load_input(path)
    assert {"family", "benchmark", "scale_b", "measure", "mean"} <= set(loaded.columns)
    assert len(loaded) == len(rows)


def test_config_records_truncation_percentiles():
    from analysis import table4
    cfg = sf.build_report(_means(), n_boot=1)["config"]
    assert cfg["truncation_percentiles"] == list(table4.TRUNC_PCT)
