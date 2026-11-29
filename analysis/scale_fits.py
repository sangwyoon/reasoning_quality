"""Quadratic-in-log-size fits of necessity and robustness curves.

Input is either

* the per-scale means of the scale table (columns ``family``, ``benchmark``,
  ``scale_b``, ``measure``, ``mean``) as csv/parquet, or ``table4.json`` itself
  (its ``rows``). Rows with non-finite ``scale_b`` or ``mean`` (table4's
  ``no_usable_questions`` rows) are dropped before grouping; or
* the long records used by ``analysis.table4`` (columns include
  ``question_id`` and ``subtask``). Means are then computed with the same
  truncation and normalization for descriptive fits. A separate raw-outcome
  subtask bootstrap implements Appendix B.3.

The fits use the means rounded to the table's displayed precision
(``table4.DEFAULT_DECIMALS``); the pooled average of rounded means is not
rounded again.

Fits (numpy least squares): ``value = b0 + b1 * s + b2 * s**2`` with
``s = log(size_B)``, for each (family, benchmark) and for the equal-weight
pool across benchmarks (the mean of benchmark means at each scale, over the
benchmarks present at that scale). A fit needs >= 3 distinct scales. When the
benchmark set differs across scales the pooled curve can show purely
compositional curvature: the pooled fit then carries ``benchmarks_by_scale`` /
``n_benchmarks_by_scale`` / ``composition_varies``, and a sensitivity fit
``pooled_equal_weight_common_scales`` uses only scales present for ALL
benchmarks of the family (the bootstrap rows carry the same composition fields
and ``frac_expected_curvature_common_scales``).

Reported per fit: beta2; turning point ``exp(-b1 / (2 b2))`` in billions of
parameters; ``interior`` (turning point strictly between the smallest and
largest scale); slopes (per unit of log size) at the smallest and largest
scale; ``expected_sign`` (necessity: beta2 < 0, robustness: beta2 > 0).

Subtask bootstrap (records input only): raw outcomes, averaged first over
duplicate observations of a question, then within each (benchmark, subtask,
scale) cell with at least five valid questions (Appendix B.2). Within each
family and outcome, draw J benchmark-qualified subtasks with replacement from
all J eligible subtasks, without benchmark strata. Average the sampled subtask
means equally over the subtasks present at each scale; repeated draws retain
their multiplicity. Refit OLS in log model size to every unrounded curve.
Among replicates with >=3 distinct valid scales, report the expected-curvature
fraction and the expected-curvature-and-interior-turning-point fraction.
The default is 500 replicates (Appendix B.3). The optional common-scale
composition sensitivity is labelled separately from this paper specification.

Outputs ``scale_fits.json`` and ``scale_fits.md``. These are descriptive fits
of a three-parameter curve to few scales; they are not a test of a
mechanism.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import table4
from analysis.jsonutil import dumps_strict

MEASURES = table4.MEASURES
EXPECTED_SIGN = {"necessity": -1, "robustness": 1}
DEFAULT_N_BOOT = 500
DEFAULT_SEED = 0
MIN_SCALES = 3
MIN_VALID_OBS = 5
COMMON_SCALE_BENCHMARK = "pooled_equal_weight_common_scales"
BOOTSTRAP_OUTCOME_SCALE = 'raw, unrounded; equal-weight sampled subtask means within family'


def fit_quadratic(sizes_b, values) -> dict | None:
    """OLS quadratic in log size. None when fewer than 3 distinct scales."""
    x = np.asarray(sizes_b, dtype=float)
    y = np.asarray(values, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if len(np.unique(x)) < MIN_SCALES:
        return None
    s = np.log(x)
    b2, b1, b0 = np.polyfit(s, y, 2)
    smin, smax = float(s.min()), float(s.max())
    res = {"b0": float(b0), "b1": float(b1), "b2": float(b2),
           "n_scales": int(len(np.unique(x))),
           "slope_smallest": float(b1 + 2 * b2 * smin),
           "slope_largest": float(b1 + 2 * b2 * smax),
           "turning_point_b": None, "interior": False}
    if abs(b2) > 1e-12:
        s_star = -b1 / (2 * b2)
        res["turning_point_b"] = float(np.exp(s_star))
        res["interior"] = bool(smin < s_star < smax)
    return res


def add_flags(fit: dict | None, measure: str) -> dict | None:
    if fit is None:
        return None
    fit = dict(fit)
    fit["expected_sign"] = bool(np.sign(fit["b2"]) == EXPECTED_SIGN[measure])
    return fit


def _normalized(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with ``<measure>_norm`` columns (table4 pipeline)."""
    df = df.copy()
    df["question_id"] = df["question_id"].astype(str)
    table4._check_finite(df)
    for m in MEASURES:
        df[m + "_norm"] = table4.normalize(df, m)
    return df


def means_from_records(df: pd.DataFrame) -> pd.DataFrame:
    """Per (family, benchmark, scale, measure) mean of normalized values."""
    df = _normalized(df)
    rows = []
    for m in MEASURES:
        per_q = (df.groupby(["family", "benchmark", "scale_b", "question_id"])
                 [m + "_norm"].mean().dropna().reset_index())
        g = (per_q.groupby(["family", "benchmark", "scale_b"])[m + "_norm"]
             .mean().reset_index(name="mean"))
        g["measure"] = m
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _finite_means(means: pd.DataFrame) -> pd.DataFrame:
    """Drop rows without a finite scale or mean (e.g. ``no_usable_questions``)."""
    scale = pd.to_numeric(means["scale_b"], errors="coerce")
    mean = pd.to_numeric(means["mean"], errors="coerce")
    return means.loc[np.isfinite(scale) & np.isfinite(mean)]


def fits_from_means(means: pd.DataFrame) -> list:
    means = _finite_means(means)
    means = means.assign(mean=[round(float(v), table4.DEFAULT_DECIMALS)
                               for v in means["mean"]])
    out = []
    for m in MEASURES:
        sub = means[means["measure"] == m]
        for fam, fsub in sub.groupby("family", sort=True):
            groups = [(b, bsub) for b, bsub in fsub.groupby("benchmark", sort=True)]
            for bench, bsub in groups:
                fit = add_flags(fit_quadratic(bsub["scale_b"], bsub["mean"]), m)
                out.append(dict(family=fam, benchmark=bench, measure=m, fit=fit))
            present = {float(sc): sorted(str(b) for b in g["benchmark"].unique())
                       for sc, g in fsub.groupby("scale_b")}
            comp = _composition(present, [str(b) for b, _ in groups])
            pooled = fsub.groupby("scale_b")["mean"].mean()
            fit = add_flags(fit_quadratic(pooled.index, pooled.to_numpy()), m)
            out.append(dict(family=fam, benchmark="pooled_equal_weight",
                            measure=m, fit=_with(fit, comp), **comp))
            if comp["composition_varies"]:
                # Sensitivity: only scales where every benchmark of the family is present.
                common = [sc for sc, names in present.items()
                          if len(names) == comp["n_benchmarks_in_family"]]
                sub_c = pooled.loc[pooled.index.isin(common)]
                fit_c = add_flags(fit_quadratic(sub_c.index, sub_c.to_numpy()), m)
                row = dict(family=fam, benchmark=COMMON_SCALE_BENCHMARK,
                           measure=m, sensitivity=True,
                           scales_used=[float(x) for x in sorted(common)], fit=fit_c)
                if fit_c is None:
                    row["note"] = (f"fewer than {MIN_SCALES} common scales "
                                   f"({len(common)}): not fitted")
                out.append(row)
    return out


def _with(fit, extra: dict):
    return None if fit is None else {**fit, **extra}


def _scale_key(scale: float) -> str:
    return f"{scale:g}"


def _composition(present: dict, benchmarks: list) -> dict:
    """Which benchmarks enter the pooled mean at each scale (``present``: scale -> names)."""
    by_scale = {_scale_key(sc): names for sc, names in sorted(present.items())}
    counts = {k: len(v) for k, v in by_scale.items()}
    return dict(benchmarks_by_scale=by_scale, n_benchmarks_by_scale=counts,
                n_benchmarks_in_family=len(benchmarks),
                composition_varies=any(len(v) != len(benchmarks) for v in by_scale.values()))


def _subtask_arrays(fam_df: pd.DataFrame, measure: str) -> dict:
    """Raw per-question sums/counts in cells with >=5 distinct valid questions.

    Benchmark keys disambiguate identically named subtasks. They do not define
    resampling strata: `_replicate_curve` concatenates all eligible subtasks.
    """
    col = measure
    scales = np.sort(fam_df["scale_b"].unique()).astype(float)
    out = {}
    for bench, bdf in fam_df.groupby("benchmark", sort=True):
        if (bdf.groupby("question_id")["subtask"].nunique() > 1).any():
            raise ValueError("a question has more than one subtask")
        per_q = (bdf.assign(subtask=bdf["subtask"].astype(str))
                 .groupby(["subtask", "scale_b", "question_id"])[col].mean()
                 .dropna().reset_index())
        cells = per_q.groupby(["subtask", "scale_b"])[col].agg(["sum", "count"])
        cells = cells.loc[cells['count'] >= MIN_VALID_OBS]
        if cells.empty:
            continue
        sums = cells["sum"].unstack("scale_b").reindex(columns=scales).fillna(0.0)
        counts = cells["count"].unstack("scale_b").reindex(columns=scales).fillna(0.0)
        retained = per_q.set_index(['subtask', 'scale_b']).index.isin(cells.index)
        valid_questions = per_q.loc[retained].groupby('subtask')['question_id'].nunique()
        out[str(bench)] = dict(sums=sums.to_numpy(), counts=counts.to_numpy(float),
                               subtask_ids=[str(value) for value in sums.index],
                               n_questions=int(valid_questions.sum()), scales=scales)
    return out


def _replicate_curve(arrays: dict, rng):
    """Draw all family subtasks jointly; equal sampled-subtask weight per scale.

    Missing cells do not enter that scale's denominator. `rng=None` returns
    the unresampled raw subtask-mean curve, not normalized Table 4 means.
    """
    curves = []
    if not arrays:
        return np.empty(0), np.empty(0)
    scales = next(iter(arrays.values()))['scales']
    for bench in sorted(arrays):
        a = arrays[bench]
        if not np.array_equal(scales, a['scales']):
            raise ValueError('subtask arrays must use the same ordered scale grid')
        means = np.full(a['sums'].shape, np.nan)
        np.divide(a['sums'], a['counts'], out=means, where=a['counts'] > 0)
        curves.append(means)
    values = np.vstack(curves)
    n_sub = len(values)
    idx = np.arange(n_sub) if rng is None else rng.integers(0, n_sub, size=n_sub)
    drawn = values[idx]
    counts = np.isfinite(drawn).sum(axis=0)
    pooled = np.full(len(scales), np.nan)
    np.divide(np.nansum(drawn, axis=0), counts, out=pooled, where=counts > 0)
    return scales, pooled


def _bootstrap_composition(arrays: dict) -> dict:
    """Benchmarks with any question at each scale in the full sample."""
    if not arrays:
        return dict(benchmarks_by_scale={}, n_benchmarks_by_scale={},
                    composition_varies=False, common_mask=np.zeros(0, bool))
    scales = next(iter(arrays.values()))["scales"]
    present = {float(sc): sorted(b for b, a in arrays.items() if a["counts"][:, i].sum() > 0)
               for i, sc in enumerate(scales)}
    comp = _composition(present, list(arrays))
    comp["common_mask"] = np.array([len(present[float(sc)]) == len(arrays) for sc in scales])
    return comp


def subtask_bootstrap(df: pd.DataFrame, n_boot: int = DEFAULT_N_BOOT,
                      seed: int = DEFAULT_SEED) -> list:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError('n_boot must be a positive integer')
    rng = np.random.default_rng(seed)
    required = ['family', 'benchmark', 'subtask', 'scale_b', 'question_id', *MEASURES]
    missing = set(required)-set(df.columns)
    if missing:
        raise ValueError(f'bootstrap input missing columns: {sorted(missing)}')
    df = df.copy()
    if df[required[:5]].isna().any().any():
        raise ValueError('bootstrap identifiers and model scales must be present')
    df['question_id'] = df['question_id'].astype(str)
    df['scale_b'] = pd.to_numeric(df['scale_b'], errors='raise')
    if not np.isfinite(df['scale_b']).all() or (df['scale_b'] <= 0).any():
        raise ValueError('bootstrap model scales must be positive and finite')
    for measure in MEASURES:
        df[measure] = pd.to_numeric(df[measure], errors='raise')
    table4._check_finite(df)
    out = []
    for m in MEASURES:
        for fam, fdf in df.groupby("family", sort=True):
            arrays = _subtask_arrays(fdf, m)
            by_bench = {b: int(a["sums"].shape[0]) for b, a in arrays.items()}
            n_sub = sum(by_bench.values())
            comp = _bootstrap_composition(arrays)
            n_valid = n_curv = n_curv_int = 0
            n_valid_c = n_curv_c = 0
            for _ in range(n_boot if n_sub else 0):
                scales, curve = _replicate_curve(arrays, rng)
                keep = np.isfinite(curve)
                fit = fit_quadratic(scales[keep], curve[keep])
                if fit is not None:
                    n_valid += 1
                    if np.sign(fit["b2"]) == EXPECTED_SIGN[m]:
                        n_curv += 1
                        n_curv_int += int(fit["interior"])
                if comp["composition_varies"]:
                    keep_c = keep & comp["common_mask"]
                    fit_c = fit_quadratic(scales[keep_c], curve[keep_c])
                    if fit_c is not None:
                        n_valid_c += 1
                        n_curv_c += int(np.sign(fit_c["b2"]) == EXPECTED_SIGN[m])
            out.append(dict(
                family=fam, measure=m, n_subtasks=n_sub, n_boot=n_boot,
                benchmarks_by_scale=comp["benchmarks_by_scale"],
                n_benchmarks_by_scale=comp["n_benchmarks_by_scale"],
                composition_varies=comp["composition_varies"],
                n_subtasks_by_benchmark=by_bench,
                n_questions_counted=int(sum(a["n_questions"] for a in arrays.values())),
                outcome_scale=BOOTSTRAP_OUTCOME_SCALE, stratified_by=None,
                resampling_unit='benchmark-qualified subtask within family',
                weighting='equal weight for each sampled subtask present at a scale, including repeated draws',
                min_valid_questions_per_cell=MIN_VALID_OBS,
                n_valid=n_valid,
                frac_expected_curvature=(n_curv / n_valid if n_valid else None),
                frac_expected_curvature_interior=(
                    n_curv_int / n_valid if n_valid else None),
                n_valid_common_scales=(n_valid_c if comp["composition_varies"] else None),
                frac_expected_curvature_common_scales=(
                    n_curv_c / n_valid_c if n_valid_c else None)))
    return out


def load_input(path) -> pd.DataFrame:
    if Path(path).suffix == ".json":
        payload = json.loads(Path(path).read_text())
        rows = payload["rows"] if isinstance(payload, dict) else payload
        return pd.DataFrame(rows)
    return table4.load_records(path)


def is_records(df: pd.DataFrame) -> bool:
    return {"question_id", "subtask", "necessity", "robustness"} <= set(df.columns)


def build_report(df: pd.DataFrame, n_boot: int = DEFAULT_N_BOOT,
                 seed: int = DEFAULT_SEED) -> dict:
    if is_records(df):
        means = means_from_records(df)
        boot = subtask_bootstrap(df, n_boot, seed)
    else:
        need = {"family", "benchmark", "scale_b", "measure", "mean"}
        if not need <= set(df.columns):
            raise ValueError(f"means input needs columns {sorted(need)}")
        means, boot = df, []
    return {"config": {"truncation_percentiles": list(table4.TRUNC_PCT),
                       "n_boot": n_boot, "seed": seed, "decimals": table4.DEFAULT_DECIMALS, "min_scales": MIN_SCALES,
                       'descriptive_fit_outcome_scale': 'normalized Table 4 means rounded to displayed precision',
                       'min_valid_obs': MIN_VALID_OBS,
                       "bootstrap_stratified_by": None,
                       'bootstrap_resampling_unit': 'benchmark-qualified subtask within family',
                       "bootstrap_outcome_scale": BOOTSTRAP_OUTCOME_SCALE},
            "fits": fits_from_means(means), "subtask_bootstrap": boot}


def _f(x, nd=3) -> str:
    return "NA" if x is None else f"{x:.{nd}f}"


def _pool_mark(row: dict) -> str:
    if row.get("sensitivity"):
        return " (sensitivity: common scales)"
    return " (*)" if row.get("composition_varies") else ""


def render_markdown(report: dict) -> str:
    lines = ["# Quadratic fits in log size", "",
             "value = b0 + b1 s + b2 s^2, s = log(size in B). Expected sign: "
             "necessity b2 < 0, robustness b2 > 0.", "",
             "| measure | family | benchmark | beta2 | turning point (B) | "
             "interior | slope smallest | slope largest | expected sign |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in report["fits"]:
        f = r["fit"]
        name = r["benchmark"] + _pool_mark(r)
        if f is None:
            lines.append(f"| {r['measure']} | {r['family']} | {name} "
                         f"| NA ({r.get('note') or '<3 scales'}) | | | | | |")
            continue
        lines.append(
            f"| {r['measure']} | {r['family']} | {name} | "
            f"{_f(f['b2'])} | {_f(f['turning_point_b'], 2)} | {f['interior']} | "
            f"{_f(f['slope_smallest'])} | {_f(f['slope_largest'])} | "
            f"{f['expected_sign']} |")
    if any(r.get("composition_varies") for r in report["fits"]):
        lines += ["", "(*) Pooled curve whose benchmark composition varies across scales "
                  "(see `n_benchmarks_by_scale`): curvature can be compositional. "
                  f"`{COMMON_SCALE_BENCHMARK}` (sensitivity) refits the pool on the "
                  "scales shared by all benchmarks of the family."]
    if report["subtask_bootstrap"]:
        lines += ["", "## Subtask bootstrap", "",
                  f"Family-wide subtask resampling without benchmark strata; outcome: {BOOTSTRAP_OUTCOME_SCALE}.",
                  f"Cells require at least {MIN_VALID_OBS} valid questions. Descriptive Table 4 fits remain separate.", "",
                  "| measure | family | subtasks | valid reps | frac expected "
                  "curvature | frac expected curvature and interior | "
                  "frac expected curvature, common scales |",
                  "|---|---|---|---|---|---|---|"]
        for b in report["subtask_bootstrap"]:
            lines.append(
                f"| {b['measure']} | {b['family']} | {b['n_subtasks']} | "
                f"{b['n_valid']}/{b['n_boot']} | "
                f"{_f(b['frac_expected_curvature'])} | "
                f"{_f(b['frac_expected_curvature_interior'])} | "
                f"{_f(b.get('frac_expected_curvature_common_scales'))}"
                f"{' (*)' if b.get('composition_varies') else ''} |")
    return "\n".join(lines) + "\n"


def write_outputs(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "scale_fits.json").write_text(dumps_strict(report))
    (out / "scale_fits.md").write_text(render_markdown(report))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True,
                   help="table4 means (csv/parquet/table4.json) or long records")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    write_outputs(build_report(load_input(a.input), a.n_boot, a.seed), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
