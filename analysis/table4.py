"""Scale table of necessity and robustness with explicit confidence intervals.

Input: long records with columns ``family``, ``scale_b`` (size in billions of
parameters), ``benchmark``, ``subtask``, ``question_id``, ``necessity``,
``robustness``.

Procedure (per measure, applied independently):
1. Truncate at the 1st / 99th percentiles computed within (benchmark,
   family), before any normalization. Non-finite (inf) inputs are rejected
   rather than silently clipped.
2. Min-max normalize within (benchmark, family, question) over AVAILABLE scales
   (Appendix B.1). An incomplete scale grid is flagged; a question with a range
   is still normalized and kept. A question whose observed values are all equal
   (including one seen at a single scale) has no defined min-max value and is
   EXCLUDED from every mean. Three mutually exclusive counts are reported per
   (family, benchmark, measure): ``n_questions_incomplete`` = incomplete AND with a
   range (normalized and kept); ``n_questions_constant`` = complete AND constant
   (excluded); ``n_questions_incomplete_no_range`` = incomplete AND range-free
   (excluded). ``n_questions_excluded_no_range`` = constant + incomplete_no_range;
   ``n_questions_total`` = every question with an observed value, so the excluded
   share is ``n_questions_excluded_no_range / n_questions_total``.
3. For each (family, benchmark, scale): the mean of normalized values over
   questions with a ``level`` percent interval. The default is ``studentized``
   (cluster bootstrap-t), the method of the reported Table 4. A cell with fewer than
   ``MIN_CLUSTERS`` clusters keeps its mean but gets no interval
   (``too_few_clusters``); no other estimator is substituted. Methods:
   * ``studentized`` with at least ``MIN_CLUSTERS`` (3) clusters: bootstrap-t.
     Clusters are resampled with replacement (``n_boot`` replicates, only used
     for these cells). Each replicate gives t* = (mean* - mean) / se*, and the interval is
     [mean - q_hi(t*) se, mean - q_lo(t*) se]; se is the cluster-robust
     standard error of the mean. The interval need not be symmetric. With two
     clusters every replicate with se* > 0 has t* = 0 (zero width), so 3 is the
     floor. Studentized intervals with very few clusters are unstable.
   * ``normal_cluster`` with at least ``MIN_CLUSTERS_NORMAL`` (2) clusters:
     mean +/- z * cluster-robust se (a selectable alternative).
   * ``t_cluster`` with at least ``MIN_CLUSTERS_T`` (3) clusters: mean +/-
     t_{g-1, 1-alpha/2} * se. No bootstrap draws are used.
   No method clips intervals to [0,1] or switches estimator based on the data.
   Requested and applied methods are recorded for every cell.

The resampling unit (``--cluster``) is not stated in the paper. The default,
``subtask`` (all questions of a subtask are drawn together), is a chosen
default; ``question`` resamples single questions. With ``studentized`` and
``subtask``, a (family, benchmark, measure) whose usable questions cover fewer
than ``MIN_CLUSTERS`` distinct subtasks (for example a benchmark without a
natural subtask) is clustered by question at every scale; the other methods
keep the requested unit. The unit used (``cluster_unit``) and the number of
clusters and of distinct subtasks of each cell are recorded (``n_clusters``,
``n_subtasks``).

Completeness is descriptive per (benchmark, family): only scales with at
least one finite value of the measure in that benchmark count. A (family,
benchmark, measure) without any usable question gets one row with
``n_questions`` = 0 and ``ci_status`` = ``no_usable_questions``.

Studentized replicates with se* = 0 (for example, one cluster drawn every time)
have no t*; they are left out of the quantiles and counted in
``n_boot_zero_se``. No interval is given (``ci_lo`` / ``ci_hi`` empty) when
``ci_status`` is ``too_few_clusters`` (below the selected method's minimum), ``zero_variance``
(se = 0) or ``no_valid_replicates``. Each method uses the minimum cluster count
given above.

Bold markers: per (family, benchmark), the scale with the largest necessity
mean and the one with the smallest robustness mean, compared at displayed
precision (``decimals``), so ties at that precision are all marked.

Outputs ``table4.json`` and ``table4.md``. Seeded; same seed, same output.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from analysis.jsonutil import dumps_strict

MEASURES = ("necessity", "robustness")
KEYS = ("benchmark", "family")
DEFAULT_LEVEL = 99.0
DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 0
DEFAULT_DECIMALS = 2
TRUNC_PCT = (1.0, 99.0)
CLUSTER_UNITS = ("subtask", "question")
DEFAULT_CLUSTER = "subtask"
CI_METHODS = ('normal_cluster', 't_cluster', 'studentized')
DEFAULT_CI_METHOD = 'studentized'
ZERO_SE = 1e-12
MIN_CLUSTERS = 3              # bootstrap-t has zero width with 2 clusters
MIN_CLUSTERS_NORMAL = 2       # default normal-cluster interval needs at least this many clusters
NORMAL_REFERENCE_NOTE = (
    'The normal_cluster reference is anti-conservative at small numbers of clusters: '
    'true coverage of the nominal 99% interval is about 76% at G=2, 88% at G=3, 92% at G=4 and '
    '97% at G=10 for equal normal clusters. Use --ci-method t_cluster for a t(g-1) reference.')
MIN_CLUSTERS_T = 3            # optional t interval needs at least this many clusters
BOOT_CHUNK = 200
REQUIRED = ("family", "scale_b", "benchmark", "subtask", "question_id",
            "necessity", "robustness")


def load_records(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={'question_id': str})
    raise ValueError(f"unsupported input extension: {path.suffix}")


def truncate(df: pd.DataFrame, measure: str) -> pd.Series:
    """Clip ``measure`` at the 1st/99th percentile within (benchmark, family)."""
    g = df.groupby(list(KEYS))[measure]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN group -> NaN
        lo = g.transform(lambda s: np.nanpercentile(s, TRUNC_PCT[0]))
        hi = g.transform(lambda s: np.nanpercentile(s, TRUNC_PCT[1]))
    return df[measure].clip(lower=lo, upper=hi)


def _check_finite(df: pd.DataFrame) -> None:
    for m in MEASURES:
        v = pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=float)
        if np.isinf(v).any():
            raise ValueError(f"{m} must be finite (inf found); NaN means missing")


def normalize_with_status(df: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Truncate, then min-max within (benchmark, family, question).

    All available finite values enter each question's own min/max. Returns
    ``norm``, ``incomplete`` (descriptive only), and ``constant`` (zero range).
    """
    keys = list(KEYS) + ["question_id"]
    tmp = df[keys + ["scale_b"]].copy()
    tmp["_v"] = truncate(df, measure)
    # Scales counted per (benchmark, family), only those with a finite value.
    scale_if_finite = tmp["scale_b"].where(tmp["_v"].notna())
    n_family_scales = (scale_if_finite.groupby([tmp[k] for k in KEYS])
                       .transform("nunique"))
    seen = tmp.loc[tmp["_v"].notna()].groupby(keys)["scale_b"].nunique()
    n_seen = (tmp.set_index(keys).index.map(seen).to_numpy(dtype=float))
    n_seen = np.nan_to_num(n_seen, nan=0.0)
    incomplete = pd.Series(n_seen < n_family_scales.to_numpy(), index=tmp.index)
    g = tmp.groupby(keys)["_v"]
    lo, hi = g.transform("min"), g.transform("max")
    span = hi - lo
    norm = ((tmp["_v"] - lo) / span.where(span > 0))
    constant = span <= 0
    return pd.DataFrame({"norm": norm, "incomplete": incomplete, "constant": constant})


def normalize(df: pd.DataFrame, measure: str) -> pd.Series:
    """Normalized values only (see ``normalize_with_status``)."""
    return normalize_with_status(df, measure)["norm"]


def cluster_se(sums: np.ndarray, counts: np.ndarray) -> tuple:
    """Mean and cluster-robust standard error over the last axis (clusters)."""
    g = sums.shape[-1]
    total = counts.sum(axis=-1)
    mean = sums.sum(axis=-1) / total
    resid = sums - np.expand_dims(mean, -1) * counts
    return mean, np.sqrt(g / (g - 1) * (resid ** 2).sum(axis=-1)) / total


def intervals(values: np.ndarray, clusters: np.ndarray, level: float, n_boot: int,
              rng: np.random.Generator, ci_method: str = DEFAULT_CI_METHOD) -> dict:
    """Unbounded mean CI with explicitly selected cluster-based estimator."""
    if ci_method not in CI_METHODS:
        raise ValueError(f'ci_method must be one of {CI_METHODS}')
    if not np.isfinite(level) or not 0 < level < 100:
        raise ValueError('confidence level must be between 0 and 100')
    if ci_method == 'studentized' and (not isinstance(n_boot, int) or n_boot < 1):
        raise ValueError('studentized intervals require a positive integer n_boot')
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("values must be finite")
    clusters = np.asarray(clusters)
    if clusters.ndim != 1 or len(clusters) != len(values) or pd.isna(clusters).any():
        raise ValueError('one nonmissing cluster identifier per value required')
    codes, uniq = pd.factorize(pd.Series(clusters))
    g = len(uniq)
    nan = float("nan")
    out = dict(mean=float(values.mean()), n_questions=int(len(values)), n_clusters=int(g),
               se=nan, ci_lo=nan, ci_hi=nan, n_boot_zero_se=0, ci_method="none",
               clipped=False, ci_method_requested=ci_method, n_boot_used=0)
    minimum = {'normal_cluster': MIN_CLUSTERS_NORMAL, 't_cluster': MIN_CLUSTERS_T, 'studentized': MIN_CLUSTERS}[ci_method]
    if g < minimum:
        return dict(out, ci_status="too_few_clusters")
    sums = np.bincount(codes, weights=values, minlength=g)
    counts = np.bincount(codes, minlength=g).astype(float)
    se = float(cluster_se(sums, counts)[1])
    out["se"] = se
    if se <= ZERO_SE:
        return dict(out, ci_status="zero_variance")
    a = (100.0 - level) / 2.0
    if ci_method in ('normal_cluster', 't_cluster'):
        quantile = (stats.norm.ppf(1.0-a/100.0) if ci_method == 'normal_cluster'
                    else stats.t.ppf(1.0-a/100.0, g-1))
        half = float(quantile)*se
        return dict(out, ci_lo=out['mean']-half, ci_hi=out['mean']+half,
                    ci_status='ok', ci_method=ci_method)
    stats_b = []
    for start in range(0, n_boot, BOOT_CHUNK):
        idx = rng.integers(0, g, size=(min(BOOT_CHUNK, n_boot - start), g))
        mean_b, se_b = cluster_se(sums[idx], counts[idx])
        use = se_b > ZERO_SE
        stats_b.append((mean_b[use] - out["mean"]) / se_b[use])
    stats_b = np.concatenate(stats_b)
    out["n_boot_zero_se"] = int(n_boot - len(stats_b))
    out['n_boot_used'] = n_boot
    if not len(stats_b):
        return dict(out, ci_status="no_valid_replicates")
    q_lo, q_hi = np.percentile(stats_b, [a, 100.0 - a])
    return dict(out, ci_lo=float(out['mean']-q_hi*se), ci_hi=float(out['mean']-q_lo*se),
                ci_status='ok', ci_method='studentized')


def _empty_row(fam, bench, measure, cluster, counts) -> dict:
    """Visible row for a (family, benchmark, measure) with no usable question."""
    nan = float("nan")
    return dict(family=fam, benchmark=bench, scale_b=nan, measure=measure,
                cluster_unit=cluster, n_subtasks=0,
                **counts, mean=nan, n_questions=0, n_clusters=0, se=nan, ci_lo=nan, ci_hi=nan,
                n_boot_zero_se=0, ci_method="none", clipped=False,
                ci_status="no_usable_questions", bold=False)


def _cluster_unit(group: pd.DataFrame, measure: str, cluster: str, ci_method: str) -> str:
    """Unit used for one (family, benchmark, measure), the same at every scale."""
    if cluster != "subtask" or ci_method != "studentized":
        return cluster
    usable = group.dropna(subset=[measure + "_norm"])
    if usable.empty:
        return cluster
    return "question" if usable["subtask"].nunique() < MIN_CLUSTERS else cluster


def build_table(df: pd.DataFrame, level: float = DEFAULT_LEVEL,
                n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                decimals: int = DEFAULT_DECIMALS,
                cluster: str = DEFAULT_CLUSTER,
                ci_method: str = DEFAULT_CI_METHOD) -> pd.DataFrame:
    if cluster not in CLUSTER_UNITS:
        raise ValueError(f"cluster must be one of {CLUSTER_UNITS}, got {cluster!r}")
    if ci_method not in CI_METHODS:
        raise ValueError(f'ci_method must be one of {CI_METHODS}')
    if not np.isfinite(level) or not 0 < level < 100:
        raise ValueError('confidence level must be between 0 and 100')
    if ci_method == 'studentized' and (not isinstance(n_boot, int) or n_boot < 1):
        raise ValueError('studentized intervals require a positive integer n_boot')
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    df = df.copy()
    df["question_id"] = df["question_id"].astype(str)
    if cluster == "subtask":
        if df["subtask"].isna().any():
            raise ValueError("subtask clusters need a subtask on every row")
        df["subtask"] = df["subtask"].astype(str)
        per_question = df.groupby(["family", "benchmark", "question_id"])["subtask"]
        if (per_question.nunique() > 1).any():
            raise ValueError("a question has more than one subtask")
    _check_finite(df)
    for m in MEASURES:
        status = normalize_with_status(df, m)
        df[m + "_norm"] = status["norm"]
        df[m + "_incomplete"] = status["incomplete"]
        df[m + "_constant"] = status["constant"]
    rng = np.random.default_rng(seed)
    rows = []
    for (fam, bench), sub in df.groupby(["family", "benchmark"], sort=True):
        for m in MEASURES:
            observed = sub.dropna(subset=[m])
            inc, const = observed[m + "_incomplete"], observed[m + "_constant"]
            def _n(mask):
                return int(observed.loc[mask, "question_id"].nunique())
            # Three mutually exclusive counts; a single-scale question is incomplete
            # AND range-free, so it is excluded from the means (norm is NaN).
            counts = dict(n_questions_incomplete=_n(inc & ~const),
                          n_questions_constant=_n(const & ~inc),
                          n_questions_incomplete_no_range=_n(inc & const))
            counts["n_questions_excluded_no_range"] = (counts["n_questions_constant"]
                                                       + counts["n_questions_incomplete_no_range"])
            counts["n_questions_total"] = int(observed["question_id"].nunique())
            unit = _cluster_unit(sub, m, cluster, ci_method)
            per_scale = []
            for scale, cell in sub.groupby("scale_b", sort=True):
                s = cell.dropna(subset=[m + "_norm"])
                if s.empty:
                    continue
                by_q = s.groupby("question_id")
                per_q = by_q[m + "_norm"].mean()
                clusters = (by_q["subtask"].first() if unit == "subtask"
                            else per_q.index).to_numpy()
                r = intervals(per_q.to_numpy(), clusters, level, n_boot, rng, ci_method)
                n_sub = int(s["subtask"].astype(str).nunique()
                            if s["subtask"].notna().any() else 0)
                per_scale.append(dict(family=fam, benchmark=bench, scale_b=float(scale),
                                      measure=m, cluster_unit=unit, n_subtasks=n_sub,
                                      **counts, **r))
            if not per_scale:
                rows.append(dict(_empty_row(fam, bench, m, cluster, counts),
                                 ci_method_requested=ci_method, n_boot_used=0))
                continue
            shown = [round(r["mean"], decimals) for r in per_scale]
            best = max(shown) if m == "necessity" else min(shown)
            for r, sh in zip(per_scale, shown):
                r["bold"] = bool(sh == best)
            rows.extend(per_scale)
    return pd.DataFrame(rows)


def render_markdown(table: pd.DataFrame, level: float,
                    decimals: int = DEFAULT_DECIMALS) -> str:
    f = f"{{:.{decimals}f}}"
    unit = ", ".join(sorted(table["cluster_unit"].unique()))
    lines = ["# Normalized necessity / robustness by scale", "",
             f"Unbounded intervals ({level:g}%), method per cell in the `method` column: "
             f"`normal_cluster` = mean +/- z x cluster-robust se; "
             f"`studentized` = cluster bootstrap-t (default) with at least {MIN_CLUSTERS} "
             f"clusters, so cells with fewer get no interval (`too_few_clusters`); studentized intervals "
             f"with very few clusters are unstable; `t_cluster` = mean +/- t(g-1) x cluster-robust se with "
             f"at least {MIN_CLUSTERS_T} clusters; `none` = "
             f"no interval. No [0,1] clipping. Cluster unit: {unit} (column `cluster unit`; with `studentized`, "
             f"a family, benchmark and measure with fewer than {MIN_CLUSTERS} subtasks is clustered by "
             f"question). The reported Table 4 uses "
             f"the studentized cluster bootstrap (`--ci-method studentized`); the cluster unit of the "
             f"reported table is not recorded here and must be stated in the table note. `zero-se reps` = "
             f"studentized replicates left out because their standard error was "
             f"zero. Question counts (mutually exclusive, per family and benchmark): "
             f"`incomplete` = missing at some scale but with a range, so normalized over available scales and kept; "
             f"`constant` = observed at every scale with no range, EXCLUDED from the means; "
             f"`incomplete_no_range` (n_questions_incomplete_no_range) = missing at some scale and range-free "
             f"(for example seen at one scale only), also EXCLUDED from the means; "
             f"`excluded` = constant + incomplete_no_range; `total` = all questions with an observed value, "
             f"so the excluded share is excluded / total. `n_q` is the number of questions in the mean at that scale. "
             f"Bold = largest necessity / smallest robustness mean in the family and benchmark. "
             f"The normal_cluster reference is anti-conservative at small numbers of clusters "
             f"(true coverage of the nominal 99% interval is about 76% at G=2, 88% at G=3, 92% at G=4 and "
             f"97% at G=10 for equal normal clusters); use `--ci-method t_cluster` for a t(g-1) reference.", ""]
    for m in MEASURES:
        lines += [f"## {m}", "",
                  "| family | benchmark | scale_b | mean | n_q | incomplete | constant | "
                  "incomplete_no_range | excluded | total | "
                  "cluster unit | clusters | method | interval | zero-se reps |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in table[table["measure"] == m].itertuples():
            mean = f.format(r.mean) if np.isfinite(r.mean) else "NA"
            mean = f"**{mean}**" if r.bold else mean
            scale = f"{r.scale_b:g}" if np.isfinite(r.scale_b) else "NA"
            ci = (f"[{f.format(r.ci_lo)}, {f.format(r.ci_hi)}]" + ("*" if r.clipped else "")
                  if r.ci_status == "ok" else f"NA ({r.ci_status})")
            lines.append(
                f"| {r.family} | {r.benchmark} | {scale} | {mean} | "
                f"{r.n_questions} | {r.n_questions_incomplete} | "
                f"{r.n_questions_constant} | {r.n_questions_incomplete_no_range} | "
                f"{r.n_questions_excluded_no_range} | {r.n_questions_total} | {r.cluster_unit} | {r.n_clusters} | {r.ci_method} | {ci} | "
                f"{r.n_boot_zero_se} |")
        lines.append("")
    return "\n".join(lines)


def write_outputs(table: pd.DataFrame, cfg: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {"config": cfg, "rows": table.to_dict(orient="records")}
    (out / "table4.json").write_text(dumps_strict(payload))
    (out / "table4.md").write_text(
        render_markdown(table, cfg["level"], cfg["decimals"]))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--level", type=float, default=DEFAULT_LEVEL)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--decimals", type=int, default=DEFAULT_DECIMALS)
    p.add_argument("--cluster", choices=CLUSTER_UNITS, default=DEFAULT_CLUSTER,
                   help="bootstrap resampling unit (not stated in the paper); with studentized, "
                        f"subtask falls back to question below {MIN_CLUSTERS} subtasks")
    p.add_argument('--ci-method', choices=CI_METHODS, default=DEFAULT_CI_METHOD,
                   help='interval method (default: studentized cluster bootstrap-t, as in the reported '
                        f'Table 4; cells with fewer than {MIN_CLUSTERS} clusters get no interval, and very '
                        'few clusters give unstable intervals)')
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    table = build_table(load_records(a.input), a.level, a.n_boot, a.seed,
                        a.decimals, a.cluster, a.ci_method)
    write_outputs(table, dict(level=a.level, n_boot=a.n_boot, seed=a.seed,
                              decimals=a.decimals, cluster=a.cluster,
                              trunc_pct=list(TRUNC_PCT), zero_se=ZERO_SE,
                              min_clusters_normal=MIN_CLUSTERS_NORMAL,
                              min_clusters_studentized=MIN_CLUSTERS,
                              min_clusters_t_interval=MIN_CLUSTERS_T,
                              ci_method=a.ci_method, ci_clipping=False,
                              studentized_cluster_note='With studentized and cluster=subtask, a (family, benchmark, '
                                  'measure) with fewer than min_clusters_studentized subtasks is clustered by '
                                  'question; see cluster_unit of each row. Studentized intervals with very few '
                                  'clusters are unstable.',
                              normal_reference_note=NORMAL_REFERENCE_NOTE,
                              question_counts_note='n_questions_incomplete = incomplete with a range (normalized, kept); '
                                  'n_questions_constant = complete and constant (excluded); '
                                  'n_questions_incomplete_no_range = incomplete and range-free (excluded); '
                                  'n_questions_excluded_no_range = constant + incomplete_no_range; '
                                  'n_questions_total = questions with an observed value.',
                              ci_method_provenance='Default studentized by user decision; original manuscript estimator unspecified.',
                              normalization_scope='available scales per benchmark/family/question',
                              boot_chunk=BOOT_CHUNK), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
