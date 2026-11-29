"""Scale table of necessity and robustness with cluster-bootstrap intervals.

Input: long records with columns ``family``, ``scale_b`` (size in billions of
parameters), ``benchmark``, ``subtask``, ``question_id``, ``necessity``,
``robustness``.

Procedure (per measure, applied independently):
1. Truncate at the 1st / 99th percentiles computed within (benchmark,
   family), before any normalization. Non-finite (inf) inputs are rejected
   rather than silently clipped.
2. Min-max normalize within (benchmark, family, question) across scales, using
   only questions observed at ALL scales of the family (as
   ``inference.confidence_fit`` does). Questions missing at some scale
   ("incomplete") and questions with a constant value across scales
   ("constant") get no normalized value (NaN) and are skipped; their counts
   are reported per cell (``n_questions_incomplete``, ``n_questions_constant``).
3. For each (family, benchmark, scale): the mean of normalized values over
   questions with a ``level`` percent interval, by cluster bootstrap-t or, with
   few clusters, a cluster-robust t interval (see below).
   * With at least ``MIN_CLUSTERS`` (10) clusters: STUDENTIZED (bootstrap-t).
     Clusters are resampled with replacement (``n_boot`` replicates, only used
     for these cells). Each replicate gives t* = (mean* - mean) / se*, and the interval is
     [mean - q_hi(t*) se, mean - q_lo(t*) se]; se is the cluster-robust
     standard error of the mean. The interval need not be symmetric and, if it
     leaves [0, 1], it is clipped to [0, 1] and ``clipped`` is set.
   * With ``MIN_CLUSTERS_T`` (3) to ``MIN_CLUSTERS - 1`` clusters the
     bootstrap-t is unstable and the percentile bootstrap under-covers badly
     (about 74% actual at nominal 99% with 3 clusters), so a T interval is
     used: mean +/- t_{g-1, 1-alpha/2} * se, with the cluster-robust se, clipped
     to [0, 1] (``clipped`` set). No bootstrap draws are used for these cells.
   The method used is recorded per cell in ``ci_method`` (``studentized`` /
   ``t_cluster`` / ``none``) and shown in the ``method`` column of the markdown.

The resampling unit (``--cluster``) is not stated in the paper. The default,
``subtask`` (all questions of a subtask are drawn together), is a chosen
default; ``question`` resamples single questions. The number of clusters and
of distinct subtasks of each cell is recorded (``n_clusters``, ``n_subtasks``).

Questions are counted as complete per (benchmark, family): only scales with at
least one finite value of the measure in that benchmark count. A (family,
benchmark, measure) without any usable question gets one row with
``n_questions`` = 0 and ``ci_status`` = ``no_usable_questions``.

Studentized replicates with se* = 0 (for example, one cluster drawn every time)
have no t*; they are left out of the quantiles and counted in
``n_boot_zero_se``. No interval is given (``ci_lo`` / ``ci_hi`` empty) when
``ci_status`` is ``too_few_clusters`` (fewer than three), ``zero_variance``
(se = 0) or ``no_valid_replicates``. With two clusters a bootstrap interval is
degenerate, so that counts as too few.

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
ZERO_SE = 1e-12
MIN_CLUSTERS = 10             # bootstrap-t needs at least this many clusters
MIN_CLUSTERS_T = 3            # t interval from this many clusters; below it no interval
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

    Only questions observed (finite value) at every scale of their family are
    normalized. Returns columns ``norm``, ``incomplete`` and ``constant``
    (boolean row flags; a constant question is complete with zero range).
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
    tmp["_vc"] = tmp["_v"].where(~incomplete)
    g = tmp.groupby(keys)["_vc"]
    lo, hi = g.transform("min"), g.transform("max")
    span = hi - lo
    norm = ((tmp["_vc"] - lo) / span.where(span > 0))
    constant = (~incomplete) & (span <= 0)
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


def _clip_unit(lo: float, hi: float) -> tuple:
    clo, chi = min(max(lo, 0.0), 1.0), min(max(hi, 0.0), 1.0)
    return clo, chi, bool(clo != lo or chi != hi)


def intervals(values: np.ndarray, clusters: np.ndarray, level: float, n_boot: int,
              rng: np.random.Generator) -> dict:
    """Cluster bootstrap interval of the mean of ``values`` in [0, 1]
    (one entry per question; ``clusters`` gives each question's cluster).

    Studentized with at least ``MIN_CLUSTERS`` clusters, t interval of the
    cluster-robust se (``t_cluster``) with ``MIN_CLUSTERS_T`` to
    ``MIN_CLUSTERS - 1``, none below that.
    """
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    codes, uniq = pd.factorize(pd.Series(clusters))
    g = len(uniq)
    nan = float("nan")
    out = dict(mean=float(values.mean()), n_questions=int(len(values)), n_clusters=int(g),
               se=nan, ci_lo=nan, ci_hi=nan, n_boot_zero_se=0, ci_method="none",
               clipped=False)
    if g < MIN_CLUSTERS_T:
        return dict(out, ci_status="too_few_clusters")
    sums = np.bincount(codes, weights=values, minlength=g)
    counts = np.bincount(codes, minlength=g).astype(float)
    se = float(cluster_se(sums, counts)[1])
    out["se"] = se
    if se <= ZERO_SE:
        return dict(out, ci_status="zero_variance")
    a = (100.0 - level) / 2.0
    if g < MIN_CLUSTERS:
        half = float(stats.t.ppf(1.0 - a / 100.0, g - 1)) * se
        lo, hi, clipped = _clip_unit(out["mean"] - half, out["mean"] + half)
        return dict(out, ci_lo=lo, ci_hi=hi, ci_status="ok", ci_method="t_cluster",
                    clipped=clipped)
    stats_b = []
    for start in range(0, n_boot, BOOT_CHUNK):
        idx = rng.integers(0, g, size=(min(BOOT_CHUNK, n_boot - start), g))
        mean_b, se_b = cluster_se(sums[idx], counts[idx])
        use = se_b > ZERO_SE
        stats_b.append((mean_b[use] - out["mean"]) / se_b[use])
    stats_b = np.concatenate(stats_b)
    out["n_boot_zero_se"] = int(n_boot - len(stats_b))
    if not len(stats_b):
        return dict(out, ci_status="no_valid_replicates")
    q_lo, q_hi = np.percentile(stats_b, [a, 100.0 - a])
    lo, hi, clipped = _clip_unit(float(out["mean"] - q_hi * se),
                                 float(out["mean"] - q_lo * se))
    return dict(out, ci_lo=lo, ci_hi=hi, ci_status="ok", ci_method="studentized",
                clipped=clipped)


def _empty_row(fam, bench, measure, cluster, n_incomplete, n_constant) -> dict:
    """Visible row for a (family, benchmark, measure) with no usable question."""
    nan = float("nan")
    return dict(family=fam, benchmark=bench, scale_b=nan, measure=measure,
                cluster_unit=cluster, n_subtasks=0,
                n_questions_incomplete=n_incomplete, n_questions_constant=n_constant,
                mean=nan, n_questions=0, n_clusters=0, se=nan, ci_lo=nan, ci_hi=nan,
                n_boot_zero_se=0, ci_method="none", clipped=False,
                ci_status="no_usable_questions", bold=False)


def build_table(df: pd.DataFrame, level: float = DEFAULT_LEVEL,
                n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                decimals: int = DEFAULT_DECIMALS,
                cluster: str = DEFAULT_CLUSTER) -> pd.DataFrame:
    if cluster not in CLUSTER_UNITS:
        raise ValueError(f"cluster must be one of {CLUSTER_UNITS}, got {cluster!r}")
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
            n_incomplete = int(observed.loc[observed[m + "_incomplete"],
                                            "question_id"].nunique())
            n_constant = int(observed.loc[observed[m + "_constant"],
                                          "question_id"].nunique())
            per_scale = []
            for scale, cell in sub.groupby("scale_b", sort=True):
                s = cell.dropna(subset=[m + "_norm"])
                if s.empty:
                    continue
                by_q = s.groupby("question_id")
                per_q = by_q[m + "_norm"].mean()
                clusters = (by_q["subtask"].first() if cluster == "subtask"
                            else per_q.index).to_numpy()
                r = intervals(per_q.to_numpy(), clusters, level, n_boot, rng)
                n_sub = int(s["subtask"].astype(str).nunique()
                            if s["subtask"].notna().any() else 0)
                per_scale.append(dict(family=fam, benchmark=bench, scale_b=float(scale),
                                      measure=m, cluster_unit=cluster, n_subtasks=n_sub,
                                      n_questions_incomplete=n_incomplete,
                                      n_questions_constant=n_constant, **r))
            if not per_scale:
                rows.append(_empty_row(fam, bench, m, cluster, n_incomplete,
                                       n_constant))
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
             f"Intervals ({level:g}%), method per cell in the `method` column: "
             f"`studentized` = cluster bootstrap-t with at least {MIN_CLUSTERS} "
             f"clusters; `t_cluster` = mean +/- t(g-1) x cluster-robust se with "
             f"{MIN_CLUSTERS_T} to {MIN_CLUSTERS - 1} clusters; `none` = "
             f"no interval. Clipped to [0,1] and marked `*` if needed. Resampling unit: {unit} (a chosen "
             f"setting; the paper does not state the unit). `zero-se reps` = "
             f"studentized replicates left out because their standard error was "
             f"zero. `incomplete` / `constant` = questions of the family and benchmark not "
             f"used (missing at a scale of the family / constant across scales). Bold = largest "
             f"necessity / smallest robustness mean in the family and benchmark.", ""]
    for m in MEASURES:
        lines += [f"## {m}", "",
                  "| family | benchmark | scale_b | mean | n_q | incomplete | constant | "
                  "clusters | method | interval | zero-se reps |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in table[table["measure"] == m].itertuples():
            mean = f.format(r.mean) if np.isfinite(r.mean) else "NA"
            mean = f"**{mean}**" if r.bold else mean
            scale = f"{r.scale_b:g}" if np.isfinite(r.scale_b) else "NA"
            ci = (f"[{f.format(r.ci_lo)}, {f.format(r.ci_hi)}]" + ("*" if r.clipped else "")
                  if r.ci_status == "ok" else f"NA ({r.ci_status})")
            lines.append(
                f"| {r.family} | {r.benchmark} | {scale} | {mean} | "
                f"{r.n_questions} | {r.n_questions_incomplete} | "
                f"{r.n_questions_constant} | {r.n_clusters} | {r.ci_method} | {ci} | "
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
                   help="bootstrap resampling unit (not stated in the paper)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    table = build_table(load_records(a.input), a.level, a.n_boot, a.seed,
                        a.decimals, a.cluster)
    write_outputs(table, dict(level=a.level, n_boot=a.n_boot, seed=a.seed,
                              decimals=a.decimals, cluster=a.cluster,
                              trunc_pct=list(TRUNC_PCT), zero_se=ZERO_SE,
                              min_clusters_studentized=MIN_CLUSTERS,
                              min_clusters_t_interval=MIN_CLUSTERS_T,
                              boot_chunk=BOOT_CHUNK), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
