"""Scale table of necessity and robustness with cluster-bootstrap intervals.

Input: long records with columns ``family``, ``scale_b`` (size in billions of
parameters), ``benchmark``, ``subtask``, ``question_id``, ``necessity``,
``robustness``.

Procedure (per measure, applied independently):
1. Truncate at the 1st / 99th percentiles computed within (benchmark,
   family), before any normalization.
2. Min-max normalize within (benchmark, family, question) across scales.
   Questions with a constant value across scales get no normalized value
   (NaN) and are skipped.
3. For each (family, benchmark, scale): the mean of normalized values over
   questions, with a ``level`` percent STUDENTIZED (bootstrap-t) cluster
   bootstrap interval. Clusters are resampled with replacement (``n_boot``
   replicates); each replicate gives t* = (mean* - mean) / se*, and the
   interval is [mean - q_hi(t*) se, mean - q_lo(t*) se]. se is the
   cluster-robust standard error of the mean over questions (s / sqrt(n) when
   every question is its own cluster). The interval need not be symmetric
   around the mean and can leave [0, 1].

The resampling unit (``--cluster``) is not stated in the paper. The default,
``subtask`` (all questions of a subtask are drawn together), is a chosen
default; ``question`` resamples single questions.

Replicates with se* = 0 (for example, one cluster drawn every time) have no t*;
they are left out of the quantiles and counted in ``n_boot_zero_se``. With
few clusters they can be a sizeable share. No interval is given (``ci_lo`` /
``ci_hi`` empty) when ``ci_status`` is ``too_few_clusters`` (fewer than three),
``zero_variance`` (se = 0) or ``no_valid_replicates``. With two clusters
every replicate with se* > 0 reproduces the sample, so the interval would have
zero width; that counts as too few.

Bold markers: per (family, benchmark), the scale with the largest necessity
mean and the one with the smallest robustness mean, compared at displayed
precision (``decimals``), so ties at that precision are all marked.

Outputs ``table4.json`` and ``table4.md``. Seeded; same seed, same output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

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
MIN_CLUSTERS = 3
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
    lo = g.transform(lambda s: np.nanpercentile(s, TRUNC_PCT[0]))
    hi = g.transform(lambda s: np.nanpercentile(s, TRUNC_PCT[1]))
    return df[measure].clip(lower=lo, upper=hi)


def normalize(df: pd.DataFrame, measure: str) -> pd.Series:
    """Truncate, then min-max within (benchmark, family, question)."""
    tmp = df[list(KEYS) + ["question_id"]].copy()
    tmp["_v"] = truncate(df, measure)
    g = tmp.groupby(list(KEYS) + ["question_id"])["_v"]
    lo, hi = g.transform("min"), g.transform("max")
    span = (hi - lo).where(hi - lo > 0)
    return (tmp["_v"] - lo) / span


def cluster_se(sums: np.ndarray, counts: np.ndarray) -> tuple:
    """Mean and cluster-robust standard error over the last axis (clusters)."""
    g = sums.shape[-1]
    total = counts.sum(axis=-1)
    mean = sums.sum(axis=-1) / total
    resid = sums - np.expand_dims(mean, -1) * counts
    return mean, np.sqrt(g / (g - 1) * (resid ** 2).sum(axis=-1)) / total


def intervals(values: np.ndarray, clusters: np.ndarray, level: float, n_boot: int,
              rng: np.random.Generator) -> dict:
    """Studentized cluster bootstrap interval of the mean of ``values``
    (one entry per question; ``clusters`` gives each question's cluster)."""
    codes, uniq = pd.factorize(pd.Series(clusters))
    g = len(uniq)
    nan = float("nan")
    out = dict(mean=float(values.mean()), n_questions=int(len(values)), n_clusters=int(g),
               se=nan, ci_lo=nan, ci_hi=nan, n_boot_zero_se=0)
    if g < MIN_CLUSTERS:
        return dict(out, ci_status="too_few_clusters")
    sums = np.bincount(codes, weights=values, minlength=g)
    counts = np.bincount(codes, minlength=g).astype(float)
    se = float(cluster_se(sums, counts)[1])
    out["se"] = se
    if se <= ZERO_SE:
        return dict(out, ci_status="zero_variance")
    t_star = []
    for start in range(0, n_boot, BOOT_CHUNK):
        idx = rng.integers(0, g, size=(min(BOOT_CHUNK, n_boot - start), g))
        mean_b, se_b = cluster_se(sums[idx], counts[idx])
        use = se_b > ZERO_SE
        t_star.append((mean_b[use] - out["mean"]) / se_b[use])
    t_star = np.concatenate(t_star)
    out["n_boot_zero_se"] = int(n_boot - len(t_star))
    if not len(t_star):
        return dict(out, ci_status="no_valid_replicates")
    a = (100.0 - level) / 2.0
    q_lo, q_hi = np.percentile(t_star, [a, 100.0 - a])
    return dict(out, ci_lo=float(out["mean"] - q_hi * se),
                ci_hi=float(out["mean"] - q_lo * se), ci_status="ok")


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
    for m in MEASURES:
        df[m + "_norm"] = normalize(df, m)
    rng = np.random.default_rng(seed)
    rows = []
    for (fam, bench), sub in df.groupby(["family", "benchmark"], sort=True):
        for m in MEASURES:
            per_scale = []
            for scale, s in sub.groupby("scale_b", sort=True):
                s = s.dropna(subset=[m + "_norm"])
                if s.empty:
                    continue
                by_q = s.groupby("question_id")
                per_q = by_q[m + "_norm"].mean()
                clusters = (by_q["subtask"].first() if cluster == "subtask"
                            else per_q.index).to_numpy()
                r = intervals(per_q.to_numpy(), clusters, level, n_boot, rng)
                per_scale.append(dict(family=fam, benchmark=bench, scale_b=float(scale),
                                      measure=m, cluster_unit=cluster, **r))
            if not per_scale:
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
             f"Intervals: {level:g}% studentized (bootstrap-t) cluster bootstrap, "
             f"resampling unit: {unit} (a chosen setting; the paper does not state "
             f"the unit). They can be asymmetric and leave [0,1]. `zero-se reps` = "
             f"replicates left out because their standard error was zero. Bold = "
             f"largest necessity / smallest robustness mean in the family and "
             f"benchmark.", ""]
    for m in MEASURES:
        lines += [f"## {m}", "",
                  "| family | benchmark | scale_b | mean | n_q | clusters | interval | "
                  "zero-se reps |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in table[table["measure"] == m].itertuples():
            mean = f.format(r.mean)
            mean = f"**{mean}**" if r.bold else mean
            ci = (f"[{f.format(r.ci_lo)}, {f.format(r.ci_hi)}]"
                  if r.ci_status == "ok" else f"NA ({r.ci_status})")
            lines.append(
                f"| {r.family} | {r.benchmark} | {r.scale_b:g} | {mean} | "
                f"{r.n_questions} | {r.n_clusters} | {ci} | {r.n_boot_zero_se} |")
        lines.append("")
    return "\n".join(lines)


def write_outputs(table: pd.DataFrame, cfg: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {"config": cfg, "rows": json.loads(table.to_json(orient="records"))}
    (out / "table4.json").write_text(json.dumps(payload, indent=2))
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
                              decimals=a.decimals, cluster=a.cluster), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
