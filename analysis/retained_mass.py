"""Retained probability mass of the observed top-k outputs, per checkpoint.

Input: one row per (item, condition) with columns ``model``, ``benchmark``,
``condition`` and at least one of the required mass columns

* ``topk_mass``: the probability mass of the observed top-k outputs (retained
  mass, used directly);
* ``tail_mass``: the mass outside the observed top-k (retained mass is
  ``1 - tail_mass``).

Optional: ``choice_mass_observed`` (multiple choice), the mass that falls on
the valid choice labels among the observed top-k outputs; it is reported
separately and is never a substitute for either required column.

``n_choices_missing`` (multiple-choice only) is the number of valid choices
that did not appear in the observed top-k.

``tail_mass`` is the residual mass, one minus the sum of the returned top-k
probabilities (averaged over positions for open-ended items). Residual mass is
reported from ``tail_mass`` only: ``choice_mass_observed`` covers the valid
labels, not all returned tokens, so it does not give the residual. With a
``family`` column, each family's least favourable (model, benchmark, condition)
cell is also reported.

Optional ``n_gold_positions`` / ``n_gold_covered`` (open-ended only) give the gold
positions of an item and how many had the next gold token among the returned top-k;
a cell reports the percentage of positions covered over the rows that record them.
Rows with neither these nor ``n_choices_missing`` are counted as
``n_gold_coverage_unknown``; coverage is never inferred from other columns.

Retained mass is ``topk_mass`` or ``1 - tail_mass``. Choice-only mass is
reported separately and never substituted for vocabulary retained mass.
Rows with neither top-k nor tail mass are reported as unknown and
are excluded from every statistic (their count is listed).

Outputs ``retained_mass.json`` and ``retained_mass.md``. Groups are
(model, benchmark, condition). Nothing here is random.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from analysis.jsonutil import dumps_strict

GROUP_COLS = ["model", "benchmark", "condition"]
PERCENTILES = (5, 10, 25, 50, 75, 90)
DEFAULT_THRESHOLD = 0.9


def load_records(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={'question_id': str})
    raise ValueError(f"unsupported input extension: {path.suffix}")


def retained_mass(df: pd.DataFrame) -> pd.Series:
    """Per-row retained mass (NaN when neither mass column is available)."""
    for c in ("topk_mass", "tail_mass"):
        if c not in df.columns:
            df = df.assign(**{c: np.nan})
    mc = pd.to_numeric(df["topk_mass"], errors="coerce")
    tail = pd.to_numeric(df["tail_mass"], errors="coerce")
    return mc.where(mc.notna(), 1.0 - tail).astype(float)


def retained_mask(df: pd.DataFrame, threshold: float) -> pd.Series:
    """True for rows whose retained mass is >= threshold (unknown -> False)."""
    return (retained_mass(df) >= threshold).fillna(False).astype(bool)


def dropped_counts(df: pd.DataFrame, threshold: float,
                   group_cols: Sequence[str] = GROUP_COLS) -> pd.DataFrame:
    """Per-group counts of rows kept / dropped at ``threshold``."""
    cols = [c for c in group_cols if c in df.columns]
    keep = retained_mask(df, threshold)
    known = retained_mass(df).notna()
    tmp = df[cols].copy()
    tmp["_keep"] = keep.to_numpy()
    tmp["_unknown"] = (~known).to_numpy()
    out = tmp.groupby(cols, dropna=False).agg(
        n_rows=("_keep", "size"), n_kept=("_keep", "sum"),
        n_unknown=("_unknown", "sum")).reset_index()
    # Dropped = known retained mass below the threshold; unknown rows are never
    # kept either, but are counted on their own. n_not_kept = dropped + unknown.
    out["n_not_kept"] = out["n_rows"] - out["n_kept"]
    out["n_dropped"] = out["n_not_kept"] - out["n_unknown"]
    out["threshold"] = float(threshold)
    return out


def summarize_group(sub: pd.DataFrame) -> dict:
    vals = retained_mass(sub).dropna().to_numpy()
    res = {"n_rows": int(len(sub)), "n_known": int(len(vals)),
           "n_unknown": int(len(sub) - len(vals))}
    if len(vals):
        res["min"] = float(vals.min())
        res["mean"] = float(vals.mean())
        res["median"] = float(np.median(vals))
        res["percentiles"] = {str(p): float(np.percentile(vals, p))
                              for p in PERCENTILES}
    tail = (pd.to_numeric(sub["tail_mass"], errors="coerce").dropna()
            if "tail_mass" in sub.columns else pd.Series(dtype=float))
    res["n_residual_known"] = int(len(tail))
    res["mean_residual_mass"] = float(tail.mean()) if len(tail) else None
    positions, covered = (
        pd.to_numeric(sub[c], errors="coerce") if c in sub.columns
        else pd.Series(np.nan, index=sub.index) for c in ("n_gold_positions", "n_gold_covered"))
    known = positions.notna() & covered.notna()
    mc_known = (pd.to_numeric(sub["n_choices_missing"], errors="coerce").notna()
                if "n_choices_missing" in sub.columns else pd.Series(False, index=sub.index))
    total = int(positions[known].sum())
    res["n_gold_positions"] = total
    res["n_gold_covered"] = int(covered[known].sum())
    res["pct_gold_positions_covered"] = 100.0 * res["n_gold_covered"] / total if total else None
    res["n_gold_coverage_unknown"] = int((~known & ~mc_known).sum())
    if "n_choices_missing" in sub.columns:
        mc = pd.to_numeric(sub["n_choices_missing"], errors="coerce").dropna()
        res["n_mc_items"] = int(len(mc))
        res["pct_mc_all_choices_observed"] = (
            float(100.0 * (mc == 0).mean()) if len(mc) else None)
    return res


def family_extremes(df: pd.DataFrame, cols: Sequence[str]) -> list:
    """Per family, the least favourable cell value of each measure."""
    out = []
    for family, fdf in df.groupby("family"):
        cells = [summarize_group(sub) for _, sub in fdf.groupby(list(cols), dropna=False)]
        covered = [c.get("pct_mc_all_choices_observed") for c in cells]
        residual = [c["mean_residual_mass"] for c in cells]
        gold = [c["pct_gold_positions_covered"] for c in cells]
        out.append({
            "family": str(family),
            "min_pct_mc_all_choices_observed":
                min((v for v in covered if v is not None), default=None),
            "min_pct_gold_positions_covered":
                min((v for v in gold if v is not None), default=None),
            "max_mean_residual_mass":
                max((v for v in residual if v is not None), default=None)})
    return out


def build_report(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> dict:
    cols = [c for c in GROUP_COLS if c in df.columns]
    groups = []
    for key, sub in df.groupby(cols, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(cols, [str(k) for k in key]))
        row.update(summarize_group(sub))
        groups.append(row)
    drops = dropped_counts(df, threshold, cols)
    return {"threshold": float(threshold), "group_cols": cols,
            "groups": groups,
            "families": family_extremes(df, cols) if "family" in df.columns else [],
            "dropped_at_threshold": json.loads(drops.to_json(orient="records"))}


def _fmt(x) -> str:
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def _pct(x) -> str:
    return "NA" if x is None else f"{100 * x:.3f}%"


def render_markdown(report: dict) -> str:
    cols = report["group_cols"]
    lines = ["# Retained top-k mass", "",
             "Retained mass = topk_mass or 1 - tail_mass. Choice-only mass is separate.", "",
             "| " + " | ".join(cols) + " | n | min | p5 | p10 | median | "
             "% MC all choices observed | % gold positions covered | gold coverage unknown rows | "
             "mean residual mass |",
             "|" + "---|" * (len(cols) + 9)]
    for g in report["groups"]:
        p = g.get("percentiles", {})
        pct = g.get("pct_mc_all_choices_observed")
        pct_s = "NA" if pct is None else f"{pct:.1f}"
        lines.append("| " + " | ".join(g[c] for c in cols)
                     + f" | {g['n_known']} | {_fmt(g.get('min'))} | "
                       f"{_fmt(p.get('5'))} | {_fmt(p.get('10'))} | "
                       f"{_fmt(g.get('median'))} | {pct_s} | "
                       f"{_fmt(g['pct_gold_positions_covered'])} | {g['n_gold_coverage_unknown']} | "
                       f"{_pct(g['mean_residual_mass'])} |")
    if report["families"]:
        lines += ["", "## Each family's least favourable cell", "",
                  "| family | all MC labels, min % | gold positions covered, min % | "
                  "mean residual mass, max |",
                  "|---|---|---|---|"]
        for f in report["families"]:
            lines.append(f"| {f['family']} | "
                         f"{_fmt(f['min_pct_mc_all_choices_observed'])} | "
                         f"{_fmt(f['min_pct_gold_positions_covered'])} | "
                         f"{_pct(f['max_mean_residual_mass'])} |")
    t = report["threshold"]
    lines += ["", f"## Rows dropped at retained mass >= {t}", "",
              "| " + " | ".join(cols) + " | rows | kept | dropped (known, below threshold) | unknown (not kept) |",
              "|" + "---|" * (len(cols) + 4)]
    for d in report["dropped_at_threshold"]:
        lines.append("| " + " | ".join(str(d[c]) for c in cols)
                     + f" | {d['n_rows']} | {d['n_kept']} | {d['n_dropped']} "
                       f"| {d['n_unknown']} |")
    return "\n".join(lines) + "\n"


def write_outputs(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "retained_mass.json").write_text(dumps_strict(report))
    (out / "retained_mass.md").write_text(render_markdown(report))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="records.parquet or records.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    df = load_records(a.input)
    if not ({"topk_mass", "tail_mass"} & set(df.columns)):
        print("need topk_mass and/or tail_mass", file=sys.stderr)
        return 2
    write_outputs(build_report(df, a.threshold), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
