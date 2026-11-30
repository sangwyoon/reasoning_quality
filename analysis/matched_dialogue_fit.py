"""Per-family quadratic in log model size for the matched-dialogue contrasts.

Input: one or more ``run_matched_dialogue.py`` output files (any checkpoints and benchmarks).
For every contrast, family and benchmark set (``pooled`` and each benchmark alone) the model of
``analysis.inference.mixed_fit`` is fitted to the cell means of ``analysis.inference.subtask_means``:

* cell = (family, benchmark, subtask, scale_b) mean of the per-question contrast; cells with
  fewer than ``--min-valid`` questions (default 5) are dropped;
* ``value ~ s + s2`` with ``s = ln(scale_b)``, REML, L-BFGS;
* random effects: variance components for benchmark and subtask when more than one benchmark is
  present, otherwise a random intercept per subtask; if the first specification fails the
  subtask-only one is tried (``specification`` in the output says which was used);
* the reported coefficient is ``beta2`` (on ``s2``) with its two-sided Wald p-value against the
  normal reference (``p_two_sided_normal``); with a single subtask the fit has no random
  effect and the t reference on the residual df is reported instead.

A row is ``not_estimable`` when fewer than ``--min-scales`` (default 3) distinct scales have
cells, or when every mixed-model specification fails; the reason is recorded and no
coefficient is reported.  With exactly three scales the quadratic has no lack-of-fit degrees
of freedom across scale levels; such rows carry ``scale_saturated: true``.

Record inclusion: per (model, benchmark, question_id) the last record is used; a contrast is
taken from a record when both of its conditions succeeded, so a record with one failed
condition still contributes its other contrasts.  Each (family, scale_b) must come from one
checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import pandas as pd

from analysis import inference
from analysis.jsonutil import dumps_strict

CONTRASTS = ("own_minus_direct", "own_minus_empty", "own_minus_neutral", "empty_minus_direct")
OPTIONAL_CONTRASTS = ("own_minus_filler", "own_minus_shuffled")
DEFAULT_MIN_SCALES = 3
MODEL_DESCRIPTION = {
    "formula": "value ~ s + s2",
    "s": "natural log of scale_b (parameters in billions)",
    "cells": "mean contrast per (family, benchmark, subtask, scale_b) with >= min_valid questions",
    "estimation": "statsmodels MixedLM, REML, lbfgs (analysis.inference.mixed_fit)",
    "random_effects": "benchmark and subtask variance components when >1 benchmark, else subtask "
                      "random intercept; subtask-only fallback if the first fails",
    "reported": "beta2 (coefficient on s2), se_beta2, two-sided Wald p (normal reference; t on "
                "residual df when only one subtask)",
}


def _read(path: Path) -> List[Dict[str, Any]]:
    out = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON") from exc
    return out


def load_frame(paths: Iterable[Any]) -> pd.DataFrame:
    """One row per (model, benchmark, question) with the contrast columns."""
    latest: Dict[tuple, Dict[str, Any]] = {}
    for path in paths:
        for rec in _read(Path(path)):
            latest[(rec["model"], rec["benchmark"], rec["question_id"])] = rec
    rows = []
    for rec in latest.values():
        contrasts = rec.get("contrasts") or {}
        rows.append({"family": rec["family"], "benchmark": rec["benchmark"], "subtask": rec["subtask"],
                     "question_id": rec["question_id"], "scale_b": float(rec["scale_b"]), "model": rec["model"],
                     **{c: contrasts.get(c) for c in CONTRASTS + OPTIONAL_CONTRASTS}})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("no records")
    models = frame.groupby(["family", "scale_b"])["model"].nunique()
    if (models > 1).any():
        bad = [f"{f} {s}B" for (f, s), n in models.items() if n > 1]
        raise ValueError(f"more than one checkpoint at one family scale: {bad}")
    if (frame["scale_b"] <= 0).any():
        raise ValueError("scale_b must be positive")
    for column in CONTRASTS + OPTIONAL_CONTRASTS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _fit_one(cells: pd.DataFrame, min_scales: int) -> Dict[str, Any]:
    n_scales = int(cells["scale_b"].nunique()) if len(cells) else 0
    base = {"n_scales": n_scales, "n_cells": int(len(cells)), "scale_saturated": n_scales == 3,
            "beta2": None, "se_beta2": None, "p_two_sided": None}
    if n_scales < max(3, min_scales):
        return {**base, "status": "not_estimable",
                "reason": f"{n_scales} scales with cells; at least {max(3, min_scales)} required"}
    try:
        fit = inference.mixed_fit(cells, "necessity")  # outcome only sets the one-sided direction
    except ValueError as exc:
        fit = {"error": str(exc)}
    if "error" in fit:
        return {**base, "status": "not_estimable", "reason": fit["error"], "attempts": fit.get("attempts")}
    degenerate = bool(fit["degenerate_random_effect"])
    p = fit.get("p_two_sided_t") if degenerate else fit["p_two_sided_normal"]
    return {**base, "status": "estimated", "beta1": fit["beta1"], "beta2": fit["beta2"],
            "se_beta2": fit["se_beta2"], "p_two_sided": p,
            "p_reference": "t" if degenerate else "normal", "specification": fit["specification"],
            "n_subtasks": fit["n_subtasks"], "residual_df": fit["residual_df"],
            "fit_warnings": fit["warnings"], "fallback_attempts": fit["fallback_attempts"]}


def fit_contrasts(frame: pd.DataFrame, *, contrasts: Sequence[str] = CONTRASTS,
                  min_valid: int = inference.DEFAULT_MIN_VALID,
                  min_scales: int = DEFAULT_MIN_SCALES) -> List[Dict[str, Any]]:
    rows = []
    for contrast in contrasts:
        if contrast not in frame or frame[contrast].notna().sum() == 0:
            continue
        cells = inference.subtask_means(frame, contrast, min_valid)
        for family in sorted(frame["family"].unique()):
            group = cells.loc[cells["family"] == family]
            benchmarks = sorted(frame.loc[frame["family"] == family, "benchmark"].unique())
            parts = [("pooled", group)] + [(b, group.loc[group["benchmark"] == b]) for b in benchmarks]
            for benchmark, part in parts:
                rows.append({"contrast": contrast, "family": family, "benchmark": benchmark,
                             **_fit_one(part, min_scales)})
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--records", nargs="+", required=True, help="run_matched_dialogue.py output JSONL files")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--min-valid", type=int, default=inference.DEFAULT_MIN_VALID)
    p.add_argument("--min-scales", type=int, default=DEFAULT_MIN_SCALES)
    p.add_argument("--include-optional", action="store_true", help="also fit own_minus_filler/shuffled")
    a = p.parse_args(argv)
    if a.min_valid < 1 or a.min_scales < 3:
        p.error("--min-valid must be >= 1 and --min-scales >= 3")
    frame = load_frame(a.records)
    contrasts = CONTRASTS + (OPTIONAL_CONTRASTS if a.include_optional else ())
    rows = fit_contrasts(frame, contrasts=contrasts, min_valid=a.min_valid, min_scales=a.min_scales)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"model": MODEL_DESCRIPTION, "config": {"min_valid": a.min_valid, "min_scales": a.min_scales,
              "records": [Path(r).name for r in a.records]}, "fits": rows}
    (out / "matched_dialogue_fit.json").write_text(dumps_strict(report))
    pd.DataFrame(rows).to_csv(out / "matched_dialogue_fit.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
