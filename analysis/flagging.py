"""Fixed-budget flagging of items that flip from correct to incorrect.

Uses the same records and the same question-level split as
``analysis.predictive_value`` (``prepare`` and ``split_questions``): rows
with y undefined are dropped, held-out questions are chosen by seed.

For each budget k (share of held-out rows) the top-k rows by risk are
flagged under two scores:

* ``confidence``: confidence alone, risk = ``1 - p_intact_max`` (or
  ``entropy_intact`` with ``--confidence entropy``). No fitting.
* ``logistic``: an L2 logistic regression on the training questions using N,
  R and the same confidence column; risk = predicted probability of y = 1.

The catch rate (recall) is the share of held-out y = 1 rows that are flagged;
precision is the share of flagged rows with y = 1. Every
budget also reports the integer counts behind both: flagged rows, true positives per
score, all y = 1 rows and N (held-out rows); the markdown prints rates to 6 decimals.
The
interval for the difference (logistic - confidence) is a percentile cluster
bootstrap over held-out questions: questions are resampled with replacement
and the top-k flagging is recomputed inside each replicate. It is conditional
on the fitted logistic model (no refitting) and on the single split. Ties in
risk are broken by row order.

Outputs ``flagging.json`` and ``flagging.md``. Seeded.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from analysis.jsonutil import dumps_strict

from analysis import predictive_value as pv

DEFAULT_BUDGETS = (0.05, 0.10, 0.20)
DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 0
BOOTSTRAP_SEED_OFFSET = 6700417  # bootstrap stream distinct from the split seed
DEFAULT_C = 1.0
LOGISTIC_MAX_ITER = 5000
CI_LEVEL = 95.0


def confidence_risk(df: pd.DataFrame, kind: str = "p_intact_max") -> np.ndarray:
    if kind == "entropy":
        return df["entropy_intact"].to_numpy(dtype=float)
    return 1.0 - df["p_intact_max"].to_numpy(dtype=float)


def n_flagged(n_rows: int, budget: float) -> int:
    return min(n_rows, max(1, int(math.ceil(budget * n_rows))))


def top_rows(risk: np.ndarray, budget: float) -> np.ndarray:
    """Indices of the top ``budget`` fraction by risk."""
    return np.argsort(-risk, kind="stable")[:n_flagged(len(risk), budget)]


def precision(y: np.ndarray, risk: np.ndarray, budget: float) -> float:
    """Share of the flagged rows with y == 1."""
    return float(y[top_rows(risk, budget)].mean())


def catch_rate(y: np.ndarray, risk: np.ndarray, budget: float) -> float:
    """Share of y == 1 rows among the top ``budget`` fraction by risk."""
    total = y.sum()
    if total == 0:
        return float("nan")
    return float(y[top_rows(risk, budget)].sum() / total)


def true_positives(y: np.ndarray, risk: np.ndarray, budget: float) -> int:
    """Number of flagged rows with y == 1."""
    return int(y[top_rows(risk, budget)].sum())


def fit_logistic_risk(train: pd.DataFrame, test: pd.DataFrame, conf_kind: str,
                      C: float = DEFAULT_C) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def feats(d):
        return np.column_stack([d["N"].to_numpy(float), d["R"].to_numpy(float),
                                confidence_risk(d, conf_kind)])
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=LOGISTIC_MAX_ITER))
    pipe.fit(feats(train), train["y"].to_numpy())
    return pipe.predict_proba(feats(test))[:, 1]


def bootstrap_difference(question_ids, y, risk_a, risk_b, budget: float,
                         n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Replicates of catch(b) - catch(a), resampling whole questions."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(question_ids)))
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    reps = np.full(n_boot, np.nan)
    for r in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[i] for i in draw])
        ya = y[idx]
        reps[r] = (catch_rate(ya, risk_b[idx], budget)
                   - catch_rate(ya, risk_a[idx], budget))
    return reps


def build_report(data: pd.DataFrame, info: dict, budgets=DEFAULT_BUDGETS,
                 seed: int = DEFAULT_SEED, test_frac: float = pv.DEFAULT_TEST_FRAC,
                 n_boot: int = DEFAULT_N_BOOT,
                 confidence: str = "p_intact_max") -> dict:
    train_ids, test_ids = pv.split_questions(data["question_id"], seed, test_frac)
    in_test = data["question_id"].isin(set(test_ids))
    train, test = data.loc[~in_test], data.loc[in_test].reset_index(drop=True)
    y = test["y"].to_numpy(dtype=int)
    risk_conf = confidence_risk(test, confidence)
    risk_log = fit_logistic_risk(train, test, confidence)
    rng = np.random.default_rng(seed + BOOTSTRAP_SEED_OFFSET)
    lo_q, hi_q = (100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2
    rows = []
    for b in budgets:
        reps = bootstrap_difference(test["question_id"], y, risk_conf, risk_log,
                                    b, n_boot, rng)
        # Replicates whose resample has no y = 1 row have an undefined catch rate.
        n_dropped = int(np.isnan(reps).sum())
        c_conf, c_log = catch_rate(y, risk_conf, b), catch_rate(y, risk_log, b)
        rows.append({
            "budget": float(b), "n_flagged": n_flagged(len(y), b),
            "n_rows": int(len(y)), "n_positives": int(y.sum()),
            "true_positives_confidence": true_positives(y, risk_conf, b),
            "true_positives_logistic": true_positives(y, risk_log, b),
            "catch_confidence": c_conf, "catch_logistic": c_log,
            "difference": c_log - c_conf,
            "precision_confidence": precision(y, risk_conf, b),
            "precision_logistic": precision(y, risk_log, b),
            "n_boot_dropped": n_dropped, "n_boot_used": int(len(reps) - n_dropped),
            "difference_ci": ([float(v) for v in np.nanpercentile(reps, [lo_q, hi_q])]
                              if n_dropped < len(reps) else None)})
    return {"data": info,
            "config": {"seed": seed, "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
                       "bootstrap_seed": seed + BOOTSTRAP_SEED_OFFSET, "test_frac": test_frac, "n_boot": n_boot,
                       "confidence": confidence, "ci_level": CI_LEVEL,
                       "logistic_C": DEFAULT_C, "logistic_max_iter": LOGISTIC_MAX_ITER,
                       "train_rows": int(len(train)),
                       "train_questions": len(train_ids),
                       "train_failure_prevalence": float(train["y"].mean())},
            "heldout_rows": int(len(test)), "heldout_positives": int(y.sum()),
            "heldout_question_ids": test_ids, "budgets": rows}


def render_markdown(report: dict) -> str:
    lines = ["# Fixed-budget flagging on held-out questions", "",
             f"Held-out rows {report['heldout_rows']}, y=1 rows "
             f"{report['heldout_positives']}. Catch rate (recall) = share of y=1 "
             f"rows flagged; precision = share of flagged rows with y=1. The interval is a {report['config']['ci_level']:g}% "
             f"percentile cluster bootstrap over held-out questions for "
             f"(logistic - confidence), conditional on the fitted model.", "",
             f"Sentence-edit flags among y-defined rows: overlapping_selection "
             f"{report['data'].get('rows_overlapping_selection')}, delete_empties_trace "
             f"{report['data'].get('rows_delete_empties_trace')} (None: column absent); "
             f"drop_overlapping={report['data'].get('drop_overlapping', False)}; rows dropped by --drop-overlapping: "
             f"{report['data'].get('rows_dropped_overlapping', 0)}; overlap flag missing: "
             f"{report['data'].get('rows_overlap_flag_missing')}. Question universe without / with the drop: "
             f"{report['data'].get('questions_without_drop')} / {report['data'].get('questions_with_drop')}; "
             f"the drop can change the question universe and therefore the split.", "",
             "R definition: " + ", ".join(f"{k}={v}" for k, v in
                                          (report['data'].get('robustness_definition') or {}).items()) + ".", "",
             "| budget | flagged rows | N | positives | TP (confidence) | TP (logistic) | "
             "precision (confidence) | precision "
             "(logistic N, R, confidence) | catch (confidence) | catch (logistic "
             "N, R, confidence) | difference | interval |",
             "|" + "---|" * 12]
    for r in report["budgets"]:
        ci = r["difference_ci"]
        ci_s = "NA" if ci is None else f"[{ci[0]:.6f}, {ci[1]:.6f}]"
        if r["n_boot_dropped"]:
            ci_s += f" ({r['n_boot_dropped']} undefined replicates dropped)"
        lines.append(f"| {r['budget']:.0%} | {r['n_flagged']} | {r['n_rows']} | {r['n_positives']} | "
                     f"{r['true_positives_confidence']} | {r['true_positives_logistic']} | "
                     f"{r['precision_confidence']:.6f} | {r['precision_logistic']:.6f} | "
                     f"{r['catch_confidence']:.6f} | {r['catch_logistic']:.6f} | "
                     f"{r['difference']:.6f} | {ci_s} |")
    return "\n".join(lines) + "\n"


def write_outputs(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "flagging.json").write_text(dumps_strict(report))
    (out / "flagging.md").write_text(render_markdown(report))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="records.parquet or records.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--test-frac", type=float, default=pv.DEFAULT_TEST_FRAC)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--budgets", type=float, nargs="+",
                   default=list(DEFAULT_BUDGETS))
    p.add_argument("--confidence", choices=["p_intact_max", "entropy"],
                   default="p_intact_max")
    p.add_argument("--drop-overlapping", action="store_true",
                   help="drop rows flagged overlapping_selection before fitting "
                        "(default: keep, counted in the report)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    data, info = pv.prepare(pv.load_records(a.input), drop_overlapping=a.drop_overlapping)
    report = build_report(data, info, tuple(a.budgets), a.seed, a.test_frac,
                          a.n_boot, a.confidence)
    write_outputs(report, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
