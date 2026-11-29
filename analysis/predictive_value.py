"""Incremental predictive value of necessity (N) and robustness (R).

Question: once a set of baseline covariates is in the model, how much does
adding N and/or R reduce held-out log loss when predicting y (an item that is
correct with the intact trace becomes incorrect under an independent
meaning-breaking edit)?

Design
------
* One row per (model, question). Rows with y undefined (items that are not
  correct with the intact trace) are dropped, and the number dropped is
  reported.
* The split is by benchmark-qualified question id (``benchmark:question_id``,
  sorted, unique): every model's row for a question lands in the same fold.
  Training and held-out question ids are written to ``split.json``.
* Every predictor is a penalized (L2) logistic regression. Continuous
  features enter through B-spline bases (``SplineTransformer`` with the
  ``n_knots`` / ``degree`` given in the config); the inverse regularization
  strength C is chosen per model by inner grouped CV on the training
  questions only.
* Baselines: ``B`` (size, trace length, intact/question-only confidence,
  entropy, answer agreement, correctness flags, family, benchmark) and
  ``B*`` = ``B`` + log P_S(y) + log P_0(y) + their product + the interaction
  of each of the two with log model size. In ``B*`` the raw log-probabilities
  from which N is built are available to the predictor; their difference
  (which is N) is not a separate column, though an additive model over both can
  represent it.
* ``B*`` is the reviewer-requested probability-extension baseline and is the
  headline comparison here; ``B`` is secondary. Both are labelled in the report
  and in ``gains.csv`` (``baseline_role``).
* Gains are differences in mean held-out log loss, in bits per prediction
  (nats / ln 2): dN|R = L(base+R) - L(base+N+R), dR|N = L(base+N) -
  L(base+N+R), plus the marginal and joint gains.

Two kinds of uncertainty (reported separately, labelled differently)
-------------------------------------------------------------------
(a) ``conditional_on_fitted_predictor``: one split, predictors fitted once;
    a cluster bootstrap over held-out questions (all model rows of a
    question resampled together) gives paired CIs for the loss differences.
    It captures sampling variability of the held-out questions only, not
    variability from refitting.
(b) ``refit_over_random_splits``: the whole split + fit (including choice of
    C) is repeated over S random question splits; mean / SD / percentiles of
    the gains are reported. The splits overlap, so the SD is a
    split-sensitivity measure, not a sampling standard error.

What this can and cannot support
--------------------------------
A positive gain means that, within the chosen predictor class (penalized
logistic regression with spline terms on these columns), N or R carries
information about y that the listed covariates do not expose to that class.
It does not show that N or R is a causal or mechanistic quantity. If N is a
deterministic transform of the raw log-probabilities, a gain over ``B`` can
be feature engineering that a flexible enough predictor could reproduce from
the raw inputs; the ``B*`` comparison is the check for that, but a gain over
``B*`` is also limited to the predictor class, the spline resolution and the
sample size. A gain near zero is not proof of no information: it can reflect
limited power. Items outside the intact-correct subset are not covered.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from analysis.jsonutil import dumps_strict

LN2 = math.log(2.0)
PROB_EPS = 1e-6

DEFAULT_SEED = 0
DEFAULT_TEST_FRAC = 0.2
DEFAULT_N_KNOTS = 5
DEFAULT_DEGREE = 3
DEFAULT_C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
DEFAULT_INNER_FOLDS = 5
DEFAULT_N_BOOT = 2000
DEFAULT_N_SPLITS = 50
CI_LEVEL = 95.0
MAX_ITER = 5000
PENALTY = "l2"
SPLINE_KNOTS = "uniform"
SPLINE_EXTRAPOLATION = "constant"
BOOTSTRAP_SEED_OFFSET = 7919
HEADLINE_SEED_OFFSET = 15485863  # dedicated stream for the headline CI
REFIT_SEED_OFFSET = 1
HEADLINE_BASELINE = "B*"
BASELINE_ROLES = {"B*": "reviewer_requested_probability_extension", "B": "secondary"}

REQUIRED_COLUMNS = (
    "question_id", "model", "family", "benchmark", "log_size", "log_trace_len",
    "N", "R", "p_intact_max", "p_q_max", "entropy_intact", "correct_intact",
    "correct_qonly", "logp_gold_intact", "logp_gold_q", "agree_rate", "y",
)

BASE_SPLINE = ["log_size", "log_trace_len", "p_intact_max", "p_q_max",
               "entropy_intact", "agree_rate"]
BASE_LINEAR = ["correct_intact", "correct_qonly"]
BASE_CAT = ["family", "benchmark"]
STAR_SPLINE = ["logp_gold_intact", "logp_gold_q", "logp_gold_product",
               "logp_gold_intact_x_log_size", "logp_gold_q_x_log_size"]


@dataclass(frozen=True)
class Config:
    seed: int = DEFAULT_SEED
    test_frac: float = DEFAULT_TEST_FRAC
    n_knots: int = DEFAULT_N_KNOTS
    degree: int = DEFAULT_DEGREE
    c_grid: tuple = DEFAULT_C_GRID
    inner_folds: int = DEFAULT_INNER_FOLDS
    n_boot: int = DEFAULT_N_BOOT
    n_splits: int = DEFAULT_N_SPLITS


def _blocks():
    base = (BASE_SPLINE, BASE_LINEAR, BASE_CAT)
    star = (BASE_SPLINE + STAR_SPLINE, BASE_LINEAR, BASE_CAT)
    return {"B": base, "B*": star}


def model_specs() -> dict:
    """Map model name -> (spline cols, linear cols, categorical cols)."""
    specs = {}
    for name, (sp, li, ca) in _blocks().items():
        specs[name] = (list(sp), list(li), list(ca))
        specs[name + "+N"] = (sp + ["N"], list(li), list(ca))
        specs[name + "+R"] = (sp + ["R"], list(li), list(ca))
        specs[name + "+N+R"] = (sp + ["N", "R"], list(li), list(ca))
    return specs


def gain_definitions() -> dict:
    """Gain name -> (loss of the smaller model, loss of the larger model)."""
    defs = {}
    for b in ("B", "B*"):
        defs[f"{b}: dN|R"] = (f"{b}+R", f"{b}+N+R")
        defs[f"{b}: dR|N"] = (f"{b}+N", f"{b}+N+R")
        defs[f"{b}: dN (marginal)"] = (b, f"{b}+N")
        defs[f"{b}: dR (marginal)"] = (b, f"{b}+R")
        defs[f"{b}: dN+R (joint)"] = (b, f"{b}+N+R")
    return defs


def baseline_of(name: str) -> str:
    """Baseline block ('B' or 'B*') a model / gain name belongs to."""
    return "B*" if name.startswith("B*") else "B"


def baseline_role(name: str) -> str:
    return BASELINE_ROLES[baseline_of(name)]


def load_records(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={'question_id': str})
    raise ValueError(f"unsupported input extension: {path.suffix}")


DEFINITION_COLUMNS = ("robustness_kind", "robustness_draw", "validation_draw")
OVERLAP_COLUMN = "overlapping_selection"
EMPTIES_COLUMN = "delete_empties_trace"


def _flag_values(series: pd.Series) -> pd.Series:
    """Boolean flags, also from CSV strings ('True'/'False'); missing is False."""
    return series.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))


def _constant_setting(series: pd.Series):
    """The single value of a constant definition column; None if absent or empty."""
    values = series.dropna().unique().tolist()
    values = [int(v) if isinstance(v, float) and v.is_integer() else v for v in values]
    if not values:
        return None
    return values[0] if len(values) == 1 else {"mixed": sorted(map(str, values))}


def _n_questions(frame: pd.DataFrame) -> int:
    return int((frame["benchmark"].astype(str) + ":" + frame["question_id"].astype(str)).nunique())


def prepare(df: pd.DataFrame, drop_overlapping: bool = False) -> tuple[pd.DataFrame, dict]:
    """Validate columns, keep rows with y defined, add derived columns.

    Sentence-edit robustness (``--robustness para|neg|del``) keeps R for rows whose
    two independent edit draws overlap or whose deletion emptied the trace, and
    flags them (``overlapping_selection`` / ``delete_empties_trace``). Those rows
    are counted in the returned info (None when the column is absent). With
    ``drop_overlapping`` the overlapping rows are dropped before fitting; the
    default keeps them.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    n_total = len(df)
    data = df.loc[df["y"].notna()].copy()
    n_y_defined = len(data)
    flag_counts = {}
    for key, column in (("rows_overlapping_selection", OVERLAP_COLUMN),
                        ("rows_delete_empties_trace", EMPTIES_COLUMN)):
        flag_counts[key] = int(_flag_values(data[column]).sum()) if column in data else None
    n_dropped_overlap = 0
    feature_cols = [c for c in REQUIRED_COLUMNS if c not in ("y",)]
    n_flag_missing = int(data[OVERLAP_COLUMN].isna().sum()) if OVERLAP_COLUMN in data else None
    n_questions_without_drop = _n_questions(data.dropna(subset=feature_cols))
    n_questions_with_drop = None
    if OVERLAP_COLUMN in data:
        n_questions_with_drop = _n_questions(
            data.loc[~_flag_values(data[OVERLAP_COLUMN])].dropna(subset=feature_cols))
    if drop_overlapping:
        if OVERLAP_COLUMN not in data:
            raise ValueError(f"drop_overlapping needs the {OVERLAP_COLUMN!r} column")
        if n_flag_missing:
            raise ValueError(f"rows_overlap_flag_missing={n_flag_missing}: {OVERLAP_COLUMN!r} is missing "
                             "for y-defined rows; fix the flag upstream rather than treating them as "
                             "not overlapping")
        keep = ~_flag_values(data[OVERLAP_COLUMN])
        n_dropped_overlap = int((~keep).sum())
        data = data.loc[keep].copy()
    if not set(data["y"].unique()) <= {0, 1}:
        raise ValueError("y must be binary (0/1) where defined")
    numeric = [c for c in feature_cols
               if c not in ("question_id", "model", "family", "benchmark")]
    infinite = [c for c in numeric
                if np.isinf(pd.to_numeric(data[c], errors="coerce").to_numpy(dtype=float)).any()]
    if infinite:
        raise ValueError(f"non-finite (inf) values in feature columns: {infinite}; "
                         "fix or drop these rows upstream (NaN rows are dropped and counted)")
    data = data.dropna(subset=feature_cols)
    data["y"] = data["y"].astype(int)
    data["question_id"] = (data["benchmark"].astype(str) + ":"
                           + data["question_id"].astype(str))
    data["correct_intact"] = data["correct_intact"].astype(float)
    data["logp_gold_product"] = data["logp_gold_intact"] * data["logp_gold_q"]
    for col in ("logp_gold_intact", "logp_gold_q"):
        data[f"{col}_x_log_size"] = data[col] * data["log_size"]
    data = data.reset_index(drop=True)
    definition = {c: (_constant_setting(df[c]) if c in df else None) for c in DEFINITION_COLUMNS}
    info = {
        "robustness_definition": definition,
        "rows_input": int(n_total),
        "rows_y_defined": int(n_y_defined),
        "rows_dropped_y_undefined": int(n_total - n_y_defined),
        "drop_overlapping": bool(drop_overlapping),
        "rows_dropped_overlapping": n_dropped_overlap,
        **flag_counts,
        "rows_overlap_flag_missing": n_flag_missing,
        "questions_without_drop": n_questions_without_drop,
        "questions_with_drop": n_questions_with_drop,
        "question_universe_changed_by_drop": (None if n_questions_with_drop is None
                                              else bool(n_questions_with_drop != n_questions_without_drop)),
        "rows_dropped_missing_features": int(n_y_defined - n_dropped_overlap - len(data)),
        "rows_used": int(len(data)),
        "questions_used": int(data["question_id"].nunique()),
    }
    return data, info


def split_questions(question_ids: Sequence, seed: int,
                    test_frac: float = DEFAULT_TEST_FRAC) -> tuple[list, list]:
    """Question-level split. Returns (train_ids, test_ids), each sorted."""
    uniq = np.array(sorted(set(str(q) for q in question_ids)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_test = max(1, int(round(test_frac * len(uniq))))
    test = sorted(uniq[perm[:n_test]].tolist())
    train = sorted(uniq[perm[n_test:]].tolist())
    return train, test


def _make_pipeline(spline_cols, linear_cols, cat_cols, C, cfg: Config):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

    parts = []
    if spline_cols:
        spl = Pipeline([
            ("spline", SplineTransformer(n_knots=cfg.n_knots, degree=cfg.degree,
                                         knots=SPLINE_KNOTS,
                                         extrapolation=SPLINE_EXTRAPOLATION,
                                         include_bias=False)),
            ("scale", StandardScaler()),
        ])
        parts.append(("spline", spl, list(spline_cols)))
    if linear_cols:
        parts.append(("linear", StandardScaler(), list(linear_cols)))
    if cat_cols:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_cols)))
    return Pipeline([
        ("features", ColumnTransformer(parts, remainder="drop")),
        ("logit", LogisticRegression(C=C, max_iter=MAX_ITER)),
    ])


def _varying(train: pd.DataFrame, cols: Sequence[str]) -> list:
    return [c for c in cols if train[c].nunique() > 1]


def per_row_logloss(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), PROB_EPS, 1 - PROB_EPS)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def select_c(train: pd.DataFrame, spec, cfg: Config, details=None) -> float:
    """Choose C by inner grouped CV (groups = question_id) on train only.

    ``details`` (optional dict) receives ``inner_folds_usable``: the number of inner
    folds whose training part has both outcome classes (the folds actually scored)."""
    from sklearn.model_selection import GroupKFold

    sp, li, ca = (_varying(train, c) for c in spec)
    groups = train["question_id"].to_numpy()
    n_folds = min(cfg.inner_folds, len(set(groups)))
    folds = list(GroupKFold(n_splits=n_folds).split(train, groups=groups))
    usable = [(tr, va) for tr, va in folds if train.iloc[tr]["y"].nunique() == 2]
    if not usable:
        raise ValueError("cannot choose C: no inner fold has both outcome classes in its "
                         "training part (too few questions or too rare an outcome)")
    if details is not None:
        details["inner_folds_usable"] = len(usable)
    best_c, best_loss = None, np.inf
    for C in cfg.c_grid:
        losses = []
        for tr, va in usable:
            a, b = train.iloc[tr], train.iloc[va]
            pipe = _make_pipeline(sp, li, ca, C, cfg).fit(a, a["y"])
            losses.append(per_row_logloss(b["y"], pipe.predict_proba(b)[:, 1]))
        score = float(np.mean(np.concatenate(losses)))
        if score < best_loss:
            best_c, best_loss = C, score
    return float(best_c)


def fitted_knots(pipe, spline_cols: Sequence[str]) -> dict:
    """Base knot positions (``n_knots`` per feature) of a fitted pipeline."""
    if not spline_cols:
        return {}
    spl = pipe.named_steps["features"].named_transformers_["spline"].named_steps["spline"]
    degree = spl.degree
    return {c: [float(k) for k in b.t[degree:len(b.t) - degree]]
            for c, b in zip(spline_cols, spl.bsplines_)}


def c_on_grid_edge(C: float, grid: Sequence[float]) -> bool:
    return bool(C == min(grid) or C == max(grid))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, spec, cfg: Config, details=None):
    C = select_c(train, spec, cfg, details)
    sp, li, ca = (_varying(train, c) for c in spec)
    pipe = _make_pipeline(sp, li, ca, C, cfg).fit(train, train["y"])
    if details is not None:
        details["knots"] = fitted_knots(pipe, sp)
        details["dropped_constant"] = sorted(
            {c for block in spec for c in block} - {c for block in (sp, li, ca) for c in block})
    return pipe.predict_proba(test)[:, 1], C


def run_split(data: pd.DataFrame, seed: int, cfg: Config) -> dict:
    """Fit every model on the train questions; return held-out per-row losses."""
    train_ids, test_ids = split_questions(data["question_id"], seed, cfg.test_frac)
    in_test = data["question_id"].isin(set(test_ids))
    train, test = data.loc[~in_test], data.loc[in_test].reset_index(drop=True)
    losses, chosen, knots, usable, dropped = {}, {}, {}, {}, {}
    for name, spec in model_specs().items():
        details = {}
        p, C = fit_predict(train, test, spec, cfg, details)
        losses[name] = per_row_logloss(test["y"], p)
        chosen[name] = C
        knots[name] = details["knots"]
        usable[name] = details["inner_folds_usable"]
        dropped[name] = details["dropped_constant"]
    return {"train_ids": train_ids, "test_ids": test_ids, "train": train,
            "test": test, "losses": losses, "chosen_c": chosen, "knots": knots,
            "inner_folds_usable": usable,
            "dropped_constant": dropped}


def resample_question_indices(n_questions: int, n_boot: int,
                              rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_questions) indices of questions drawn with replacement."""
    return rng.integers(0, n_questions, size=(n_boot, n_questions))


def cluster_bootstrap_means(question_ids, values, idx: np.ndarray) -> np.ndarray:
    """Bootstrap replicates of the row-mean of ``values``.

    Each replicate resamples questions (``idx`` row) and takes every row of
    each drawn question, so rows of one question are never split.
    """
    codes, uniq = pd.factorize(pd.Series(np.asarray(question_ids)))
    n_q = len(uniq)
    sums = np.bincount(codes, weights=np.asarray(values, dtype=float), minlength=n_q)
    cnts = np.bincount(codes, minlength=n_q).astype(float)
    return sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)


def _ci(reps: np.ndarray) -> list:
    lo, hi = np.percentile(reps, [(100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2])
    return [float(lo), float(hi)]


def gains_with_ci(question_ids, losses: Mapping[str, np.ndarray], n_boot: int,
                  rng: np.random.Generator) -> dict:
    """Paired gains (bits/prediction) with cluster-bootstrap percentile CIs."""
    n_q = len(set(np.asarray(question_ids).tolist()))
    idx = resample_question_indices(n_q, n_boot, rng)
    out = {}
    for name, (small, large) in gain_definitions().items():
        diff = (losses[small] - losses[large]) / LN2
        reps = cluster_bootstrap_means(question_ids, diff, idx)
        out[name] = {"gain_bits": float(diff.mean()), "ci95": _ci(reps),
                     "baseline": baseline_of(name), "baseline_role": baseline_role(name)}
    return out


def point_gains(losses: Mapping[str, np.ndarray]) -> dict:
    return {n: float(((losses[a] - losses[b]) / LN2).mean())
            for n, (a, b) in gain_definitions().items()}


def refit_summary(data: pd.DataFrame, cfg: Config) -> dict:
    """Repeat split + fit over ``cfg.n_splits`` seeds; summarise the gains."""
    rows = [point_gains(run_split(data, cfg.seed + REFIT_SEED_OFFSET + s, cfg)["losses"])
            for s in range(cfg.n_splits)]
    frame = pd.DataFrame(rows)
    summary = {}
    for col in frame.columns:
        v = frame[col].to_numpy()
        summary[col] = {
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "p2.5": float(np.percentile(v, 2.5)),
            "p50": float(np.percentile(v, 50)),
            "p97.5": float(np.percentile(v, 97.5)),
            "frac_positive": float((v > 0).mean()),
        }
    return {"n_splits": cfg.n_splits, "gains_bits": summary}


def subset_gains(sub: pd.DataFrame, losses: Mapping[str, np.ndarray], n_boot: int,
                 rng: np.random.Generator) -> dict:
    """Held-out counts and gains for the rows of ``sub`` (index = loss position)."""
    sel = sub.index.to_numpy()
    return {"test_rows": int(len(sub)),
            "test_questions": int(sub["question_id"].nunique()),
            "gains": gains_with_ci(sub["question_id"].to_numpy(),
                                   {k: v[sel] for k, v in losses.items()},
                                   n_boot, rng)}


def build_report(data: pd.DataFrame, info: dict, cfg: Config,
                 skip_refit: bool = False) -> tuple[dict, dict]:
    split = run_split(data, cfg.seed, cfg)
    test, train, losses = split["test"], split["train"], split["losses"]
    rng = np.random.default_rng(cfg.seed + BOOTSTRAP_SEED_OFFSET)
    # Headline CI has its own stream so it does not move with the number of
    # families / (benchmark, model) cells bootstrapped before it.
    headline_seed = cfg.seed + HEADLINE_SEED_OFFSET
    qids = test["question_id"].to_numpy()
    headline = gains_with_ci(qids, losses, cfg.n_boot, np.random.default_rng(headline_seed))

    per_family = {str(fam): subset_gains(sub, losses, cfg.n_boot, rng)
                  for fam, sub in test.groupby("family")}
    per_cell = [{"benchmark": str(bench), "model": str(model),
                 **subset_gains(sub, losses, cfg.n_boot, rng)}
                for (bench, model), sub in test.groupby(["benchmark", "model"])]

    report = {
        "config": {
            "seed": cfg.seed, "test_frac": cfg.test_frac, "n_knots": cfg.n_knots,
            "degree": cfg.degree, "c_grid": list(cfg.c_grid),
            "inner_folds": cfg.inner_folds, "n_boot": cfg.n_boot,
            "n_splits": cfg.n_splits, "spline_knots": "uniform",
        },
        "data": info,
        "counts": {
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "train_questions": len(split["train_ids"]),
            "test_questions": len(split["test_ids"]),
        },
        "settings": {
            "prob_eps": PROB_EPS, "ci_level": CI_LEVEL,
            "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
            "bootstrap_seed": cfg.seed + BOOTSTRAP_SEED_OFFSET,
            "refit_seed_offset": REFIT_SEED_OFFSET,
            "refit_seeds": [cfg.seed + REFIT_SEED_OFFSET + k for k in range(cfg.n_splits)],
            "spline_knots": SPLINE_KNOTS, "spline_extrapolation": SPLINE_EXTRAPOLATION,
            "penalty": PENALTY, "max_iter": MAX_ITER,
            "drop_overlapping": bool(info.get("drop_overlapping", False)),
            "robustness_definition": info.get("robustness_definition"),
            "headline_baseline": HEADLINE_BASELINE, "baseline_roles": BASELINE_ROLES,
            "fitted_knots": split["knots"],
            "headline_bootstrap_seed": headline_seed,
            "dropped_constant_columns": split["dropped_constant"],
        },
        "chosen_c_on_grid_edge": {n: c_on_grid_edge(c, cfg.c_grid)
                                  for n, c in split["chosen_c"].items()},
        "prevalence": {
            "train": float(train["y"].mean()), "heldout": float(test["y"].mean()),
            "overall": float(data["y"].mean()),
            "per_family": {str(k): float(v) for k, v in
                           data.groupby("family")["y"].mean().items()},
        },
        "chosen_c": split["chosen_c"],
        "inner_folds_usable": split["inner_folds_usable"],
        "absolute_log_loss": {
            n: {"nats": float(l.mean()), "bits": float(l.mean() / LN2)}
            for n, l in losses.items()
        },
        "conditional_on_fitted_predictor": {
            "description": "single split, predictors fitted once; cluster "
                           "bootstrap over held-out questions",
            "gains": headline,
        },
        "per_family_conditional_on_fitted_predictor": per_family,
        "per_benchmark_checkpoint_conditional_on_fitted_predictor": per_cell,
    }
    if not skip_refit:
        report["refit_over_random_splits"] = refit_summary(data, cfg)
    return report, split


def render_markdown(report: dict) -> str:
    c, d, n = report["config"], report["data"], report["counts"]
    L = ["# Incremental predictive value of N and R", ""]
    L += [f"- rows used: {d['rows_used']} (dropped, y undefined: "
          f"{d['rows_dropped_y_undefined']}; dropped, missing features: "
          f"{d['rows_dropped_missing_features']}); questions: {d['questions_used']}",
          f"- train: {n['train_rows']} rows / {n['train_questions']} questions; "
          f"test: {n['test_rows']} rows / {n['test_questions']} questions",
          f"- splines: n_knots={c['n_knots']}, degree={c['degree']}; "
          f"seed={c['seed']}; bootstrap reps={c['n_boot']}",
          f"- prevalence of y: {report['prevalence']['overall']:.4f} (train "
          f"{report['prevalence']['train']:.4f}, held-out {report['prevalence']['heldout']:.4f})",
          f"- penalty {report['settings']['penalty']}, max_iter {report['settings']['max_iter']}, "
          f"prob clip eps {report['settings']['prob_eps']:g}, spline extrapolation "
          f"{report['settings']['spline_extrapolation']}, CI level {report['settings']['ci_level']:g}",
          f"- sentence-edit flags among y-defined rows: overlapping_selection "
          f"{d.get('rows_overlapping_selection')}, delete_empties_trace "
          f"{d.get('rows_delete_empties_trace')} (None: column absent); "
          f"drop_overlapping={d.get('drop_overlapping', False)}, dropped "
          f"{d.get('rows_dropped_overlapping', 0)}",
          f"- overlap flag missing on y-defined rows: {d.get('rows_overlap_flag_missing')}; "
          f"question universe without / with --drop-overlapping: {d.get('questions_without_drop')} / "
          f"{d.get('questions_with_drop')} (changed by the drop: {d.get('question_universe_changed_by_drop')}). "
          "--drop-overlapping can change the question universe and therefore the question-level split, "
          "so results with and without it are not on identical held-out questions",
          "- B* is the reviewer-requested probability-extension baseline, reported "
          "as the headline comparison; B is secondary", ""]
    L += ["| family | prevalence |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in report["prevalence"]["per_family"].items()]
    L += ["", "## Chosen C and held-out log loss", "",
          "| model | C | C on grid edge | loss (nats) | loss (bits) |", "|---|---|---|---|---|"]
    for m, v in report["absolute_log_loss"].items():
        L.append(f"| {m} | {report['chosen_c'][m]} | {report['chosen_c_on_grid_edge'][m]} | "
                 f"{v['nats']:.4f} | {v['bits']:.4f} |")
    L += ["", "## (a) Gains, conditional on the fitted predictor "
          "(cluster bootstrap over held-out questions)", "",
          "| gain | bits/prediction | 95% CI |", "|---|---|---|"]
    for k, v in report["conditional_on_fitted_predictor"]["gains"].items():
        tag = " (reviewer-requested B* headline)" if v["baseline"] == HEADLINE_BASELINE else ""
        L.append(f"| {k}{tag} | {v['gain_bits']:.4f} | [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] |")
    if "refit_over_random_splits" in report:
        r = report["refit_over_random_splits"]
        L += ["", f"## (b) Gains, refit over {r['n_splits']} random question splits", "",
              "| gain | mean | SD | p2.5 | p50 | p97.5 | frac > 0 |",
              "|---|---|---|---|---|---|---|"]
        for k, v in r["gains_bits"].items():
            L.append(f"| {k} | {v['mean']:.4f} | {v['sd']:.4f} | {v['p2.5']:.4f} | "
                     f"{v['p50']:.4f} | {v['p97.5']:.4f} | {v['frac_positive']:.2f} |")
    L += ["", "## Per-family gains (conditional on the fitted predictor)", ""]
    for fam, v in report["per_family_conditional_on_fitted_predictor"].items():
        L += [f"### {fam} ({v['test_rows']} rows, {v['test_questions']} questions)", "",
              "| gain | bits/prediction | 95% CI |", "|---|---|---|"]
        for k, g in v["gains"].items():
            L.append(f"| {k} | {g['gain_bits']:.4f} | "
                     f"[{g['ci95'][0]:.4f}, {g['ci95'][1]:.4f}] |")
        L.append("")
    L += ["## Gains by benchmark and checkpoint (conditional on the fitted predictor)", "",
          "| benchmark | model | rows | gain | bits/prediction | 95% CI |",
          "|---|---|---|---|---|---|"]
    for v in report["per_benchmark_checkpoint_conditional_on_fitted_predictor"]:
        for k, g in v["gains"].items():
            L.append(f"| {v['benchmark']} | {v['model']} | {v['test_rows']} | {k} | "
                     f"{g['gain_bits']:.4f} | [{g['ci95'][0]:.4f}, {g['ci95'][1]:.4f}] |")
    return "\n".join(L) + "\n"


def write_outputs(report: dict, split: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(dumps_strict({
        "seed": report["config"]["seed"], "test_frac": report["config"]["test_frac"],
        "train_question_ids": split["train_ids"],
        "heldout_question_ids": split["test_ids"]}))
    (out / "report.json").write_text(
        dumps_strict(report))
    pd.DataFrame([dict(gain=k, baseline=v["baseline"], baseline_role=v["baseline_role"],
                       gain_bits=v["gain_bits"], ci_lo=v["ci95"][0], ci_hi=v["ci95"][1])
                  for k, v in report["conditional_on_fitted_predictor"]["gains"].items()]
                 ).to_csv(out / "gains.csv", index=False)
    (out / "report.md").write_text(render_markdown(report))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="records.parquet or records.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--test-frac", type=float, default=DEFAULT_TEST_FRAC)
    p.add_argument("--n-knots", type=int, default=DEFAULT_N_KNOTS)
    p.add_argument("--degree", type=int, default=DEFAULT_DEGREE)
    p.add_argument("--c-grid", type=float, nargs="+", default=list(DEFAULT_C_GRID))
    p.add_argument("--inner-folds", type=int, default=DEFAULT_INNER_FOLDS)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    p.add_argument("--skip-refit", action="store_true")
    p.add_argument("--drop-overlapping", action="store_true",
                   help="drop rows whose overlapping_selection flag is True before fitting "
                        "(default: keep them; they are counted in the report)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = Config(seed=a.seed, test_frac=a.test_frac, n_knots=a.n_knots,
                 degree=a.degree, c_grid=tuple(a.c_grid), inner_folds=a.inner_folds,
                 n_boot=a.n_boot, n_splits=a.n_splits)
    data, info = prepare(load_records(a.input), drop_overlapping=a.drop_overlapping)
    print(f"rows used {info['rows_used']} (dropped y undefined: "
          f"{info['rows_dropped_y_undefined']})", file=sys.stderr)
    report, split = build_report(data, info, cfg, skip_refit=a.skip_refit)
    write_outputs(report, split, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
