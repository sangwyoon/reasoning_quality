"""Four N/R regimes and adjusted failure probability per regime.

Regimes come from median splits of N and R, with the medians computed on the
training questions only. Code = 2 * [N high] + [R high]
(0: low N / low R, 1: low N / high R, 2: high N / low R, 3: high N / high R).

The adjusted failure probability of a regime is the mean predicted
probability on the held-out rows when every row is assigned that regime, from
the penalized logistic predictor of ``analysis.predictive_value`` with the
controls of the chosen ``baseline`` (default ``B``, the manuscript's Panel D
controls; ``B*`` (the reviewer-requested probability extension) additionally includes the gold-answer log-probabilities
with their product and size interactions; same spline
terms, same grouped-CV choice of C on the training questions) plus regime
indicators. This is
standardization over the held-out covariate distribution. The CI is a cluster
bootstrap over held-out questions conditional on the fitted model (it does
not include refitting variability). With the probability-extension baseline B*, N is a
function of the controls (N = logp_gold_intact - logp_gold_q), so the adjusted
regime probabilities extrapolate to covariate combinations that cannot occur.
The estimates are model-based
associations within an additive spline-logit specification; they are not causal
effects of N or R.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from analysis.jsonutil import dumps_strict

from analysis import predictive_value as pv
from analysis.predictive_value import (
    BASE_CAT, BASE_LINEAR, BASE_SPLINE, CI_LEVEL, STAR_SPLINE,
    cluster_bootstrap_means, resample_question_indices, split_questions,
)

REGIME_LABELS = {0: "low N / low R", 1: "low N / high R",
                 2: "high N / low R", 3: "high N / high R"}
REGIME_COLS = ["regime_1", "regime_2", "regime_3"]
DEFAULT_BASELINE = 'B'
BASELINE_ROLES = {'B': 'manuscript_panel_d', 'B*': 'reviewer_requested_probability_extension'}


def _config(cfg=None, *, seed=None, test_frac=None, n_boot=None):
    """Retain the historical keyword API while accepting a shared Config."""
    cfg = pv.Config() if cfg is None else cfg
    overrides = {k: v for k, v in dict(seed=seed, test_frac=test_frac, n_boot=n_boot).items()
                 if v is not None}
    cfg = replace(cfg, **overrides)
    if not 0 < cfg.test_frac < 1:
        raise ValueError('test_frac must lie strictly between 0 and 1')
    if cfg.n_boot < 2 or cfg.inner_folds < 2 or cfg.n_knots < 2 or cfg.degree < 1:
        raise ValueError('n_boot, inner_folds, n_knots >= 2 and degree >= 1 required')
    if not cfg.c_grid or any(not np.isfinite(c) or c <= 0 for c in cfg.c_grid):
        raise ValueError('c_grid must contain positive finite regularization strengths')
    return cfg


def _split(data, cfg):
    required = ['question_id', 'N', 'R', 'y']
    if any(c not in data for c in required):
        raise ValueError(f'prepared data must contain {required}')
    if data[required].isna().any().any() or not np.isfinite(data[['N', 'R', 'y']]).all().all():
        raise ValueError('prepared data must have finite N/R and defined outcomes')
    if not set(data['y'].unique()) <= {0, 1}:
        raise ValueError('failure outcomes must be binary')
    # predictive_value.prepare provides benchmark-qualified string question IDs.
    # Converting here also preserves the historical API for numeric input IDs.
    data = data.assign(question_id=data['question_id'].astype(str))
    train_ids, test_ids = split_questions(data['question_id'], cfg.seed, cfg.test_frac)
    if len(train_ids) < 2 or not test_ids:
        raise ValueError('at least two training questions and one held-out question required')
    in_test = data['question_id'].isin(set(test_ids))
    train, test = data.loc[~in_test].copy(), data.loc[in_test].reset_index(drop=True)
    split = dict(train_question_ids=train_ids, heldout_question_ids=test_ids)
    return train, test, split


def median_thresholds(train: pd.DataFrame) -> dict:
    return {"N": float(train["N"].median()), "R": float(train["R"].median())}


def regime_codes(df: pd.DataFrame, thresholds: dict) -> np.ndarray:
    return (2 * (df["N"].to_numpy() > thresholds["N"]).astype(int)
            + (df["R"].to_numpy() > thresholds["R"]).astype(int))


def _with_indicators(df: pd.DataFrame, codes: np.ndarray) -> pd.DataFrame:
    return df.assign(**{col: (codes == k).astype(float)
                        for k, col in enumerate(REGIME_COLS, start=1)})


def _baseline_spline(baseline: str) -> list:
    if baseline not in BASELINE_ROLES:
        raise ValueError(f'baseline must be one of {sorted(BASELINE_ROLES)}, got {baseline!r}')
    return BASE_SPLINE + (STAR_SPLINE if baseline == 'B*' else [])


def adjusted_failure_by_regime(data: pd.DataFrame, seed: int | None = None,
                               test_frac: float | None = None,
                               n_boot: int | None = None, *, cfg: pv.Config | None = None,
                               baseline: str = DEFAULT_BASELINE) -> dict:
    """Return thresholds, raw rates and adjusted probabilities with CIs."""
    cfg = _config(cfg, seed=seed, test_frac=test_frac, n_boot=n_boot)
    base_spline = _baseline_spline(baseline)
    train, test, split = _split(data, cfg)
    if train['y'].nunique() != 2:
        raise ValueError('regime logistic fit requires both failure outcomes in training')
    thr = median_thresholds(train)

    codes_train = regime_codes(train, thr)
    train = _with_indicators(train, codes_train)
    spec = (base_spline, BASE_LINEAR + REGIME_COLS, BASE_CAT)
    c_details = {}
    C = pv.select_c(train, spec, cfg, c_details)
    cols = tuple(pv._varying(train, c) for c in spec)
    model = pv._make_pipeline(*cols, C, cfg).fit(train, train["y"])

    codes_test = regime_codes(test, thr)
    preds = {k: model.predict_proba(
        _with_indicators(test, np.full(len(test), k)))[:, 1] for k in REGIME_LABELS}

    bootstrap_seed = cfg.seed + 104729
    rng = np.random.default_rng(bootstrap_seed)
    idx = resample_question_indices(test["question_id"].nunique(), cfg.n_boot, rng)
    lo_q, hi_q = (100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2
    out = {}
    for k, label in REGIME_LABELS.items():
        reps = cluster_bootstrap_means(test["question_id"].to_numpy(), preds[k], idx)
        sel = codes_test == k
        out[label] = {
            "adjusted_failure_prob": float(preds[k].mean()),
            "ci95": [float(np.percentile(reps, lo_q)), float(np.percentile(reps, hi_q))],
            "raw_failure_rate_heldout": float(test.loc[sel, "y"].mean()) if sel.any() else None,
            "n_heldout_rows": int(sel.sum()),
            "n_training_rows": int((codes_train == k).sum()),
            "n_heldout_questions": int(test.loc[sel, 'question_id'].nunique()),
            "regime_observed_in_training": bool((codes_train == k).any()),
        }
    ci_note = ('95% percentile cluster bootstrap over held-out questions, conditional on '
               'the fitted model; no refitting or edit regeneration.')
    if baseline == 'B*':
        ci_note += (' With B* the N split is a function of the controls '
                    '(N = logp_gold_intact - logp_gold_q), so adjusted regime probabilities '
                    'extrapolate to covariate combinations that cannot occur.')
    return {"thresholds_from_train": thr, "chosen_c": C, "regimes": out,
            'baseline': baseline, 'baseline_role': BASELINE_ROLES[baseline],
            'config': asdict(cfg), 'split': split, 'median_ties': 'low',
            'bootstrap_seed': bootstrap_seed, 'ci_level': CI_LEVEL,
            'standardization': 'assign each regime to every held-out row; average over the same held-out controls',
            'model_spec': {'baseline': baseline, 'spline': list(base_spline), 'linear': list(BASE_LINEAR + REGIME_COLS),
                           'categorical': list(BASE_CAT)},
            'fitted_features': dict(zip(('spline', 'linear', 'categorical'), cols)),
            'fitted_knots': pv.fitted_knots(model, cols[0]),
            'inner_folds_usable': c_details['inner_folds_usable'],  # folds scored (both classes in the training part)
            'counts': {'train_rows': len(train), 'heldout_rows': len(test),
                       'train_questions': len(split['train_question_ids']),
                       'heldout_questions': len(split['heldout_question_ids']),
                       'train_failure_prevalence': float(train['y'].mean()),
                       'heldout_failure_prevalence': float(test['y'].mean())},
            "ci_note": ci_note}


def quintile_cutpoints(train: pd.DataFrame) -> dict:
    """Pooled training-row cutpoints, using NumPy's linear quantiles."""
    return {metric: np.quantile(train[metric].to_numpy(), [.2, .4, .6, .8],
                               method='linear').tolist() for metric in ('N', 'R')}


def quintile_codes(values, cutpoints) -> np.ndarray:
    """Bins 1..5, ties go to the lower bin; repeated cuts leave empty bins."""
    values, cuts = np.asarray(values, dtype=float), np.asarray(cutpoints, dtype=float)
    if len(cuts) != 4 or not np.isfinite(cuts).all() or (np.diff(cuts) < 0).any():
        raise ValueError('four finite nondecreasing cutpoints required')
    if not np.isfinite(values).all():
        raise ValueError('finite quintile values required')
    return np.searchsorted(cuts, values, side='left')+1


def heldout_quintile_grid(data: pd.DataFrame, seed: int | None = None,
                          test_frac: float | None = None, *, cfg: pv.Config | None = None) -> dict:
    """Panel C: descriptive failure rates, with every cutpoint fixed on training."""
    cfg = _config(cfg, seed=seed, test_frac=test_frac)
    train, test, split = _split(data, cfg)
    cuts = quintile_cutpoints(train)
    codes_n, codes_r = (quintile_codes(test[m], cuts[m]) for m in ('N', 'R'))
    train_n, train_r = (quintile_codes(train[m], cuts[m]) for m in ('N', 'R'))
    cells = []
    # Increasing R goes from most negative (fragile) at the bottom to robust.
    for r in range(1, 6):
        for n in range(1, 6):
            selected = (codes_n == n) & (codes_r == r)
            n_rows = int(selected.sum())
            n_failures = int(test.loc[selected, 'y'].sum())
            cells.append(dict(necessity_quintile=n, robustness_quintile=r,
                n_training_rows=int(((train_n == n) & (train_r == r)).sum()),
                n_heldout_rows=n_rows,
                n_heldout_questions=int(test.loc[selected, 'question_id'].nunique()),
                n_failures=n_failures, failure_rate=n_failures/n_rows if n_rows else None))
    return dict(cutpoints_from_train=cuts, split=split, cells=cells,
        cutpoint_method='linear quantiles over pooled training model/question rows',
        ties='lower bin; repeated cutpoints may produce empty bins',
        axes={'x': 'necessity quintile 1 (low) to 5 (high)',
              'y': 'robustness quintile 1 (low/fragile) at bottom to 5 (high/robust) at top'},
        rate_definition='observed held-out correct-to-incorrect failures / rows in cell; empty cells are null',
        n_heldout_rows=len(test), n_heldout_questions=test['question_id'].nunique())


def build_report(data: pd.DataFrame, cfg: pv.Config, preparation_info=None,
                 baseline: str = DEFAULT_BASELINE) -> dict:
    cfg = _config(cfg)
    adjusted = adjusted_failure_by_regime(data, cfg=cfg, baseline=baseline)
    grid = heldout_quintile_grid(data, cfg=cfg)
    return dict(config=asdict(cfg),
        configuration_note='Defaults: cubic B-splines with five uniform knots, C chosen from the grid by five question-grouped folds, seed 0.',
        unused_config_fields=['n_splits'],
        spline_basis={'knots': 'uniform', 'extrapolation': 'constant', 'include_bias': False},
        regularization='L2 logistic; C selected by question-grouped CV using training data only',
        preparation=preparation_info, split=adjusted['split'],
        panel_c_heldout_quintiles=grid, panel_d_adjusted_regimes=adjusted)


def write_outputs(report: dict, out: Path):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out/'report.json').write_text(dumps_strict(report)+'\n')
    (out/'split.json').write_text(dumps_strict(dict(report['split'],
        seed=report['config']['seed'], test_frac=report['config']['test_frac']))+'\n')
    pd.DataFrame(report['panel_c_heldout_quintiles']['cells']).to_csv(out/'quintile_grid.csv', index=False)
    panel = report['panel_d_adjusted_regimes']
    rows = [dict(regime=label, baseline=panel['baseline'], baseline_role=panel['baseline_role'], **row)
            for label, row in panel['regimes'].items()]
    pd.DataFrame(rows).to_csv(out/'adjusted_regimes.csv', index=False)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog='Defaults (shared with predictive_value): cubic B-splines with five uniform knots, C chosen from the grid by five question-grouped folds, seed 0.')
    parser.add_argument('--input', required=True, help='records.csv or records.parquet')
    parser.add_argument('--out', required=True, help='output directory')
    parser.add_argument('--seed', type=int, default=pv.DEFAULT_SEED, help='question split seed')
    parser.add_argument('--test-frac', type=float, default=pv.DEFAULT_TEST_FRAC, help='held-out question fraction')
    parser.add_argument('--n-knots', type=int, default=pv.DEFAULT_N_KNOTS, help='uniform spline knots')
    parser.add_argument('--degree', type=int, default=pv.DEFAULT_DEGREE, help='spline degree')
    parser.add_argument('--c-grid', type=float, nargs='+', default=list(pv.DEFAULT_C_GRID), help='inverse L2 strengths')
    parser.add_argument('--inner-folds', type=int, default=pv.DEFAULT_INNER_FOLDS, help='training grouped-CV folds')
    parser.add_argument('--baseline', choices=sorted(BASELINE_ROLES), default=DEFAULT_BASELINE,
                        help='controls: B (manuscript Panel D) or B* (reviewer-requested probability extension)')
    parser.add_argument('--n-boot', type=int, default=pv.DEFAULT_N_BOOT, help='held-out question bootstrap replicates')
    parser.add_argument('--drop-overlapping', action='store_true', help='drop rows flagged overlapping_selection before fitting (default: keep, counted in preparation)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = pv.Config(seed=args.seed, test_frac=args.test_frac, n_knots=args.n_knots,
        degree=args.degree, c_grid=tuple(args.c_grid), inner_folds=args.inner_folds,
        n_boot=args.n_boot, n_splits=0)
    data, info = pv.prepare(pv.load_records(args.input), drop_overlapping=args.drop_overlapping)
    write_outputs(build_report(data, cfg, info, args.baseline), Path(args.out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
