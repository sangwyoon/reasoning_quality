"""Paper Appendix B.2 and D.7 inference on observed item records.

Required: family, benchmark, subtask, question_id, scale_b, necessity, robustness.
Confidence adjustment additionally needs logp_gold_q and log_trace_len.
No reported coefficients are embedded. All outputs are fitted from the input.

Protocol settings and explicit implementation choices (recorded in output config):
* Endpoint slope tests use one-sided t statistics as stated in Appendix B.2.
  Their degrees of freedom are not specified, so ``--endpoint-df`` is required
  to run them. An explicitly requested infinite-df normal approximation is
  labelled as a sensitivity convention, not the manuscript's default test.
* ``DEFAULT_SPLINE_DF`` = 4: cubic B-spline of the gold-answer question-only
  log-probability with one interior knot, in the confidence/difficulty control.
  The control runs by default when ``logp_gold_q`` and ``log_trace_len`` are
  present (``--skip-confidence-adjustment`` turns it off).
* ``DEFAULT_MIN_VALID`` = 5 questions per (subtask, scale) cell, as in Appendix B.2.
* ``--complete-coverage`` (off by default) is a sensitivity refit of the quadratic models
  of the full sample on rows whose ``complete_coverage`` is True (all valid labels
  observed / every gold position in the returned top-k). Rows with False or unknown
  (empty) coverage are excluded and counted.
The control's standard error is question-clustered with the LSDV
finite-sample correction (see ``se_convention`` in the output).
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
from analysis.table4 import load_records

DEFAULT_ENDPOINT_DF = None
DEFAULT_SPLINE_DF = 4
DEFAULT_MIN_VALID = 5
SE_CONVENTION = ('question-clustered sandwich covariance (CR1-style) with item fixed effects '
                 'absorbed by the within transformation (LSDV-equivalent): the finite-sample '
                 'correction G/(G-1)*(n-1)/(n-G-k) counts the G absorbed item intercepts, as '
                 'explicit item dummies would; the normal reference is used for the interval')


FINITE_COLUMNS = ('necessity', 'robustness', 'logp_gold_q', 'log_trace_len')


def _require_finite(frame, columns=FINITE_COLUMNS):
    """Reject inf in the outcome and control columns (NaN means missing)."""
    for column in columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors='coerce').to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f'{column} must be finite (inf found); NaN means missing')


def _df_fields(df):
    if df is None:
        return {'df': None, 'reference': 'not_run'}
    infinite = not np.isfinite(df)
    return {'df': None if infinite else float(df), 'reference': 'normal' if infinite else 't'}


def subtask_means(frame, outcome, min_valid=DEFAULT_MIN_VALID):
    keys = ['family', 'benchmark', 'subtask', 'scale_b']
    data = frame.dropna(subset=keys + ['question_id', outcome]).copy()
    data['subtask'] = data['subtask'].astype(str)
    # Each question contributes once even if the input contains repeated edits.
    items = data.groupby(keys + ['question_id'])[outcome].mean().reset_index()
    cells = items.groupby(keys)[outcome].agg(['mean', 'count']).reset_index()
    cells = cells.loc[cells['count'] >= min_valid].rename(columns={'mean': 'value'})
    cells['s'] = np.log(cells['scale_b'])
    cells['s2'] = cells['s'] ** 2
    cells['subtask_id'] = cells['benchmark'].astype(str) + '/' + cells['subtask']
    return cells


def endpoint_test(beta, covariance, lo, hi, outcome, df):
    """Intersection-union one-sided endpoint slope t tests; explicit df recorded."""
    expected = (1, -1) if outcome == 'necessity' else (-1, 1)
    rows = []
    for s, direction in zip((lo, hi), expected):
        gradient = np.array([1., 2 * s])
        slope = float(gradient @ beta)
        se = float(np.sqrt(max(0., gradient @ covariance @ gradient)))
        if se <= 0:
            raise ValueError('endpoint slope has nonpositive standard error')
        statistic = direction * slope / se
        rows.append(dict(s=float(s), slope=slope, se=se, t=float(statistic),
                         p_one_sided=float(stats.t.sf(statistic, df))))
    return {'endpoints': rows, 'p_intersection_union': max(r['p_one_sided'] for r in rows),
            **_df_fields(df)}


N_FIXED_EFFECTS = 3  # intercept, s, s2


def mixed_fit(cells, outcome, endpoint_df=DEFAULT_ENDPOINT_DF):
    import statsmodels.formula.api as smf
    if cells['scale_b'].nunique() < 3:
        raise ValueError('quadratic fit requires at least three scales')
    failures = []
    fit = None
    # A single dataset level has no dataset variance to estimate (spurious boundary fits).
    specifications = (('dataset_and_subtask', 'subtask_only') if cells['benchmark'].nunique() > 1
                      else ('subtask_only',))
    for specification in specifications:
        try:
            if specification == 'dataset_and_subtask':
                model = smf.mixedlm('value ~ s + s2', cells,
                    groups=np.ones(len(cells)), re_formula='0',
                    vc_formula={'dataset': '0 + C(benchmark)', 'subtask': '0 + C(subtask_id)'})
            else:
                model = smf.mixedlm('value ~ s + s2', cells, groups=cells['subtask_id'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                candidate = model.fit(reml=True, method='lbfgs', disp=False)
            covariance = candidate.cov_params().loc[['s', 's2'], ['s', 's2']].to_numpy()
            if not candidate.converged or not np.isfinite(covariance).all():
                raise ValueError('nonconvergence or nonfinite fixed-effect covariance')
            fit = candidate
            fit_warnings = [str(w.message) for w in caught]
            break
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append({'specification': specification, 'error': str(exc)})
    n_subtasks = int(cells['subtask_id'].nunique())
    residual_df = len(cells) - N_FIXED_EFFECTS
    counts = {'n_subtasks': n_subtasks, 'residual_df': residual_df}
    if fit is None:
        message = ('both mixed models failed' if len(failures) > 1 else
                   f"mixed model failed ({failures[0]['specification']} was the only specification tried)")
        return {'error': message, 'attempts': failures, **counts}
    b = fit.fe_params
    se = float(fit.bse['s2'])
    signed = (-1 if outcome == 'necessity' else 1) * float(b['s2']) / se
    b1, b2 = float(b['s']), float(b['s2'])
    turning = float(np.exp(-b1 / (2 * b2))) if b2 != 0 else None
    interior = (None if turning is None
                else bool(cells['s'].min() < -b1 / (2 * b2) < cells['s'].max()))
    result = {'specification': specification, 'reml': True,
        'turning_point_from_mixed_coefficients': turning,
        'turning_point_interior_from_mixed_coefficients': interior,
        'turning_point_note': 'exp(-beta1/(2 beta2)) in scale_b units from mixed-model coefficients; '
                              'interior = inside the observed scale range; scale_fits reports its own OLS turning points', 'optimizer': 'lbfgs',
        'n_cells': len(cells), 'beta0': float(b['Intercept']), 'beta1': float(b['s']),
        'beta2': float(b['s2']), 'se_beta2': se,
        'p_two_sided_normal': float(2 * stats.norm.sf(abs(signed))),
        'p_directional_normal': float(stats.norm.sf(signed)),
        'warnings': fit_warnings, 'fallback_attempts': failures, **counts,
        'degenerate_random_effect': n_subtasks < 2}
    # One subtask leaves no between-subtask variance to estimate: s and s2 are then OLS estimates
    # on the n_cells cells, for which the normal reference is anti-conservative.
    if result['degenerate_random_effect']:
        has_df = residual_df > 0
        result['p_two_sided_t'] = float(2 * stats.t.sf(abs(signed), residual_df)) if has_df else None
        result['p_directional_t'] = float(stats.t.sf(signed, residual_df)) if has_df else None
    # Appendix B.2 specifies t statistics but leaves their df unspecified.
    if endpoint_df is not None:
        # A degenerate endpoint standard error must not discard the fitted beta2/se.
        try:
            result['endpoint_test'] = endpoint_test(b[['s', 's2']].to_numpy(), covariance,
                cells['s'].min(), cells['s'].max(), outcome, endpoint_df)
        except ValueError as exc:
            result['endpoint_test'] = {'error': str(exc), **_df_fields(endpoint_df)}
    else:
        result['endpoint_test'] = {'status': 'requires --endpoint-df: t reference df not specified in paper'}
    return result


def _complete_items(frame, outcome, required_scales=None):
    """Items observed at every required scale, plus the disclosure fields for the row.

    The required grid is fixed before missing outcomes/controls are removed, so a
    missing entire scale cannot redefine which questions are complete. Benchmarks
    with no complete item are excluded from the fit; the disclosure names them.
    """
    columns = ['benchmark', 'question_id', 'scale_b', outcome, 'logp_gold_q', 'log_trace_len']
    data = frame.dropna(subset=columns).copy()
    sizes = set(frame['scale_b'].dropna()) if required_scales is None else set(required_scales)
    data['_item'] = data['benchmark'].astype(str) + '/' + data['question_id'].astype(str)
    observed = data.groupby(data['benchmark'].astype(str))['scale_b'].agg(set)
    complete = data.groupby('_item')['scale_b'].agg(lambda values: set(values) == sizes)
    data = data[data['_item'].isin(complete[complete].index)].reset_index(drop=True)
    seen = sorted(frame['benchmark'].astype(str).unique())
    included = sorted(data['benchmark'].astype(str).unique())
    excluded = []
    for benchmark in seen:
        if benchmark in included:
            continue
        have = observed.get(benchmark, set())
        reason = ('no non-missing rows for this outcome and controls' if not have else
                  f'no item observed at every required scale; scales with data '
                  f'{sorted(float(v) for v in have)}, missing '
                  f'{sorted(float(v) for v in sizes - have)}')
        excluded.append({'benchmark': benchmark, 'reason': reason})
    n_total = int((frame['benchmark'].astype(str) + '/' + frame['question_id'].astype(str)).nunique())
    n_used = int(data['_item'].nunique())
    disclosure = {'required_scales': sorted(float(v) for v in sizes),
                  'benchmarks_included': included, 'benchmarks_excluded': excluded,
                  'n_items_total': n_total, 'n_items_dropped_incomplete': n_total - n_used}
    if excluded:
        disclosure['note'] = ('benchmarks excluded from this row (not observed at every '
                              'required family scale): ' + ', '.join(e['benchmark'] for e in excluded)
                              + '; the row describes only the included benchmarks')
    return data, disclosure


def confidence_fit(frame, outcome, spline_df=DEFAULT_SPLINE_DF, *, required_scales=None):
    """Item fixed effects by within transformation, with question-cluster covariance."""
    import statsmodels.api as sm
    from patsy import dmatrix
    _require_finite(frame, (outcome, 'logp_gold_q', 'log_trace_len'))
    data, disclosure = _complete_items(frame, outcome, required_scales)
    if data.duplicated(['_item', 'scale_b']).any():
        raise ValueError('duplicate (item, scale) rows: each question may appear once per scale')
    if data.empty:
        raise ValueError('no common items across all family scales')
    data['s'] = np.log(data['scale_b'])
    data['s2'] = data['s'] ** 2
    design = dmatrix(f's + s2 + log_trace_len + bs(logp_gold_q, df={spline_df}, degree=3)',
                     data, return_type='dataframe')
    design = design - design.groupby(data['_item']).transform('mean')
    design = design.loc[:, design.abs().max() > 1e-12]
    design_rank = int(np.linalg.matrix_rank(design.to_numpy()))
    if design_rank < design.shape[1]:
        raise ValueError(f'rank-deficient within design: rank {design_rank} < '
                         f'{design.shape[1]} columns')
    y = data[outcome] - data.groupby('_item')[outcome].transform('mean')
    n_items = data['_item'].nunique()
    residual_df = len(data) - n_items - design_rank
    if n_items < 2 or residual_df <= 0:
        raise ValueError('insufficient item clusters or residual degrees of freedom')
    fit = sm.OLS(y, design).fit(cov_type='cluster',
        cov_kwds={'groups': data['_item'], 'use_correction': False})
    # Count the absorbed item intercepts in the finite-sample correction.
    # This equals explicit item dummies with the same cluster covariance.
    correction = n_items/(n_items-1) * (len(data)-1)/residual_df
    base_variance = fit.cov_params().loc['s2','s2']
    se = float(np.sqrt(base_variance * correction))
    # Alternative: item intercepts nested in the clusters are not counted (n-k).
    nested_correction = n_items/(n_items-1) * (len(data)-1)/(len(data)-design_rank)
    se_nested = float(np.sqrt(base_variance * nested_correction))
    coefficient = float(fit.params['s2'])
    if not (np.isfinite(coefficient) and np.isfinite(se)):
        raise ValueError(f'non-finite s2 coefficient or standard error '
                         f'(coefficient={coefficient}, se={se})')
    interval = [float(coefficient - stats.norm.ppf(.975)*se), float(coefficient + stats.norm.ppf(.975)*se)]
    return {'n_rows': len(data), 'n_items': data['_item'].nunique(),
            'spline_df': spline_df, 'beta2': coefficient, 'se_beta2': se,
            'ci95': interval, 'p': float(2*stats.norm.sf(abs(coefficient/se))),
            'covariance': 'question clustered', 'item_effects': 'within transformation',
            'finite_sample_correction': float(correction), 'absorbed_intercepts': n_items,
            'residual_df': int(residual_df), 'interval_reference': 'normal',
            'correction_convention': 'G/(G-1)*(n-1)/(n-item_intercepts-within_design_rank)',
            'se_convention': SE_CONVENTION, 'se_nested_convention': se_nested,
            'nested_correction_convention': 'G/(G-1)*(n-1)/(n-within_design_rank)',
            'design_columns': int(design.shape[1]),
            'design_rank': design_rank, **disclosure}


COVERAGE_VALUES = {'true': True, '1': True, '1.0': True, 'false': False, '0': False, '0.0': False}
MIXED_COEFFICIENTS = ('beta0', 'beta1', 'beta2')


def _coverage_flags(frame):
    """complete_coverage as True / False / None (unknown)."""
    if 'complete_coverage' not in frame:
        raise ValueError('the complete-coverage refit needs a complete_coverage column; '
                         're-assemble the input table (coverage is never assumed)')
    def parse(value):
        if pd.isna(value):
            return None
        text = str(value).strip().lower()
        if text not in COVERAGE_VALUES:
            raise ValueError(f'complete_coverage must be True, False or empty, got {value!r}')
        return COVERAGE_VALUES[text]
    return frame['complete_coverage'].astype(object).map(parse)


def _compare(key, full, part, names, size_key):
    """Full-sample and complete-coverage coefficients side by side with their absolute change."""
    row = dict(key)
    for name in names:
        before, after = full.get(name), part.get(name)
        row.update({f'full_{name}': before, f'complete_{name}': after,
                    f'abs_change_{name}': (None if before is None or after is None
                                           else abs(after - before))})
    row.update({f'full_{size_key}': full.get(size_key), f'complete_{size_key}': part.get(size_key),
                'full_error': full.get('error'), 'complete_error': part.get('error')})
    return row


def coverage_sensitivity(frame, mixed_rows, adjusted_rows, *, min_valid, endpoint_df, spline_df):
    """Refit the full-sample quadratic models on complete-coverage rows only."""
    flags = _coverage_flags(frame)
    complete = frame.loc[flags.map(lambda v: v is True)]
    counts = {'n_rows': len(frame), 'n_complete': len(complete),
              'n_incomplete': int(flags.map(lambda v: v is False).sum()),
              'n_unknown': int(flags.map(lambda v: v is None).sum())}

    def part_of(data, family, benchmark):
        group = data.loc[data['family'] == family]
        return group if benchmark == 'pooled' else group.loc[group['benchmark'] == benchmark]

    mixed, cells_by_outcome = [], {}
    for full in mixed_rows:
        if full['subset'] != 'full':
            continue
        outcome = full['outcome']
        if outcome not in cells_by_outcome:
            cells_by_outcome[outcome] = subtask_means(complete, outcome, min_valid)
        cells = part_of(cells_by_outcome[outcome], full['family'], full['benchmark'])
        try:
            part = (mixed_fit(cells, outcome, endpoint_df) if len(cells)
                    else {'error': 'no cells with enough complete-coverage questions'})
        except ValueError as exc:
            part = {'error': str(exc)}
        key = {k: full[k] for k in ('family', 'benchmark', 'outcome')}
        mixed.append(_compare(key, full, part, MIXED_COEFFICIENTS, 'n_cells'))
    adjusted = []
    for full in adjusted_rows:
        family, benchmark, outcome = full['family'], full['benchmark'], full['outcome']
        try:
            part = confidence_fit(part_of(complete, family, benchmark), outcome, spline_df,
                required_scales=set(frame.loc[frame['family'] == family, 'scale_b'].dropna()))
        except (ValueError, KeyError) as exc:
            part = {'error': str(exc)}
        key = {k: full[k] for k in ('family', 'benchmark', 'outcome')}
        adjusted.append(_compare(key, full, part, ('beta2',), 'n_rows'))
    return {'counts': counts, 'mixed_effects': mixed, 'confidence_adjustment': adjusted,
            'definition': 'full = all rows (including unknown coverage); complete = rows with '
                          'complete_coverage True; incomplete and unknown rows are excluded'}


def build_report(frame, endpoint_df=DEFAULT_ENDPOINT_DF, spline_df=DEFAULT_SPLINE_DF,
                 outcomes=('necessity','robustness'), correctness_covariance=None,
                 correctness_size=None, min_valid=DEFAULT_MIN_VALID, complete_coverage=False):
    if (frame['scale_b'] <= 0).any():
        raise ValueError('scale_b must be positive')
    _require_finite(frame)
    variants = {'full': frame}
    if 'leakage' in frame:
        variants['leakage_excluded'] = frame.loc[frame['leakage'].eq(False)]
    if 'correct_intact' in frame:
        variants['correct_positive'] = frame.loc[frame['correct_intact'].eq(1) & (frame['necessity'] > 0)]
    variants['positive'] = frame.loc[frame['necessity'] > 0]
    rows = []
    for subset, data in variants.items():
        for outcome in outcomes:
            cells = subtask_means(data, outcome, min_valid)
            for family, group in cells.groupby('family'):
                for benchmark, part in [('pooled', group), *list(group.groupby('benchmark'))]:
                    try:
                        result = mixed_fit(part, outcome, endpoint_df)
                    except ValueError as exc:
                        result = {'error': str(exc)}
                    rows.append(dict(subset=subset, family=family, benchmark=benchmark,
                                     outcome=outcome, **result))
    adjusted = []
    needed = {'logp_gold_q', 'log_trace_len'}
    adjustment_status = 'skipped: spline_df=None'
    if spline_df is not None and not needed <= set(frame.columns):
        adjustment_status = f'skipped: missing columns {sorted(needed - set(frame.columns))}'
    elif spline_df is not None:
        adjustment_status = 'run'
        for family, group in frame.groupby('family'):
            for benchmark, part in [('pooled', group), *list(group.groupby('benchmark'))]:
                for outcome in outcomes:
                    try:
                        result = confidence_fit(part, outcome, spline_df,
                                                required_scales=set(group['scale_b'].dropna()))
                    except (ValueError, KeyError) as exc:
                        result = {'error': str(exc)}
                        if outcome in part:
                            result.update(_complete_items(part, outcome, set(group['scale_b'].dropna()))[1])
                    adjusted.append(dict(family=family, benchmark=benchmark, outcome=outcome, **result))
    correctness = {'status':'select --correctness-covariance and --correctness-size to run the unspecified test convention'}
    if correctness_covariance is not None:
        from analysis.statistical_contrasts import correctness_report
        correctness = correctness_report(frame,covariance=correctness_covariance,size_transform=correctness_size)
    sensitivity = {}
    if complete_coverage:
        sensitivity['complete_coverage_sensitivity'] = coverage_sensitivity(
            frame, rows, adjusted, min_valid=min_valid, endpoint_df=endpoint_df, spline_df=spline_df)
    return {**sensitivity, 'mixed_effects': rows, 'confidence_adjustment': adjusted, 'correctness':correctness,
            'config': {'min_valid': min_valid,
                       # leakage_excluded keeps audited non-leaking rows only; unaudited rows drop too.
                       'n_unaudited_excluded': (int(frame['leakage'].isna().sum())
                                                if 'leakage' in frame else None),
                       'endpoint_df': _df_fields(endpoint_df)['df'],
                       'endpoint_df_reference': _df_fields(endpoint_df)['reference'],
                       'endpoint_df_default': 'not run until t reference df is supplied',
                       'spline_df': spline_df, 'spline_df_default': DEFAULT_SPLINE_DF,
                       'confidence_adjustment_status': adjustment_status,
                       'se_convention': SE_CONVENTION,
                       'mixed_model_outcomes': 'raw, untruncated necessity/robustness '
                           '(no 1st/99th percentile truncation, no min-max normalization)'}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--endpoint-df', type=float, default=DEFAULT_ENDPOINT_DF,
                   help='endpoint t df; required to run endpoint tests; inf explicitly requests a normal sensitivity')
    p.add_argument('--spline-df', type=int, default=DEFAULT_SPLINE_DF,
                   help='df of the gold-logprob spline in the confidence control (chosen default)')
    p.add_argument('--skip-confidence-adjustment', action='store_true')
    p.add_argument('--min-valid', type=int, default=DEFAULT_MIN_VALID,
                   help='minimum questions per (subtask, scale) cell')
    p.add_argument('--outcomes',nargs='+',choices=('necessity','robustness'),default=['necessity','robustness'])
    p.add_argument('--correctness-covariance',choices=('question_cluster','HC1','nonrobust'))
    p.add_argument('--correctness-size',choices=('log','linear'))
    p.add_argument('--complete-coverage', action='store_true',
                   help='also refit the quadratic models on rows with complete_coverage True')
    a = p.parse_args(argv)
    if a.endpoint_df is not None and not a.endpoint_df > 0:  # also rejects nan
        p.error('--endpoint-df must be positive (nan and -inf are rejected; inf = normal)')
    if a.spline_df is not None and a.spline_df < 3:
        p.error('--spline-df must be at least 3')
    if bool(a.correctness_covariance) != bool(a.correctness_size):
        p.error('select both --correctness-covariance and --correctness-size')
    if a.min_valid < 1:
        p.error('--min-valid must be at least 1')
    result = build_report(load_records(a.input), a.endpoint_df,
                          None if a.skip_confidence_adjustment else a.spline_df, a.outcomes,
                          a.correctness_covariance, a.correctness_size, a.min_valid,
                          a.complete_coverage)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'inference.json').write_text(dumps_strict(result))
    pd.DataFrame(result['mixed_effects']).to_csv(out / 'mixed_effects.csv', index=False)
    pd.DataFrame(result['confidence_adjustment']).to_csv(out / 'confidence_adjustment.csv', index=False)
    if a.complete_coverage:
        sensitivity = result['complete_coverage_sensitivity']
        pd.DataFrame([dict(model=name, **row) for name in ('mixed_effects', 'confidence_adjustment')
                      for row in sensitivity[name]]).to_csv(out / 'coverage_sensitivity.csv', index=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
