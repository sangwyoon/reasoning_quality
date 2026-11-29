"""Paper Appendix B.2 and D.7 inference on observed item records.

Required: family, benchmark, subtask, question_id, scale_b, necessity, robustness.
Confidence adjustment additionally needs logp_gold_q and log_trace_len.
No reported coefficients are embedded. All outputs are fitted from the input.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from analysis.table4 import load_records


def subtask_means(frame, outcome, min_valid=5):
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
            'df': float(df)}


def mixed_fit(cells, outcome, endpoint_df=None):
    import statsmodels.formula.api as smf
    if cells['scale_b'].nunique() < 3:
        raise ValueError('quadratic fit requires at least three scales')
    failures = []
    fit = None
    for specification in ('dataset_and_subtask', 'subtask_only'):
        try:
            if specification == 'dataset_and_subtask':
                model = smf.mixedlm('value ~ s + s2', cells,
                    groups=np.ones(len(cells)), re_formula='0',
                    vc_formula={'dataset': '0 + C(benchmark)', 'subtask': '0 + C(subtask_id)'})
            else:
                model = smf.mixedlm('value ~ s + s2', cells, groups=cells['subtask_id'])
            with warnings.catch_warnings(record=True) as caught:
                candidate = model.fit(reml=True, method='lbfgs', disp=False)
            covariance = candidate.cov_params().loc[['s', 's2'], ['s', 's2']].to_numpy()
            if not candidate.converged or not np.isfinite(covariance).all():
                raise ValueError('nonconvergence or nonfinite fixed-effect covariance')
            fit = candidate
            fit_warnings = [str(w.message) for w in caught]
            break
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append({'specification': specification, 'error': str(exc)})
    if fit is None:
        return {'error': 'both mixed models failed', 'attempts': failures}
    b = fit.fe_params
    se = float(fit.bse['s2'])
    signed = (-1 if outcome == 'necessity' else 1) * float(b['s2']) / se
    result = {'specification': specification, 'reml': True, 'optimizer': 'lbfgs',
        'n_cells': len(cells), 'beta0': float(b['Intercept']), 'beta1': float(b['s']),
        'beta2': float(b['s2']), 'se_beta2': se,
        'p_two_sided_normal': float(2 * stats.norm.sf(abs(signed))),
        'p_directional_normal': float(stats.norm.sf(signed)),
        'warnings': fit_warnings, 'fallback_attempts': failures}
    # The manuscript does not specify the endpoint t degrees of freedom.
    # Do not silently label an arbitrary approximation as the reported test.
    if endpoint_df is not None:
        result['endpoint_test'] = endpoint_test(b[['s', 's2']].to_numpy(), covariance,
            cells['s'].min(), cells['s'].max(), outcome, endpoint_df)
    else:
        result['endpoint_test'] = {'status': 'requires --endpoint-df (not specified in paper)'}
    return result


def confidence_fit(frame, outcome, spline_df):
    """Item fixed effects by within transformation, with question-cluster covariance."""
    import statsmodels.api as sm
    from patsy import dmatrix
    columns = ['benchmark', 'question_id', 'scale_b', outcome, 'logp_gold_q', 'log_trace_len']
    data = frame.dropna(subset=columns).copy()
    sizes = set(frame['scale_b'].unique())
    data['_item'] = data['benchmark'].astype(str) + '/' + data['question_id'].astype(str)
    complete = data.groupby('_item')['scale_b'].agg(lambda s: set(s) == sizes)
    data = data[data['_item'].isin(complete[complete].index)].reset_index(drop=True)
    if data.empty:
        raise ValueError('no common items across all family scales')
    data['s'] = np.log(data['scale_b'])
    data['s2'] = data['s'] ** 2
    design = dmatrix(f's + s2 + log_trace_len + bs(logp_gold_q, df={spline_df}, degree=3)',
                     data, return_type='dataframe')
    design = design - design.groupby(data['_item']).transform('mean')
    design = design.loc[:, design.abs().max() > 1e-12]
    y = data[outcome] - data.groupby('_item')[outcome].transform('mean')
    n_items = data['_item'].nunique()
    rank = int(np.linalg.matrix_rank(design.to_numpy()))
    residual_df = len(data) - n_items - rank
    if n_items < 2 or residual_df <= 0:
        raise ValueError('insufficient item clusters or residual degrees of freedom')
    fit = sm.OLS(y, design).fit(cov_type='cluster',
        cov_kwds={'groups': data['_item'], 'use_correction': False})
    # Count the absorbed item intercepts in the finite-sample correction.
    # This equals explicit item dummies with the same cluster covariance.
    correction = n_items/(n_items-1) * (len(data)-1)/residual_df
    se = float(np.sqrt(fit.cov_params().loc['s2','s2'] * correction))
    coefficient = float(fit.params['s2'])
    interval = [float(coefficient - stats.norm.ppf(.975)*se), float(coefficient + stats.norm.ppf(.975)*se)]
    return {'n_rows': len(data), 'n_items': data['_item'].nunique(),
            'spline_df': spline_df, 'beta2': coefficient, 'se_beta2': se,
            'ci95': interval, 'p': float(2*stats.norm.sf(abs(coefficient/se))),
            'covariance': 'question clustered', 'item_effects': 'within transformation',
            'finite_sample_correction': float(correction), 'absorbed_intercepts': n_items,
            'residual_df': int(residual_df), 'interval_reference': 'normal',
            'correction_convention': 'G/(G-1)*(n-1)/(n-item_intercepts-within_design_rank)'}


def build_report(frame, endpoint_df=None, spline_df=None, outcomes=('necessity','robustness'),
                 correctness_covariance=None, correctness_size=None):
    if (frame['scale_b'] <= 0).any():
        raise ValueError('scale_b must be positive')
    variants = {'full': frame}
    if 'leakage' in frame:
        variants['leakage_excluded'] = frame.loc[frame['leakage'].eq(False)]
    if 'correct_intact' in frame:
        variants['correct_positive'] = frame.loc[frame['correct_intact'].eq(1) & (frame['necessity'] > 0)]
    variants['positive'] = frame.loc[frame['necessity'] > 0]
    rows = []
    for subset, data in variants.items():
        for outcome in outcomes:
            cells = subtask_means(data, outcome)
            for family, group in cells.groupby('family'):
                for benchmark, part in [('pooled', group), *list(group.groupby('benchmark'))]:
                    try:
                        result = mixed_fit(part, outcome, endpoint_df)
                    except ValueError as exc:
                        result = {'error': str(exc)}
                    rows.append(dict(subset=subset, family=family, benchmark=benchmark,
                                     outcome=outcome, **result))
    adjusted = []
    if spline_df is not None:
        for family, group in frame.groupby('family'):
            for benchmark, part in [('pooled', group), *list(group.groupby('benchmark'))]:
                for outcome in outcomes:
                    try:
                        result = confidence_fit(part, outcome, spline_df)
                    except (ValueError, KeyError) as exc:
                        result = {'error': str(exc)}
                    adjusted.append(dict(family=family, benchmark=benchmark, outcome=outcome, **result))
    correctness = {'status':'select --correctness-covariance and --correctness-size to run the unspecified test convention'}
    if correctness_covariance is not None:
        from analysis.statistical_contrasts import correctness_report
        correctness = correctness_report(frame,covariance=correctness_covariance,size_transform=correctness_size)
    return {'mixed_effects': rows, 'confidence_adjustment': adjusted, 'correctness':correctness,
            'config': {'min_valid': 5, 'endpoint_df': endpoint_df, 'spline_df': spline_df}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--endpoint-df', type=float)
    p.add_argument('--spline-df', type=int)
    p.add_argument('--outcomes',nargs='+',choices=('necessity','robustness'),default=['necessity','robustness'])
    p.add_argument('--correctness-covariance',choices=('question_cluster','HC1','nonrobust'))
    p.add_argument('--correctness-size',choices=('log','linear'))
    a = p.parse_args(argv)
    if a.endpoint_df is not None and a.endpoint_df <= 0:
        p.error('--endpoint-df must be positive')
    if a.spline_df is not None and a.spline_df < 3:
        p.error('--spline-df must be at least 3')
    if bool(a.correctness_covariance) != bool(a.correctness_size):
        p.error('select both --correctness-covariance and --correctness-size')
    result = build_report(load_records(a.input), a.endpoint_df, a.spline_df, a.outcomes,
                          a.correctness_covariance, a.correctness_size)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'inference.json').write_text(json.dumps(result, indent=2))
    pd.DataFrame(result['mixed_effects']).to_csv(out / 'mixed_effects.csv', index=False)
    pd.DataFrame(result['confidence_adjustment']).to_csv(out / 'confidence_adjustment.csv', index=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
