"""Explicitly configured tests for the paper's correctness and semantic contrasts.

The manuscript does not identify these covariance/test conventions. Callers must
select them; outputs record the selected calculation. No benchmark sampling or
result constants.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats


def question_groups(frame):
    return pd.factorize(pd.MultiIndex.from_frame(frame[['benchmark', 'question_id']]))[0]


def fit_covariance(model, frame, covariance):
    if covariance == 'question_cluster':
        groups = question_groups(frame)
        count = len(set(groups))
        if count < 2:
            raise ValueError('at least two question clusters required')
        fit = model.fit(cov_type='cluster', cov_kwds={'groups': groups}, use_t=True)
        return fit, count-1
    if covariance == 'HC1':
        fit = model.fit(cov_type='HC1', use_t=True)
    elif covariance == 'nonrobust':
        fit = model.fit(use_t=True)
    else:
        raise ValueError('choose question_cluster, HC1, or nonrobust covariance')
    return fit, float(fit.df_resid)


def _coefficient(fit, name, df):
    value, se = float(fit.params[name]), float(fit.bse[name])
    if not math.isfinite(se) or se <= 0 or df <= 0:
        raise ValueError('positive finite coefficient SE and reference df required')
    critical = stats.t.ppf(.975, df)
    return dict(coefficient=value, se=se, t=value/se, reference_df=df,
                p_two_sided=float(2*stats.t.sf(abs(value/se), df)),
                ci95=[value-critical*se, value+critical*se])


def correctness_report(frame, *, covariance, size_transform):
    """Raw R means and JS ~ correctness + size + dataset + family controls."""
    import statsmodels.formula.api as smf
    if size_transform not in ('log', 'linear'):
        raise ValueError('size_transform must explicitly be log or linear')
    columns = ['benchmark','question_id','family','model','scale_b','robustness','correct_intact']
    data = frame.dropna(subset=columns).copy()
    if data.duplicated(['model','benchmark','question_id']).any():
        raise ValueError('duplicate model/item rows; keep one outcome per original item')
    if not np.isfinite(data[['scale_b','robustness']].to_numpy()).all() or (data.scale_b <= 0).any():
        raise ValueError('finite positive scale and finite robustness required')
    if not data.correct_intact.isin([0,1]).all() or data.correct_intact.nunique()!=2:
        raise ValueError('both binary correctness groups required')
    if ((data.robustness > 1e-10) | (data.robustness < -math.log(2)-1e-10)).any():
        raise ValueError('raw negative-JS robustness in nats required')
    data['correct_intact'] = data.correct_intact.astype(int)
    data['js'] = -data.robustness
    data['size_control'] = np.log(data.scale_b) if size_transform=='log' else data.scale_b
    means = data.groupby('correct_intact').robustness.agg(['mean','count']).reset_index().to_dict('records')
    results = {}
    for name, formula in [('unadjusted','js ~ correct_intact'),
                          ('adjusted','js ~ correct_intact + size_control + C(benchmark) + C(family)')]:
        model = smf.ols(formula,data)
        if np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
            raise ValueError(f'{name} correctness design is rank deficient')
        fit, df = fit_covariance(model,data,covariance)
        results[name] = dict(formula=formula, **_coefficient(fit,'correct_intact',df))
    return dict(n_rows=len(data),n_excluded_missing=len(frame)-len(data),
        n_questions=len(set(question_groups(data))),covariance=covariance,size_transform=size_transform,
        raw_robustness_means=means, **results,
        coefficient_direction='JS(correct) minus JS(incorrect); negative means greater stability for correct answers',
        test_reference='two-sided t; question clusters use G-1 df, otherwise residual df')


def semantic_paired_test(items, *, method):
    """Test mean matched robustness(paraphrase)-robustness(breaking) against zero."""
    import statsmodels.formula.api as smf
    if method != 'question_cluster_t':
        raise ValueError('supported explicit semantic test: question_cluster_t')
    data = pd.DataFrame(items)
    column = 'paraphrase_minus_breaking_robustness'
    if data.empty or not np.isfinite(data[column]).all():
        raise ValueError('finite paired semantic contrasts required')
    fit, df = fit_covariance(smf.ols(f'{column} ~ 1',data),data,'question_cluster')
    return dict(method=method,n_model_items=len(data),n_question_clusters=len(set(question_groups(data))),
                null='mean matched robustness contrast equals zero',
                **_coefficient(fit,'Intercept',df))


def slack_paired_test(pairs, *, method):
    """Correct-choice minus fixed-distractor bound slack, paired within probes."""
    import statsmodels.formula.api as smf
    if method != 'question_cluster_t':
        raise ValueError('supported explicit slack test: question_cluster_t')
    frame=pd.DataFrame(pairs)
    keys=['model','benchmark','question_id']
    if frame.empty or not set(keys+['scope','draw','event','slack']) <= set(frame.columns):
        raise ValueError('no paired MC events with complete slack metadata')
    frame=frame.loc[frame['scope']=='multiple_choice_answer_events']
    if frame.empty:
        raise ValueError('no paired MC events')
    if frame.duplicated(keys+['draw','event']).any():
        raise ValueError('duplicate probe/event slack rows')
    wide=frame.pivot(index=keys+['draw'],columns='event',values='slack')
    events=['correct_choice','intact_max_distractor']
    if any(e not in wide for e in events) or wide[events].isna().any().any():
        raise ValueError('paired correct-choice and explicitly selected distractor slacks required')
    wide['difference']=wide.correct_choice-wide.intact_max_distractor
    data=wide.reset_index().groupby(keys,as_index=False).difference.mean()
    fit,df=fit_covariance(smf.ols('difference ~ 1',data),data,'question_cluster')
    return dict(method=method,n_probe_pairs=len(wide),n_model_items=len(data),
        n_question_clusters=len(set(question_groups(data))),
        contrast='correct-choice slack minus intact-max-distractor slack; probes averaged within model/item',
        null='mean paired slack contrast equals zero',**_coefficient(fit,'Intercept',df))
