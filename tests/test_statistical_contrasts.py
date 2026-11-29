import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from analysis.statistical_contrasts import correctness_report, semantic_paired_test
from analysis.single_crossing import evaluate_curve, crossings


def test_correctness_regression_matches_explicit_fit_with_js_sign():
    rng=np.random.default_rng(12)
    rows=[]
    for q in range(30):
        for m in range(3):
            correct=int(rng.random()<.6)
            js=.08-.01*correct+.003*m+rng.normal(0,.002)
            rows.append(dict(question_id=f'q{q}',benchmark=f'b{q%2}',family=f'f{m%2}',
                model=f'm{m}',scale_b=float(2**m),correct_intact=correct,robustness=-js))
    frame=pd.DataFrame(rows)
    result=correctness_report(frame,covariance='HC1',size_transform='log')
    direct=smf.ols('js ~ correct_intact + size_control + C(benchmark) + C(family)',
        frame.assign(js=-frame.robustness,size_control=np.log(frame.scale_b))).fit(cov_type='HC1',use_t=True)
    assert result['adjusted']['coefficient']==pytest.approx(direct.params['correct_intact'])
    assert result['adjusted']['p_two_sided']==pytest.approx(direct.pvalues['correct_intact'])
    assert result['adjusted']['coefficient']<0


def test_semantic_test_pairs_items_and_clusters_all_models_of_question():
    rows=[dict(model=f'm{m}',benchmark='b',question_id=f'q{q}',
          paraphrase_minus_breaking_robustness=.01+q*.001+m*.0001)
          for q in range(8) for m in range(3)]
    result=semantic_paired_test(rows,method='question_cluster_t')
    assert result['n_model_items']==24 and result['n_question_clusters']==8
    assert result['reference_df']==7
    assert result['coefficient']==pytest.approx(np.mean([r['paraphrase_minus_breaking_robustness'] for r in rows]))
    with pytest.raises(ValueError,match='two question'):
        semantic_paired_test(rows[:3],method='question_cluster_t')


def analytic_curve():
    m=np.linspace(.05,3,300)
    return pd.DataFrame(dict(capability=m,ell=m/(1+m),sigma=m/(2+m),r=m/(1+m),u=m/(3+m),
        ell_prime=1/(1+m)**2,sigma_prime=2/(2+m)**2,r_prime=1/(1+m)**2,u_prime=3/(3+m)**2))


def test_single_crossing_uses_likelihood_denominator_and_analytic_derivatives():
    curve,report=evaluate_curve(analytic_curve(),b=.1,d=.5,derivative_method='supplied')
    assert report['necessity']['unique_positive_to_negative']
    assert report['instability']['unique_positive_to_negative']
    assert report['necessity']['transitions'][0]['location']==pytest.approx(np.sqrt(1/3),abs=.0002)
    assert report['instability']['transitions'][0]['location']==pytest.approx(np.sqrt(3),abs=.0002)
    exact=np.log1p(.5*curve.ell*(1-curve.sigma)/(.1+.5*curve.sigma))
    np.testing.assert_allclose(curve.implied_necessity,exact)


def test_finite_difference_is_explicit_and_approaches_analytic_conditions():
    curve,_=evaluate_curve(analytic_curve(),b=.1,d=.5,derivative_method='finite_difference')
    exact,_=evaluate_curve(analytic_curve(),b=.1,d=.5,derivative_method='supplied')
    np.testing.assert_allclose(curve.necessity_condition.iloc[10:],exact.necessity_condition.iloc[10:],atol=.002)
    with pytest.raises(ValueError,match='duplicate'):
        evaluate_curve(pd.concat([analytic_curve(),analytic_curve().iloc[:1]]),b=.1,d=.5,derivative_method='supplied')


def test_crossing_reports_zero_plateau_without_inventing_unique_location():
    result=crossings(np.arange(4),np.array([1.,0.,0.,-1.]))
    assert result['transitions'][0]['location'] is None
    assert result['transitions'][0]['zero_interval']==[1.,2.]
    assert not crossings(np.arange(3),np.array([1.,2.,3.]))['unique_positive_to_negative']


def test_slack_test_matches_paired_item_mean_and_handles_empty():
    from analysis.statistical_contrasts import slack_paired_test
    pairs=[]
    for q in range(8):
        for draw in range(2):
            for event,value in [('correct_choice',.02+q*.001),('intact_max_distractor',.05)]:
                pairs.append(dict(model='m',benchmark='b',question_id=str(q),draw=draw,
                    event=event,slack=value,scope='multiple_choice_answer_events'))
    result=slack_paired_test(pairs,method='question_cluster_t')
    assert result['n_probe_pairs']==16 and result['n_model_items']==8
    assert result['coefficient']==pytest.approx(-.03+.0035)
    with pytest.raises(ValueError,match='no paired'):
        slack_paired_test([],method='question_cluster_t')
