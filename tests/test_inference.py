import numpy as np
import pandas as pd
import pytest
from scipy import stats

from analysis.inference import subtask_means, endpoint_test, confidence_fit


def fixture_data():
    rng = np.random.default_rng(5)
    rows = []
    for i in range(30):
        effect = rng.normal()
        for size in [1., 3., 9., 27.]:
            s = np.log(size)
            baseline = -rng.uniform(.1, 3)
            length = rng.uniform(2, 5)
            rows.append(dict(family='f', benchmark='b',subtask='sub',question_id=f'{i:03}',
                scale_b=size, necessity=effect+.6*s-.08*s*s+.03*baseline+.01*length+rng.normal(0,.02),
                logp_gold_q=baseline,log_trace_len=length))
    return pd.DataFrame(rows)


def test_minimum_subtask_counts_are_questions_not_edit_replicates():
    data = fixture_data().iloc[:16]
    repeated = pd.concat([data]*3)
    assert subtask_means(repeated,'necessity').empty
    complete = fixture_data().iloc[:20]
    assert set(subtask_means(complete,'necessity')['count']) == {5}


def test_endpoint_test_uses_outcome_direction_and_intersection_union():
    beta = np.array([1.,-.25]); cov=np.eye(2)*.001
    result = endpoint_test(beta,cov,0,4,'necessity',40)
    assert result['endpoints'][0]['slope'] == 1
    assert result['endpoints'][1]['slope'] == -1
    assert result['p_intersection_union'] == max(r['p_one_sided'] for r in result['endpoints'])
    assert endpoint_test(beta,cov,0,4,'robustness',40)['p_intersection_union'] > .99


def test_absorbed_item_effects_match_explicit_dummy_coefficients_and_covariance():
    import statsmodels.formula.api as smf
    data = fixture_data()
    observed = confidence_fit(data,'necessity',4)
    explicit = data.assign(s=np.log(data['scale_b']))
    fit = smf.ols('necessity ~ s + I(s**2) + log_trace_len + bs(logp_gold_q, df=4, degree=3) + C(question_id)',
                  explicit).fit(cov_type='cluster',cov_kwds={'groups':explicit.question_id})
    assert observed['beta2'] == pytest.approx(fit.params['I(s ** 2)'], abs=1e-10)
    assert observed['se_beta2'] == pytest.approx(fit.bse['I(s ** 2)'], rel=1e-9)
    assert observed['absorbed_intercepts'] == 30


def test_confidence_adjustment_keeps_common_question_composition():
    data = fixture_data().drop(index=0)
    result = confidence_fit(data,'necessity',4)
    assert result['n_items'] == 29
    assert result['n_rows'] == 29*4


def test_pooled_confidence_fit_uses_common_family_scale_set():
    a = fixture_data()
    b = fixture_data().assign(benchmark='b2', question_id=lambda d: 'x' + d['question_id'])
    b = b[b['scale_b'] != 27.]
    result = confidence_fit(pd.concat([a, b]), 'necessity', 4)
    assert result['n_items'] == 30
    assert result['n_rows'] == 30*4


def test_main_writes_confidence_adjustment_json(tmp_path):
    import json
    from analysis import inference
    data = fixture_data().assign(robustness=lambda d: -d['necessity'].abs())
    path = tmp_path / 'items.csv'
    data.to_csv(path, index=False)
    assert inference.main(['--input', str(path), '--out', str(tmp_path / 'out'), '--spline-df', '4']) == 0
    report = json.loads((tmp_path / 'out' / 'inference.json').read_text())
    assert report['confidence_adjustment'][0]['residual_df'] > 0


def test_confidence_adjustment_csv_interval_is_numeric(tmp_path):
    from analysis import inference
    path = tmp_path / 'items.csv'
    fixture_data().to_csv(path, index=False)
    inference.main(['--input', str(path), '--out', str(tmp_path / 'out'), '--spline-df', '4',
                    '--outcomes', 'necessity'])
    written = pd.read_csv(tmp_path / 'out' / 'confidence_adjustment.csv')
    assert 'np.float64' not in written.loc[0, 'ci95']


def multi_subtask_data(n_sub=8, n_q=6, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_sub):
        sub_effect = rng.normal(0, .1)
        for i in range(n_q):
            for size in [1., 3., 9., 27.]:
                s = np.log(size)
                rows.append(dict(family='f', benchmark=f'b{t % 2}', subtask=f'sub{t}',
                    question_id=f'{t}-{i}', scale_b=size,
                    necessity=sub_effect + .6*s - .09*s*s + rng.normal(0, .05),
                    robustness=sub_effect - .6*s + .09*s*s + rng.normal(0, .05),
                    logp_gold_q=-rng.uniform(.1, 3), log_trace_len=rng.uniform(2, 5)))
    return pd.DataFrame(rows)


def _strict_json(path):
    import json

    def refuse(token):
        raise AssertionError(f'non-standard JSON constant {token}')
    return json.loads(path.read_text(), parse_constant=refuse)


def test_endpoint_requires_explicit_df_and_confidence_control_runs(tmp_path):
    from analysis import inference
    path = tmp_path / 'items.csv'
    multi_subtask_data().to_csv(path, index=False)
    assert inference.main(['--input', str(path), '--out', str(tmp_path / 'out'),
                           '--outcomes', 'necessity']) == 0
    report = _strict_json(tmp_path / 'out' / 'inference.json')
    pooled = next(r for r in report['mixed_effects']
                  if r['benchmark'] == 'pooled' and r['subset'] == 'full')
    test = pooled['endpoint_test']
    assert 'requires --endpoint-df' in test['status']
    assert report['confidence_adjustment'] and 'beta2' in report['confidence_adjustment'][0]
    cfg = report['config']
    assert cfg['endpoint_df'] is None and cfg['endpoint_df_reference'] == 'not_run'
    assert cfg['spline_df'] == inference.DEFAULT_SPLINE_DF
    assert cfg['min_valid'] == inference.DEFAULT_MIN_VALID
    assert report['confidence_adjustment'][0]['se_convention']


def test_finite_endpoint_df_is_reported_as_t():
    result = endpoint_test(np.array([1., -.25]), np.eye(2) * .001, 0, 4, 'necessity', 40)
    assert result['df'] == 40.0 and result['reference'] == 't'
    inf = endpoint_test(np.array([1., -.25]), np.eye(2) * .001, 0, 4, 'necessity', float('inf'))
    assert inf['df'] is None and inf['reference'] == 'normal'


def test_rank_deficient_confidence_design_is_rejected():
    data = fixture_data()
    data['log_trace_len'] = 2 * np.log(data['scale_b'])
    with pytest.raises(ValueError, match='rank'):
        confidence_fit(data, 'necessity', 4)


def test_confidence_fit_records_design_rank_and_se_convention():
    result = confidence_fit(fixture_data(), 'necessity', 4)
    assert result['design_rank'] == result['design_columns']
    assert 'LSDV' in result['se_convention']


def test_mixed_fit_captures_repeated_warnings():
    import warnings
    from statsmodels.regression.mixed_linear_model import MixedLM
    from analysis import inference
    cells = subtask_means(multi_subtask_data(), 'necessity')
    original = MixedLM.fit

    def noisy(self, *args, **kwargs):
        for _ in range(2):
            warnings.warn('repeat-me', UserWarning)
        return original(self, *args, **kwargs)
    MixedLM.fit = noisy
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('default')
            result = inference.mixed_fit(cells, 'necessity', float('inf'))
    finally:
        MixedLM.fit = original
    assert result['warnings'].count('repeat-me') == 2


def test_min_valid_is_tied_to_function_default_and_threads_through():
    import inspect
    from analysis import inference
    assert inspect.signature(subtask_means).parameters['min_valid'].default == inference.DEFAULT_MIN_VALID
    report = inference.build_report(multi_subtask_data(), outcomes=('necessity',), min_valid=100)
    assert report['config']['min_valid'] == 100
    assert not [r for r in report['mixed_effects'] if 'endpoint_test' in r]


@pytest.mark.parametrize('bad', ['nan', '-inf', '0', '-1'])
def test_endpoint_df_rejects_nan_and_nonpositive(tmp_path, bad):
    from analysis import inference
    path = tmp_path / 'items.csv'
    fixture_data().to_csv(path, index=False)
    with pytest.raises(SystemExit):
        inference.main(['--input', str(path), '--out', str(tmp_path / 'o'), f'--endpoint-df={bad}'])


# ---- review fixes: non-finite inputs, non-finite coefficients, SE convention ----
from analysis.inference import build_report


@pytest.mark.parametrize('column', ['necessity', 'robustness', 'logp_gold_q', 'log_trace_len'])
def test_build_report_rejects_infinite_values(column):
    data = fixture_data().assign(robustness=0.5)
    data.loc[3, column] = np.inf
    with pytest.raises(ValueError, match='finite'):
        build_report(data)


def test_confidence_fit_raises_when_coefficient_is_not_finite(monkeypatch):
    import statsmodels.regression.linear_model as lm
    real = lm.RegressionResultsWrapper.cov_params

    def nan_cov(self, *a, **k):
        out = real(self, *a, **k)
        return out * np.nan
    monkeypatch.setattr(lm.RegressionResultsWrapper, 'cov_params', nan_cov)
    with pytest.raises(ValueError, match='non-finite'):
        confidence_fit(fixture_data(), 'necessity', 4)


def test_confidence_fit_reports_nested_convention_se_next_to_default():
    r = confidence_fit(fixture_data(), 'necessity', 4)
    g, n, k = r['n_items'], r['n_rows'], r['design_rank']
    ratio = r['se_nested_convention'] / r['se_beta2']
    default_corr = g / (g - 1) * (n - 1) / r['residual_df']
    nested_corr = g / (g - 1) * (n - 1) / (n - k)
    assert ratio == pytest.approx(np.sqrt(nested_corr / default_corr), rel=1e-9)
    assert r['se_nested_convention'] < r['se_beta2']


def test_report_config_records_raw_untruncated_mixed_model_outcomes():
    cfg = build_report(fixture_data().assign(robustness=0.5), outcomes=('necessity',))['config']
    assert 'untruncated' in cfg['mixed_model_outcomes']
