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
