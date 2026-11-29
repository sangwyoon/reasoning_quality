import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.stats import f

from analysis import human_ratings as human


MATRIX = np.array([[1, 2, 2], [2, 3, 2], [4, 3, 5], [5, 5, 4]], dtype=float)


def ratings(matrix=MATRIX):
    rows = []
    for edit in human.EDITS:
        for step in range(len(matrix)):
            for rater, role in enumerate(('research_assistant', 'research_assistant', 'author')):
                rows.append(dict(step_id=f's{step}', rater_id=f'r{rater}', rater_role=role,
                                 edit=edit, score=matrix[step, rater]))
    return pd.DataFrame(rows)


def exact_mean_squares(matrix):
    """Independent rational-arithmetic ANOVA reference for synthetic ratings."""
    x = [[Fraction(int(v)) for v in row] for row in matrix]
    n, k = len(x), len(x[0])
    grand = sum(sum(row) for row in x)/(n*k)
    rows = [sum(row)/k for row in x]
    columns = [sum(x[i][j] for i in range(n))/n for j in range(k)]
    total_ss = sum((x[i][j]-grand)**2 for i in range(n) for j in range(k))
    rows_ss = k*sum((v-grand)**2 for v in rows)
    columns_ss = n*sum((v-grand)**2 for v in columns)
    return float(rows_ss/(n-1)), float(columns_ss/(k-1)), float((total_ss-rows_ss-columns_ss)/((n-1)*(k-1)))


@pytest.mark.parametrize('icc_type', human.ICC_TYPES)
def test_icc_points_against_exact_fraction_anova_equations(icc_type):
    b, j, e = exact_mean_squares(MATRIX)
    n, k = MATRIX.shape
    actual = human.icc(MATRIX, icc_type=icc_type, ci_level=.95)
    assert actual['anova']['ms_steps'] == pytest.approx(b)
    assert actual['anova']['ms_raters'] == pytest.approx(j)
    assert actual['anova']['ms_error'] == pytest.approx(e)
    absolute, average = icc_type.startswith('ICC2'), icc_type.endswith('_k')
    denominator = b+(k-1)*e+(k*(j-e)/n if absolute else 0)
    rho = (b-e)/denominator
    expected = k*rho/(1+(k-1)*rho) if average else rho
    assert actual['value'] == pytest.approx(expected)
    assert actual['ci'][0] <= actual['value'] <= actual['ci'][1]


def test_consistency_f_interval_and_average_rating_transform():
    b, _, e = exact_mean_squares(MATRIX)
    n, k = MATRIX.shape
    ratio = b/e
    low_f = ratio/f.ppf(.975, n-1, (n-1)*(k-1))
    high_f = ratio*f.ppf(.975, (n-1)*(k-1), n-1)
    lower, upper = (low_f-1)/(low_f+k-1), (high_f-1)/(high_f+k-1)
    single = human.icc(MATRIX, icc_type='ICC3_1', ci_level=.95)
    average = human.icc(MATRIX, icc_type='ICC3_k', ci_level=.95)
    np.testing.assert_allclose(single['ci'], [lower, upper])
    np.testing.assert_allclose(average['ci'], [k*lower/(1+(k-1)*lower), k*upper/(1+(k-1)*upper)])


def test_absolute_interval_against_original_unscaled_satterthwaite_equation():
    b, j, e = exact_mean_squares(MATRIX)
    n, k = MATRIX.shape
    rho = (b-e)/(b+(k-1)*e+k*(j-e)/n)
    fj = j/e
    term = n*(1+(k-1)*rho)-k*rho
    nu = (k-1)*(n-1)*(k*rho*fj+term)**2/((n-1)*k*k*rho*rho*fj*fj+term*term)
    fl, fu = f.ppf(.975, n-1, nu), f.ppf(.975, nu, n-1)
    lower = n*(b-fl*e)/(fl*(k*j+(k*n-k-n)*e)+n*b)
    upper = n*(fu*b-e)/(k*j+(k*n-k-n)*e+n*fu*b)
    actual = human.icc(MATRIX, icc_type='ICC2_1', ci_level=.95)
    assert actual['approximate_denominator_df'] == pytest.approx(nu)
    np.testing.assert_allclose(actual['ci'], [lower, upper])


def test_rater_offsets_affect_absolute_agreement_not_consistency():
    matrix = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    agreement = human.icc(matrix, icc_type='ICC2_1', ci_level=.95)
    consistency = human.icc(matrix, icc_type='ICC3_1', ci_level=.95)
    assert agreement['value'] == pytest.approx(.5)
    assert consistency['value'] == 1
    assert consistency['ci'] == [1., 1.]
    # n=k=3 and residual=0 gives v=2 and F(.975;2,2)=39.
    np.testing.assert_allclose(agreement['ci'], [.025, .975])
    assert human.icc(matrix, icc_type='ICC2_k', ci_level=.95)['value'] == pytest.approx(.75)


def test_constant_and_negative_icc_have_explicit_status_without_clipping():
    constant = human.icc(np.full((4, 3), 5), icc_type='ICC3_1', ci_level=.95)
    assert constant['value'] is None and constant['ci'] is None
    assert constant['status'].startswith('undefined')
    negative = human.icc([[1, 5, 3], [5, 1, 3], [3, 3, 3]], icc_type='ICC3_1', ci_level=.95)
    assert negative['value'] == pytest.approx(-.5)
    perfect = human.icc([[1, 1, 1], [2, 2, 2], [4, 4, 4]], icc_type='ICC2_1', ci_level=.95)
    assert perfect['value'] == 1 and perfect['ci'] == [1, 1]
    json.dumps([constant, negative, perfect], allow_nan=False)


def test_configurable_ci_level_changes_interval_width():
    wide = human.icc(MATRIX, icc_type='ICC3_1', ci_level=.99)
    narrow = human.icc(MATRIX, icc_type='ICC3_1', ci_level=.8)
    assert wide['ci'][0] < narrow['ci'][0] < narrow['ci'][1] < wide['ci'][1]
    assert wide['value'] == narrow['value']
    with pytest.raises(ValueError, match='ci_level'):
        human.icc(MATRIX, icc_type='ICC3_1', ci_level=95)
    with pytest.raises(ValueError, match='icc_type'):
        human.icc(MATRIX, icc_type='unspecified', ci_level=.95)


def test_descriptive_sd_unit_and_denominator_are_explicit():
    data = ratings()
    report = human.build_report(data, icc_type='ICC3_1', ci_level=.95,
                               sd_unit='step_means', sd_ddof=1, expected_steps=4)
    row = report['summaries'][0]
    assert row['mean'] == pytest.approx(MATRIX.mean())
    assert row['sd'] == pytest.approx(MATRIX.mean(axis=1).std(ddof=1))
    assert row['sd_individual_ratings'] == pytest.approx(MATRIX.std(ddof=1))
    assert len(report['participants']) == 3
    assert report['n_rows'] == 24
    assert row['n_steps'] == 4
    population = human.build_report(data, icc_type='ICC2_k', ci_level=.9,
                                    sd_unit='individual_ratings', sd_ddof=0, expected_steps=4)
    assert population['summaries'][0]['sd'] == pytest.approx(MATRIX.std(ddof=0))


def test_missing_duplicate_mismatched_roles_and_invalid_scores_rejected():
    data = ratings()
    with pytest.raises(ValueError, match='every rater'):
        human.validate_ratings(data.iloc[:-1], expected_steps=4)
    with pytest.raises(ValueError, match='duplicate'):
        human.validate_ratings(pd.concat([data, data.iloc[:1]]), expected_steps=4)
    bad = data.copy(); bad.loc[0, 'rater_role'] = 'author'
    with pytest.raises(ValueError, match='consistent role'):
        human.validate_ratings(bad, expected_steps=4)
    bad = data.assign(rater_role='research_assistant')
    with pytest.raises(ValueError, match='two research assistants'):
        human.validate_ratings(bad, expected_steps=4)
    for score in (0, 6, 4.5, float('inf')):
        bad = data.copy(); bad.loc[0, 'score'] = score
        with pytest.raises(ValueError, match='1--5'):
            human.validate_ratings(bad, expected_steps=4)
    with pytest.raises(ValueError, match='expected exactly 100'):
        human.validate_ratings(data, expected_steps=100)


def test_cli_requires_unspecified_choices_and_consumes_all_rows(tmp_path):
    source, output = tmp_path/'ratings.csv', tmp_path/'report.json'
    ratings().to_csv(source, index=False)
    with pytest.raises(SystemExit):
        human.main(['--input', str(source), '--out', str(output)])
    result = human.main(['--input', str(source), '--out', str(output),
        '--icc-type', 'ICC3_1', '--ci-level', '.95', '--sd-unit', 'individual_ratings',
        '--sd-ddof', '1', '--expected-steps', '4'])
    assert result == 0
    report = json.loads(output.read_text())
    assert report['n_rows'] == 24
    assert report['step_ids'] == ['s0', 's1', 's2', 's3']
    assert len(report['input_sha256']) == 64
    assert report['config']['icc_type'] == 'ICC3_1'
