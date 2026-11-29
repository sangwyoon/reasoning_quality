"""Finite arithmetic in the paper's supplied-curve single-crossing diagnostics."""
import numpy as np
import pandas as pd
import pytest

from analysis.single_crossing import crossings, evaluate_curve


def _curve():
    return pd.DataFrame({
        'capability': [1., 2., 3.], 'ell': [.5] * 3, 'sigma': [.2] * 3,
        'r': [1.] * 3, 'u': [.2] * 3,
        **{name + '_prime': [0.] * 3 for name in ('ell', 'sigma', 'r', 'u')},
    })


@pytest.mark.parametrize('component', ['ell', 'r'])
def test_overflowing_derived_condition_is_rejected(component):
    frame = _curve()
    frame[component] = np.nextafter(0., 1.)
    frame[component + '_prime'] = 1.
    with pytest.raises(ValueError, match='conditions must be finite'):
        evaluate_curve(frame, b=.1, d=.5, derivative_method='supplied')


def test_large_finite_conditions_have_finite_interpolated_crossing():
    result = crossings([1., 3.], [1e308, -1e308])
    transition, = result['transitions']
    assert transition['location'] == 2.
    assert transition['location_method'] == 'linear_interpolation'
    assert result['unique_positive_to_negative']


def test_large_finite_capability_grid_has_finite_interpolated_crossing():
    result = crossings([-1e308, 1e308], [1e308, -1e308])
    assert result['transitions'][0]['location'] == 0.


def test_tiny_positive_baseline_has_finite_log_likelihood_gain():
    frame = _curve().assign(ell=1., sigma=0., u=0.)
    baseline = np.nextafter(0., 1.)
    result, _ = evaluate_curve(frame, b=baseline, d=.5, derivative_method='supplied')
    expected = np.log(.5) - np.log(baseline)
    assert np.isfinite(result['implied_necessity']).all()
    np.testing.assert_allclose(result['implied_necessity'], expected)
