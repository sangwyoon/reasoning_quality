import pytest

from analysis.single_crossing import crossings


def test_linear_interpolation_is_asymmetric_toward_the_smaller_magnitude():
    # 3 -> -1 over [0, 1] crosses zero at 3/4, not 1/4.
    found = crossings([0, 1, 2], [3, -1, -2])['transitions'][0]
    assert found['location_method'] == 'linear_interpolation'
    assert found['location'] == pytest.approx(0.75)
    assert crossings([0, 1, 2], [3, -1, -2])['unique_positive_to_negative']


def test_linear_interpolation_mirror_case_and_scaled_grid():
    found = crossings([10, 14], [-1, 3])['transitions'][0]
    assert found['direction'] == 'negative_to_positive'
    assert found['location'] == pytest.approx(11.0)
