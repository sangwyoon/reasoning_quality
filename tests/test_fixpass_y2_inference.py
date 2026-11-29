import numpy as np
import pandas as pd
import pytest

from analysis import inference
from test_inference import fixture_data, multi_subtask_data


def test_one_nan_scale_does_not_break_confidence_fits():
    frame = fixture_data().assign(robustness=0.)
    extra = frame.iloc[[0]].copy()
    extra['scale_b'] = np.nan
    report = inference.build_report(pd.concat([frame, extra], ignore_index=True), outcomes=('necessity',))
    rows = report['confidence_adjustment']
    assert rows and all('error' not in row for row in rows)
    assert rows[0]['required_scales'] == [1., 3., 9., 27.]


def test_single_dataset_mixed_fit_uses_subtask_only_without_boundary_attempt():
    data = multi_subtask_data()
    data = data[data.benchmark == 'b0']
    cells = inference.subtask_means(data, 'necessity')
    result = inference.mixed_fit(cells, 'necessity', float('inf'))
    assert result['specification'] == 'subtask_only'
    assert result['fallback_attempts'] == []


def test_two_dataset_mixed_fit_still_tries_dataset_variance_first():
    cells = inference.subtask_means(multi_subtask_data(), 'necessity')
    result = inference.mixed_fit(cells, 'necessity', float('inf'))
    attempted = [a['specification'] for a in result['fallback_attempts']] + [result['specification']]
    assert attempted[0] == 'dataset_and_subtask'


def test_mixed_rows_carry_labelled_turning_point_and_interior_flag():
    cells = inference.subtask_means(multi_subtask_data(), 'necessity')
    result = inference.mixed_fit(cells, 'necessity', float('inf'))
    expected = float(np.exp(-result['beta1'] / (2 * result['beta2'])))
    assert result['turning_point_from_mixed_coefficients'] == pytest.approx(expected)
    inside = cells['s'].min() < np.log(expected) < cells['s'].max()
    assert result['turning_point_interior_from_mixed_coefficients'] is bool(inside)
    assert 'mixed-model coefficients' in result['turning_point_note']


def test_confidence_fit_rejects_duplicate_item_scale_rows():
    frame = fixture_data()
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='duplicate'):
        inference.confidence_fit(duplicated, 'necessity', 4)
