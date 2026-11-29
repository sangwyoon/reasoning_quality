"""Regression coverage for valid predictors with no varying spline features."""
import numpy as np
import pandas as pd

from analysis import predictive_value as pv


def test_constant_continuous_predictors_keep_linear_fit_and_metadata():
    frame = pd.DataFrame({
        'question_id': [str(i) for i in range(24)],
        'y': [i % 2 for i in range(24)],
        'constant_continuous': [1.] * 24,
        'binary_control': [int(i % 3 == 0) for i in range(24)],
    })
    details = {}
    probabilities, chosen_c = pv.fit_predict(
        frame, frame, (['constant_continuous'], ['binary_control'], []),
        pv.Config(inner_folds=3, c_grid=(1.,)), details=details)
    assert chosen_c == 1.
    assert np.isfinite(probabilities).all()
    assert ((probabilities > 0) & (probabilities < 1)).all()
    assert details['knots'] == {}
    assert details['dropped_constant'] == ['constant_continuous']
    assert details['inner_folds_usable'] == 3
