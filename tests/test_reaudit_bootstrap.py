"""Paper Appendix B.2/B.3 estimand and resampling-unit regression checks."""
import numpy as np
import pandas as pd
import pytest

from analysis import scale_fits as sf


def unequal_records():
    rows = []
    for benchmark, subtask, count, offset in [('A', 'x', 5, 0.), ('A', 'y', 50, 10.), ('B', 'x', 5, 100.)]:
        for scale, change in zip([1., 2., 4.], [0., 2., 0.]):
            for q in range(count):
                rows.append(dict(family='f', benchmark=benchmark, subtask=subtask,
                    question_id=f'{subtask}_{q}', scale_b=scale,
                    necessity=offset+change, robustness=-.001*(offset+change)))
    return pd.DataFrame(rows)


def test_raw_equal_subtask_curve_not_question_or_equal_benchmark_weighted():
    frame = unequal_records()
    arrays = sf._subtask_arrays(frame, 'necessity')
    scales, curve = sf._replicate_curve(arrays, None)
    np.testing.assert_allclose(scales, [1., 2., 4.])
    np.testing.assert_allclose(curve, np.array([0., 2., 0.])+(0+10+100)/3)
    assert curve[0] != pytest.approx((0*5+10*50+100*5)/60)
    assert curve[0] != pytest.approx(((0+10)/2+100)/2)
    assert curve.max() > 1  # Normalization must not enter the bootstrap.
    assert arrays['A']['counts'][:, 0].tolist() == [5., 50.]


def test_joint_family_draw_retains_multiplicity_and_can_omit_a_benchmark():
    arrays = sf._subtask_arrays(unequal_records(), 'necessity')

    class FixedDraw:
        def __init__(self):
            self.calls = []

        def integers(self, low, high, size):
            self.calls.append((low, high, size))
            return np.array([2, 2, 0])

    rng = FixedDraw()
    _, curve = sf._replicate_curve(arrays, rng)
    assert rng.calls == [(0, 3, 3)]
    np.testing.assert_allclose(curve, (100+100+0)/3+np.array([0., 2., 0.]))
    # The same subtask name x in benchmarks A and B remains two clusters.
    assert arrays['A']['subtask_ids'] == ['x', 'y']
    assert arrays['B']['subtask_ids'] == ['x']


def test_five_unique_valid_questions_required_per_measure_and_scale():
    frame = unequal_records()
    # Four unique robust observations for A/x at scale 2; necessity still has five.
    frame.loc[(frame.benchmark == 'A') & (frame.subtask == 'x') &
              (frame.scale_b == 2) & (frame.question_id == 'x_4'), 'robustness'] = np.nan
    frame = pd.concat([frame]*4, ignore_index=True)  # Repeated probes are not new questions.
    necessity = sf._subtask_arrays(frame, 'necessity')
    robustness = sf._subtask_arrays(frame, 'robustness')
    assert necessity['A']['counts'][0].tolist() == [5., 5., 5.]
    assert robustness['A']['counts'][0].tolist() == [5., 0., 5.]
    _, robust_curve = sf._replicate_curve(robustness, None)
    assert robust_curve[1] == pytest.approx((-.012-.102)/2)
    assert necessity['A']['n_questions'] == 55


def test_success_fraction_denominator_only_replicates_with_three_scales(monkeypatch):
    rows = []
    for subtask, scales in [('a', [1., 2.]), ('b', [1., 2., 4.])]:
        for scale in scales:
            change = {1.: 0., 2.: 1., 4.: 0.}[scale]
            for q in range(5):
                rows.append(dict(family='f', benchmark='B', subtask=subtask, question_id=f'{subtask}{q}',
                                 scale_b=scale, necessity=change, robustness=-change))

    class Alternating:
        def __init__(self):
            self.i = 0

        def integers(self, low, high, size):
            draw = np.repeat(self.i % 2, size)
            self.i += 1
            return draw

    monkeypatch.setattr(sf.np.random, 'default_rng', lambda seed: Alternating())
    report = sf.subtask_bootstrap(pd.DataFrame(rows), n_boot=2, seed=4)
    for outcome in report:
        assert outcome['n_boot'] == 2 and outcome['n_valid'] == 1
        assert outcome['frac_expected_curvature'] == 1.
        assert outcome['frac_expected_curvature_interior'] == 1.


def test_minimum_exclusion_does_not_remove_constant_raw_subtasks():
    frame = unequal_records().assign(necessity=7., robustness=-.02)
    report = sf.subtask_bootstrap(frame, n_boot=4, seed=0)
    assert all(row['n_subtasks'] == 3 and row['n_valid'] == 4 for row in report)
    arrays = sf._subtask_arrays(frame, 'necessity')
    np.testing.assert_allclose(sf._replicate_curve(arrays, None)[1], [7., 7., 7.])


def test_default_500_replicates_and_explicit_estimand_labels():
    assert sf.DEFAULT_N_BOOT == 500
    report = sf.build_report(unequal_records(), n_boot=3, seed=15)
    assert report['config']['bootstrap_stratified_by'] is None
    assert report['config']['min_valid_obs'] == 5
    assert report['config']['bootstrap_outcome_scale'].startswith('raw')
    assert report['config']['descriptive_fit_outcome_scale'].startswith('normalized Table 4')
    for row in report['subtask_bootstrap']:
        assert row['n_subtasks_by_benchmark'] == {'A': 2, 'B': 1}
        assert row['n_questions_counted'] == 60
        assert row['stratified_by'] is None


def test_invalid_bootstrap_metadata_and_infinite_values_are_not_silently_used():
    frame = unequal_records()
    with pytest.raises(ValueError, match='positive integer'):
        sf.subtask_bootstrap(frame, n_boot=-1)
    with pytest.raises(ValueError, match='identifiers'):
        sf.subtask_bootstrap(frame.assign(subtask=None), n_boot=2)
    with pytest.raises(ValueError, match='positive and finite'):
        sf.subtask_bootstrap(frame.assign(scale_b=0.), n_boot=2)
    with pytest.raises(ValueError, match='finite'):
        sf.subtask_bootstrap(frame.assign(necessity=np.inf), n_boot=2)
