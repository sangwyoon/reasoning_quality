"""Available-scale normalization and explicitly labelled unbounded intervals."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from analysis import table4


def partial_grid():
    rows = []
    for question, scales, values in [
        ('complete', [1., 2., 4.], [0., 2., 4.]),
        ('partial', [1., 2.], [10., 20.]),
        ('single', [1.], [5.]),
    ]:
        for scale, value in zip(scales, values):
            rows.append(dict(family='f', benchmark='b', subtask=question, question_id=question,
                             scale_b=scale, necessity=value, robustness=-value))
    return pd.DataFrame(rows)


def test_missing_size_does_not_exclude_the_other_observed_values():
    frame = partial_grid()
    status = table4.normalize_with_status(frame, 'necessity')
    selected = frame.question_id == 'partial'
    np.testing.assert_allclose(status.loc[selected, 'norm'], [0., 1.])
    assert status.loc[selected, 'incomplete'].all()
    assert not status.loc[selected, 'constant'].any()
    singleton = frame.question_id == 'single'
    assert status.loc[singleton, 'incomplete'].all()
    assert status.loc[singleton, 'constant'].all()
    assert status.loc[singleton, 'norm'].isna().all()
    table = table4.build_table(frame).query("measure == 'necessity'").set_index('scale_b')
    assert table.loc[1., 'n_questions'] == 2
    assert table.loc[2., 'n_questions'] == 2
    assert table.loc[4., 'n_questions'] == 1


def test_truncation_then_per_question_available_scale_range_by_hand():
    frame = partial_grid()
    clipped = table4.truncate(frame, 'necessity')
    selected = frame.question_id == 'complete'
    expected = (clipped[selected]-clipped[selected].min())/(clipped[selected].max()-clipped[selected].min())
    np.testing.assert_allclose(table4.normalize(frame, 'necessity')[selected], expected)


def test_normal_ci_uses_cluster_se_and_is_not_clipped():
    values = np.array([0., 0., 1.])
    clusters = np.arange(3)
    result = table4.intervals(values, clusters, 99., 5, np.random.default_rng(0), ci_method='normal_cluster')
    expected_se = values.std(ddof=1)/np.sqrt(3)
    half = norm.ppf(.995)*expected_se
    assert result['ci_method'] == result['ci_method_requested'] == 'normal_cluster'
    assert result['se'] == pytest.approx(expected_se)
    assert result['ci_lo'] == pytest.approx(values.mean()-half)
    assert result['ci_hi'] == pytest.approx(values.mean()+half)
    assert result['ci_lo'] < 0 and result['ci_hi'] > 1
    assert result['clipped'] is False and result['n_boot_used'] == 0


def test_ci_method_does_not_switch_with_cluster_count():
    for n in (3, 12):
        values = np.linspace(0, 1, n)
        normal = table4.intervals(values, np.arange(n), 95., 40, np.random.default_rng(0), ci_method='normal_cluster')
        assert normal['ci_method'] == 'normal_cluster'
        t = table4.intervals(values, np.arange(n), 95., 40, np.random.default_rng(0), ci_method='t_cluster')
        assert t['ci_method'] == 't_cluster'
    too_small = table4.intervals(np.array([0., 1.]), np.arange(2), 95., 40,
                                np.random.default_rng(0), ci_method='studentized')
    assert too_small['ci_status'] == 'too_few_clusters'
    assert too_small['ci_method_requested'] == 'studentized'


def test_cli_logs_method_as_implementation_choice_and_available_scale_scope(tmp_path):
    source, out = tmp_path/'items.csv', tmp_path/'table'
    partial_grid().to_csv(source, index=False)
    assert table4.main(['--input', str(source), '--out', str(out)]) == 0
    report = json.loads((out/'table4.json').read_text())
    config = report['config']
    assert config['ci_method'] == 'studentized'
    assert config['ci_clipping'] is False
    assert 'unspecified' in config['ci_method_provenance']
    assert config['normalization_scope'].startswith('available scales')
    markdown = (out/'table4.md').read_text()
    assert 'No [0,1] clipping' in markdown and 'reported Table 4 uses' in markdown and '--ci-method studentized' in markdown


def test_invalid_intervals_do_not_silently_produce_another_estimator():
    values = np.array([0., .5, 1.])
    with pytest.raises(ValueError, match='ci_method'):
        table4.intervals(values, np.arange(3), 99., 10, np.random.default_rng(0), ci_method='guess')
    with pytest.raises(ValueError, match='confidence level'):
        table4.intervals(values, np.arange(3), 100., 10, np.random.default_rng(0))
    with pytest.raises(ValueError, match='nonmissing cluster'):
        table4.intervals(values, np.array(['a', None, 'b']), 99., 10, np.random.default_rng(0))
