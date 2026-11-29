import numpy as np
import pandas as pd
import pytest

from analysis import inference
from test_inference import fixture_data


def uneven_family():
    """Benchmark A at four scales, benchmark B only at three of them."""
    a = fixture_data().assign(benchmark='A')
    b = fixture_data().assign(benchmark='B')
    b = b[b.scale_b != 27.]
    frame = pd.concat([a, b], ignore_index=True)
    return frame.assign(robustness=-frame.necessity.abs() / 10)


def adjusted(frame, **kwargs):
    report = inference.build_report(frame, outcomes=('necessity',), **kwargs)
    return {row['benchmark']: row for row in report['confidence_adjustment']}


def test_report_rows_record_family_wide_required_scales_and_exclusions():
    rows = adjusted(uneven_family())
    grid = [1., 3., 9., 27.]
    for row in rows.values():
        assert row['required_scales'] == grid
    pooled, a, b = rows['pooled'], rows['A'], rows['B']
    assert pooled['benchmarks_included'] == ['A']
    assert [e['benchmark'] for e in pooled['benchmarks_excluded']] == ['B']
    assert 'scale' in pooled['benchmarks_excluded'][0]['reason']
    assert pooled['n_items_total'] == 60 and pooled['n_items'] == 30
    assert pooled['n_items_dropped_incomplete'] == 30
    assert 'B' in pooled['note'] and 'excluded' in pooled['note']
    assert pooled['beta2'] == pytest.approx(a['beta2'])
    # The benchmark that misses a family scale is an error row, still carrying its disclosure.
    assert 'no common items' in b['error']
    assert b['required_scales'] == grid and b['benchmarks_included'] == []
    assert b['n_items_total'] == 30 and b['n_items_dropped_incomplete'] == 30
    assert 'note' in b


def test_complete_family_has_no_exclusion_note():
    frame = pd.concat([fixture_data().assign(benchmark='A'), fixture_data().assign(benchmark='B')],
                      ignore_index=True)
    pooled = adjusted(frame.assign(robustness=0.))['pooled']
    assert pooled['benchmarks_included'] == ['A', 'B'] and pooled['benchmarks_excluded'] == []
    assert pooled['n_items_dropped_incomplete'] == 0 and 'note' not in pooled


def test_confidence_fit_returns_disclosure_fields():
    result = inference.confidence_fit(fixture_data(), 'necessity', 4)
    assert result['required_scales'] == [1., 3., 9., 27.]
    assert result['n_items_total'] == 30 and result['n_items_dropped_incomplete'] == 0


def test_endpoint_failure_keeps_fitted_beta2_and_reports_error_under_endpoint_test(monkeypatch):
    from test_inference import multi_subtask_data

    def boom(*args, **kwargs):
        raise ValueError('endpoint slope has nonpositive standard error')

    monkeypatch.setattr(inference, 'endpoint_test', boom)
    cells = inference.subtask_means(multi_subtask_data(), 'necessity')
    result = inference.mixed_fit(cells, 'necessity', 10.)
    assert 'error' not in result and np.isfinite(result['beta2']) and np.isfinite(result['se_beta2'])
    assert 'nonpositive standard error' in result['endpoint_test']['error']
