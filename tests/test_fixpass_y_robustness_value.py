import copy

import pytest

import paper_protocol as pp
from analysis import evaluation_records
from test_paper_protocol import editor, item, mc_evaluator


def record_with_distinct_delete_penalties(n_edits=2):
    """Draw 0 deletes with a nonzero JS; the other draws have JS 0."""
    record = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor,
                         n_validation_edits=n_edits)
    first = record['validation_edits'][0]
    first['delete'] = copy.deepcopy(first['meaning_breaking'])
    assert first['delete']['js'] > 0
    return record


def test_emptied_delete_draw_value_is_retained_in_the_mean_robustness():
    record = record_with_distinct_delete_penalties()
    record['validation_edits'][0]['delete_empties_trace'] = True
    record['validation_edits'][1]['delete_empties_trace'] = False
    row = evaluation_records.intervention_tables([record])['delete'].iloc[0]
    penalty = record['validation_edits'][0]['delete']['js']
    # Policy: the emptied draw's measured JS stays in the mean (flag columns carry the caveat).
    assert row['robustness'] == pytest.approx(-penalty / 2)
    assert row['n_delete_empties_trace'] == 1 and row['delete_empties_trace']


def test_all_draws_emptied_still_yield_a_measured_robustness():
    record = record_with_distinct_delete_penalties(n_edits=1)
    record['validation_edits'][0]['delete_empties_trace'] = True
    row = evaluation_records.intervention_tables([record])['delete'].iloc[0]
    assert row['robustness'] == pytest.approx(-record['validation_edits'][0]['delete']['js'])
    assert row['n_delete_empties_trace'] == 1
