import pytest

from analysis import paper_diagnostics as diagnostics
from test_paper_diagnostics import record


def _records():
    multi = record('m', 'q1')
    multi['structural']['sm']['js'] = .2
    multi['structural']['sm']['signed_effect'] = -multi['robustness'] - .2
    single = record('m', 'q2')
    cot = -single['robustness']
    single.update(n_steps=1)
    # Removing the only step leaves an empty trace: SM equals CoT by construction.
    single['structural']['sm'].update(js=cot, signed_effect=0.)
    flagged = record('m', 'q3')
    flagged.update(last_step_defined=False)
    flagged['structural']['sm'].update(js=-flagged['robustness'], signed_effect=0.)
    return multi, single, flagged


def test_completeness_effect_reported_pooled_and_without_single_step_traces():
    multi, single, flagged = _records()
    result = diagnostics.structural_summary([multi, single, flagged])
    row = next(r for r in result['summaries'] if r['condition'] == 'sm')
    effect_multi = -multi['robustness'] - .2
    assert row['n_paired'] == 3 and row['n_paired_multi_step'] == 1 and row['n_paired_single_step'] == 2
    assert row['mean_signed_effect'] == pytest.approx(effect_multi / 3)
    assert row['mean_signed_effect_multi_step'] == pytest.approx(effect_multi)
    assert row['mean_cot_js_multi_step'] == pytest.approx(-multi['robustness'])
    assert row['mean_variant_js_multi_step'] == pytest.approx(.2)
    assert result['n_single_step']['sm'] == 2
    assert [i['single_step'] for i in result['items'] if i['condition'] == 'sm'] == [False, True, True]
    assert 'single-step' in result['single_step_note']


def test_group_with_only_single_step_traces_has_no_multi_step_mean():
    _, single, _ = _records()
    row = diagnostics.structural_summary([single])['summaries'][0]
    assert row['n_paired_multi_step'] == 0 and row['mean_signed_effect_multi_step'] is None


def test_zero_mask_structural_probes_are_counted_when_n_selected_exists():
    multi, single, _ = _records()
    multi['structural']['sm']['n_selected'] = [0, 3]
    single['structural']['sm']['n_selected'] = [0]
    single['structural']['dup'] = {'defined': True, 'js': .1, 'signed_effect': -single['robustness'] - .1,
                                   'n_selected': [2]}
    result = diagnostics.structural_summary([multi, single])
    assert result['n_zero_mask_structural_probes'] == {'sm': 2, 'dup': 0}
    assert result['n_structural_probes_with_n_selected'] == {'sm': 3, 'dup': 1}
    # The intact-trace masking count is a separate, unchanged field.
    assert 'n_zero_mask_probes' in diagnostics.masking_probe_summary([multi, single])[0]


def test_missing_n_selected_is_tolerated():
    multi, _, _ = _records()
    result = diagnostics.structural_summary([multi])
    assert result['n_structural_probes_with_n_selected'] == {'sm': 0, 'dup': 0}
    assert result['n_zero_mask_structural_probes'] == {'sm': 0, 'dup': 0}
