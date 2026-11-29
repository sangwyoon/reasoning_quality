"""Value-level tests of analysis.paper_diagnostics (fault-sensitive: exact expected numbers)."""
import copy
import math

import numpy as np
import pytest

from analysis import paper_diagnostics as diagnostics
from test_paper_diagnostics import record, semantic_draw

LN2 = math.log(2)


def _pooled(rows):
    return rows[0]


# ---- leakage audit definition ------------------------------------------------------------
def test_audited_means_a_boolean_flag_only():
    rows = []
    for index, value in enumerate([True, False, None, 'true', 1]):
        r = record('m', f'q{index}')
        r['leakage'] = value
        rows.append(r)
    result = _pooled(diagnostics.leakage_summary(rows))
    assert result['n_audited'] == 2 and result['n_unaudited'] == 3
    assert result['n_flagged_raw'] == 1
    assert result['leakage_rate_raw'] == .5


# ---- masking probes -----------------------------------------------------------------------
def _with_selected(question, selected, recorded=None):
    r = record('m', question)
    r['probes'] = [dict(r['probes'][0], n_selected=n) for n in selected]
    if recorded is not None:
        r['n_zero_mask_probes'] = recorded
    return r


def test_zero_mask_counts_are_per_probe_per_item_and_recorded_sum():
    rows = [_with_selected('a', [0, 0, 0], 3), _with_selected('b', [0, 0], 2), _with_selected('c', [5], 0)]
    result = _pooled(diagnostics.masking_probe_summary(rows))
    assert result['n_probes'] == 6 and result['n_probes_with_n_selected'] == 6
    assert result['n_zero_mask_probes'] == 5            # sum over probes, not items
    assert result['n_items_with_zero_mask_probe'] == 2
    assert result['share_items_with_zero_mask_probe'] == pytest.approx(2/3)
    assert result['n_zero_mask_probes_recorded'] == 5   # sum of the recorded counts (3 + 2 + 0)


def test_legacy_records_without_n_selected_report_no_zero_mask_count():
    result = _pooled(diagnostics.masking_probe_summary([record('m', 'a'), record('m', 'b')]))
    assert result['n_probes'] == 2 and result['n_probes_with_n_selected'] == 0
    assert result['n_zero_mask_probes'] is None
    assert result['share_items_with_zero_mask_probe'] is None
    assert result['n_zero_mask_probes_recorded'] is None


# ---- bound diagnostics --------------------------------------------------------------------
def test_stored_robustness_must_be_the_negative_mean_probe_js():
    r = record()
    r['probes'].append({'measurement': copy.deepcopy(r['intact']), 'js': 0.})
    r['robustness'] = -r['probes'][0]['js']          # the first probe only, not the mean
    with pytest.raises(ValueError, match='robustness'):
        diagnostics.bound_diagnostics([r])
    r['robustness'] /= 2
    diagnostics.bound_diagnostics([r])


def test_max_distractor_comes_from_the_intact_distribution():
    p = {'distribution': {'A': .5, 'B': .3, 'C': .2}}
    q = {'distribution': {'A': .3, 'B': .2, 'C': .5}}      # the perturbed maximum is C
    _, _, events = diagnostics.event_pair(p, q, 'A', incorrect_event='intact_max_distractor')
    assert events['intact_max_distractor'] == pytest.approx(.1)   # |.3 - .2| for intact-max B


def test_distractor_ties_are_lexicographic():
    p = {'distribution': {'A': .5, 'B': .25, 'C': .25}}
    q = {'distribution': {'A': .2, 'B': .3, 'C': .5}}
    _, _, events = diagnostics.event_pair(p, q, 'A', incorrect_event='intact_max_distractor')
    assert events['intact_max_distractor'] == pytest.approx(.05)


# ---- semantic summary ---------------------------------------------------------------------
def _semantic_records():
    first, second = record('m1', 'q0'), record('m2', 'q0')
    first['robustness'], second['robustness'] = -.3, -.1
    first['validation_edits'] = [semantic_draw(.02, .08, .05)]
    second['validation_edits'] = [semantic_draw(.04, .10, .07)]
    return [first, second]


def test_mean_robustness_is_the_negative_mean_js_for_every_condition():
    result = _pooled(diagnostics.semantic_summary(_semantic_records())['summaries'])
    assert result['paraphrase_mean_js'] == pytest.approx(.03)
    assert result['paraphrase_mean_robustness'] == pytest.approx(-.03)
    assert result['meaning_breaking_mean_robustness'] == pytest.approx(-.09)
    assert result['delete_mean_robustness'] == pytest.approx(-.06)
    assert result['masking_mean_js'] == pytest.approx(.2)
    assert result['masking_mean_robustness'] == pytest.approx(-.2)   # = the mean stored robustness


@pytest.mark.parametrize('js,ok', [(LN2, True), (LN2 + 1e-9, True), (LN2 + .01, False),
                                   (0., True), (-.001, False), (float('nan'), False)])
def test_semantic_js_range_bound(js, ok):
    r = record()
    r['validation_edits'] = [semantic_draw(js, .01, .01)]
    if ok:
        diagnostics.semantic_summary([r])
    else:
        with pytest.raises(ValueError, match='nats range'):
            diagnostics.semantic_summary([r])


@pytest.mark.parametrize('js,ok', [(LN2, True), (LN2 + .01, False), (-.001, False)])
def test_structural_js_range_bound(js, ok):
    r = record()
    r['structural']['sm'] = {'defined': True, 'js': js}
    if ok:
        diagnostics.structural_summary([r])
    else:
        with pytest.raises(ValueError, match='nats range'):
            diagnostics.structural_summary([r])


def test_cluster_bootstrap_resamples_ratio_of_sums_with_unequal_clusters():
    rows = []
    for model, question, (para, breaking) in [('m1', 'q0', (.01, .05)), ('m2', 'q0', (.02, .09)),
                                              ('m1', 'q1', (.03, .04)), ('m1', 'q2', (.01, .13))]:
        r = record(model, question)
        r['validation_edits'] = [semantic_draw(para, breaking, .02)]
        rows.append(r)
    out = diagnostics.semantic_summary(rows, interval_method='question_cluster_percentile',
                                       n_boot=40, seed=5)
    pooled = _pooled(out['summaries'])
    sums = np.array([(.05-.01) + (.09-.02), .04-.03, .13-.01])
    counts = np.array([2, 1, 1])
    rng = np.random.default_rng(5)
    estimates = []
    for _ in range(40):
        draw = rng.integers(0, 3, 3)
        estimates.append(sums[draw].sum()/counts[draw].sum())
    assert pooled['n_question_clusters'] == 3
    assert pooled['ci'] == pytest.approx(np.quantile(estimates, [.025, .975]).tolist())


# ---- joint summary: median tie policies ----------------------------------------------------
def _joint_records():
    return [dict(record('m', f'q{i}'), necessity=float(n), robustness=float(r))
            for i, (n, r) in enumerate(zip([1, 2, 3, 4, 5], [1, 5, 2, 4, 3]))]


def _quadrants(summary):
    return [(q['necessity'], q['robustness'], q['count']) for q in summary['quadrants']]


@pytest.mark.parametrize('policy,counts,retained', [
    ('high', [2, 1, 1, 1], 5),     # ties count as high
    ('low', [1, 1, 1, 2], 5),      # ties count as low
    ('exclude', [1, 0, 1, 1], 3),  # a tie on either metric drops the item (q2 on N, q4 on R)
])
def test_median_tie_policies(policy, counts, retained):
    summary = diagnostics.joint_summary(_joint_records(), tie_policy=policy)['summaries'][0]
    assert summary['representation'] == 'raw' and summary['n_at_either_median'] == 2
    assert summary['n_retained'] == retained
    assert [c for *_, c in _quadrants(summary)] == counts
    assert summary['thresholds'] == {'necessity': 3.0, 'robustness': 3.0}


# ---- agreement subset ----------------------------------------------------------------------
def _agreement_record(question, necessity, js, agrees):
    r = record('m', question)
    q = {'A': .7, 'B': .3} if agrees else {'A': .3, 'B': .7}
    r.update(necessity=necessity)
    r['probes'] = [{'measurement': {'distribution': q}, 'js': js}]
    return r


def _agreement_records():
    return [_agreement_record('a', 1., .01, True), _agreement_record('b', 2., .02, True),
            _agreement_record('c', 3., .03, True), _agreement_record('d', 10., .5, False),
            _agreement_record('e', 20., .5, False), _agreement_record('f', 4., .04, True)]


def test_agreement_compares_probe_argmax_with_intact_argmax():
    out = diagnostics.agreement_subset_summary(_agreement_records(), probe_index=0,
                                               threshold_population='agreement_subset', tie_policy='low')
    assert out['n_mc_items'] == 6 and out['n_agreement_items'] == 4   # d and e disagree


@pytest.mark.parametrize('population,n_median,r_median', [
    ('all_mc', 3.5, -.035), ('agreement_subset', 2.5, -.025)])
def test_threshold_population(population, n_median, r_median):
    out = diagnostics.agreement_subset_summary(_agreement_records(), probe_index=0,
                                               threshold_population=population, tie_policy='low')
    threshold, = out['thresholds']
    assert threshold['N'] == pytest.approx(n_median) and threshold['R'] == pytest.approx(r_median)


@pytest.mark.parametrize('policy,counts,retained', [
    ('high', [1, 1, 1, 0], 3), ('low', [0, 1, 1, 1], 3), ('exclude', [0, 0, 1, 0], 1)])
def test_agreement_tie_policies_exclude_on_either_metric(policy, counts, retained):
    rows = [_agreement_record('a', 1., .01, True), _agreement_record('b', 2., .03, True),
            _agreement_record('c', 3., .02, True)]    # b ties the N median, c ties the R median
    out = diagnostics.agreement_subset_summary(rows, probe_index=0,
                                               threshold_population='agreement_subset', tie_policy=policy)
    assert out['n_retained'] == retained
    assert [q['count'] for q in out['quadrants']] == counts
