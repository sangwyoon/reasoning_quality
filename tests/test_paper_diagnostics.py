import copy
import json
import math

import pytest

import measures
from analysis import paper_diagnostics as diagnostics


def record(model='m1', question='q1'):
    p, q = {'A': .8, 'B': .2}, {'A': .4, 'B': .6}
    js = measures.js_choice(p, q)
    return dict(model=model, benchmark='test', question_id=question, family='family',
        necessity=1., robustness=-js, ground_truth='A', vocab_size=4,
        intact={'distribution': p}, probes=[{'measurement': {'distribution': q}, 'js': js}],
        necessity_without_last_step=.8, n_steps=3, leakage=False,
        structural={'sm': {'defined': True, 'js': .2, 'signed_effect': js-.2},
                    'dup': {'defined': False}})


def semantic_draw(paraphrase, breaking, deletion):
    return {'indices': [0], 'n_sentences': 3,
        'paraphrase': {'js': paraphrase}, 'meaning_breaking': {'js': breaking},
        'delete': {'js': deletion}}


def test_full_residual_js_bounds_the_gold_token_shift():
    p = {'positions': [{'gold_token': 'x', 'distribution': {'x': .8}, 'mass': .8}]}
    q = {'positions': [{'gold_token': 'x', 'distribution': {'x': .4}, 'mass': .4}]}
    scope, js, events = diagnostics.event_pair(p, q, 'x', vocab_size=5)
    assert scope == 'gold_prefix_token_events_only'
    assert js == pytest.approx(.0863046217355342)
    assert events['gold_token'] == pytest.approx(.4)
    assert math.sqrt(2*js) >= events['gold_token']
    explicit_p = dict(x=.8, a=.05, b=.05, c=.05, d=.05)
    explicit_q = dict(x=.4, a=.15, b=.15, c=.15, d=.15)
    assert js == pytest.approx(measures.js_choice(explicit_p, explicit_q))


def test_gold_prefix_average_bound_not_sequence_bound():
    p = {'positions': [
        {'gold_token': 'x', 'distribution': {'x': .8}, 'mass': .8},
        {'gold_token': 'y', 'distribution': {'x': .6}, 'mass': .6}]}
    q = {'positions': [
        {'gold_token': 'x', 'distribution': {'x': .4}, 'mass': .4},
        {'gold_token': 'y', 'distribution': {'x': .6}, 'mass': .6}]}
    _, js, shifts = diagnostics.event_pair(p, q, 'xy', vocab_size=5)
    assert js == pytest.approx(.0863046217355342/2)
    assert shifts['gold_token'] == pytest.approx(.2)
    assert shifts['gold_token'] <= math.sqrt(2*js)
    q['positions'][1]['gold_token'] = 'z'
    with pytest.raises(ValueError, match='gold-prefix'):
        diagnostics.event_pair(p, q, 'xy', vocab_size=5)


def test_mc_support_and_distractor_selection_explicit():
    p = {'distribution': {'A': .5, 'B': .3, 'C': .2}}
    q = {'distribution': {'A': .3, 'B': .4, 'C': .3}}
    _, _, events = diagnostics.event_pair(p, q, 'A')
    assert set(events) == {'correct_choice'}
    _, _, events = diagnostics.event_pair(p, q, 'A', incorrect_event='intact_max_distractor')
    assert events['intact_max_distractor'] == pytest.approx(.1)
    with pytest.raises(ValueError, match='supports'):
        diagnostics.event_pair(p, {'distribution': {'A': .5, 'D': .5}}, 'A')


def test_reject_invalid_completed_distribution():
    p = {'positions': [{'gold_token': 'x', 'distribution': {'x': .8}, 'mass': .7}]}
    with pytest.raises(ValueError, match='probability sum'):
        diagnostics.event_pair(p, p, 'x', vocab_size=5)
    p['positions'][0]['mass'] = .8
    with pytest.raises(ValueError, match='no unobserved'):
        diagnostics.event_pair(p, p, 'x', vocab_size=1)


def test_bound_expected_over_multiple_probes_and_stale_js_detection():
    r = record()
    r['probes'].append({'measurement': copy.deepcopy(r['intact']), 'js': 0.})
    r['robustness'] /= 2
    result = diagnostics.bound_diagnostics([r])
    expected = result['expected_over_probes'][0]
    assert expected['mean_delta'] == pytest.approx(.2)
    assert expected['mean_pair_bound'] <= expected['bound_of_mean_js']
    assert not any(p['violation'] for p in result['pairs'])
    r['probes'][0]['js'] = 0.
    with pytest.raises(ValueError, match='recomputed'):
        diagnostics.bound_diagnostics([r])


def test_last_step_estimands_not_silently_interchanged():
    first, second, zero = record(), record('m2'), record('m3')
    first.update(necessity=1., necessity_without_last_step=.5)
    second.update(necessity=3., necessity_without_last_step=3.)
    zero.update(necessity=0., necessity_without_last_step=-1.)
    result = diagnostics.last_step_summary([first, second])[0]
    assert result['relative_drop_of_means'] == pytest.approx(.125)
    assert result['mean_item_relative_drop'] == pytest.approx(.25)
    result = diagnostics.last_step_summary([first, second, zero])[0]
    assert result['n_zero_baseline_excluded_from_item_relative_drop'] == 1
    assert result['mean_item_relative_drop'] == pytest.approx(.25)
    assert result['n_paired'] == 3


def test_audit_denominator_excludes_unaudited_not_all_items():
    first, second, third = record(), record('m2'), record('m3')
    first['leakage'] = True
    del third['leakage']
    result = diagnostics.leakage_summary([first, second, third])[0]
    assert result['leakage_rate_verified_only'] == .5
    assert result['n_audited'] == 2
    assert result['n_unaudited'] == 1


def test_semantic_uses_paired_item_means_not_unequal_draw_counts():
    first, second = record(), record('m2', 'q2')
    first['validation_edits'] = [semantic_draw(.01, .05, .02)]*3
    second['validation_edits'] = [semantic_draw(.03, .05, .04)]
    result = diagnostics.semantic_summary([first, second])['summaries'][0]
    assert result['n_matched_draws'] == 4
    assert result['paraphrase_mean_js'] == pytest.approx(.02)
    assert result['paraphrase_minus_breaking_robustness'] == pytest.approx(.03)
    assert result['ratio_mean_breaking_js_to_mean_paraphrase_js'] == pytest.approx(2.5)
    del second['validation_edits'][0]['delete']
    with pytest.raises(ValueError, match='all three'):
        diagnostics.semantic_summary([first, second])


def test_semantic_interval_requires_configuration_and_clusters_questions_across_models():
    rows = [record(f'm{i}', f'q{i//2}') for i in range(4)]
    for i, r in enumerate(rows):
        r['validation_edits'] = [semantic_draw(.01, .02+i*.01, .03)]
    with pytest.raises(ValueError, match='explicit seed'):
        diagnostics.semantic_summary(rows, interval_method='question_cluster_percentile')
    kwargs = dict(interval_method='question_cluster_percentile', seed=17, n_boot=50)
    result = diagnostics.semantic_summary(rows, **kwargs)
    assert result == diagnostics.semantic_summary(rows, **kwargs)
    assert result['summaries'][0]['n_question_clusters'] == 2
    assert result['summaries'][0]['n_model_items'] == 4
    assert 'p_value' not in result['summaries'][0]


def test_structural_effect_orientation_and_undefined_counts():
    r = record()
    result = diagnostics.structural_summary([r])
    effect = result['items'][0]['signed_effect']
    assert effect == pytest.approx(-r['robustness']-.2)
    assert effect < 0  # Step removal makes the masking penalty larger.
    assert result['n_missing_or_undefined']['dup'] == 1
    r['structural']['sm']['signed_effect'] *= -1
    with pytest.raises(ValueError, match='inconsistent'):
        diagnostics.structural_summary([r])


def test_normalized_joint_shares_and_raw_spearman():
    rows = []
    for q in range(2):
        for m, (n, r) in enumerate(((0., 0.), (2., -2.), (1., -1.))):
            row = record(f'm{m}', f'q{q}')
            row.update(necessity=n, robustness=r)
            rows.append(row)
    result = diagnostics.joint_summary(rows, tie_policy='exclude')
    assert all(s['n_at_either_median'] == 2 for s in result['summaries'])
    assert all(s['n_retained'] == 4 for s in result['summaries'])
    for summary in result['summaries']:
        assert sum(x['share'] for x in summary['quadrants']) == pytest.approx(1.)
    assert all(r['spearman_rho'] == pytest.approx(-1.) for r in result['spearman'])
    assert all(r['n_model_items'] == 6 for r in result['spearman'])


def test_duplicates_failures_and_json_serializable_constant_scores():
    r = record()
    with pytest.raises(ValueError, match='duplicate'):
        diagnostics.valid_records([r, r])
    report = diagnostics.build_report([r, {'model': 'failed', 'error': 'bad response'}], tie_policy='high')
    assert len(report['failures']) == 1
    assert report['joint']['summaries'][1]['n_missing_or_constant'] == 1
    json.dumps(report, allow_nan=False)


def test_cli_jsonl_end_to_end(tmp_path):
    path = tmp_path/'input.jsonl'; output = tmp_path/'report.json'
    path.write_text(json.dumps(record())+'\n')
    diagnostics.main(['--input', str(path), '--out', str(output), '--median-ties', 'low'])
    result = json.loads(output.read_text())
    assert result['n_successful_records'] == 1
    assert result['bounds']['pairs'][0]['scope'] == 'multiple_choice_answer_events'
    assert result['semantic']['interval_method'] is None


def test_open_position_with_rounded_mass_accepted_by_runner_is_accepted():
    dist, mass = measures.topk_distribution(
        [type('T', (), {'token': ' 4', 'logprob': 0.0})(), type('T', (), {'token': 'x', 'logprob': -14.5})()], 100)
    assert mass == pytest.approx(1.0)
    assert sum(dist.values()) == pytest.approx(1.0)
    p = {'positions': [{'gold_token': ' 4', 'distribution': dist, 'mass': mass}]}
    _, js, _ = diagnostics.event_pair(p, p, ' 4', vocab_size=100)
    assert js == pytest.approx(0, abs=1e-9)


def test_single_step_predicate_is_shared_and_covers_legacy_records():
    legacy = record('legacy', 'q1')
    legacy.update(n_steps=1, necessity_without_last_step=.5)  # no last_step_defined, SM stored as defined
    assert legacy['structural']['sm']['defined'] is True
    flagged = record('flagged', 'q2')
    flagged.update(last_step_defined=False, necessity_without_last_step=None)
    multi = record('multi', 'q3')
    assert diagnostics.is_single_step(legacy) and diagnostics.is_single_step(flagged)
    assert not diagnostics.is_single_step(multi)
    last = diagnostics.last_step_summary([legacy, flagged, multi])[0]
    assert (last['n_paired'], last['n_single_step']) == (2, 2)
    structural = diagnostics.structural_summary([legacy, flagged, multi])
    assert structural['n_single_step']['sm'] == 2
    assert [r['model'] for r in structural['items'] if r['condition'] == 'sm'] == ['legacy', 'flagged', 'multi']


def test_delete_that_empties_the_trace_is_counted_and_retained_in_delete_mean():
    first, second = record(), record('m2', 'q2')
    emptied = {**semantic_draw(.01, .05, .6), 'indices': [0, 1, 2], 'delete_empties_trace': True,
               'edit_fraction': 1.0}
    first['validation_edits'] = [emptied, semantic_draw(.01, .05, .02)]
    second['validation_edits'] = [{**semantic_draw(.01, .05, .65), 'indices': [0, 1, 2]}]  # legacy: derived
    result = diagnostics.semantic_summary([first, second])
    summary = result['summaries'][0]
    assert summary['n_delete_empties_trace'] == 2 and summary['n_full_edit_draws'] == 2
    assert summary['delete_mean_js'] == pytest.approx(((.6+.02)/2+.65)/2)
    assert summary['paraphrase_mean_js'] == pytest.approx(.01)
    assert result['items'][1]['delete_js'] == pytest.approx(.65)


# ---- review fixes: leakage three ways, zero-mask probes, vocab_size, docstring ----
def test_leakage_reported_verified_only_raw_and_with_bounds():
    rows = [record('m1'), record('m2'), record('m3'), record('m4'), record('m5')]
    rows[0].update(leakage=True, leakage_audit={'leakage': True, 'evidence_verified': True})
    rows[1].update(leakage=True, leakage_audit={'leakage': True, 'evidence_verified': False})  # quote not verbatim
    rows[2].update(leakage=True)                            # legacy: evidence_verified absent -> True
    rows[3].update(leakage=False, leakage_audit={'leakage': False, 'evidence_verified': True})
    del rows[4]['leakage']                                   # unaudited
    result = diagnostics.leakage_summary(rows)[0]
    assert result['n_audited'] == 4 and result['n_unaudited'] == 1
    assert result['leakage_rate_verified_only'] == pytest.approx(2/4)
    assert result['leakage_rate_raw'] == pytest.approx(3/4)
    assert result['n_flagged_verified'] == 2 and result['n_flagged_raw'] == 3
    assert result['leakage_rate_bounds']['lower'] == pytest.approx(2/5)
    assert result['leakage_rate_bounds']['upper'] == pytest.approx((3+1)/5)


def test_leakage_rates_none_when_nothing_audited():
    row = record(); del row['leakage']
    result = diagnostics.leakage_summary([row])[0]
    assert result['leakage_rate_verified_only'] is None and result['leakage_rate_raw'] is None
    assert result['leakage_rate_bounds'] == {'lower': 0.0, 'upper': 1.0}


def test_zero_mask_probes_are_counted_per_group():
    a, b, c = record('m1'), record('m2'), record('m3')
    probe = a['probes'][0]
    a['probes'] = [{**probe, 'n_selected': 0}, {**probe, 'n_selected': 2}]
    b['probes'] = [{**probe, 'n_selected': 3}]
    c['probes'] = [{**probe, 'n_selected': 0}]
    c['n_zero_mask_probes'] = 1
    summary = diagnostics.masking_probe_summary([a, b, c])[0]
    assert summary['n_probes'] == 4 and summary['n_zero_mask_probes'] == 2
    assert summary['n_items_with_zero_mask_probe'] == 2
    assert summary['share_items_with_zero_mask_probe'] == pytest.approx(2/3)
    assert summary['n_zero_mask_probes_recorded'] == 1


def test_build_report_includes_masking_probe_summary():
    report = diagnostics.build_report([record()], tie_policy='high')
    # record() carries no n_selected (legacy): nothing was recorded, which is not zero.
    assert report['masking_probes'][0]['n_zero_mask_probes'] is None


def test_open_ended_pair_without_vocab_size_raises_value_error():
    p = {'positions': [{'gold_token': 'x', 'distribution': {'x': .8}, 'mass': .8}]}
    with pytest.raises(ValueError, match='vocabulary size'):
        diagnostics.event_pair(p, p, 'x', vocab_size=None)


def test_valid_records_docstring_matches_duplicate_behaviour():
    doc = diagnostics.valid_records.__doc__
    assert 'raise' in doc and 'read_records' in doc


def _corrupt_js(monkeypatch, value=.001):
    """Make the recomputed JS (hence the bound sqrt(2 JS)) far too small for the observed shift."""
    monkeypatch.setattr(measures, 'js_choice', lambda p, q: value)
    r = record()
    r['probes'][0]['js'] = value
    r['robustness'] = -value
    return r


def test_bound_violation_is_detected_for_a_corrupted_record(monkeypatch):
    r = _corrupt_js(monkeypatch)
    result = diagnostics.bound_diagnostics([r])
    assert all(p['violation'] for p in result['pairs'])
    assert result['expected_over_probes'][0]['violation'] is True
    summary = result['pair_summaries'][0]
    assert summary['n_violations'] == 1 and summary['violation_rate'] == 1.0
    assert summary['median_slack'] < 0


def test_violation_tolerance_is_honoured(monkeypatch):
    r = _corrupt_js(monkeypatch)
    # delta - bound = .4 - sqrt(.002) ~ .355
    assert diagnostics.bound_diagnostics([r], tolerance=.3)['pairs'][0]['violation'] is True
    loose = diagnostics.bound_diagnostics([r], tolerance=.4)
    assert loose['pairs'][0]['violation'] is False
    assert loose['expected_over_probes'][0]['violation'] is False
