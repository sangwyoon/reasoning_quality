import copy
import json
import math

import pytest

import measures
from analysis import structural_proxies as proxies


def mc_record(question='q', benchmark='benchmark', direct_probability=.2):
    p = {'A': .8, 'B': .2}
    q = {'A': direct_probability, 'B': 1-direct_probability}
    changed = {'A': .4, 'B': .6}
    js = measures.js_choice(p, changed)
    return dict(question_id=question, model='model', family='family', benchmark=benchmark,
        scale_b=3., ground_truth='A', mask_ratio=.1, necessity=math.log(.8/direct_probability),
        robustness=-js, vocab_size=4, direct={'distribution': q, 'correct': False,
        'gold_nll': -math.log(direct_probability)}, intact={'distribution': p, 'correct': True},
        probes=[{'measurement': {'distribution': changed}, 'js': js}],
        correct_intact=True, correct_qonly=False)


def open_record():
    record = mc_record()
    left = [{'gold_token': 'x', 'distribution': {'x': .8}, 'mass': .8}]*2
    right = [{'gold_token': 'x', 'distribution': {'x': .4}, 'mass': .4},
             {'gold_token': 'x', 'distribution': {'x': .16}, 'mass': .16}]
    record.update(vocab_size=3, ground_truth='xx',
        direct={'positions': right, 'correct': True,
                'gold_nll': -(math.log(.4)+math.log(.16))/2},
        intact={'positions': left, 'correct': False}, correct_intact=False, correct_qonly=True,
        robustness=0., probes=[{'measurement': {'positions': copy.deepcopy(left)}, 'js': 0.}])
    return record


def test_choice_proxy_definitions_and_kl_direction():
    record = mc_record()
    item = proxies.item_proxies(record)
    expected = .8*math.log(.8/.2)+.2*math.log(.2/.8)
    assert item['ell_KL'] == pytest.approx(expected)
    assert item['sigma_prob'] == pytest.approx(.2)
    assert item['r_acc'] == 1
    assert item['u_JS'] == pytest.approx(1+record['robustness']/math.log(2))
    asymmetric = mc_record(direct_probability=.35)
    item = proxies.item_proxies(asymmetric)
    assert item['ell_KL'] == pytest.approx(.8*math.log(.8/.35)+.2*math.log(.2/.65))
    assert item['ell_KL'] != pytest.approx(.35*math.log(.35/.8)+.65*math.log(.65/.2))


def test_open_full_tail_kl_and_geometric_not_arithmetic_gold_probability():
    item = proxies.item_proxies(open_record())
    first = .8*math.log(.8/.4)+.2*math.log(.2/.6)
    second = .8*math.log(.8/.16)+.2*math.log(.2/.84)
    assert item['ell_KL'] == pytest.approx((first+second)/2)
    assert item['sigma_prob'] == pytest.approx(math.sqrt(.4*.16))
    assert item['sigma_prob'] != pytest.approx((.4+.16)/2)
    assert item['r_acc'] == -1  # Accuracy difference is allowed to be negative.
    assert item['u_JS'] == 1
    assert item['scope'] == 'mean_gold_prefix_token_distribution'


def test_open_prefix_mismatch_and_stale_nll_rejected():
    record = open_record()
    record['direct']['positions'][1]['gold_token'] = 'y'
    with pytest.raises(ValueError, match='gold-prefix'):
        proxies.item_proxies(record)
    record = open_record(); record['direct']['gold_nll'] = 123
    with pytest.raises(ValueError, match='stored direct NLL'):
        proxies.item_proxies(record)


def test_u_js_averages_probe_divergences_before_transform():
    record = mc_record()
    record['probes'].append({'measurement': {'distribution': {'A': .8, 'B': .2}}, 'js': 0.})
    record['robustness'] /= 2
    item = proxies.item_proxies(record)
    assert item['n_probes'] == 2
    assert item['u_JS'] == pytest.approx(1+record['robustness']/math.log(2))
    record['robustness'] = 0
    with pytest.raises(ValueError, match='negative mean probe'):
        proxies.item_proxies(record)


def test_pooled_summary_weights_benchmarks_equally_not_items():
    records = [mc_record(f'q{i}', 'large', .1) for i in range(3)]
    records.append(mc_record('q0', 'small', .9))
    report = proxies.build_report(records)
    pooled = report['pooled_equal_benchmark_summaries'][0]
    assert pooled['sigma_prob'] == pytest.approx(.5)
    assert pooled['n_model_items'] == 4 and pooled['n_benchmarks'] == 2
    assert pooled['benchmarks'] == ['large', 'small']
    assert len(report['benchmark_summaries']) == 2


def test_infinite_kl_is_not_dropped_or_replaced_by_finite_floor():
    record = mc_record(direct_probability=1.)
    report = proxies.build_report([record, mc_record('another')])
    assert report['items'][0]['ell_KL'] is None
    assert report['items'][0]['ell_KL_status'] == 'positive_infinity'
    assert report['benchmark_summaries'][0]['ell_KL_status'] == 'positive_infinity'
    assert report['pooled_equal_benchmark_summaries'][0]['ell_KL'] is None
    assert report['pooled_equal_benchmark_summaries'][0]['n_infinite_kl'] == 1
    json.dumps(report, allow_nan=False)


def test_mask_rate_must_be_confirmed_and_match_provenance(tmp_path):
    record = mc_record()
    del record['mask_ratio']
    with pytest.raises(ValueError, match='documented'):
        proxies.item_proxies(record)
    config = tmp_path/'config.json'; config.write_text(json.dumps({'mask_ratio': .1}))
    record['run_config'] = str(config)
    assert proxies.item_proxies(record)['mask_ratio'] == .1
    record['mask_ratio'] = .2
    with pytest.raises(ValueError, match='disagree'):
        proxies.item_proxies(record)
    del record['run_config']
    with pytest.raises(ValueError, match='requires 10%'):
        proxies.item_proxies(record)


def test_correctness_and_checkpoint_metadata_must_be_consistent():
    record = mc_record(); record['correct_intact'] = False
    with pytest.raises(ValueError, match='correctness verdicts disagree'):
        proxies.item_proxies(record)
    record = mc_record(); record['intact']['correct'] = 'yes'
    with pytest.raises(ValueError, match='recorded binary verdict'):
        proxies.item_proxies(record)
    first, second = mc_record(), mc_record('q2')
    second['scale_b'] = 7
    with pytest.raises(ValueError, match='one family and parameter'):
        proxies.build_report([first, second])


def test_cli_empty_and_failed_records_are_reported(tmp_path):
    source = tmp_path/'input.jsonl'; output = tmp_path/'report.json'
    source.write_text(json.dumps(mc_record())+'\n'+json.dumps({'error': 'missing logprobs'})+'\n')
    assert proxies.main(['--input', str(source), '--out', str(output)]) == 0
    report = json.loads(output.read_text())
    assert report['n_successful_records'] == 1
    assert len(report['failures']) == 1
    assert 'single-crossing' in report['scope']
    empty = proxies.build_report([])
    assert empty['pooled_equal_benchmark_summaries'] == []
def test_failed_generation_step_leaves_accuracy_unset_and_is_counted(tmp_path):
    judged = open_record()
    unjudged = open_record()
    unjudged.update(question_id='q2', correct_intact=None, error='generation: judge unavailable',
                    step_errors={'generation': 'judge unavailable'})
    unjudged['intact'] = dict(unjudged['intact'], correct=None)
    source = tmp_path/'input.jsonl'; output = tmp_path/'report.json'
    source.write_text(json.dumps(judged)+'\n'+json.dumps(unjudged)+'\n')
    assert proxies.main(['--input', str(source), '--out', str(output)]) == 0
    report = json.loads(output.read_text())
    item = report['items'][1]
    assert item['r_acc'] is None and item['accuracy_intact'] is None
    assert item['accuracy_direct'] is None and item['u_JS'] == 1 and item['ell_KL'] is not None
    cell = report['benchmark_summaries'][0]
    assert cell['n_model_items'] == 2 and cell['n_without_verdict'] == 1
    assert cell['r_acc'] == -1 and cell['accuracy_intact'] == 0 and cell['accuracy_direct'] == 1
    assert report['pooled_equal_benchmark_summaries'][0]['n_without_verdict'] == 1
    missing = open_record()
    missing['intact'] = dict(missing['intact'], correct=None)
    missing['correct_intact'] = None
    with pytest.raises(ValueError, match='binary verdict'):
        proxies.item_proxies(missing)


def test_positive_subnormal_probability_has_finite_choice_kl():
    from analysis.structural_proxies import _kl_choice
    import math
    value = _kl_choice({'A': .5, 'B': .5}, {'A': 1e-320, 'B': 1.})
    assert math.isfinite(value)
    assert value == pytest.approx(.5*(math.log(.5)-math.log(1e-320))+.5*math.log(.5))

