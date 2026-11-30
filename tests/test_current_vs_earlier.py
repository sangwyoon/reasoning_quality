"""Earlier metric definitions and the Current-vs-Earlier comparison tool."""
import json
import math

import numpy as np
import pytest

import measures
from analysis import current_vs_earlier as cve
from analysis import earlier_definitions as ed

FLOOR = 1e-10


# ---- earlier definitions ----

def test_earlier_choice_distribution_renormalizes_over_observed_letters_only():
    tops = [('A', math.log(.5)), (' A', math.log(.2)), ('B.', math.log(.1)), ('x', math.log(.1))]
    dist = ed.choice_distribution(tops)
    assert dist == pytest.approx({'A': 5 / 6, 'B': 1 / 6, 'C': 0., 'D': 0.})
    assert ed.choice_nll(dist, 'C') == pytest.approx(-math.log(FLOOR))
    assert ed.choice_nll(dist, 'A') == pytest.approx(-math.log(5 / 6))
    assert ed.choice_distribution([('x', 0.)]) == {k: .25 for k in 'ABCD'}


def test_earlier_choice_js_floors_each_letter():
    p, q = {'A': 1., 'B': 0., 'C': 0., 'D': 0.}, {'A': 0., 'B': 1., 'C': 0., 'D': 0.}
    expected = 0.
    for pv, qv in ((1., FLOOR), (FLOOR, 1.), (FLOOR, FLOOR), (FLOOR, FLOOR)):
        m = (pv + qv) / 2
        expected += .5 * pv * math.log(pv / m) + .5 * qv * math.log(qv / m)
    assert ed.choice_js(p, q) == pytest.approx(expected)
    assert ed.choice_js(p, p) == 0


def test_earlier_open_js_sums_union_only():
    vocab = 10
    p, q = {'a': .5}, {'b': .4}
    p_def, q_def = .5 / 9, .6 / 9
    expected = 0.
    for pv, qv in ((.5, q_def), (p_def, .4)):
        m = (pv + qv) / 2
        expected += .5 * pv * math.log(pv / m) + .5 * qv * math.log(qv / m)
    assert ed.open_js(p, .5, q, .4, vocab) == pytest.approx(expected)
    assert ed.open_js(p, .5, q, .4, vocab) != pytest.approx(measures.js_open_ended(p, .5, q, .4, vocab))


def test_earlier_open_nll_fills_missing_gold_from_tail():
    assert ed.open_nll('a', {'a': .5}, .5, 10) == pytest.approx(-math.log(.5))
    assert ed.open_nll('z', {'a': .5}, .5, 10) == pytest.approx(-math.log(.5 / 9))
    assert ed.open_nll('z', {'a': 1.}, 1., 10) == pytest.approx(-math.log(FLOOR / 9))


def test_substring_correctness():
    assert ed.substring_correct('12', 'The answer is 12.') is True
    assert ed.substring_correct('1', 'The answer is 12.') is True  # substring, as defined
    assert ed.substring_correct('Pi', 'pi') is True
    assert ed.substring_correct('3', 'four') is False


def test_open_ended_record_conversion_uses_stored_positions():
    def m(p):
        return {'positions': [{'gold_token': 'token_id:1', 'distribution': {'token_id:1': p}, 'mass': p}]}
    record = {'benchmark': 'math_t', 'vocab_size': 10, 'direct': m(.1), 'intact': m(.5),
              'probes': [{'measurement': m(.4)}, {'measurement': m(.5)}]}
    out = ed.open_ended_record(record)
    assert out['necessity'] == pytest.approx(math.log(.5 / .1))
    expected_js = ed.open_js({'token_id:1': .5}, .5, {'token_id:1': .4}, .4, 10)
    assert out['robustness'] == pytest.approx(-expected_js / 2)
    with pytest.raises(ValueError, match='raw top-k'):
        ed.open_ended_record({'benchmark': 'gpqa', 'intact': {'distribution': {'A': 1.}}})


# ---- comparison ----

OFFSET = {'phys': .03, 'chem': -.02, 'alg': .05, 'geo': -.04}


def records(shift=0., flip=()):
    rows = []
    for scale in (1., 3., 8., 24.):
        s = math.log(scale)
        for bench, subtasks in (('gpqa', ('phys', 'chem')), ('math_t', ('alg', 'geo'))):
            for sub in subtasks:
                cell = ((int(scale) * 3 + len(sub)) % 4 - 1.5) * .01
                for q in range(5):
                    qid = f'{sub}{q}'
                    noise = ((q * 7 + int(scale)) % 5 - 2) * 1e-3 + cell + OFFSET[sub]
                    rows.append(dict(model=f'fam-{scale}', family='fam', scale_b=scale, benchmark=bench,
                                     subtask=sub, question_id=qid, trace_sha256=f'{scale}{bench}{qid}',
                                     necessity=1 + .3 * s - .1 * s * s + noise + shift,
                                     robustness=-.01 - .002 * s + .001 * s * s + noise / 10,
                                     correct_intact=(qid, scale) not in flip, error=None))
    return rows


def test_compare_reports_coefficients_differences_and_agreement_vs_earlier():
    current, earlier = records(), records(shift=.01, flip={('phys0', 1.)})
    report = cve.compare(current, earlier)
    assert report['difference_target'] == 'current_vs_earlier'
    assert report['n_paired'] == len(current)
    coef = report['coefficients']['fam']
    assert coef['current']['necessity']['beta2'] < 0 < coef['current']['robustness']['beta2']
    diff = report['mean_absolute_difference']['current_vs_earlier']
    assert diff['necessity'] == pytest.approx(.01)
    assert diff['robustness'] == pytest.approx(0, abs=1e-12)
    agree = report['correctness_label_agreement']['current_vs_earlier']
    assert agree == pytest.approx(1 - 1 / len(current))


def test_compare_against_named_reference_reports_both_columns():
    reference = records()
    report = cve.compare(records(), records(shift=.02), reference=reference, reference_label='manuscript')
    assert report['difference_target'] == 'reference:manuscript'
    diffs = report['mean_absolute_difference']
    assert diffs['current_vs_reference']['necessity'] == pytest.approx(0)
    assert diffs['earlier_vs_reference']['necessity'] == pytest.approx(.02)
    with pytest.raises(ValueError, match='label'):
        cve.compare(records(), records(), reference=reference)


def test_pairing_is_strict_on_identity_and_traces():
    earlier = records()
    earlier[0] = dict(earlier[0], trace_sha256='other')
    with pytest.raises(ValueError, match='trace'):
        cve.compare(records(), earlier)
    with pytest.raises(ValueError, match='unpaired'):
        cve.compare(records(), records()[1:])
    report = cve.compare(records(), records()[1:], allow_unpaired=True)
    assert report['unpaired'] == {'current_only': 1, 'earlier_only': 0}


def test_choice_example_contrasts_definitions():
    example = {'kind': 'choice', 'labels': ['A', 'B', 'C', 'D'], 'gold': 'D', 'vocab_size': 1000,
               'reference_top_logprobs': [['A', math.log(.6)], ['B', math.log(.3)], ['x', math.log(.05)]],
               'perturbed_top_logprobs': [['A', math.log(.2)], ['B', math.log(.7)], ['x', math.log(.05)]]}
    out = cve.example_metrics(example)
    assert out['earlier']['nll_reference'] == pytest.approx(-math.log(FLOOR))
    dist, _ = measures.choice_distribution(example['reference_top_logprobs'], example['labels'], 1000)
    assert out['current']['nll_reference'] == pytest.approx(-math.log(dist['D']))
    assert out['current']['js'] > 0 and out['earlier']['js'] > 0


def test_open_example_contrasts_definitions():
    example = {'kind': 'open', 'vocab_size': 50, 'gold_token': 'a',
               'reference': {'distribution': {'a': .6, 'b': .2}},
               'perturbed': {'distribution': {'a': .2, 'b': .6}}}
    out = cve.example_metrics(example)
    assert out['current']['js'] == pytest.approx(measures.js_open_ended({'a': .6, 'b': .2}, .8,
                                                                        {'a': .2, 'b': .6}, .8, 50))
    assert out['earlier']['js'] == pytest.approx(ed.open_js({'a': .6, 'b': .2}, .8, {'a': .2, 'b': .6}, .8, 50))
    assert out['current']['nll_reference'] == pytest.approx(-math.log(.6))


def test_cli_writes_explicit_target(tmp_path):
    def dump(name, rows):
        path = tmp_path / name
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return str(path)
    out = tmp_path / 'cmp.json'
    assert cve.main(['--current', dump('c.jsonl', records()), '--earlier', dump('e.jsonl', records(shift=.01)),
                     '--out', str(out)]) == 0
    report = json.loads(out.read_text())
    assert report['difference_target'] == 'current_vs_earlier'
    assert np.isfinite(report['coefficients']['fam']['earlier']['necessity']['beta2'])
