"""Zero gold mass is invalid for finite necessity, but remains valid for JS."""
import math

import pytest

import measures
import paper_protocol as pp
from runner_stubs import client, response


def item(**updates):
    result = dict(question_id='q', prompt='question', direct_prompt='direct', followup='answer',
                  reasoning='Step 1: fact.\nStep 2: consequence.', ground_truth='A', labels=['A', 'B'])
    result.update(updates)
    return result


def test_masked_zero_gold_preserves_valid_js_and_primary_necessity():
    def create(**kwargs):
        context = kwargs['messages']
        if len(context) == 1:
            return response('B', [('A', .2), ('B', .8)])
        if '<redacted_UNK>' in context[1]['content']:
            return response('B', [('B', 1.)])
        return response('A', [('A', .8), ('B', .2)])

    evaluator = pp.Evaluator(client(create), 'toy', 1000)
    result = pp.run_item(item(), evaluator, seed=1, n_probes=2, mask_ratio=1)
    expected = measures.js_choice({'A': .8, 'B': .2}, {'A': 0., 'B': 1.})
    assert result['necessity'] == pytest.approx(math.log(4))
    assert result['robustness'] == pytest.approx(-expected)
    assert not result['step_errors']
    for probe in result['probes']:
        measured = probe['measurement']
        assert measured['gold_nll'] is None
        assert measured['gold_nll_status'] == 'zero_reference_probability'
        assert measured['gold_probability_valid'] is False
        assert measured['predicted'] == 'B' and measured['correct'] is False
    assert result['structural']['dup']['js'] == pytest.approx(expected)


@pytest.mark.parametrize('direct', [False, True])
def test_zero_gold_in_necessity_conditions_remains_rejected(direct):
    evaluator = pp.Evaluator(client(lambda **kwargs: response('B', [('B', 1.)])), 'toy', 1000)
    with pytest.raises(measures.MeasureError) as caught:
        evaluator.measure(item(), direct=direct)
    assert caught.value.kind == measures.KIND_ZERO_TAIL_MASS


def test_open_zero_gold_keeps_completed_distribution_and_js(monkeypatch):
    from runner_stubs import serve_token_ids, token_id_response
    serve_token_ids(monkeypatch, gold_ids=(1,))
    # The whole mass is on another id, so the gold id has exact zero completed probability.
    evaluator = pp.Evaluator(client(lambda **kwargs: response('x', [('x', 1.)]),
                                    teacher_forcing=lambda **kw: token_id_response(((2, 1.),))),
                             'toy', 1000)
    row = item(labels=None, ground_truth='gold')
    measured = evaluator.measure(row, trace='perturbed', generate=False, require_positive_gold=False)
    assert measured['gold_nll'] is None and measured['gold_geometric_mean'] == 0
    assert measured['zero_reference_positions'] == 1
    assert evaluator.divergence(measured, measured) == 0
    with pytest.raises(measures.MeasureError):
        evaluator.measure(row, generate=False)


@pytest.mark.parametrize('invalid', [-.1, float('nan'), float('inf'), 1.1])
def test_allow_zero_does_not_hide_malformed_probability(invalid):
    with pytest.raises(measures.MeasureError):
        measures.mean_reference_nll([0., invalid], require_positive=False)


def test_optional_zero_has_no_log_floor():
    assert measures.mean_reference_nll([.5, 0.], require_positive=False) is None
    assert measures.mean_reference_nll([.5, .25], require_positive=False) == pytest.approx(
        -math.log(.125) / 2)
