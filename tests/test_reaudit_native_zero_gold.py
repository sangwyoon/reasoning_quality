"""Native runners retain JS when intervention gold probability is exactly zero."""
import importlib
import math

import pytest

import measures
from runner_stubs import client, response
from test_failure_records import _kl, MC_KL_RUNNERS
from test_open_failure_alignment import RUNNERS, item


TRACE = 'Step 1: fact.\nStep 2: consequence.'


def configure(module, monkeypatch):
    monkeypatch.setattr(module, 'VOCAB_SIZE', 1000)
    monkeypatch.setattr(module, 'THINKING_MODEL', False, raising=False)
    monkeypatch.setattr(module, 'N_PROBES', 2, raising=False)
    monkeypatch.setattr(module, 'apply_mask10', lambda text, *args: 'MASK ' + text)
    monkeypatch.setattr(module, 'duplicate_step', lambda *args: ('DUP', 0))
    monkeypatch.setattr(module, 'remove_one_step', lambda *args: ('SM', 1))


@pytest.mark.parametrize('name', MC_KL_RUNNERS)
@pytest.mark.parametrize('zero_intact', [False, True])
def test_mc_js_survives_optional_zero_but_intact_is_strict(name, zero_intact, monkeypatch, tmp_path):
    module = importlib.import_module(name)
    configure(module, monkeypatch)

    def create(**kwargs):
        intact = kwargs['messages'][1]['content'] == TRACE
        tokens = [('A', .7), ('B', .1), ('C', .1), ('D', .1)] if intact and not zero_intact else [('B', 1.)]
        return response('B', tokens)

    result = _kl(module, client(create), tmp_path / 'mc.jsonl', {'reasoning': TRACE})
    if zero_intact:
        assert result['error_kind'] == measures.KIND_ZERO_TAIL_MASS
        return
    assert result.get('error') is None
    assert result['kl_oh_cot'] == pytest.approx(-math.log(.7))
    assert result['kl_oh_cot_m'] is None
    assert result['js_cot_cotm'] > 0
    assert result['kl_oh_dup'] is None and result['js_dup_dupm'] == 0
    assert not result['reference_probability_status']['cot_m']['gold_probability_valid']


@pytest.mark.parametrize('name', RUNNERS)
@pytest.mark.parametrize('zero_intact', [False, True])
def test_open_js_survives_optional_zero_but_intact_is_strict(name, zero_intact, monkeypatch, tmp_path):
    module = importlib.import_module(name)
    configure(module, monkeypatch)

    def teacher_force(_client, messages, _gold):
        intact = messages[1]['content'] == TRACE
        probability = .7 if intact and not zero_intact else 0.
        return [('2', {'2': probability, 'x': 1-probability}, 1.)]

    monkeypatch.setattr(module, 'teacher_force', teacher_force)
    result = module.process_kl(None, item(name), 0, tmp_path / 'open.jsonl', {'reasoning': TRACE})
    if zero_intact:
        assert result['error_kind'] == measures.KIND_ZERO_TAIL_MASS
        return
    assert result.get('error') is None
    assert result['kl_oh_cot'] == pytest.approx(-math.log(.7))
    assert result['kl_oh_cot_m'] is None and result['js_cot_cotm'] > 0
    assert result['kl_oh_sm'] is None and result['js_sm_smm'] == 0
    assert result['reference_probability_status']['cot_m']['zero_reference_positions'] == 1


def test_sentence_open_zero_gold_and_prefix_identity(monkeypatch):
    module = importlib.import_module('run_sentence_ablation_all')
    monkeypatch.setattr(module, 'VOCAB_SIZE', 1000)
    monkeypatch.setattr(module, 'generate_answer', lambda *args: 'wrong')
    monkeypatch.setattr(module, 'JUDGE', lambda *args: False)
    def measure(_client, _prompt, _followup, text, _gold):
        probability = .7 if text == 'original' else 0.
        return [('2', {'2': probability, 'x': 1-probability}, 1.)]
    monkeypatch.setattr(module, 'open_measure', measure)
    row = {'prompt': 'q', 'followup': 'answer'}
    result = module._open_metrics(None, row, '2', {'orig': 'original', 'del': ''})
    assert result['kl_oh_del'] is None and result['js_del'] > 0
    assert not result['reference_probability_status_del']['gold_probability_valid']
    monkeypatch.setattr(module, 'open_measure', lambda *args: (
        [('2', {'2': .7}, .7)] if args[3] == 'original' else [('other', {'2': .7}, .7)]))
    with pytest.raises(ValueError, match='gold prefixes'):
        module._open_metrics(None, row, '2', {'orig': 'original', 'del': ''})


def test_sentence_mc_zero_gold(monkeypatch):
    module = importlib.import_module('run_sentence_ablation_all')
    def answer(_client, _prompt, text, _followup, _letters):
        tokens = [('A', .7), ('B', .3)] if text == 'original' else [('B', 1.)]
        return measures.extract_choice_probs(response('B', tokens).choices[0].logprobs.content,
                                             ['A', 'B'], 1000)
    monkeypatch.setattr(module, 'mcq_answer_dist', answer)
    row = {'prompt': 'q', 'followup': 'answer', 'letters': ['A', 'B']}
    result = module._mcq_metrics(None, row, 'A', {'orig': 'original', 'del': ''})
    assert result['kl_oh_del'] is None and result['js_del'] > 0
    assert result['is_correct_del'] is False
