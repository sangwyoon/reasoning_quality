"""Auxiliary controls preserve primary measurements when one control fails."""
from types import SimpleNamespace

import pytest

import measures
import paper_protocol as pp
import semantic_edits


def item():
    return dict(question_id='q', prompt='question', direct_prompt='direct',
                followup='answer', reasoning='Step 1: fact.\nStep 2: inference.',
                ground_truth='A', labels=['A', 'B'])


class Evaluator:
    vocab_size = 1000

    def __init__(self, fail):
        self.fail = fail
        self.calls = {}

    def measure(self, item, trace=None, direct=False, generate=True, **kwargs):
        if not generate:
            self.calls[trace] = self.calls.get(trace, 0) + 1
            self.fail(trace, self.calls[trace])
        return dict(gold_nll=2. if direct else 1., predicted='A', correct=True)

    def divergence(self, intact, perturbed):
        return .01


@pytest.fixture
def auxiliary_traces(monkeypatch):
    monkeypatch.setattr(pp, 'remove_last_step', lambda trace: 'LAST')
    monkeypatch.setattr(pp.paraphrase, 'duplicate_one_step', lambda *args: ('DUP', 0))
    monkeypatch.setattr(pp.paraphrase, 'remove_one_step', lambda *args: ('SM', 1))


@pytest.mark.parametrize('trace,step', [('LAST', 'last_step'), ('SM', 'structural_sm'),
                                      ('DUP', 'structural_dup')])
@pytest.mark.parametrize('final', [False, True])
def test_auxiliary_failure_preserves_core_and_other_controls(auxiliary_traces, trace, step, final):
    def fail(value, count):
        if value == trace:
            if final:
                raise measures.MeasureError('zero probability', measures.KIND_ZERO_TAIL_MASS)
            raise RuntimeError('server unavailable')

    result = pp.run_item(item(), Evaluator(fail), seed=1, n_probes=2, mask_ratio=0)
    assert result['necessity'] == 1.
    assert result['robustness'] == -.01
    assert len(result['probes']) == 2
    assert set(result['step_errors']) == {step}
    expected_kind = measures.KIND_ZERO_TAIL_MASS if final else None
    assert result['step_error_kinds'][step] == expected_kind
    if trace == 'LAST':
        assert result['last_step_defined']
        assert result['necessity_without_last_step'] is None
        assert all(v['defined'] for v in result['structural'].values())
    else:
        assert result['necessity_without_last_step'] == 1.
        variant = result['structural'][trace.lower()]
        assert not variant['defined'] and variant['status'] == 'error'
        assert variant['js'] is None and variant['error_kind'] == expected_kind
        other = 'sm' if trace == 'DUP' else 'dup'
        assert result['structural'][other]['defined']


def test_partial_structural_probes_are_not_averaged_as_complete(auxiliary_traces):
    def fail(trace, count):
        if trace == 'SM' and count == 3:  # baseline, first probe, failing second probe
            raise RuntimeError('second probe failed')

    result = pp.run_item(item(), Evaluator(fail), seed=1, n_probes=3, mask_ratio=0)
    variant = result['structural']['sm']
    assert variant['js_probes'] == [.01]
    assert variant['js'] is None and variant['signed_effect'] is None
    assert result['robustness'] == pytest.approx(-.01)


def test_editor_sends_no_temperature_and_surfaces_rejection():
    requests = []

    def reject(**kwargs):
        requests.append(kwargs)
        raise ValueError('provider rejection')

    client = SimpleNamespace(messages=SimpleNamespace(create=reject))
    editor = semantic_edits.make_anthropic_editor(client, 'editor-model', 4096)
    with pytest.raises(ValueError, match='provider rejection'):
        editor('original sentence')
    assert len(requests) == 1  # no silent retry that changes the protocol
    assert 'temperature' not in requests[0]
