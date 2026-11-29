"""Same-checkpoint Ministral request protocol; mocks, no inference service."""
import copy
import math
from types import SimpleNamespace as NS

import pytest

import llm_client as llm
from paper_protocol import Evaluator

MODEL = 'mistralai/Ministral-3-8B-Reasoning-2512'
SP = llm._VLLMClient._Chat._Completions.MISTRAL_REASONING_SP


def response(text='A', probabilities=None):
    probabilities = probabilities or {'A': .8, 'B': .2}
    alternatives = [NS(token=token, logprob=math.log(p)) for token, p in probabilities.items()]
    return NS(choices=[NS(message=NS(content=text), finish_reason='stop',
        logprobs=NS(content=[NS(token=next(iter(probabilities)), top_logprobs=alternatives)]))])


def wrapped(response_value=None):
    calls = []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        return response_value or response()

    def raw(**kwargs):
        raise AssertionError('Ministral must not use Qwen raw ChatML completions')

    transport = NS(chat=NS(completions=NS(create=create)))
    client = NS(chat=NS(completions=llm._VLLMClient._Chat._Completions(transport)),
                completions=NS(create=raw))
    return client, calls


def test_explicit_thinking_on_injects_reference_prompt_without_budget_heuristics(monkeypatch):
    monkeypatch.delenv('MISTRAL_REASONING', raising=False)
    client, calls = wrapped(response('[THINK]A checked inference.[/THINK]A'))
    messages = [{'role': 'user', 'content': 'question'}]
    kwargs = llm.thinking_kwargs(True, True)
    value = client.chat.completions.create(model=MODEL, messages=messages,
        temperature=0, max_tokens=73, **kwargs)
    assert calls[0]['model'] == MODEL
    assert calls[0]['messages'] == [{'role': 'system', 'content': SP}]+messages
    assert calls[0]['max_tokens'] == 73
    assert calls[0]['temperature'] == 0
    assert 'extra_body' not in calls[0]
    assert messages == [{'role': 'user', 'content': 'question'}]
    assert kwargs == llm.thinking_kwargs(True, True)
    assert llm.thinking_trace(value.choices[0]) == 'A checked inference.'


def test_false_removes_only_injected_system_prompt_and_keeps_user_system():
    client, calls = wrapped()
    user_system = {'role': 'system', 'content': 'Return a short answer.'}
    client.chat.completions.create(model=MODEL,
        messages=[{'role': 'system', 'content': SP}, user_system, {'role': 'user', 'content': 'q'}],
        **llm.thinking_kwargs(True, False))
    assert calls[0]['messages'] == [user_system, {'role': 'user', 'content': 'q'}]
    assert 'extra_body' not in calls[0]
    # Matches the reference: a pre-existing caller system is left intact.
    client.chat.completions.create(model=MODEL, messages=[user_system], **llm.thinking_kwargs(True, True))
    assert calls[1]['messages'] == [user_system]


def test_template_kwargs_removed_for_ministral_without_mutating_caller_fields():
    client, calls = wrapped()
    extra = {'chat_template_kwargs': {'enable_thinking': False},
             'continue_final_message': True, 'add_generation_prompt': False, 'custom_flag': 1}
    original = copy.deepcopy(extra)
    client.chat.completions.create(model=MODEL, messages=[{'role': 'assistant', 'content': '4'}], extra_body=extra)
    assert calls[0]['extra_body'] == {'continue_final_message': True, 'add_generation_prompt': False, 'custom_flag': 1}
    assert extra == original
    with pytest.raises(ValueError, match='boolean'):
        client.chat.completions.create(model=MODEL, messages=[],
            extra_body={'chat_template_kwargs': {'enable_thinking': 'false'}})


@pytest.mark.parametrize('model', [
    'Qwen/Qwen2.5-7B-Instruct', 'google/gemma-3-4b-it',
    'meta-llama/Llama-3.1-8B-Instruct', 'mistralai/Ministral-3-8B-Instruct-2512', MODEL])
def test_default_qwen_thinking_kwargs_never_leak_to_other_families(model):
    client, calls = wrapped()
    client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': 'q'}])
    assert 'extra_body' not in calls[0]
    assert not any(m['role'] == 'system' for m in calls[0]['messages'])


def test_qwen_default_off_and_explicit_on_still_work():
    client, calls = wrapped()
    client.chat.completions.create(model='Qwen/Qwen3-8B', messages=[])
    client.chat.completions.create(model='Qwen/Qwen3-8B', messages=[], **llm.thinking_kwargs(True, True))
    assert calls[0]['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
    assert calls[1]['extra_body'] == {'chat_template_kwargs': {'enable_thinking': True}}


def test_direct_intact_perturbed_answer_extraction_use_same_weights_without_thinking_prompt():
    client, calls = wrapped()
    evaluator = Evaluator(client, MODEL, vocab_size=4)
    item = dict(prompt='trace question', direct_prompt='direct question', followup='Answer A or B.',
                reasoning='Step 1: intact inference.', ground_truth='A', labels=['A', 'B'])
    direct = evaluator.measure(item, direct=True)
    intact = evaluator.measure(item)
    perturbed = evaluator.measure(item, trace='Step 1: altered inference.')
    assert direct['correct'] and intact['correct'] and perturbed['correct']
    assert len(calls) == 3
    assert all(call['model'] == MODEL and call['top_logprobs'] == 200 for call in calls)
    assert all('extra_body' not in call for call in calls)
    assert all(not any(m['role'] == 'system' for m in call['messages']) for call in calls)
    assert calls[0]['messages'] == [{'role': 'user', 'content': 'direct question'}]
    assert calls[1]['messages'][1]['content'] == 'Step 1: intact inference.'
    assert calls[2]['messages'][1]['content'] == 'Step 1: altered inference.'


@pytest.mark.parametrize('thinking_model', [True, False])
def test_native_gold_prefix_requests_never_use_qwen_chatml(monkeypatch, thinking_model):
    import vllm_server
    rendered = []
    monkeypatch.setattr(vllm_server, 'tokenize', lambda model, text, add_special_tokens=False:
                        pytest.fail('raw ChatML') if add_special_tokens else [4, 2])
    monkeypatch.setattr(vllm_server, 'tokenize_chat', lambda model, messages, kwargs=None:
                        rendered.append((messages, kwargs)) or [1, 5])
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return NS(choices=[NS(logprobs=NS(top_logprobs=[{'token_id:4': math.log(.6),
                                                         'token_id:2': math.log(.4)}]))])
    client = NS(completions=NS(create=create),
                chat=NS(completions=NS(create=lambda **kw: pytest.fail('chat continuation'))))
    context = [{'role': 'system', 'content': SP}, {'role': 'user', 'content': 'q'},
               {'role': 'assistant', 'content': 'reasoning'}, {'role': 'user', 'content': 'final answer'}]
    results = llm.teacher_force_gold(client, MODEL, context, '42', 200, 4, thinking_model)
    assert results[0][1] == pytest.approx({'token_id:4': .6, 'token_id:2': .4})
    assert results[0][2] == pytest.approx(1.)
    assert rendered == [(context[1:], None)]  # native template, no reasoning system prompt
    assert [call['prompt'] for call in calls] == [[1, 5], [1, 5, 4]]
    assert all(call['model'] == MODEL and call['logprobs'] == 200 and call['max_tokens'] == 1
               and call['temperature'] == 0 for call in calls)
    assert context[0]['content'] == SP  # Input history was not mutated.


@pytest.mark.parametrize('text,trace', [
    ('[THINK] reason [/THINK]answer', 'reason'),
    ('reason[/THINK]answer', 'reason'),
    ('<think> reason </think>answer', 'reason')])
def test_both_model_thinking_delimiters(text, trace):
    assert llm.thinking_trace(NS(message=NS(content=text))) == trace


@pytest.mark.parametrize('text', ['[THINK] unfinished', '[THINK][/THINK]answer', 'plain answer'])
def test_truncated_empty_and_unmarked_reasoning_rejected(text):
    with pytest.raises(ValueError, match='closed, non-empty'):
        llm.thinking_trace(NS(message=NS(content=text)))


def test_support_guard_requires_explicit_trace_mode_and_vllm():
    llm.check_reasoning_support(MODEL, 'vllm', thinking_model=True)
    llm.check_reasoning_support(MODEL, 'vllm', generates_trace=False)
    with pytest.raises(ValueError, match='--thinking-model'):
        llm.check_reasoning_support(MODEL, 'vllm')
    with pytest.raises(ValueError, match='vllm'):
        llm.check_reasoning_support(MODEL, 'openai', thinking_model=True)


def test_parsed_reasoning_field_supported_for_native_mistral():
    choice = NS(message=NS(content='A', reasoning_content='parsed reasoning'))
    assert llm.thinking_trace(choice) == 'parsed reasoning'
    choice.message.content = ''
    with pytest.raises(ValueError):
        llm.thinking_trace(choice)
def test_normally_stopped_parsed_trace_does_not_require_a_final_answer():
    from types import SimpleNamespace
    from llm_client import thinking_trace
    choice=SimpleNamespace(message=SimpleNamespace(content='',reasoning_content='Reasoning only'),finish_reason='stop')
    assert thinking_trace(choice)=='Reasoning only'
    choice.finish_reason='length'
    with pytest.raises(ValueError):
        thinking_trace(choice)

