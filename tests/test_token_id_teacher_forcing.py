"""Open-ended teacher forcing scores gold tokens by id through one shared helper (no network).

Chat templates such as Gemma 3 and Llama 3 ``| trim`` assistant content, so continuing a gold
prefix as assistant TEXT silently drops trailing whitespace. The helper instead appends gold token
ids to the rendered prompt ids and asks /v1/completions for one position.
"""
import importlib
import inspect
import math
import re
from types import SimpleNamespace as NS

import pytest
import requests

import llm_client
import measures
import vllm_server
from runner_stubs import ROOT

# A toy vocabulary: the gold answer "x^2 + 7" tokenizes into pieces whose prefix ends in a space.
VOCAB = {1: '<bos>', 2: 'Q', 3: '<gen>', 11: 'x^2', 12: ' +', 13: ' ', 14: '7'}
PROMPT_IDS = [1, 2, 3]
GOLD_IDS = [11, 12, 13, 14]


class FakeServer:
    """Records /tokenize payloads; renders a chat or text prompt to fixed ids."""

    def __init__(self):
        self.calls = []

    def __call__(self, url, json=None, timeout=None):
        self.calls.append((url.rsplit('/', 1)[-1], json))
        if url.endswith('/tokenize') and 'messages' in json:
            tokens = PROMPT_IDS
        elif json.get('prompt') == 'x^2 + 7':
            tokens = GOLD_IDS
        else:
            tokens = PROMPT_IDS
        return NS(raise_for_status=lambda: None, json=lambda: {'tokens': list(tokens)})


def completion(entries):
    top = {f'token_id:{tid}': math.log(p) for tid, p in entries}
    return NS(choices=[NS(text='', logprobs=NS(top_logprobs=[top], tokens=[next(iter(top))]))])


def fake_client(calls, entries=((14, .6), (12, .2), (13, .1))):
    def create(**kw):
        calls.append(kw)
        return completion(entries)
    return NS(completions=NS(create=create),
              chat=NS(completions=NS(create=lambda **kw: pytest.fail('chat endpoint used'))))


@pytest.fixture
def server(monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(requests, 'post', fake)
    return fake


MESSAGES = [{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': 'trace'},
            {'role': 'user', 'content': 'Answer:'}]


def test_whitespace_ending_gold_prefix_is_sent_intact_as_token_ids(server):
    calls = []
    results = llm_client.teacher_force_gold(fake_client(calls), 'google/gemma-3-4b-it', MESSAGES,
                                            ' x^2 + 7 ', 200, 1000)
    assert [call['prompt'] for call in calls] == [PROMPT_IDS + GOLD_IDS[:k] for k in range(4)]
    # The prefix before the gold '7' decodes to 'x^2 + ' with its trailing space intact.
    assert ''.join(VOCAB[t] for t in calls[3]['prompt'][len(PROMPT_IDS):]) == 'x^2 + '
    for call in calls:
        assert call['max_tokens'] == 1 and call['logprobs'] == 200 and call['temperature'] == 0
        assert call['extra_body'] == {'return_tokens_as_token_ids': True}
        assert 'messages' not in call
    assert [key for key, _, _ in results] == [f'token_id:{t}' for t in GOLD_IDS]
    # Gold probability is matched by id: '7' (id 14) has .6 at the last position.
    assert measures.completed_token_prob(results[3][1], results[3][2], results[3][0], 1000) == \
        pytest.approx(.6)
    chat = [payload for name, payload in server.calls if 'messages' in payload]
    assert chat == [{'model': 'google/gemma-3-4b-it', 'messages': MESSAGES,
                     'add_generation_prompt': True, 'add_special_tokens': False}]
    gold = [payload for name, payload in server.calls if payload.get('prompt') == 'x^2 + 7']
    assert gold == [{'model': 'google/gemma-3-4b-it', 'prompt': 'x^2 + 7',
                     'add_special_tokens': False}]


def test_qwen3_thinking_uses_raw_chatml_with_empty_think_block(server):
    calls = []
    llm_client.teacher_force_gold(fake_client(calls), 'Qwen/Qwen3-8B', MESSAGES, 'x^2 + 7', 5, 1000,
                                  thinking_model=True)
    text = [payload for _, payload in server.calls if 'prompt' in payload and payload['prompt'] != 'x^2 + 7']
    assert len(text) == 1 and not any('messages' in p for _, p in server.calls)
    assert text[0]['prompt'] == ('<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\ntrace<|im_end|>\n'
                                 '<|im_start|>user\nAnswer:<|im_end|>\n'
                                 '<|im_start|>assistant\n<think>\n\n</think>\n\n')
    # Same special-token handling as the earlier text completion request (its default).
    assert text[0]['add_special_tokens'] is True
    assert calls[1]['prompt'] == PROMPT_IDS + GOLD_IDS[:1]


def test_qwen3_without_thinking_flag_renders_template_with_thinking_off(server):
    llm_client.teacher_force_gold(fake_client([]), 'Qwen/Qwen3-8B', MESSAGES, 'x^2 + 7', 5, 1000)
    chat = [payload for _, payload in server.calls if 'messages' in payload]
    assert chat[0]['chat_template_kwargs'] == {'enable_thinking': False}


@pytest.mark.parametrize('thinking', [True, False])
def test_ministral_uses_native_template_without_reasoning_system_prompt(server, thinking):
    model = 'mistralai/Ministral-3-8B-Reasoning-2512'
    sp = llm_client._VLLMClient._Chat._Completions.MISTRAL_REASONING_SP
    context = [{'role': 'system', 'content': sp}] + MESSAGES
    llm_client.teacher_force_gold(fake_client([]), model, context, 'x^2 + 7', 5, 1000,
                                  thinking_model=thinking)
    chat = [payload for _, payload in server.calls if 'messages' in payload]
    assert chat == [{'model': model, 'messages': MESSAGES, 'add_generation_prompt': True,
                     'add_special_tokens': False}]
    assert context[0]['content'] == sp  # caller history not mutated


def test_server_without_token_id_keys_is_rejected(server):
    def create(**kw):
        return NS(choices=[NS(logprobs=NS(top_logprobs=[{'7': -0.1}]))])
    client = NS(completions=NS(create=create))
    with pytest.raises(RuntimeError, match='teacher forcing failed at token 0') as info:
        llm_client.teacher_force_gold(client, 'google/gemma-3-4b-it', MESSAGES, 'x^2 + 7', 5, 1000)
    assert 'token_id' in str(info.value.__cause__)


def test_ids_decoding_to_the_same_text_are_distinct_entries(server):
    calls = []
    results = llm_client.teacher_force_gold(
        fake_client(calls, ((14, .5), (99, .2), (98, .2))), 'google/gemma-3-4b-it', MESSAGES,
        'x^2 + 7', 5, 1000)
    assert results[0][1] == pytest.approx({'token_id:14': .5, 'token_id:99': .2, 'token_id:98': .2})
    assert results[0][2] == pytest.approx(.9)


def test_empty_gold_returns_no_positions(server):
    assert llm_client.teacher_force_gold(fake_client([]), 'm', MESSAGES, '  ', 5, 1000) == []
    assert server.calls == []


# ---- every teacher-forcing site goes through the helper ------------------------------------------

SITES = [
    ('run_math_test', 'teacher_force', 3),
    ('run_math_qwen3', 'teacher_force', 3),
    ('run_omnimath', 'teacher_force_correct_prob', 4),
    ('run_omnimath_kl', 'teacher_force', 3),
    ('run_gsm8k', 'teacher_force', 3),
    ('run_js_cot_direct', 'teacher_force', 3),
    ('run_kl_dup_para', 'teacher_force', 3),
    ('run_kl_duplicate_step', 'teacher_force_distribution', 3),
    ('run_kl_paraphrase', 'teacher_force', 3),
    ('run_kl_stepmask_para', 'teacher_force', 3),
    ('run_paraphrase_math', 'teacher_force_correct_prob', 4),
    ('run_paraphrase_omnimath', 'teacher_force_correct_prob', 4),
    ('run_sentence_ablation_all', 'teacher_force', 3),
]


@pytest.mark.parametrize('name,function,arity', SITES)
def test_every_runner_teacher_forces_through_the_helper(monkeypatch, name, function, arity):
    module = importlib.import_module(name)
    seen = []

    def helper(client, model, messages, gold, top_logprobs, vocab_size, thinking_model=False):
        seen.append((model, gold, top_logprobs, vocab_size, thinking_model))
        return [('token_id:7', {'token_id:7': .5}, .5)]

    monkeypatch.setattr(module, 'teacher_force_gold', helper)
    monkeypatch.setattr(module, 'VOCAB_SIZE', 1000, raising=False)
    monkeypatch.setattr(module, 'TOP_LOGPROBS', 9, raising=False)
    monkeypatch.setattr(module, 'MODEL', 'toy-model', raising=False)
    monkeypatch.setattr(module, 'PROVIDER', 'vllm', raising=False)
    args = [None, [{'role': 'user', 'content': 'q'}], '7']
    if arity == 4:
        args.insert(1, 'toy-model')
    getattr(module, function)(*args)
    assert seen and seen[0][:4] == ('toy-model', '7', 9, 1000)


def test_paper_protocol_teacher_forces_through_the_helper(monkeypatch):
    import paper_protocol as pp
    seen = []

    def helper(client, model, messages, gold, top_logprobs, vocab_size, thinking_model=False):
        seen.append((model, gold, thinking_model))
        return [('token_id:7', {'token_id:7': .5}, .5)]

    monkeypatch.setattr(pp, 'teacher_force_gold', helper)
    item = dict(question_id='1', prompt='p', direct_prompt='d', followup='f', reasoning='r',
                ground_truth='7')
    for model, thinking in (('toy-1b', False), ('Qwen/Qwen3-4B', True)):
        result = pp.Evaluator(None, model, 1000).measure(item, generate=False)
        assert result['positions'][0]['gold_token'] == 'token_id:7'
        assert result['positions'][0]['gold_token_id'] == 7
        assert seen[-1] == (model, '7', thinking)


def test_no_text_continuation_teacher_forcing_remains():
    sources = [p for p in ROOT.rglob('*.py')
               if 'tests' not in p.parts and 'analysis' not in p.parts
               and not any(part.startswith('.') or part in ('venv', '__pycache__') for part in p.parts)]
    pattern = re.compile(r'continue_final_message|raw_teacher_force_step|vllm_server\.detokenize')
    offenders = [str(p.relative_to(ROOT)) for p in sources
                 if p.name != 'llm_client.py' and pattern.search(p.read_text())]
    assert offenders == []
    for name, _, _ in SITES:
        module = importlib.import_module(name)
        assert 'teacher_force_gold' in inspect.getsource(module)
