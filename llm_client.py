"""Unified LLM client for OpenAI, LiteLLM, and vLLM."""

import os

from dotenv import load_dotenv

import measures
import vllm_server

load_dotenv()


# ---------------------------------------------------------------------------
# Logprobs normalization (Together AI -> OpenAI format)
# ---------------------------------------------------------------------------

class _TokenLogprob:
    """Matches OpenAI top_logprobs item interface."""
    __slots__ = ("token", "logprob")

    def __init__(self, token, logprob):
        self.token = token
        self.logprob = logprob


class _TokenInfo:
    """Matches OpenAI logprobs.content item interface."""
    __slots__ = ("token", "logprob", "top_logprobs")

    def __init__(self, token, logprob, top_logprobs):
        self.token = token
        self.logprob = logprob
        self.top_logprobs = top_logprobs


class _Logprobs:
    """Matches OpenAI choices[].logprobs interface."""
    __slots__ = ("content",)

    def __init__(self, content):
        self.content = content


def _normalize_logprobs(choice):
    """Convert Together AI logprobs format to OpenAI format.

    Together AI format:
        logprobs.tokens = ["4", "<|end|>"]
        logprobs.token_logprobs = [0.0, -0.001]
        logprobs.top_logprobs = [{"4": 0.0, "2": -26.0}, ...]

    OpenAI format:
        logprobs.content = [TokenInfo(token="4", logprob=0.0, top_logprobs=[...])]
    """
    lp = getattr(choice, "logprobs", None)
    if lp is None:
        return

    # Skip if already OpenAI format
    content = getattr(lp, "content", None)
    if content is not None and isinstance(content, list) and len(content) > 0:
        return

    # Check Together AI format
    tokens = getattr(lp, "tokens", None)
    token_logprobs = getattr(lp, "token_logprobs", None)
    top_lps = getattr(lp, "top_logprobs", None)

    if tokens is None or token_logprobs is None:
        return

    normalized = []
    for i, (tok, tok_lp) in enumerate(zip(tokens, token_logprobs)):
        alts = []
        if top_lps and i < len(top_lps) and isinstance(top_lps[i], dict):
            for alt_tok, alt_lp in top_lps[i].items():
                alts.append(_TokenLogprob(alt_tok, alt_lp))

        normalized.append(_TokenInfo(tok, tok_lp, alts))

    choice.logprobs = _Logprobs(normalized if normalized else None)


# ---------------------------------------------------------------------------
# Client creation
# ---------------------------------------------------------------------------

def create_client(provider="openai"):
    """Return an OpenAI-compatible client for the given provider.

    Args:
        provider: "openai" | "litellm" | "vllm"

    Returns:
        client: object supporting client.chat.completions.create()
    """
    if provider == "openai":
        from openai import OpenAI
        return OpenAI()

    if provider == "litellm":
        return _LiteLLMClient()

    if provider == "vllm":
        return _VLLMClient()

    raise ValueError(f"Unknown provider: {provider}. Use 'openai', 'litellm', or 'vllm'.")


class _VLLMClient:
    """vLLM wrapper with family-specific, same-checkpoint request protocols."""

    def __init__(self):
        from openai import OpenAI
        base_url = os.environ.get("VLLM_API_BASE", "http://localhost:8000/v1")
        self._client = OpenAI(base_url=base_url, api_key="dummy")
        self.chat = self._Chat(self._client)
        self.completions = self._client.completions

    class _Chat:
        def __init__(self, client):
            self.completions = self._Completions(client)

        class _Completions:
            # System prompt that switches Ministral 3 Reasoning into thinking mode.
            MISTRAL_REASONING_SP = (
                "# HOW YOU SHOULD THINK AND ANSWER\n\n"
                "First draft your thinking process (inner monologue) until you arrive at a response. "
                "Format your response using Markdown, and use LaTeX for any mathematical equations. "
                "Write both your thoughts and the response in the same language as the input.\n\n"
                "Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, "
                "like working through an exercise on scratch paper. Be as casual and as long as you want "
                "until you are confident to generate the response to the user.[/THINK]Here, provide a "
                "self-contained response."
            )

            def __init__(self, client):
                self._client = client

            def create(self, **kwargs):
                extra_body = dict(kwargs.pop("extra_body", {}) or {})
                model_name = str(kwargs.get('model', '')).lower()
                if is_ministral_reasoning(model_name):
                    # Mistral's native tokenizer does not accept Qwen template
                    # kwargs. This dictionary is only our caller-side carrier.
                    template = extra_body.pop('chat_template_kwargs', {}) or {}
                    enable = template.get('enable_thinking', False)
                    if type(enable) is not bool:
                        raise ValueError('enable_thinking must be an explicit boolean')
                    messages = list(kwargs.get('messages', []))
                    if enable:
                        # Keep a caller-supplied system message; otherwise add this one.
                        if not messages or messages[0].get('role') != 'system':
                            messages.insert(0, {'role': 'system', 'content': self.MISTRAL_REASONING_SP})
                    else:
                        # Never carry our thinking prompt into answer extraction
                        # or prefix continuation, even if an on-request is reused.
                        messages = [message for message in messages
                            if not (message.get('role') == 'system'
                                    and message.get('content') == self.MISTRAL_REASONING_SP)]
                    kwargs['messages'] = messages
                elif 'qwen3' in model_name and 'chat_template_kwargs' not in extra_body:
                    # Only disable thinking when continue_final_message is not set
                    if "continue_final_message" not in extra_body:
                        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
                if extra_body:
                    kwargs["extra_body"] = extra_body
                return self._client.chat.completions.create(**kwargs)


class _LiteLLMClient:
    """Wrapper around litellm.completion() with OpenAI client interface.

    Usage is identical to OpenAI() client:
        client = _LiteLLMClient()
        resp = client.chat.completions.create(model=..., messages=..., ...)
    """

    def __init__(self):
        self.chat = self._Chat()

    class _Chat:
        def __init__(self):
            self.completions = self._Completions()

        class _Completions:
            @staticmethod
            def create(**kwargs):
                import litellm
                litellm.drop_params = False
                resp = litellm.completion(**kwargs)

                # Normalize logprobs format
                if resp.choices:
                    for choice in resp.choices:
                        _normalize_logprobs(choice)

                return resp


# ---------------------------------------------------------------------------
# Model tag (filesystem safe)
# ---------------------------------------------------------------------------

def make_model_tag(model: str) -> str:
    """Generate a filesystem-safe tag from model name.

    Examples:
        gpt-4.1-nano         -> gpt-41-nano
        openrouter/qwen/qwen3-235b-a22b -> qwen3-235b-a22b
        together_ai/Qwen/Qwen3-32B      -> Qwen3-32B
    """
    name = model.split("/")[-1]
    name = name.replace(".", "")
    return name


# ---------------------------------------------------------------------------
# Tokenizer (for teacher forcing)
# ---------------------------------------------------------------------------

def get_tokenizer(model: str):
    """Return the model's own tiktoken tokenizer; ValueError when tiktoken has none."""
    import tiktoken

    try:
        return tiktoken.encoding_for_model(model)
    except KeyError as exc:
        raise ValueError(f"tiktoken has no tokenizer for model {model!r}") from exc


def resolve_tiktoken_vocab_size(provider: str, model: str, explicit=None) -> int:
    """Vocabulary size for runners that tokenize with tiktoken under the OpenAI provider."""
    if explicit is None and provider == "openai":
        return get_tokenizer(model).n_vocab
    return measures.resolve_vocab_size(model, explicit)


THINKING_COT_MAX_TOKENS = 8192
_EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"


def thinking_kwargs(thinking_model: bool, enable: bool) -> dict:
    """Explicit mode request; vLLM translates it for Qwen3 or Ministral.

    For Ministral, this controls the reference system-prompt protocol, not an
    assertion about unobservable internal reasoning being enabled or disabled.
    """
    if not thinking_model:
        return {}
    return {"extra_body": {"chat_template_kwargs": {"enable_thinking": enable}}}


_NO_THINK_BLOCK = "thinking output has no closed, non-empty think block"


def extract_think_block(text: str) -> str:
    """First closed Qwen ``<think>`` or Ministral ``[THINK]`` block.

    A server may consume the opening marker. Its closing marker remains
    required, so truncated or empty traces do not silently become valid traces.
    """
    candidates = [(text.find(close), opening, close)
        for opening, close in (('<think>', '</think>'), ('[THINK]', '[/THINK]'))
        if close in text]
    if not candidates:
        raise measures.MeasureError(_NO_THINK_BLOCK, measures.KIND_TRACE_TRUNCATED)
    _, opening, close = min(candidates)
    head = text.partition(close)[0]
    trace = head.split(opening, 1)[-1].strip()
    if not trace:
        raise ValueError(_NO_THINK_BLOCK)
    return trace


def thinking_trace(choice) -> str:
    """Trace of a thinking-mode response.

    A server with a reasoning parser returns a separate field. A normally
    stopped parsed trace may have no final answer, as the trace prompt requests.
    """
    message = choice.message
    parsed = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
    if not parsed:
        return extract_think_block(message.content or "")
    if not (message.content or "").strip() and getattr(choice,'finish_reason',None) != 'stop':
        raise measures.MeasureError(_NO_THINK_BLOCK, measures.KIND_TRACE_TRUNCATED)
    if not parsed.strip():
        raise ValueError(_NO_THINK_BLOCK)
    return parsed.strip()


def is_ministral_reasoning(model: str) -> bool:
    """True for a Ministral reasoning checkpoint."""
    name = str(model).lower()
    return 'ministral' in name and 'reasoning' in name


def check_reasoning_support(model: str, provider: str, thinking_model: bool = False,
                            generates_trace: bool = True) -> None:
    """Raise at startup for a model / mode combination the runners cannot run correctly.

    Thinking mode needs vLLM: Qwen3 switches it with a chat-template option,
    Ministral reasoning uses a system prompt for thinking mode.
    """
    name = model.lower()
    supported = 'qwen3' in name or is_ministral_reasoning(model)
    if thinking_model and not (supported and provider == 'vllm'):
        raise ValueError('--thinking-model supports Qwen3 or Ministral Reasoning with --provider vllm only')
    if is_ministral_reasoning(model) and provider != 'vllm':
        raise ValueError('Ministral Reasoning system-prompt mode control requires --provider vllm')
    if generates_trace and not thinking_model and supported:
        raise ValueError(
            f"{model!r} is a reasoning model: use a runner with --thinking-model and pass it")


def require_prefix_continuation(provider: str) -> None:
    """Open-ended teacher forcing scores gold token ids on a vLLM server (``teacher_force_gold``)."""
    if provider != "vllm":
        raise ValueError(
            f"teacher forcing needs --provider vllm; {provider!r} cannot score gold token ids")


def reasoning_protocol(model: str) -> str:
    """Record which explicit request convention the shared client applies."""
    if is_ministral_reasoning(model):
        return 'ministral_reference_system_prompt'
    return 'qwen_enable_thinking' if 'qwen3' in model.lower() else 'standard_instruction'


TOKEN_ID_PREFIX = "token_id:"


def teacher_force_prompt_ids(model: str, messages: list, thinking_model: bool = False) -> list[int]:
    """Prompt ids that end where the answer begins, rendered by the vLLM server.

    Qwen3 thinking checkpoints use raw ChatML with an empty think block (thinking off).
    Ministral Reasoning uses its native template without the reasoning system prompt. Any other
    model uses its chat template with the generation prompt; Qwen3 there with thinking off,
    as the shared client requests. The template writes BOS, so none is added on top.
    """
    if is_ministral_reasoning(model):
        system_prompt = _VLLMClient._Chat._Completions.MISTRAL_REASONING_SP
        context = [m for m in messages
                   if not (m.get('role') == 'system' and m.get('content') == system_prompt)]
        return vllm_server.tokenize_chat(model, context)
    if thinking_model:
        turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        # Same special-token handling as the text completion request this replaces.
        return vllm_server.tokenize(model, f"{turns}<|im_start|>assistant\n{_EMPTY_THINK_BLOCK}",
                                    add_special_tokens=True)
    kwargs = {'enable_thinking': False} if 'qwen3' in model.lower() else None
    return vllm_server.tokenize_chat(model, messages, kwargs)


def _token_id_distribution(response, vocab_size: int, top_logprobs: int):
    """Top-k of one completion position keyed by ``token_id:<id>``; text keys are rejected."""
    logprobs = response.choices[0].logprobs
    top = getattr(logprobs, 'top_logprobs', None)
    if not top or not top[0]:
        raise ValueError("empty logprobs")
    if not all(str(key).startswith(TOKEN_ID_PREFIX) for key in top[0]):
        raise ValueError("server did not return token_id keys (return_tokens_as_token_ids)")
    items = [(key, logprob) for key, logprob in top[0].items()]
    return measures.topk_distribution(items, vocab_size, top_logprobs)


def teacher_force_gold(client, model, messages, gold, top_logprobs, vocab_size, thinking_model=False):
    """Teacher-force ``gold`` after ``messages``; one ``(gold_key, distribution, mass)`` per token.

    The gold answer is tokenized once and its ids are appended to the rendered prompt ids, so
    no chat template can trim or re-tokenize a gold prefix. Each position is one
    ``/v1/completions`` request on a token-id prompt; entries and the gold key are
    ``token_id:<id>``, so distinct ids never collide. An empty gold answer gives ``[]``.
    """
    text = str(gold).strip()
    if not text:
        return []
    gold_ids = vllm_server.tokenize(model, text)
    prompt = teacher_force_prompt_ids(model, messages, thinking_model)
    results = []
    for position, gold_id in enumerate(gold_ids):
        try:
            response = client.completions.create(
                model=model, prompt=prompt + gold_ids[:position], temperature=0, max_tokens=1,
                logprobs=top_logprobs, extra_body={'return_tokens_as_token_ids': True})
            dist, mass = _token_id_distribution(response, vocab_size, top_logprobs)
        except Exception as e:
            raise RuntimeError(f"teacher forcing failed at token {position}: {e}") from e
        results.append((f"{TOKEN_ID_PREFIX}{gold_id}", dist, mass))
    return results
