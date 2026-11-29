"""Import paths and OpenAI-style fakes shared by the runner tests (no network)."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
for sub in ("additional_experiments/benchmarks", "additional_experiments/semantic_and_structural"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))


def response(content, tokens=(("x", 0.9),), first=None):
    top = [SimpleNamespace(token=t, logprob=math.log(p)) for t, p in tokens]
    item = SimpleNamespace(token=first or top[0].token, logprob=top[0].logprob, top_logprobs=top)
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), logprobs=SimpleNamespace(content=[item]))])


def token_id_response(entries=((7, 0.5), (8, 0.3))):
    """A /v1/completions response with ``return_tokens_as_token_ids`` top-k keys."""
    top = {f"token_id:{tid}": math.log(p) for tid, p in entries}
    return SimpleNamespace(choices=[SimpleNamespace(text="", logprobs=SimpleNamespace(top_logprobs=[top]))])


def serve_token_ids(monkeypatch, gold_ids=(7,), prompt_ids=(1, 2)):
    """Fake vLLM /tokenize: gold text -> ``gold_ids``; any rendered prompt -> ``prompt_ids``."""
    import vllm_server
    monkeypatch.setattr(vllm_server, "tokenize", lambda model, text, add_special_tokens=False:
                        list(prompt_ids if add_special_tokens else gold_ids))
    monkeypatch.setattr(vllm_server, "tokenize_chat", lambda model, messages, chat_template_kwargs=None:
                        list(prompt_ids))


def client(create, teacher_forcing=None):
    """Fake OpenAI-style client. Token-id prompts (teacher forcing) go to ``teacher_forcing``
    (default: a fixed token-id top-k); every other request goes to ``create``."""
    forced = teacher_forcing or (lambda **kw: token_id_response())

    def completions(**kw):
        return forced(**kw) if isinstance(kw.get("prompt"), list) else create(**kw)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                           completions=SimpleNamespace(create=completions))
