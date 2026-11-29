"""Tokenize / detokenize requests against a vLLM server; failures raise."""

import os


def base_url() -> str:
    """Server root: ``VLLM_API_BASE`` without a trailing "/v1"."""
    base = os.environ.get("VLLM_API_BASE", "http://localhost:8000/v1").rstrip("/")
    return base.removesuffix("/v1")


def _post(endpoint: str, payload: dict) -> dict:
    import requests
    resp = requests.post(f"{base_url()}/{endpoint}", json=payload, timeout=10)
    resp.raise_for_status()
    return resp.json()


def tokenize(model: str, text: str, add_special_tokens: bool = False) -> list[int]:
    """Token ids of ``text``, without special tokens unless requested."""
    tokens = _post("tokenize", {"model": model, "prompt": text,
                                "add_special_tokens": add_special_tokens}).get("tokens")
    if not tokens:
        raise ValueError(f"vLLM /tokenize returned no tokens for {text!r}")
    return tokens


def tokenize_chat(model: str, messages: list[dict], chat_template_kwargs: dict | None = None) -> list[int]:
    """Prompt ids of ``messages`` rendered with the server's chat template and generation prompt.

    vLLM renders ``/tokenize`` chat requests with the same preprocessing as chat completions;
    ``add_special_tokens`` stays False because the template itself writes BOS.
    """
    payload = {"model": model, "messages": messages, "add_generation_prompt": True,
               "add_special_tokens": False}
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    tokens = _post("tokenize", payload).get("tokens")
    if not tokens:
        raise ValueError("vLLM /tokenize returned no tokens for the chat prompt")
    return tokens


def detokenize(model: str, token_ids: list[int]) -> list[str]:
    """The string of each token id, one request per id."""
    if not token_ids:
        raise ValueError("no token ids to detokenize")
    pieces = [_post("detokenize", {"model": model, "tokens": [tid]})["prompt"] for tid in token_ids]
    if any("\ufffd" in piece for piece in pieces):
        raise ValueError("a token splits a character, so the gold prefix cannot be rebuilt as text")
    return pieces
