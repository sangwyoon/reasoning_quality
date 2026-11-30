"""Masking of reasoning traces in units of the model tokenizer's tokens (default) or whitespace words.

``--mask_unit token`` (default): the trace alone is tokenized with the model's tokenizer (no
special tokens added) and each token is selected independently with probability lambda; a
selected token is replaced by ``<redacted_UNK>``. ``--mask_unit word``: the earlier behaviour,
each maximal non-whitespace run is a unit (``paraphrase.TokenMasker``).

Token boundaries come from the tokenizer's character offsets:

* vLLM provider: the model's Hugging Face ``tokenizer.json`` is loaded with the ``tokenizers``
  library (from ``--mask_tokenizer``, default the model id) and its token ids for every masked
  text are compared with the served model's ``/tokenize`` ids; a difference raises. vLLM's
  ``/tokenize`` returns ids and vocabulary pieces but no offsets, so the offsets are computed
  locally and the server only confirms that the local tokenizer is the served one.
* OpenAI / LiteLLM providers: the model's ``tiktoken`` encoding; spans come from the token bytes.
  A model without a ``tiktoken`` encoding is an error.

Exact text handling (every character that is not inside a selected token's replaced core is
copied unchanged from the trace, so unselected text is preserved byte for byte):

* Tokens whose character spans overlap (byte-fallback or byte-level pieces of one character,
  e.g. ``<0xE3><0x89><0xBF>``) form one unit, since part of a character cannot be replaced.
  Zero-width spans carry no characters and are dropped; characters covered by no token are kept.
* Spacing: leading and trailing whitespace of a unit (``str.isspace``; e.g. the space of
  ``"Ġword"``/``"▁word"``, or a newline) is kept and only the core between them is replaced, so
  ``" world"`` becomes ``" <redacted_UNK>"`` and neighbouring words are never glued together.
  Whitespace-only tokens are not eligible: they are kept, get no random draw and are not counted.
* Text that looks like a special token (``<|im_end|>``, ``<end_of_turn>``) is tokenized as the
  tokenizer does it (Hugging Face: as the special token, one unit; tiktoken: as ordinary text).

Random draws: one ``rng.random()`` per eligible unit in text order, so a seed fixes the result.
"""
from __future__ import annotations

import hashlib
import os
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import measures
import paraphrase

UNK = paraphrase.TokenMasker.UNK
MASK_UNITS = ("token", "word")
DEFAULT_MASK_UNIT = "token"
LEGACY_MASK_UNIT = measures.LEGACY_MASK_UNIT

Span = tuple[int, int]
Encoder = Callable[[str], tuple[list[int], list[Span]]]


class MaskTokenizerError(RuntimeError):
    """The masking tokenizer is unavailable or disagrees with the served model."""


class TraceTokenizer:
    """A model tokenizer reduced to what masking needs: token ids and character spans."""

    def __init__(self, *, kind: str, name: str, sha256: str, encode: Encoder,
                 server_check: Optional[Callable[[str], Sequence[int]]] = None,
                 server_check_name: Optional[str] = None):
        self.kind, self.name, self.sha256 = kind, name, sha256
        self._encode = encode
        self._server_check = server_check
        self.server_check_name = server_check_name if server_check else None
        self._cache: dict[str, tuple[list[int], list[Span]]] = {}
        self._lock = threading.Lock()

    def identity(self) -> dict:
        return {"kind": self.kind, "name": self.name, "sha256": self.sha256,
                "server_check": self.server_check_name}

    @property
    def tag(self) -> str:
        return f"{self.kind}:{self.name}@sha256:{self.sha256[:16]}"

    def tokenize(self, text: str) -> tuple[list[int], list[Span]]:
        """Token ids and character spans of ``text``; checked against the server when configured."""
        with self._lock:
            cached = self._cache.get(text)
        if cached is not None:
            return cached
        ids, spans = self._encode(text)
        ids, spans = [int(i) for i in ids], [(int(s), int(e)) for s, e in spans]
        if len(ids) != len(spans):
            raise MaskTokenizerError("tokenizer returned different numbers of ids and offsets")
        if self._server_check is not None and ids:
            served = [int(i) for i in self._server_check(text)]
            if served != ids:
                raise MaskTokenizerError(
                    f"masking tokenizer {self.tag} disagrees with the server's /tokenize "
                    f"({len(ids)} vs {len(served)} ids); pass the served model's tokenizer "
                    "with --mask_tokenizer")
        with self._lock:
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[text] = (ids, spans)
        return ids, spans


def merge_spans(text: str, spans: Sequence[Span]) -> list[Span]:
    """Sorted units: overlapping token spans merged, zero-width spans dropped."""
    n = len(text)
    clean = []
    for start, end in spans:
        if not 0 <= start <= end <= n:
            raise MaskTokenizerError(f"token offset ({start}, {end}) outside a text of length {n}")
        if start < end:
            clean.append((start, end))
    merged: list[Span] = []
    for start, end in sorted(clean):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def eligible_cores(text: str, spans: Sequence[Span]) -> list[Span]:
    """Replaceable core of every unit: the unit without leading/trailing whitespace."""
    cores = []
    for start, end in merge_spans(text, spans):
        piece = text[start:end]
        core_start = start + (len(piece) - len(piece.lstrip()))
        core_end = end - (len(piece) - len(piece.rstrip()))
        if core_start < core_end:
            cores.append((core_start, core_end))
    return cores


class ModelTokenMasker:
    """Bernoulli(lambda) masking of model-tokenizer tokens (see the module docstring)."""

    UNK = UNK

    def __init__(self, mask_ratio: float, rng: random.Random, tokenizer: TraceTokenizer):
        if not 0.0 <= mask_ratio <= 1.0:
            raise ValueError(f"mask_ratio must be between 0.0 and 1.0, got {mask_ratio}")
        if tokenizer is None:
            raise MaskTokenizerError("token masking needs a tokenizer")
        self.mask_ratio, self.rng, self.tokenizer = mask_ratio, rng, tokenizer

    def mask_spans(self, text: str) -> tuple[str, list[Span], int]:
        """(masked text, replaced character spans of ``text``, number of eligible units)."""
        if not text.strip():
            return text, [], 0
        _, spans = self.tokenizer.tokenize(text)
        cores = eligible_cores(text, spans)
        selected = [core for core in cores if self.rng.random() < self.mask_ratio]
        parts, position = [], 0
        for start, end in selected:
            parts += [text[position:start], UNK]
            position = end
        parts.append(text[position:])
        return "".join(parts), selected, len(cores)

    def mask(self, text: str) -> tuple[str, int, int]:
        """(masked_text, num_masked, num_total), as ``paraphrase.TokenMasker.mask``."""
        masked, selected, total = self.mask_spans(text)
        return masked, len(selected), total


@dataclass(frozen=True)
class MaskSpec:
    """Masking unit and, for ``token``, the tokenizer that defines it."""
    unit: str
    tokenizer: Optional[TraceTokenizer] = field(default=None, compare=False)

    def __post_init__(self):
        if self.unit not in MASK_UNITS:
            raise ValueError(f"mask unit must be one of {MASK_UNITS}, got {self.unit!r}")
        if (self.unit == "token") != (self.tokenizer is not None):
            raise MaskTokenizerError("--mask_unit token needs a tokenizer and word takes none")

    def masker(self, mask_ratio: float, rng: random.Random):
        if self.unit == "token":
            return ModelTokenMasker(mask_ratio, rng, self.tokenizer)
        return paraphrase.TokenMasker(mask_ratio, rng)

    def mask(self, text: str, mask_ratio: float, rng: random.Random) -> tuple[str, int, int]:
        return self.masker(mask_ratio, rng).mask(text)

    def config(self) -> dict:
        """run_config.json fields."""
        return {"mask_unit": self.unit,
                "mask_tokenizer": self.tokenizer.identity() if self.tokenizer else None}

    def record_fields(self) -> dict:
        """Per-record fields."""
        return {"mask_unit": self.unit, "mask_tokenizer": self.tokenizer.tag if self.tokenizer else None}


def require_spec(spec: Optional[MaskSpec]) -> MaskSpec:
    if not isinstance(spec, MaskSpec):
        raise MaskTokenizerError("no masking unit configured (build one with trace_masking.build_mask_spec)")
    return spec


# ---------------------------------------------------------------------------
# Tokenizer loading
# ---------------------------------------------------------------------------

def _display_name(source: str) -> str:
    """A local path is recorded by its basename (no home directory in run configs)."""
    path = Path(source).expanduser()
    return path.name if path.exists() else source


def hf_trace_tokenizer(tokenizer, name: str, server_check=None, server_check_name=None) -> TraceTokenizer:
    """Wrap a ``tokenizers.Tokenizer``; offsets are character offsets into the trace."""
    def encode(text):
        encoding = tokenizer.encode(text, add_special_tokens=False)
        return list(encoding.ids), [tuple(o) for o in encoding.offsets]
    digest = hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()
    return TraceTokenizer(kind="hf_tokenizers", name=name, sha256=digest, encode=encode,
                          server_check=server_check, server_check_name=server_check_name)


def load_hf_tokenizer(source: str, *, server_model: Optional[str] = None) -> TraceTokenizer:
    """``tokenizer.json`` from a file, a model directory or a Hugging Face model id.

    With ``server_model`` every tokenized text is checked against vLLM ``/tokenize`` of that model.
    """
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise MaskTokenizerError(
            "--mask_unit token with --provider vllm needs the 'tokenizers' package "
            "(pip install tokenizers); --mask_unit word selects whitespace words instead") from exc
    path = Path(source).expanduser()
    try:
        if path.is_file():
            tokenizer = Tokenizer.from_file(str(path))
        elif path.is_dir():
            if not (path / "tokenizer.json").is_file():
                raise MaskTokenizerError(f"{path} has no tokenizer.json")
            tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        else:
            tokenizer = Tokenizer.from_pretrained(source, token=os.environ.get("HF_TOKEN"))
    except MaskTokenizerError:
        raise
    except Exception as exc:
        raise MaskTokenizerError(
            f"cannot load tokenizer.json for {source!r} ({exc}); pass --mask_tokenizer "
            "with the served model's tokenizer.json, file or directory") from exc
    check = None
    if server_model is not None:
        import vllm_server

        def check(text):
            return vllm_server.tokenize(server_model, text, add_special_tokens=False)
    return hf_trace_tokenizer(tokenizer, _display_name(source), check,
                              "vllm /tokenize ids" if check else None)


def tiktoken_trace_tokenizer(encoding) -> TraceTokenizer:
    """Spans from token bytes; a character split across tokens is in both tokens' spans."""
    def encode(text):
        ids = encoding.encode(text, disallowed_special=())
        pieces = [encoding.decode_single_token_bytes(i) for i in ids]
        data = text.encode("utf-8")
        if b"".join(pieces) != data:
            raise MaskTokenizerError("tiktoken tokens do not reproduce the trace bytes")
        char_of_byte = []
        for index, char in enumerate(text):
            char_of_byte += [index] * len(char.encode("utf-8"))
        spans, position = [], 0
        for piece in pieces:
            end = position + len(piece)
            spans.append((char_of_byte[position], char_of_byte[end - 1] + 1) if piece else
                         (len(text), len(text)))
            position = end
        return ids, spans
    digest = hashlib.sha256(f"tiktoken:{encoding.name}:{encoding.n_vocab}".encode()).hexdigest()
    return TraceTokenizer(kind="tiktoken", name=encoding.name, sha256=digest, encode=encode)


def load_trace_tokenizer(model: str, provider: str, source: Optional[str] = None,
                         server_check: bool = True) -> TraceTokenizer:
    """The tokenizer that defines masking units for ``model`` served by ``provider``."""
    if provider == "vllm":
        return load_hf_tokenizer(source or model, server_model=model if server_check else None)
    if provider in ("openai", "litellm"):
        if source is not None:
            raise MaskTokenizerError("--mask_tokenizer applies to --provider vllm only")
        import llm_client
        try:
            return tiktoken_trace_tokenizer(llm_client.get_tokenizer(model))
        except ValueError as exc:
            raise MaskTokenizerError(
                f"no tokenizer for masking {model!r} tokens under --provider {provider} ({exc}); "
                "--mask_unit word selects whitespace words instead") from exc
    raise MaskTokenizerError(f"token masking is not available for provider {provider!r}")


def build_mask_spec(unit: str, *, model: Optional[str] = None, provider: Optional[str] = None,
                    tokenizer_source: Optional[str] = None, server_check: bool = True) -> MaskSpec:
    if unit == "word":
        if tokenizer_source is not None:
            raise MaskTokenizerError("--mask_tokenizer is meaningless with --mask_unit word")
        return MaskSpec("word")
    if unit != "token":
        raise ValueError(f"mask unit must be one of {MASK_UNITS}, got {unit!r}")
    if not model or not provider:
        raise MaskTokenizerError("token masking needs the model and provider")
    return MaskSpec("token", load_trace_tokenizer(model, provider, tokenizer_source, server_check))


def add_mask_arguments(parser) -> None:
    """``--mask_unit`` / ``--mask-unit`` and ``--mask_tokenizer`` / ``--mask-tokenizer``."""
    parser.add_argument("--mask_unit", "--mask-unit", dest="mask_unit", choices=MASK_UNITS,
                        default=DEFAULT_MASK_UNIT,
                        help="masking unit: model-tokenizer tokens (default) or whitespace words")
    parser.add_argument("--mask_tokenizer", "--mask-tokenizer", dest="mask_tokenizer", default=None,
                        help="tokenizer.json, model directory or Hugging Face id defining tokens "
                             "for --mask_unit token with vLLM (default: the model)")


def stored_tokenizer_argument(value: Optional[str]) -> Optional[str]:
    """``--mask_tokenizer`` as stored in settings: a local path by its basename."""
    return None if value is None else _display_name(value)
