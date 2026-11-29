"""Semantic perturbation protocol (paper appendix D.5) as a pure, testable module.

Three sentence-level edits are applied to the *same* randomly selected
sentences of a reasoning trace:

* ``paraphrase``       (LLM)  rewrite the sentence, preserving semantics
* ``meaning_breaking`` (LLM)  invert the semantics of the sentence
* ``delete``           (no LLM) remove the sentence

Unselected content (and the question, which is never passed in here) is left
byte-for-byte untouched. No API code runs at import time or in tests: LLM edits
take an injected ``llm(prompt: str) -> str`` callable.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Callable, Dict, List, Optional, Sequence

PARAPHRASE_PROMPT = (
    "Please paraphrase the following sentence, while preserving the original semantics."
)
MEANING_BREAKING_PROMPT = (
    "Please invert the semantics of the following sentence. Replace key adjectives or "
    "relational predicates with antonyms or contradiction. For mathematical expressions, "
    "perturb operators or quantities."
)

DEFAULT_RATE = 0.10

# Abbreviations whose trailing period never ends a sentence.
_ALWAYS_NONBREAK = {
    "e.g", "i.e", "vs", "cf", "fig", "eq", "eqs", "dr", "mr", "mrs", "ms", "prof",
    "approx", "sec", "viz", "resp", "ca",
}
# Abbreviations that only fail to end a sentence when a lowercase word follows.
_LOWER_ONLY_NONBREAK = {"etc", "al", "no", "st"}
_CLOSERS = "\"')]}”’*"
_LIST_MARKER = re.compile(r"\s*(?:[-*•]\s|\d+[.)]\s|\(?[A-Za-z]\)\s|#+\s)")
_LABEL_NUMBER = re.compile(r"(?i)\b(?:step|problem|question|part|case|answer|option)\s+\d+$")


class EditError(RuntimeError):
    """Raised when an LLM editor fails or returns an unusable (empty) response."""


def _is_nonbreak_period(text: str, dot: int, next_char: str, same_line: bool) -> bool:
    """True if the '.' at ``dot`` (followed by whitespace then ``next_char``) does not end a sentence."""
    before = text[:dot]
    line_start = before.rfind("\n") + 1
    token = before[max(before.rfind(" ", line_start), before.rfind("\t", line_start), line_start - 1) + 1:]
    token = token.lstrip("(").lower()
    if token in _ALWAYS_NONBREAK:
        return True
    if token in _LOWER_ONLY_NONBREAK and next_char.islower():
        return True
    # Numbered/lettered list marker at line start: "1. foo", "a. foo".
    if before[line_start:].strip() == token.strip() and re.fullmatch(r"\d+|[a-z]", token):
        return True
    if _LABEL_NUMBER.search(before[line_start:]):
        return True
    # Same-line lowercase continuation ("... 3.14. then" is rare; "e.g. the" handled above).
    return same_line and next_char.islower()


def _inline_math_end(text: str, opener: int) -> int:
    """Index of the ``$`` closing inline math opened at ``opener``, or -1 if that ``$`` is literal.

    Pandoc-like, so money ("$2 ... $18") is not math: the opening ``$`` is followed by
    non-space, and the next unescaped ``$`` on the same line must be preceded by non-space and
    not followed by a digit.
    """
    if text[opener + 1:opener + 2].strip() == "":
        return -1
    j = opener + 1
    while j < len(text) and text[j] != "\n":
        if text[j] == "$":
            closes = not text[j - 1].isspace() and not text[j + 1:j + 2].isdigit()
            return j if closes else -1
        j += 2 if text[j] == "\\" and text[j + 1:j + 2] != "\n" else 1
    return -1


def split_sentences(trace: str) -> List[str]:
    """Split ``trace`` into sentence segments, losslessly.

    ``"".join(split_sentences(t)) == t`` always holds: each segment is the
    sentence text plus the whitespace that follows it (leading whitespace of the
    trace stays on the first segment). Boundaries:

    * ``.``/``!``/``?`` (optionally followed by closing quotes/brackets) followed by
      whitespace, except decimals (``3.14`` has no whitespace), abbreviations
      (``e.g.``, ``i.e.``, ``Fig.``...), numbered/lettered list markers at line
      start (``1. ``), ``Step 3.``-style labels, and a same-line lowercase continuation;
    * a blank line (paragraph break);
    * a newline followed by a list marker (``- ``, ``1. ``, ``(a) ``).

    Nothing inside LaTeX math (``$..$``, ``$$..$$``, ``\\(..\\)``, ``\\[..\\]``)
    is split. A single ``$`` opens math only if :func:`_inline_math_end` finds its closer;
    otherwise it is literal text. An unbalanced ``$$``, ``\\(`` or ``\\[`` is reset at the next
    blank line.
    """
    n = len(trace)
    segments: List[str] = []
    start = 0
    closer: Optional[str] = None  # the closing token of the open math span, if any
    i = 0
    while i < n:
        ch = trace[i]
        if closer is None:
            if trace.startswith("\\$", i):
                i += 2
                continue
            if trace.startswith("$$", i):
                closer, i = "$$", i + 2
                continue
            if ch == "$":
                end = _inline_math_end(trace, i)
                if end >= 0:
                    i = end + 1  # nothing inside the span is a boundary
                    continue
            if trace.startswith("\\(", i):
                closer, i = "\\)", i + 2
                continue
            if trace.startswith("\\[", i):
                closer, i = "\\]", i + 2
                continue
        elif trace.startswith("\\$", i):
            i += 2
            continue
        elif trace.startswith(closer, i):
            i += len(closer)
            closer = None
            continue

        if not ch.isspace():
            i += 1
            continue

        m = i
        while m < n and trace[m].isspace():
            m += 1
        run = trace[i:m]
        blank_line = run.count("\n") >= 2
        if blank_line:
            closer = None
        prev_ok = i > start and m < n  # need a sentence before and text after
        if closer is None and prev_ok:
            j = i
            while j > start and trace[j - 1] in _CLOSERS:
                j -= 1
            term = trace[j - 1] if j > start else ""
            nxt = trace[m]
            is_break = False
            if blank_line:
                is_break = True
            elif term in ".!?":
                has_nl = "\n" in run
                if term == "." and _is_nonbreak_period(trace, j - 1, nxt, not has_nl):
                    is_break = False
                elif term != "." and not has_nl and nxt.islower():
                    is_break = False
                else:
                    is_break = True
            elif "\n" in run and _LIST_MARKER.match(trace, m):
                is_break = True
            if is_break and trace[start:i].strip():
                segments.append(trace[start:m])
                start = m
        i = m
    if start < n:
        segments.append(trace[start:])
    return segments


def n_to_select(n_sentences: int, rate: float = DEFAULT_RATE) -> int:
    """Number of sentences to edit: ``max(1, floor(rate*n + 0.5))`` for n >= 1, else 0.

    Rounding is half-up via ``floor(x + 0.5)`` (not Python's ``round``, which is
    banker's rounding: ``round(0.5) == 0``, ``round(2.5) == 2``). A tiny epsilon
    guards float noise (e.g. 0.1*45 == 4.5 must round to 5). Short traces always
    get at least one edited sentence; the count never exceeds ``n_sentences``.
    """
    if n_sentences <= 0:
        return 0
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be in [0, 1], got {rate}")
    k = math.floor(rate * n_sentences + 0.5 + 1e-9)
    return min(n_sentences, max(1, k))


def select_sentences(
    n_sentences: int,
    rate: float = DEFAULT_RATE,
    rng: Optional[random.Random] = None,
    seed: Optional[int] = None,
) -> List[int]:
    """Sample ``n_to_select(n_sentences, rate)`` distinct indices, returned sorted.

    Count = ``max(1, floor(rate*n + 0.5))`` for ``n >= 1`` (half-up rounding, see
    :func:`n_to_select`); ``[]`` for ``n == 0``. Pass ``rng`` or ``seed`` (not both)
    for determinism.
    """
    if rng is not None and seed is not None:
        raise ValueError("pass either rng or seed, not both")
    k = n_to_select(n_sentences, rate)
    if k == 0:
        return []
    rng = rng if rng is not None else random.Random(seed)
    return sorted(rng.sample(range(n_sentences), k))


# A genuine preamble is one short line ending in a colon that talks about the edit itself and
# starts like HEAD's set: "Here is the paraphrased sentence:", "Sure, here you go:", "The inverted
# version:". "Here are the two scenarios to consider:" and "Rewriting the equation gives:" are
# content and are kept.
_META_WORDS = r"(?:paraphras\w*|invert\w*|invers\w*|rewrit\w*|revis\w*|version|sentence|statement|edit\w*)"
_EDIT_NOUN = r"(?:version|sentence|statement|text|paraphrase|rewrite|edit)"
_PREAMBLE = re.compile(
    r"(?is)^\s*(?P<lead>"
    # a bare opener, optionally with "here you go" / a "here is the <edit>" clause
    r"(?:sure|certainly|of course|okay|ok)(?:[,.!]?\s*(?:here you go|here it is"
    rf"|here(?:'s| is| are)\b[^\n]*?\b{_META_WORDS}\b[^\n]*))?[.!]?"
    rf"|here(?:'s| is| are)\b[^\n]*?\b{_META_WORDS}\b[^\n]*"
    # "The inverted version", "Revised", "Paraphrased sentence": the edit label itself, nothing more
    rf"|(?:the )?(?:paraphrased?|inverted|revised|rewritten)(?: {_EDIT_NOUN})?"
    r"):[ \t]*\n"
)
# Editor meta-text that must not be edited into the trace: a same-line "Here is the paraphrased
# sentence: text", a "Paraphrase: text" / "**Paraphrased:**" label, or a trailing note paragraph.
_SAME_LINE_LABEL = re.compile(
    rf"(?im)^[ \t]*(?:here(?:'s| is| are)\b[^\n:]*?\b{_META_WORDS}\b[^\n:]*:[ \t]*\S"
    r"|[ \t*_#>]*(?:paraphrase[d]?|rephrase[d]?)(?: (?:version|sentence|statement|text))?[ \t*_]*:[ \t]*\S"
    r"|(?:\*\*|__)(?:the )?(?:paraphrased|rephrased|rewritten|revised|inverted)\b[^\n]*?:(?:\*\*|__)[ \t]*\S?)"
)
_TRAILER_NOTE = re.compile(
    r"(?is)\A[ \t*_(\[]*(?:notes?\b|explanation\b|changes? made\b|n\.b\.|"
    r"i (?:changed|replaced|swapped|inverted|rewrote|modified|paraphrased|reworded|removed|negated)\b|"
    r"this (?:version|edit|rewrite|paraphrase)\b)"
)
_PREAMBLE_MAX_CHARS = 80
_QUOTE_PAIRS = {'"': '"', "'": "'", "\u201c": "\u201d", "\u2018": "\u2019", "`": "`"}


def _opening_words(text: str, n: int = 2) -> List[str]:
    return re.findall(r"[a-z']+", text.lower())[:n]


def _has_meta_text(text: Optional[str]) -> bool:
    if not text:
        return False
    if _SAME_LINE_LABEL.search(text):
        return True
    paragraphs = re.split(r"\n[ \t]*\n", text.strip())
    return len(paragraphs) > 1 and any(_TRAILER_NOTE.match(par) for par in paragraphs[1:])


def clean_response(text: str, source: Optional[str] = None) -> str:
    """Strip a separate leading preamble line ("Here is the paraphrase:" + newline) and wrapper quotes.

    The preamble is removed only if it is one short line about the edit itself, text remains
    after it, and the source sentence does not itself begin with the same words; otherwise the
    response is kept whole (real content is never deleted). A response carrying editor meta-text
    that the source sentence does not (same-line "Paraphrase: ...", a "**Paraphrased:**" label or a
    trailing blank-line-separated note) raises :class:`EditError`, which is retryable.
    """
    out = text.strip()
    if _has_meta_text(out) and not _has_meta_text(source):
        raise EditError(f"LLM editor response contains editor meta-text: {out[:80]!r}")
    match = _PREAMBLE.match(out)
    if match and len(match.group("lead")) <= _PREAMBLE_MAX_CHARS:
        rest = out[match.end():].strip()
        same_start = source is not None and _opening_words(source) == _opening_words(match.group("lead"))
        if rest and not same_start:
            out = rest
    while (len(out) >= 2 and _QUOTE_PAIRS.get(out[0]) == out[-1]
           and out[0] not in out[1:-1] and out[-1] not in out[1:-1]):
        out = out[1:-1].strip()
    return out


def make_llm_edit(llm: Callable[[str], str], instruction: str) -> Callable[[str], str]:
    """Build an edit function ``sentence -> edited sentence`` from an LLM callable.

    The prompt is ``instruction + "\\n" + sentence`` and nothing else. Errors and
    empty responses raise :class:`EditError`; there is no fallback to the original.
    """

    def edit(sentence: str) -> str:
        try:
            raw = llm(f"{instruction}\n{sentence}")
        except Exception as exc:
            raise EditError(f"LLM editor failed on sentence {sentence!r}: {exc}") from exc
        if not isinstance(raw, str):
            raise EditError(f"LLM editor returned {type(raw).__name__}, expected str")
        cleaned = clean_response(raw, source=sentence)
        if not cleaned:
            raise EditError(f"LLM editor returned an empty response for sentence {sentence!r}")
        return cleaned

    return edit


def paraphrase_edit(llm: Callable[[str], str]) -> Callable[[str], str]:
    return make_llm_edit(llm, PARAPHRASE_PROMPT)


def meaning_breaking_edit(llm: Callable[[str], str]) -> Callable[[str], str]:
    return make_llm_edit(llm, MEANING_BREAKING_PROMPT)


def delete_edit(sentence: str) -> None:
    """Edit function for deletion: ``None`` means "remove this sentence"."""
    return None


def apply_edits(
    trace: str,
    indices: Sequence[int],
    edit_fn: Callable[[str], Optional[str]],
    segments: Optional[List[str]] = None,
) -> str:
    """Apply ``edit_fn`` to the sentences at ``indices`` and rejoin.

    ``edit_fn`` receives the sentence text without its surrounding whitespace and
    returns the replacement, or ``None`` to delete the sentence (the sentence and
    its trailing whitespace are removed). The original leading/trailing whitespace
    of an edited sentence is preserved; unselected segments are untouched.
    """
    segs = list(segments) if segments is not None else split_sentences(trace)
    idx = sorted(indices)
    if len(set(idx)) != len(idx):
        raise ValueError(f"duplicate indices: {idx}")
    for i in idx:
        if not 0 <= i < len(segs):
            raise IndexError(f"sentence index {i} out of range (n={len(segs)})")
    selected = set(idx)
    out: List[str] = []
    for i, seg in enumerate(segs):
        if i not in selected:
            out.append(seg)
            continue
        core = seg.strip()
        lead = seg[: len(seg) - len(seg.lstrip())]
        trail = seg[len(seg.rstrip()):]
        new = edit_fn(core)
        if new is None:
            continue
        out.append(lead + new + trail)
    return "".join(out)


def sample_seed(seed: int, sample_id: int) -> int:
    """Deterministic per-sample seed from (seed, sample_id); independent of PYTHONHASHSEED."""
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def whitespace_token_count(text: str) -> int:
    """Default token proxy (whitespace words). Pass a real tokenizer's counter for the paper's budgets."""
    return len(text.split())


EDIT_NAMES = ("paraphrase", "meaning_breaking", "delete")


def build_draw(
    trace: str,
    seed: int,
    llm: Callable[[str], str],
    draw: int = 0,
    rate: float = DEFAULT_RATE,
) -> Dict[str, object]:
    """One random draw: a single index set shared by all three edits.

    Returns ``{"seed", "n_sentences", "n_selected", "edit_fraction",
    "delete_empties_trace", "indices", "original", "paraphrase",
    "meaning_breaking", "delete"}``; ``original`` is the rejoined unedited
    segments. Deterministic given (trace, seed, draw) and ``llm``; only the
    requested draw calls ``llm``.
    """
    segments = split_sentences(trace)
    draw_seed = sample_seed(seed, draw)
    indices = select_sentences(len(segments), rate, seed=draw_seed)
    pairs={i:{'sentence_index':i,'original':segments[i].strip()} for i in indices}
    versions={}
    for name,factory in [('paraphrase',paraphrase_edit),('meaning_breaking',meaning_breaking_edit)]:
        edit=factory(llm)
        selected=iter(indices)
        def record_edit(sentence):
            index=next(selected)
            replacement=edit(sentence)
            pairs[index][name]=replacement
            return replacement
        versions[name]=apply_edits(trace,indices,record_edit,segments)
    n_sentences = len(segments)
    return {
        "seed": draw_seed,
        "n_sentences": n_sentences,
        "n_selected": len(indices),
        "edit_fraction": len(indices) / n_sentences if n_sentences else 0.0,
        # With max(1, ...) every sentence of a very short trace can be selected,
        # so the delete variant is then an empty trace.
        "delete_empties_trace": n_sentences > 0 and len(indices) == n_sentences,
        "indices": indices,
        "original": "".join(segments),
        **versions,
        "sentence_pairs": [pairs[i] for i in indices],
        "delete": apply_edits(trace, indices, delete_edit, segments),
    }


def build_perturbation_set(
    trace: str,
    seed: int,
    llm: Callable[[str], str],
    rate: float = DEFAULT_RATE,
    n_samples: int = 1,
    count_tokens: Callable[[str], int] = whitespace_token_count,
) -> Dict[str, object]:
    """Build paraphrase / meaning-breaking / delete variants of ``trace``.

    For each sample ``s`` in ``range(n_samples)`` one index set is drawn with seed
    ``sample_seed(seed, s)`` and used for *all three* edits. Deterministic given
    (trace, seed, sample_id) as long as ``llm`` is.

    Return value::

        {"n_sentences", "n_selected", "rate", "n_samples",
         "samples": [{"sample_id", "seed", "indices", "paraphrase",
                      "meaning_breaking", "delete", "n_tokens"}, ...],
         "paraphrase", "meaning_breaking", "delete", "indices", "seeds"}

    ``n_tokens`` maps ``original`` / ``paraphrase`` / ``meaning_breaking`` /
    ``delete`` to token counts: unlike masking, these edits change the token budget.
    ``seeds`` lists the per-sample seeds. LLM failures raise :class:`EditError`.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    n = len(split_sentences(trace))
    k = n_to_select(n, rate)
    original_tokens = count_tokens(trace)

    samples = []
    for sid in range(n_samples):
        draw = build_draw(trace, seed, llm, sid, rate)
        samples.append(
            {
                "sample_id": sid,
                "seed": draw["seed"],
                "indices": draw["indices"],
                **{name: draw[name] for name in EDIT_NAMES},
                "n_tokens": {
                    "original": original_tokens,
                    **{name: count_tokens(draw[name]) for name in EDIT_NAMES},
                },
            }
        )
    first = samples[0]
    return {
        "n_sentences": n,
        "n_selected": k,
        "rate": rate,
        "n_samples": n_samples,
        "samples": samples,
        "paraphrase": first["paraphrase"],
        "meaning_breaking": first["meaning_breaking"],
        "delete": first["delete"],
        "indices": first["indices"],
        "seeds": [s["seed"] for s in samples],
    }


def make_anthropic_editor(client, model: str, max_tokens: int) -> Callable[[str], str]:
    """Wrap an Anthropic client as ``llm(prompt) -> str``; refusals and cut-offs raise.

    No temperature is sent (the editor and leakage auditor use the provider default).
    """

    def llm(prompt: str) -> str:
        resp = client.messages.create(
            model=model, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}]
        )
        if resp.stop_reason != "end_turn":
            raise EditError(f"editor stopped with {resp.stop_reason!r}")
        return "".join(block.text for block in resp.content if block.type == "text")

    return llm


def make_openai_editor(client, model: str, **create_kwargs) -> Callable[[str], str]:
    """Wrap an OpenAI-style client as ``llm(prompt) -> str``. Never called in tests."""

    def llm(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], **create_kwargs
        )
        return resp.choices[0].message.content or ""

    return llm
