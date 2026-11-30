"""Question-independent Wikipedia passages of a given whitespace-word count (pure, no network).

The corpus is a local JSONL file supplied by the user, one object per line with string
fields ``id`` (unique), ``title`` and ``text``.  See ``docs/controls.md`` for how to build one.

Selection for a question with ``n`` trace words:

1. every passage gets the rank key ``sha256(f"{seed}\\x1f{question_id}\\x1f{passage_id}")``;
2. among passages with at least ``n`` whitespace words, the one with the smallest key is taken;
3. its first ``n`` whitespace words are joined by single spaces.

The key depends only on the seed, the question id and the passage id, never on the question
text, so the passage is independent of the question content.  Because the key does not
depend on ``n``, a question keeps the same passage across traces of different lengths
whenever that passage is long enough.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

KEY_SEPARATOR = "\x1f"


class NoEligiblePassage(ValueError):
    """No corpus passage has at least the requested number of words."""


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str
    n_words: int


@dataclass(frozen=True)
class Corpus:
    path: str
    sha256: str
    passages: Tuple[Passage, ...]

    @property
    def max_words(self) -> int:
        return max(p.n_words for p in self.passages)


@dataclass(frozen=True)
class Selection:
    passage_id: str
    title: str
    text: str
    n_words: int
    text_sha256: str
    corpus_sha256: str

    def to_record(self) -> dict:
        return {"passage_id": self.passage_id, "title": self.title, "n_words": self.n_words,
                "text_sha256": self.text_sha256, "corpus_sha256": self.corpus_sha256}


def _string(row: Any, field: str, line: int, *, nonempty: bool) -> str:
    value = row.get(field) if isinstance(row, dict) else None
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f"corpus line {line}: {field!r} must be a{' nonempty' if nonempty else ''} string")
    return value


def load_corpus(path: Any) -> Corpus:
    """Read and validate the corpus; the hash is over the file's exact bytes."""
    raw = Path(path).read_bytes()
    passages = []
    seen = set()
    # Split on "\n" only: str.splitlines() also splits on U+2028/U+2029 inside JSON strings.
    for number, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"corpus line {number}: invalid JSON") from exc
        pid = _string(row, "id", number, nonempty=True)
        title = _string(row, "title", number, nonempty=False)
        text = _string(row, "text", number, nonempty=True)
        if pid in seen:
            raise ValueError(f"corpus line {number}: duplicate passage id {pid!r}")
        seen.add(pid)
        passages.append(Passage(pid, title, text, len(text.split())))
    if not passages:
        raise ValueError(f"{path}: corpus has no passages")
    return Corpus(str(path), hashlib.sha256(raw).hexdigest(), tuple(passages))


def rank_key(seed: int, question_id: str, passage_id: str) -> bytes:
    return hashlib.sha256(KEY_SEPARATOR.join((str(seed), str(question_id), passage_id)).encode()).digest()


def select_passage(corpus: Corpus, seed: int, question_id: str, n_words: int) -> Selection:
    """The passage for ``question_id`` truncated to exactly ``n_words`` whitespace words."""
    if n_words < 0:
        raise ValueError("n_words must be >= 0")
    eligible = [p for p in corpus.passages if p.n_words >= n_words]
    if not eligible:
        raise NoEligiblePassage(
            f"no corpus passage has >= {n_words} words (longest: {corpus.max_words})")
    chosen = min(eligible, key=lambda p: rank_key(seed, question_id, p.id))
    text = " ".join(chosen.text.split()[:n_words])
    return Selection(chosen.id, chosen.title, text, n_words,
                     hashlib.sha256(text.encode()).hexdigest(), corpus.sha256)
