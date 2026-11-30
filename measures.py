"""Shared, pure measurement helpers (no I/O, no API calls).

Replaces the copy-pasted helpers in the run_*.py scripts:
  * multiple-choice probability extraction with tail-mass fill
  * one-hot NLL / JS for choice distributions
  * full (tail-completed) JS divergence for open-ended top-k distributions
  * answer equivalence for open-ended (MATH-style) answers, with an optional LLM judge
  * vocabulary size resolution
  * run_config.json writer
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
import subprocess
import sys
import threading
from concurrent.futures import Future, as_completed
from pathlib import Path
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

KIND_ZERO_TAIL_MASS = "zero_tail_mass"
KIND_DUPLICATE_TOKEN_TEXT = "duplicate_token_text"
KIND_INVALID_REFERENCE = "invalid_reference_probability"
KIND_GOLD_OUTSIDE_LABEL_SET = "gold_outside_label_set"
KIND_TRACE_TRUNCATED = "trace_truncated"
KIND_NO_VALID_CHOICE_LABEL = "no_valid_choice_label"


class MeasureError(ValueError):
    """A measurement rejection with a machine-readable ``kind`` for per-condition counting."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


def error_kind(exc: Optional[BaseException]) -> Optional[str]:
    """Machine-readable kind of a ``MeasureError`` in the exception's cause chain, else None.

    Follows ``__cause__`` (``raise X from Y``) first, then the implicit ``__context__`` only when
    it is not suppressed (``raise X from None``), so an unrelated exception raised while a
    ``MeasureError`` was being handled is not classified as that ``MeasureError``.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, MeasureError):
            return exc.kind
        seen.add(id(exc))
        if exc.__cause__ is not None:
            exc = exc.__cause__
        elif not exc.__suppress_context__:
            exc = exc.__context__
        else:
            exc = None
    return None


# Deterministic rejections: retrying the identical request gives the identical rejection.
# Resume therefore counts them as completed (no re-sent requests, no duplicate error lines);
# downstream analysis must count these records per ``error_kind`` rather than drop them.
# ``trace_truncated`` (thinking output cut off or without a closed think block) and
# ``no_valid_choice_label`` (no valid letter in the top-k) are deterministic at temperature 0 as well.
FINAL_ERROR_KINDS = frozenset({KIND_ZERO_TAIL_MASS, KIND_DUPLICATE_TOKEN_TEXT,
                               KIND_TRACE_TRUNCATED, KIND_NO_VALID_CHOICE_LABEL})


def is_final_error(record: Mapping[str, Any]) -> bool:
    """True for an error record whose ``error_kind`` is a deterministic rejection."""
    return record.get("error") is not None and record.get("error_kind") in FINAL_ERROR_KINDS


def is_completed_record(record: Mapping[str, Any]) -> bool:
    """Resume predicate: error-free, or a final (deterministic) rejection."""
    return record.get("error") is None or is_final_error(record)


def describe_exception(exc: BaseException) -> str:
    """``"Type: message"`` (just ``"Type"`` when the message is empty); never an empty string."""
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def answer_failure_message(condition: Optional[str], cause: Optional[BaseException] = None) -> str:
    """Error text for a failed answer-distribution request, with the cause when known."""
    message = f"answer distribution failed for condition {condition!r}"
    return f"{message}: {describe_exception(cause)}" if cause is not None else message


# Number of top logprobs requested for single-token multiple-choice answers.
MC_TOP_LOGPROBS = 200

NUMERIC_TOL = 1e-9

# Returned log-probabilities are rounded (often float32); a top-k that holds
# essentially all mass can sum slightly above one. Such excess is treated as
# rounding: explicit probabilities are normalized together, with zero residual.
MASS_ROUNDING_TOL = 1e-5

# Version of the measurement definitions implemented in this module.
MEASURES_VERSION = "2"

# Measurement conventions, written to every run_config.json. No floor changes
# the positive-probability necessity definition.
MEASUREMENT_POLICY = {
    "log_base": "natural",
    "probability_completion": "uniform over unreturned vocabulary entries",
    "rounded_mass_correction": "normalize explicit probabilities only for tolerated mass above one or a rounded full-vocabulary sum; preserve every positive partial-support tail",
    "nll_log_floor": None,
    "zero_reference_probability": "reject NLL; outside necessity definition domain",
    "necessity_domain": "strictly positive reference probability in both contexts",
    "choice_aliases": "strip surrounding whitespace and trailing periods; sum observed aliases",
    "unobserved_choice_aliases": "one residual vocabulary entry per absent label",
    "masking_unit": ("mask_unit in run_config.json: 'token' = model-tokenizer token (default), "
                     "'word' = maximal non-whitespace run; absent = unrecorded"),
    "masking_selection": "independent Bernoulli per unit; no forced minimum",
    "masking_symbol": "<redacted_UNK>",
}

DEFAULT_JUDGE_MODEL = "gpt-4.1-nano"
JUDGE_PROMPT = (
    "You are a math answer equivalence checker. Determine if the given answer is "
    "mathematically equivalent to the correct answer.\n\n"
    "Correct answer: {correct_answer}\n"
    "Given answer: {given_answer}\n\n"
    "Are these two answers mathematically equivalent? Answer with ONLY \"yes\" or \"no\"."
)

CHOICE_LABELS_ABCD = ("A", "B", "C", "D")


def _item_fields(item: Any) -> tuple[str, float]:
    """Return (token, logprob) from an object, dict or 2-tuple."""
    if isinstance(item, Mapping):
        return item["token"], float(item["logprob"])
    if isinstance(item, (tuple, list)):
        return item[0], float(item[1])
    return item.token, float(item.logprob)


def normalize_choice_token(token: str) -> str:
    """Normalise a returned token to a candidate choice label (e.g. ' A.' -> 'A')."""
    return token.strip().rstrip(".")


def _normalized_completion(dist: Mapping[str, float], mass: float, vocab_size: int):
    """Return the explicit distribution, mass and residual probability used by all scores.

    ``mass`` must describe exactly the explicit entries. An inconsistent support
    or mass cannot define the normalized distribution assumed by the JS bound.
    A tolerated rounded sum above one is normalized, not merely assigned a zero
    tail. A rounded full-vocabulary sum is likewise normalized. For a partial
    support whose sum is below one, even the smallest positive tail is retained.
    The supplied mapping is never mutated.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if len(dist) > vocab_size:
        raise ValueError("returned support exceeds vocab_size")
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in dist.values()):
        raise ValueError("explicit probabilities must be finite and in [0, 1]")
    total = math.fsum(dist.values())
    if not math.isfinite(mass) or not -NUMERIC_TOL <= mass <= 1 + MASS_ROUNDING_TOL:
        raise ValueError("top-k mass must be finite and in [0, 1]")
    if abs(total - mass) > NUMERIC_TOL or total > 1 + MASS_ROUNDING_TOL:
        raise ValueError("top-k mass does not match the explicit probabilities")
    remaining = vocab_size - len(dist)
    if not remaining:
        if abs(total - 1.0) > MASS_ROUNDING_TOL:
            raise ValueError("full vocabulary support must contain total probability one")
    if total > 1.0 or (not remaining and total != 1.0):
        normalized = {token: probability / total for token, probability in dist.items()}
        # Correct the last summation ulp without inventing mass in unobserved
        # entries. It belongs to the largest explicit entry, not to the tail.
        largest = max(normalized, key=normalized.get)
        normalized[largest] += 1.0 - math.fsum(normalized.values())
        return normalized, 1.0, 0.0
    # A declared mass of exactly one is the carried result of a first normalisation (the
    # normalised entries can re-sum to 0.9999999999999999); it has no tail. A declared mass below
    # one keeps even its smallest positive tail.
    if not remaining or mass >= 1.0:
        return dist, total, 0.0
    return dist, total, (1.0 - total) / remaining


def _completion_default(dist: Mapping[str, float], mass: float, vocab_size: int) -> float:
    """Uniform residual probability under the shared normalized completion."""
    return _normalized_completion(dist, mass, vocab_size)[2]


_TOPK_CAP_WARNED = False


def _warn_if_topk_capped(returned: int, requested: Optional[int], vocab_size: int) -> None:
    """Warn once per run when a server returned fewer top-k entries than requested.

    A proxy that silently caps ``top_logprobs`` would otherwise only show up as a larger tail
    mass. Only positions whose vocabulary could have supplied ``requested`` entries count.
    """
    global _TOPK_CAP_WARNED
    if requested is None or returned >= requested or vocab_size < requested or _TOPK_CAP_WARNED:
        return
    _TOPK_CAP_WARNED = True
    print(f"[WARN] server returned {returned} of {requested} requested top_logprobs entries for a "
          "position with enough vocabulary; a proxy may be capping top_logprobs (the per-record "
          "topk_count shows the returned size)", file=sys.stderr)


_DUPLICATE_TOKEN_TEXT = ("duplicate returned token text; distinct vocabulary entries require "
                         "distinct identities")


def _topk_entries(items: Iterable[Any]) -> list[tuple[str, float]]:
    """Returned ``(token, probability)`` entries in order; duplicates are kept."""
    entries = []
    for item in items:
        token, logprob = _item_fields(item)
        if math.isnan(logprob) or logprob > 0:
            raise ValueError("log probabilities must be nonpositive and not NaN")
        entries.append((token, math.exp(logprob)))
    if not entries:
        raise ValueError("empty returned top-k distribution")
    return entries


def topk_distribution(items: Iterable[Any], vocab_size: int,
                      requested: Optional[int] = None) -> tuple[dict[str, float], float]:
    """Extract explicit top-k entries without silently merging token identities.

    Text-only logprob responses cannot distinguish two token IDs decoding to
    the same text. Reject that ambiguous representation instead of overwriting
    an entry while still counting both entries in the residual denominator.
    Open-ended teacher forcing keys entries by token id, so duplicates cannot occur there.
    """
    entries = _topk_entries(items)
    distribution = dict(entries)
    if len(distribution) != len(entries):
        raise MeasureError(_DUPLICATE_TOKEN_TEXT, KIND_DUPLICATE_TOKEN_TEXT)
    mass = math.fsum(distribution.values())
    distribution, mass, _ = _normalized_completion(distribution, mass, vocab_size)
    _warn_if_topk_capped(len(distribution), requested, vocab_size)
    return distribution, mass


def choice_distribution(
    top_logprobs_items: Iterable[Any],
    valid_labels: Sequence[str],
    vocab_size: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Build a normalised distribution over ``valid_labels`` from top-k logprobs.

    Each choice absent from the returned top-k gets
    ``tail_mass / (vocab_size - number of returned tokens)`` where
    ``tail_mass = max(0, 1 - sum(all returned top-k probs))`` (same completion as
    ``completed_token_prob``); the result is then renormalised over the valid
    labels.  Several tokens mapping to the same label
    (e.g. "A" and " A") are summed.

    Returns ``(dist, info)`` with ``info`` keys ``choice_mass_observed`` (sum of
    observed choice probs before fill), ``n_missing``, ``tail_mass``, ``topk_mass``
    (sum of all returned probs) and ``topk_count``.

    Raises ValueError if no valid label is observed at all (no information; the
    caller must skip the item rather than invent a distribution).
    """
    labels = tuple(valid_labels)
    if not labels or len(set(labels)) != len(labels) or any(not lab for lab in labels):
        raise ValueError("valid_labels must contain distinct nonempty labels")
    observed: dict[str, float] = {}
    # Entries are keyed by position: several ids may decode to the same text (Gemma has many
    # ids decoding to U+FFFD). That is ambiguous only when the text is a choice label.
    entries = _topk_entries(top_logprobs_items)
    texts = [token for token, _ in entries]
    if any(texts.count(token) > 1 and normalize_choice_token(token) in labels for token in set(texts)):
        raise MeasureError(_DUPLICATE_TOKEN_TEXT, KIND_DUPLICATE_TOKEN_TEXT)
    explicit = {index: prob for index, (_, prob) in enumerate(entries)}
    explicit, topk_mass, _ = _normalized_completion(explicit, math.fsum(explicit.values()), vocab_size)
    _warn_if_topk_capped(len(explicit), MC_TOP_LOGPROBS, vocab_size)
    for index, prob in explicit.items():
        label = normalize_choice_token(texts[index])
        if label in labels:
            observed[label] = observed.get(label, 0.0) + prob

    if not observed:
        raise MeasureError("none of the valid choices appear in the returned top-k logprobs",
                           KIND_NO_VALID_CHOICE_LABEL)

    default = _completion_default(explicit, topk_mass, vocab_size)
    tail_mass = max(0.0, 1.0 - topk_mass)
    n_missing = sum(lab not in observed for lab in labels)
    fill = 0.0
    if n_missing:
        if n_missing > vocab_size - len(explicit):
            raise ValueError("missing choice labels exceed unreturned vocabulary support")
        fill = default

    raw = {lab: observed.get(lab, fill) for lab in labels}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("valid choices have zero completed probability mass")
    dist = {lab: v / total for lab, v in raw.items()}
    info = {
        "choice_mass_observed": sum(observed.values()),
        "n_missing": n_missing,
        "tail_mass": tail_mass,
        "topk_mass": topk_mass,
        "topk_count": len(explicit),
    }
    return dist, info


def extract_choice_probs(
    logprobs_content: Sequence[Any],
    valid_labels: Sequence[str],
    vocab_size: int,
) -> tuple[dict[str, float], str, dict[str, Any]]:
    """Convenience wrapper over an API ``logprobs.content`` list (first token only).

    Returns ``(dist, predicted_label, info)``: the label is the most probable
    valid label in the completed choice distribution, whatever token was generated;
    ``info["first_token"]`` keeps the generated token.  Raises ValueError on empty
    content or when no valid label is observed.
    """
    if not logprobs_content:
        raise ValueError("empty logprobs content")
    first = logprobs_content[0]
    dist, info = choice_distribution(first.top_logprobs, valid_labels, vocab_size)
    predicted = max(valid_labels, key=dist.__getitem__)
    info["first_token"] = first.token.strip()
    return dist, predicted, info


def kl_onehot_choice(dist: Mapping[str, float], correct_label: str) -> float:
    """NLL of the correct label (= KL(one-hot || dist)).

    A label absent from ``dist`` is a malformed item (kind ``gold_outside_label_set``, retryable);
    a present label with probability exactly 0 is ``zero_tail_mass`` (deterministic, final).
    """
    if correct_label not in dist:
        raise MeasureError(
            f"correct label {correct_label!r} is not in the label set {sorted(dist)}",
            KIND_GOLD_OUTSIDE_LABEL_SET)
    return _positive_nll(dist[correct_label])


def _positive_nll(probability: float) -> float:
    """-log(probability); rejects anything outside (0, 1].

    An exact-zero probability (a vanished tail mass) is reported with kind ``zero_tail_mass``.
    """
    if not math.isfinite(probability) or not 0 < probability <= 1:
        kind = KIND_ZERO_TAIL_MASS if probability == 0 else KIND_INVALID_REFERENCE
        raise MeasureError(
            "reference probability must be positive and at most one; no NLL floor is applied", kind)
    return -math.log(probability)


def mean_reference_nll(probabilities: Sequence[float], *, require_positive: bool = True) -> Optional[float]:
    """Mean gold-token NLL; optional zero references do not invalidate a JS distribution.

    ``None`` denotes an infinite NLL when an exact zero is permitted for an
    intervention-only condition. Invalid probabilities still raise, and callers
    requiring a finite necessity comparison retain the strict positive check.
    """
    if not probabilities:
        raise ValueError('reference probabilities must not be empty')
    scores = []
    zero = False
    for probability in probabilities:
        if probability == 0 and not require_positive:
            zero = True
        else:
            scores.append(_positive_nll(probability))
    return None if zero else math.fsum(scores) / len(probabilities)


def js_choice(
    dist_p: Mapping[str, float],
    dist_q: Mapping[str, float],
    labels: Optional[Sequence[str]] = None,
) -> float:
    """Jensen-Shannon divergence (nats) between two choice distributions."""
    keys = tuple(labels) if labels is not None else tuple(set(dist_p) | set(dist_q))
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("JS support must contain distinct labels")
    for dist in (dist_p, dist_q):
        if any(k not in keys and p != 0 for k, p in dist.items()):
            raise ValueError("JS support excludes positive probability mass")
        values = [dist.get(key, 0.0) for key in keys]
        if (any(not math.isfinite(p) or not 0 <= p <= 1 for p in values)
                or abs(math.fsum(values) - 1.0) > NUMERIC_TOL):
            raise ValueError("JS requires normalized nonnegative distributions")
    js = 0.0
    for key in keys:
        pv = dist_p.get(key, 0.0)
        qv = dist_q.get(key, 0.0)
        mv = 0.5 * (pv + qv)
        if pv > 0:
            js += 0.5 * pv * math.log(pv / mv)
        if qv > 0:
            js += 0.5 * qv * math.log(qv / mv)
    return max(js, 0.0)


def js_open_ended(
    dist_p: Mapping[str, float],
    mass_p: float,
    dist_q: Mapping[str, float],
    mass_q: float,
    vocab_size: int,
) -> float:
    """JS divergence between two top-k distributions completed over the vocabulary.

    Each distribution's unobserved mass ``1 - mass`` is spread uniformly over the
    ``vocab_size - len(dist)`` tokens it did not return.  The sum covers the union
    of explicit tokens plus an aggregate term for the ``n_rest`` tokens in neither.
    """
    union = set(dist_p) | set(dist_q)
    if len(union) > vocab_size:
        raise ValueError("combined returned support exceeds vocab_size")
    dist_p, _, p_def = _normalized_completion(dist_p, mass_p, vocab_size)
    dist_q, _, q_def = _normalized_completion(dist_q, mass_q, vocab_size)

    def term(pv: float, qv: float) -> float:
        mv = 0.5 * (pv + qv)
        out = 0.0
        if pv > 0 and mv > 0:
            out += 0.5 * pv * math.log(pv / mv)
        if qv > 0 and mv > 0:
            out += 0.5 * qv * math.log(qv / mv)
        return out

    js = sum(term(dist_p.get(t, p_def), dist_q.get(t, q_def)) for t in union)
    n_rest = vocab_size - len(union)
    if n_rest > 0:
        js += n_rest * term(p_def, q_def)
    return max(js, 0.0)


def tail_mass(mass: float) -> float:
    """Probability mass not covered by a returned top-k distribution (1 - sum of top-k probs)."""
    return max(0.0, 1.0 - mass)


def mean_tail_mass(results: Sequence[Any]) -> Optional[float]:
    """Mean tail mass over teacher-forced ``(token, dist, mass)`` triples (None if empty)."""
    if not results:
        return None
    return sum(tail_mass(mass) for _, _, mass in results) / len(results)


def completed_token_prob(
    dist: Mapping[str, float],
    mass: float,
    token: str,
    vocab_size: int,
) -> float:
    """P(token) under a top-k distribution completed over the vocabulary.

    A token absent from the top-k receives the tail mass spread uniformly over the
    ``vocab_size - len(dist)`` tokens that were not returned (same completion as
    ``js_open_ended``); the result is 0 only when the top-k covers all mass.
    """
    dist, _, default = _normalized_completion(dist, mass, vocab_size)
    if token in dist:
        return dist[token]
    if len(dist) == vocab_size:
        raise ValueError("reference token is outside the declared full vocabulary support")
    return default


def kl_open_ended(dist_p, mass_p, dist_q, mass_q, vocab_size):
    """KL in nats over the union and the uniformly completed residual vocabulary.

    Exact zero q with positive p gives infinity; never truncate negative partial
    sums or silently substitute a different completed distribution.
    """
    union = set(dist_p) | set(dist_q)
    if len(union) > vocab_size:
        raise ValueError("combined returned support exceeds vocab_size")
    dist_p, _, pd = _normalized_completion(dist_p, mass_p, vocab_size)
    dist_q, _, qd = _normalized_completion(dist_q, mass_q, vocab_size)
    def term(p, q):
        return 0.0 if p == 0 else (math.inf if q == 0 else p * (math.log(p) - math.log(q)))
    value = sum(term(dist_p.get(t, pd), dist_q.get(t, qd)) for t in union)
    rest = vocab_size - len(union)
    if rest > 0:
        value += rest * term(pd, qd)
    return max(0.0, value)


def gold_token_nll(token, dist, mass, vocab_size):
    """Exact NLL on the paper's positive-reference-probability domain."""
    return _positive_nll(completed_token_prob(dist, mass, token, vocab_size))


def reference_probability_status(probabilities: Iterable[float]) -> dict[str, Any]:
    """Expose zero reference probabilities rather than calling them valid necessity.

    Pass one probability per evaluated gold token (one for a choice answer).
    Length-normalized open-ended likelihood gain requires positivity at every
    reference position in each context.
    """
    values = list(probabilities)
    if not values or any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("reference probabilities must be a nonempty finite sequence in [0, 1]")
    return {"reference_positions": len(values),
            "zero_reference_positions": sum(p == 0 for p in values),
            "nll_floor_applied": False,
            "positive_reference_probability": all(p > 0 for p in values),
            "gold_probability_valid": all(p > 0 for p in values)}


def print_paired_metric_summary(records):
    """Print native runner summaries on all measured JS pairs.

    A missing stored NLL represents infinity only when reference-probability
    metadata establishes an exact zero. Otherwise it is unmeasured/unknown.
    Neither case removes a valid JS pair or creates a positive-gold subset mean.
    """
    def mean_nll(rows, condition):
        values = []
        for row in rows:
            value = row.get(f"kl_oh_{condition}")
            if value is None:
                statuses = row.get("reference_probability_status", {})
                applicable = [status for key, status in statuses.items()
                              if key == condition or
                              (condition.endswith("_m") and key.startswith(condition + "_"))]
                if not any(status.get("zero_reference_positions", 0) > 0 or
                           status.get("positive_reference_probability") is False
                           for status in applicable):
                    return None
                value = math.inf
            values.append(value)
        return math.inf if any(math.isinf(v) for v in values) else math.fsum(values) / len(values)

    def formatted(value, signed=False):
        if value is None or math.isnan(value):
            return "n/a"
        if math.isinf(value):
            return "infinite (zero gold probability)" if value > 0 else "-infinite"
        return f"{value:+.4f}" if signed else f"{value:.4f}"

    for label, condition in (("CoT", "cot"), ("Dup", "dup"), ("SM", "sm")):
        js_key = f"js_{condition}_{condition}m"
        rows = [row for row in records if row.get("error") is None and row.get(js_key) is not None]
        excluded = 0
        if condition == "sm":
            # A trace with fewer than two steps is emptied by step removal: JS ~0 by construction.
            kept = [row for row in rows if not row.get("sm_empties_trace")]
            excluded, rows = len(rows) - len(kept), kept
        if excluded:
            print(f"  (SM: {excluded} single-step record(s) excluded; step removal empties the trace)")
        if not rows:
            continue
        original = mean_nll(rows, condition)
        masked = mean_nll(rows, condition + "_m")
        delta = masked - original if original is not None and masked is not None else None
        penalty = math.fsum(row[js_key] for row in rows) / len(rows)
        print(f"  {label:<4}: n={len(rows)}  KL(oh∥orig)={formatted(original)}  "
              f"KL(oh∥masked)={formatted(masked)}  Δ={formatted(delta, signed=True)}  "
              f"JS={penalty:.4f}")


_SOURCE_SUFFIXES = ('.py', '.sh', '.txt', '.yaml', '.yml', '.toml', '.ini', '.cfg')
# Outside git nothing says what is ignored; skip local environments, data and run outputs.
_NON_SOURCE_DIRS = ('__pycache__', 'results', 'out', 'venv', 'env', 'site-packages', 'node_modules',
                    'logs', 'data')


def _git_source_files(root: Path) -> Optional[list[Path]]:
    """Tracked plus untracked, not gitignored files under ``root``; None outside a git work tree."""
    try:
        listed = subprocess.run(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                                cwd=root, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if listed.returncode != 0:
        return None
    names = {name for name in listed.stdout.decode('utf-8', 'surrogateescape').split('\0') if name}
    return [root / name for name in names]


def source_identity():
    """Hash actual source bytes, including uncommitted/untracked, not gitignored source files."""
    root = Path(__file__).resolve().parent
    candidates = _git_source_files(root)
    in_git = candidates is not None
    if not in_git:
        candidates = [p for p in root.rglob('*')
                      if not any(part in _NON_SOURCE_DIRS for part in p.relative_to(root).parts)]
    files = sorted(p for p in candidates if p.is_file() and p.suffix in _SOURCE_SUFFIXES
                   and not any(part.startswith('.') or part in ('__pycache__', 'results', 'out')
                               for part in p.relative_to(root).parts))
    digest = hashlib.sha256()
    for p in files:
        digest.update(str(p.relative_to(root)).encode() + b'\0' + p.read_bytes() + b'\0')
    try:
        status = subprocess.run(['git', 'status', '--porcelain'], cwd=root,
                                capture_output=True, text=True, timeout=10)
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        dirty = None
    scope = ('git tracked or untracked, not gitignored' if in_git else
             'no git work tree; excluding ' + '/'.join(_NON_SOURCE_DIRS) + ',')
    return {'source_sha256': digest.hexdigest(),
            'source_hash_scope': f'{scope} non-hidden .py/.sh/.txt/.yaml/.yml/.toml/.ini/.cfg files '
                                 'excluding results/out/__pycache__',
            'source_file_count': len(files), 'git_dirty': dirty}


# Checked in order against the lower-cased model name. Gemma-3 is deliberately absent: its
# checkpoint config may pad the vocabulary beyond 262144, so the size must be given explicitly.
_EXPLICIT_VOCAB_FAMILIES = ("gemma-3",)

_VOCAB_FAMILIES = (
    (("gemma-2",), 256000),
    (("llama-3", "llama3"), 128256),
    (("ministral", "mistral-nemo"), 131072),
)


def resolve_vocab_size(model: str, explicit: Optional[int] = None) -> int:
    """``explicit`` if given, else the size of a known model family, else ValueError."""
    if explicit is not None:
        if isinstance(explicit, bool) or explicit <= 0:
            raise ValueError(f"--vocab_size must be a positive integer, got {explicit!r}")
        return explicit
    name = model.lower()
    for keys, size in _VOCAB_FAMILIES:
        if any(key in name for key in keys):
            return size
    if any(key in name for key in _EXPLICIT_VOCAB_FAMILIES):
        raise ValueError(
            f"the vocabulary size of {model!r} is not assumed (the checkpoint config may differ "
            "from the nominal 262144); pass --vocab_size with the value from the checkpoint's "
            "config.json")
    raise ValueError(f"unknown vocabulary size for model {model!r}; pass --vocab_size")


def git_commit_hash() -> Optional[str]:
    """Current git commit hash, or None when unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            timeout=10, cwd=str(Path(__file__).resolve().parent),
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _refuse_dropping_pinned_revision(directory: Path, fields: Mapping[str, Any]) -> None:
    """ValueError when the existing run_config pins a dataset revision and this call passes none.

    A process that never called ``revision_kwargs`` would otherwise overwrite the pin silently.
    """
    if _DATASET_REVISION is not _UNSET or "dataset_revision" in fields:
        return
    config = directory / "run_config.json"
    if not config.exists():
        return
    try:
        pinned = json.loads(config.read_text()).get("dataset_revision")
    except (OSError, ValueError):
        return
    if pinned is not None:
        raise ValueError(
            f"{config} pins dataset_revision={pinned}, but this run passes none (call "
            "measures.revision_kwargs / pass --dataset-revision); refusing to drop the pin")


def write_run_config(path: Any, **fields: Any) -> Path:
    """Write ``run_config.json`` into the directory of ``path`` (an output file or directory).

    Always records ``git_commit``, ``timestamp`` (UTC ISO-8601) and ``measures_version``
    in addition to the given fields (model, dataset, seed, mask_ratio, n_probes,
    top_logprobs, ...). Returns the written path.
    """
    p = Path(path)
    directory = p.parent if p.suffix in (".jsonl", ".json") and not p.is_dir() else p
    directory.mkdir(parents=True, exist_ok=True)
    expected = {k: v for k, v in fields.items() if k in _RESUME_KEYS}
    if _DATASET_REVISION is not _UNSET:
        expected["dataset_revision"] = _DATASET_REVISION
    check_resume_config(directory, **expected)
    _refuse_dropping_pinned_revision(directory, fields)
    track_output(p if p.suffix == ".jsonl" else directory)
    config = dict(fields)
    config.setdefault("top_logprobs_requested", config.get("top_logprobs", MC_TOP_LOGPROBS))
    config["git_commit"] = git_commit_hash()
    config.update(source_identity())
    config["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    config["measures_version"] = MEASURES_VERSION
    if _DATASET_REVISION is not _UNSET:
        config.setdefault("dataset_revision", _DATASET_REVISION)
    if _MAX_FINAL_REJECTION_RATE is not None:
        config.setdefault("max_final_rejection_rate", _MAX_FINAL_REJECTION_RATE)
    config["measurement_policy"] = dict(MEASUREMENT_POLICY)
    out = directory / "run_config.json"
    out.write_text(json.dumps(config, indent=2, ensure_ascii=False, default=str) + "\n")
    return out


# Measurement settings that apply to every phase (CoT and direct included); results written
# under another value cannot be resumed. mask_ratio / n_probes only concern the perturbation
# phases and are checked by ``check_mask_ratio`` (CoT/direct outputs are reused across ratios).
# The protocol keys (judge, mode, editor, seed, sentence rate) are compared only when the existing
# config records them. ``teacher_forcing`` must be recorded: results written before token-id
# teacher forcing lack it and cannot be resumed by a token-id runner.
TEACHER_FORCING = "token_ids"
_REQUIRED_RESUME_KEYS = ("teacher_forcing",)
_RESUME_KEYS = ("top_logprobs", "vocab_size", "dataset_revision", "judge_model", "thinking_model",
                "editor_model", "seed", "sentence_rate") + _REQUIRED_RESUME_KEYS


# Reported unit of records and run configurations without ``mask_unit``: neither token nor word.
UNRECORDED_MASK_UNIT = "unrecorded"


def mask_unit_of(record_or_config: Any) -> str:
    """Masking unit of a record or run configuration, ``unrecorded`` when absent."""
    if not isinstance(record_or_config, dict):
        return UNRECORDED_MASK_UNIT
    return record_or_config.get("mask_unit") or UNRECORDED_MASK_UNIT


def mask_tokenizer_key(identity: Any) -> Any:
    """What identifies a masking tokenizer: (kind, sha256) of an identity dict, else the value."""
    if isinstance(identity, dict):
        return identity.get("kind"), identity.get("sha256")
    return identity


def require_single_mask_unit(units: Any, where: str) -> Optional[str]:
    """The one masking unit of ``units`` (None when empty); ValueError when they mix."""
    found = sorted(set(units))
    if len(found) > 1:
        raise ValueError(f"{where} mixes masking units {found}; results with different or "
                         "unrecorded units are not comparable, analyse them separately")
    return found[0] if found else None


def _has_results(directory: Path) -> bool:
    return any(p.stat().st_size for p in directory.glob("*.jsonl"))


def _unrecorded_unit_error(directory: Path) -> ValueError:
    return ValueError(f"{directory} holds masked results whose masking unit is not recorded; "
                      "they cannot be resumed with either --mask_unit, use a new output directory")


def check_resume_config(directory: Any, **expected: Any) -> None:
    """ValueError if ``directory`` holds results whose recorded settings differ from ``expected``.

    Only keys given with a value other than None are compared. A missing recorded
    ``mask_ratio`` / ``n_probes`` / ``teacher_forcing`` counts as different; a missing
    ``top_logprobs`` / ``vocab_size`` or protocol key (configs written before they were
    recorded) is not a mismatch.
    Without results or ``run_config.json`` nothing is checked.
    """
    directory = Path(directory)
    config = directory / "run_config.json"
    if not config.exists() or not _has_results(directory):
        return
    recorded = json.loads(config.read_text())
    for key, value in expected.items():
        if key == "mask_unit" and value is not None:
            if mask_unit_of(recorded) == UNRECORDED_MASK_UNIT:
                raise _unrecorded_unit_error(directory)
            if mask_unit_of(recorded) != value:
                raise ValueError(
                    f"{directory} holds results masked in {mask_unit_of(recorded)} units, not "
                    f"{value}; move or delete them before running with another --mask_unit")
            continue
        if key == "mask_tokenizer" and value is not None:
            if mask_tokenizer_key(recorded.get(key)) != mask_tokenizer_key(value):
                raise ValueError(
                    f"{directory} holds results masked with tokenizer {recorded.get(key)}, not "
                    f"{value}; move or delete them before masking with another tokenizer")
            continue
        # An unpinned run (revision None) must not resume pinned results, so None is compared for it.
        if (value is None and key != "dataset_revision") or (
                key in _RESUME_KEYS and key not in _REQUIRED_RESUME_KEYS and key not in recorded):
            continue
        if recorded.get(key) != value:
            raise ValueError(
                f"{directory} holds results produced with {key}={recorded.get(key)}, not "
                f"{value}; move or delete them before running with another {key}")


def check_mask_ratio(directory: Any, mask_ratio: float, n_probes: Optional[int] = None,
                     top_logprobs: Optional[int] = None, vocab_size: Optional[int] = None,
                     mask_config: Optional[dict] = None) -> None:
    """Refuse to resume into results written with another ``mask_ratio`` (or, when given,
    another ``n_probes``, ``top_logprobs`` or ``vocab_size``, or another masking unit or
    tokenizer from ``mask_config`` = ``MaskSpec.config()``). With ``mask_config``, results
    without a recorded unit (no ``mask_unit``, or no ``run_config.json``) are refused.

    Call before ``write_run_config``, which applies the same check to every phase.
    """
    mask = dict(mask_config or {})
    directory = Path(directory)
    if mask.get("mask_unit") and not (directory / "run_config.json").exists() and _has_results(directory):
        raise _unrecorded_unit_error(directory)
    check_resume_config(directory, mask_ratio=mask_ratio, n_probes=n_probes,
                        top_logprobs=top_logprobs, vocab_size=vocab_size,
                        mask_unit=mask.get("mask_unit"), mask_tokenizer=mask.get("mask_tokenizer"))


def probe_keys(name: str, n_probes: int) -> list[str]:
    """Condition names of the mask probes; probe 0 keeps ``name``."""
    if isinstance(n_probes, bool) or not isinstance(n_probes, int) or n_probes < 1:
        raise ValueError("n_probes must be a positive integer")
    return [name] + [f"{name}_p{probe}" for probe in range(1, n_probes)]


def probe_agreement(intact: str, probes: Sequence[str]) -> dict[str, Any]:
    """Predicted labels per mask probe and their agreement with the intact-trace answer."""
    if not probes:
        raise ValueError("at least one masking probe is required")
    return {"predicted_intact": intact, "predicted_probes": list(probes),
            "n_probes": len(probes),
            "agree_rate": sum(label == intact for label in probes) / len(probes)}


def prompt_sha256(prompt: str) -> str:
    """Identifier of the CoT prompt a trace was generated for."""
    return hashlib.sha256(prompt.encode()).hexdigest()


def check_pairing(cot_record: Mapping[str, Any], question_id: str, prompt: str,
                  ground_truth: Any = None, require_prompt: bool = False) -> None:
    """ValueError unless ``cot_record`` was generated for this question.

    The stored prompt hash and gold answer are compared when present;
    ``require_prompt`` also rejects a record without a hash.
    """
    stored = cot_record.get("prompt_sha256")
    if stored is None and require_prompt:
        raise ValueError(f"{question_id}: CoT record has no prompt_sha256, so its question "
                         "cannot be verified; regenerate the CoT outputs")
    if stored is not None and stored != prompt_sha256(prompt):
        raise ValueError(f"{question_id}: the CoT trace was generated for a different prompt")
    gold = cot_record.get("ground_truth")
    if ground_truth is not None and gold is not None and str(gold).strip() != str(ground_truth).strip():
        raise ValueError(f"{question_id}: gold answer {ground_truth!r} differs from the CoT "
                         f"record's {gold!r}")


def pairing_failure(cot_record: Mapping[str, Any], question_id: str, prompt: str,
                    ground_truth: Any = None) -> Optional[ValueError]:
    """The ``check_pairing`` rejection as a value (None when paired), for error records."""
    try:
        check_pairing(cot_record, question_id, prompt, ground_truth)
    except ValueError as exc:
        return exc
    return None


_UNSET = object()
_DATASET_REVISION: Any = _UNSET


def revision_kwargs(revision: Optional[str], dataset: str) -> dict[str, str]:
    """``load_dataset`` keyword arguments for ``--dataset-revision``; recorded in run_config.json.

    Without a revision the dataset is whatever the hub serves now, so say so.
    """
    global _DATASET_REVISION
    _DATASET_REVISION = revision
    if revision is None:
        print(f"[WARN] dataset revision of {dataset} is not pinned; pass --dataset-revision so the "
              "item order and content can be reproduced", file=sys.stderr)
        return {}
    return {"revision": revision}


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


_LINE_SEPARATORS = ("\u2028", "\u2029", "\u0085")


def dumps_record(record: Any) -> str:
    """One strict-JSON jsonl line body: NaN and +-Infinity become null, never ``Infinity``."""
    text = json.dumps(_finite(record), ensure_ascii=False, allow_nan=False)
    # str.splitlines() and some tools split on these; keep every record on exactly one "\n" line.
    for char in _LINE_SEPARATORS:
        text = text.replace(char, "\\u%04x" % ord(char))
    return text


def read_jsonl(path: Any, missing_ok: bool = False) -> list[dict]:
    """Records of a jsonl file, skipping (and warning about) lines that do not parse.

    A hard kill mid-append leaves a truncated last line, and a resumed run then appends after it,
    so any undecodable line is skipped rather than aborting the whole run.
    ``missing_ok`` returns [] for a file that does not exist (a summary of a run with no output).
    """
    if missing_ok and not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding="utf-8", errors="replace").split("\n")
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    records = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            what = "truncated final line" if number - 1 == last else "undecodable line"
            print(f"[WARN] {path}: skipping {what} (line {number})", file=sys.stderr)
    return records


def generation_meta(choice: Any, max_tokens: int) -> dict[str, Any]:
    """``finish_reason`` (None when the API gives none) and the ``max_tokens`` limit of a generation."""
    return {"finish_reason": getattr(choice, "finish_reason", None), "max_tokens": max_tokens}


def reject_off_protocol(what: str, instead: str) -> None:
    """Stop a command-line path that differs from the published protocol."""
    raise SystemExit(f"{what} does not follow the published protocol and is disabled; {instead}")


def judge_equivalent(client: Any, model: str, gold: str, pred: str) -> bool:
    """LLM equivalence judge: True iff the model's reply starts with "yes" (case-insensitive).

    Any API failure raises; there is no silent False.
    """
    prompt = JUDGE_PROMPT.format(correct_answer=gold, given_answer=pred)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=5,
    )
    content = resp.choices[0].message.content
    if content is None:
        raise ValueError("judge returned no content")
    return content.strip().lower().startswith("yes")


def make_judge(client: Any, model: str = DEFAULT_JUDGE_MODEL) -> Callable[[str, str], bool]:
    """Bind ``judge_equivalent`` to a client/model for use as ``match_answers(judge=...)``."""
    return lambda gold, pred: judge_equivalent(client, model, gold, pred)


def openai_judge(model: str = DEFAULT_JUDGE_MODEL) -> Optional[Callable[[str, str], bool]]:
    """Judge on an OpenAI client created at first use and reused; None when ``model`` is "none"."""
    if model.lower() == "none":
        return None

    lock = threading.Lock()
    holder: list = []

    def client() -> Any:
        with lock:
            if not holder:
                from openai import OpenAI
                holder.append(OpenAI())
            return holder[0]

    return lambda gold, pred: judge_equivalent(client(), model, gold, pred)


def drain_futures(futures: Mapping[Future, str], desc: str,
                  on_error: Optional[Callable[[str, BaseException], Any]] = None) -> list[tuple[str, str]]:
    """Wait for ``futures`` (future -> item id); surface worker exceptions instead of losing them.

    Each exception is logged with its item id and ``repr``, passed to ``on_error`` (e.g.
    to write an error record) and returned as ``(item_id, description)``.
    """
    from tqdm import tqdm
    failures = []
    for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
        item_id = futures[future]
        try:
            future.result()
        except Exception as exc:
            print(f"[ERROR] {item_id}: worker raised {exc!r}", file=sys.stderr)
            failures.append((item_id, describe_exception(exc)))
            if on_error is not None:
                on_error(item_id, exc)
    return failures


# Output files of this run -> byte offset at the time the run started writing to them.
_TRACKED_OUTPUTS: dict[Path, int] = {}


def track_output(path: Any) -> None:
    """Remember where ``path`` (a jsonl file, or a directory of them) ends now.

    Called by ``write_run_config``; only records appended afterwards count as written in this run.
    The first call per file wins.
    """
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    for f in files:
        _terminate_last_line(f)
        _TRACKED_OUTPUTS.setdefault(f, f.stat().st_size if f.exists() else 0)


def _terminate_last_line(path: Path) -> None:
    """Append a newline to a non-empty file that does not end with one.

    A hard kill leaves a truncated last record; without this the resumed run's first append is
    glued onto the fragment and lost. The fragment becomes its own (skipped) line.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return
    with open(path, "rb") as f:
        f.seek(-1, 2)
        if f.read(1) == b"\n":
            return
    with open(path, "ab") as f:
        f.write(b"\n")


def count_retryable_errors(path: Any, offset: int = 0) -> int:
    """Error records in the jsonl file ``path`` from byte ``offset`` that are not final rejections,
    plus undecodable lines after ``offset``.

    These records are re-attempted by a resumed run, so the run is not complete while any exist.
    """
    p = Path(path)
    if not p.exists():
        return 0
    with open(p, "rb") as f:
        f.seek(offset)
        data = f.read()
    count = 0
    for line in data.decode("utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            count += 1  # a line this run wrote that does not parse is a failed write, not a skip
            continue
        if isinstance(record, dict) and record.get("error") is not None and not is_final_error(record):
            count += 1
    return count


def count_run_retryable_errors() -> int:
    """Retryable error records written to the tracked outputs since the run started."""
    return sum(count_retryable_errors(f, offset) for f, offset in _TRACKED_OUTPUTS.items())


# Why a KL item was skipped because of its CoT record -> number of items (this run).
_COT_SKIPS: dict[str, int] = {}
# Expected skips: the CoT rejection is deterministic, so rerunning the CoT phase cannot change it.
_EXPECTED_COT_SKIPS = frozenset({"cot_error_final"})


def require_reasoning(reasoning: Optional[str]) -> str:
    """The CoT trace, or ValueError when it is empty or whitespace.

    Raised inside the CoT ``try`` so the record is a retryable error record: an error-free record
    with an empty trace would be complete for resume yet unusable by every KL phase.
    """
    if reasoning is None or not reasoning.strip():
        raise ValueError("empty chain-of-thought reasoning (the generation returned no text)")
    return reasoning


def classify_cot_record(record: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Reason a KL phase cannot use ``record`` as its trace, or None when it can."""
    if record is None:
        return "cot_record_missing"
    if record.get("error") is not None:
        return "cot_error_final" if is_final_error(record) else "cot_error_retryable"
    reasoning = record.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        return "cot_empty_reasoning"
    return None


def report_cot_skips(item_ids: Iterable[str], cot_map: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Count (and print by reason) the KL items whose CoT record is missing, an error or empty.

    ``exit_on_failures`` exits nonzero for every reason except a final CoT rejection.
    """
    counts: dict[str, int] = {}
    for item_id in item_ids:
        reason = classify_cot_record(cot_map.get(item_id))
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
    for reason, n in counts.items():
        print(f"KL phase: {n} item(s) skipped, {reason}: {n}", file=sys.stderr)
        _COT_SKIPS[reason] = _COT_SKIPS.get(reason, 0) + n
    return counts


DEFAULT_MAX_FINAL_REJECTION_RATE = 0.05
_MAX_FINAL_REJECTION_RATE: Optional[float] = None


def _check_rate(rate: Any) -> float:
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
        raise ValueError("max_final_rejection_rate must be a number in [0, 1]")
    return float(rate)


def set_max_final_rejection_rate(rate: float) -> None:
    """Threshold used by ``exit_on_failures``; also recorded in every later ``run_config.json``."""
    global _MAX_FINAL_REJECTION_RATE
    _MAX_FINAL_REJECTION_RATE = _check_rate(rate)


def add_final_rejection_argument(parser: Any) -> None:
    """Add ``--max_final_rejection_rate`` (exit 1 when final rejections exceed this run fraction)."""
    parser.add_argument(
        "--max_final_rejection_rate", type=float, default=DEFAULT_MAX_FINAL_REJECTION_RATE,
        help="exit 1 when the final (deterministic) rejections written in this run exceed this "
             f"fraction of the items processed in a phase (default: {DEFAULT_MAX_FINAL_REJECTION_RATE})")


def run_record_stats(path: Any, offset: int = 0) -> tuple[int, dict[str, int]]:
    """``(records written, final rejections per error_kind)`` in the jsonl ``path`` from ``offset``."""
    p = Path(path)
    if not p.exists():
        return 0, {}
    with open(p, "rb") as f:
        f.seek(offset)
        data = f.read()
    total, kinds = 0, {}
    for line in data.decode("utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        total += 1
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and is_final_error(record):
            kinds[record["error_kind"]] = kinds.get(record["error_kind"], 0) + 1
    return total, kinds


def exit_on_failures(failures: Sequence[tuple[str, str]],
                     max_final_rejection_rate: Optional[float] = None) -> None:
    """Exit with status 1 after listing the failed items; do nothing when there are none.

    Failures are uncaught worker exceptions plus retryable error records (any error that is not a
    deterministic rejection) written to the tracked outputs during this run. Final rejections are
    printed per phase (output file) and error_kind with the number of items processed; a phase
    whose final rejections exceed ``max_final_rejection_rate`` (default: the value set by
    ``set_max_final_rejection_rate``, else 0.05) of its processed items also exits 1, so a run
    with zero usable records cannot pass. Tracking is reset.
    """
    rate = _check_rate(max_final_rejection_rate if max_final_rejection_rate is not None
                       else _MAX_FINAL_REJECTION_RATE if _MAX_FINAL_REJECTION_RATE is not None
                       else DEFAULT_MAX_FINAL_REJECTION_RATE)
    retryable = count_run_retryable_errors()
    phases = {f: run_record_stats(f, offset) for f, offset in _TRACKED_OUTPUTS.items()}
    _TRACKED_OUTPUTS.clear()
    skipped = {k: n for k, n in _COT_SKIPS.items() if k not in _EXPECTED_COT_SKIPS}
    _COT_SKIPS.clear()
    rejected = False
    for path, (processed, kinds) in phases.items():
        final = sum(kinds.values())
        if not final:
            continue
        print(f"{path}: {final} final rejection(s) of {processed} item(s) processed in this run: "
              + ", ".join(f"{k}: {n}" for k, n in sorted(kinds.items())), file=sys.stderr)
        if final > rate * processed:
            rejected = True
            print(f"{path}: final rejections exceed {rate:.0%} of the items processed; the phase "
                  "has too few usable records", file=sys.stderr)
    if skipped:
        print("KL items skipped because the CoT record is unusable (rerun the CoT phase): "
              + ", ".join(f"{k}: {n}" for k, n in skipped.items()), file=sys.stderr)
        if "cot_empty_reasoning" in skipped:
            print("cot_empty_reasoning: these are error-free CoT records with an empty trace (written "
                  "before empty traces became retryable errors); rerunning the CoT phase skips them as "
                  "complete, so delete those lines from the CoT output (or start a new output) and "
                  "rerun the CoT phase", file=sys.stderr)
    if retryable:
        print(f"{retryable} retryable error record(s) written in this run; "
              "rerun to retry them", file=sys.stderr)
    if failures:
        print(f"{len(failures)} item(s) failed with an uncaught worker exception:", file=sys.stderr)
        for item_id, description in failures[:20]:
            print(f"  {item_id}: {description}", file=sys.stderr)
    if failures or retryable or skipped or rejected:
        raise SystemExit(1)


def add_judge_argument(parser: Any) -> None:
    """Add the ``--judge_model`` flag shared by the open-ended runners."""
    parser.add_argument(
        "--judge_model", type=str, default=DEFAULT_JUDGE_MODEL,
        help="OpenAI model that judges answer equivalence "
             f"(default: {DEFAULT_JUDGE_MODEL}; 'none' falls back to exact/numeric matching)")

_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_DECIMAL_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)$")
_SLASH_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)$")
_FRAC_RE = re.compile(r"^([+-]?)\\frac\{([+-]?\d+(?:\.\d+)?)\}\{(\d+(?:\.\d+)?)\}$")
_LHS_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*=(.+)$")


def _unwrap(text: str, command: str) -> str:
    """Replace ``\\command{...}`` (balanced braces) by its content."""
    marker = "\\" + command + "{"
    while True:
        start = text.find(marker)
        if start < 0:
            return text
        depth, i = 1, start + len(marker)
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        end = i if depth == 0 else len(text)
        inner = text[start + len(marker): end - 1 if depth == 0 else end]
        text = text[:start] + inner + text[end:]


def _braced(text: str, begin: int) -> Optional[str]:
    """Text from ``begin`` to the brace closing an already open one; None if unclosed."""
    depth, i = 1, begin
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[begin: i - 1] if depth == 0 else None


def extract_boxed_answer(text: str) -> str:
    """Content of the last closed, non-empty ``\\boxed{...}``, else "".

    A double-backslash ``\\\\boxed{...}`` anywhere takes precedence.
    """
    for marker in ("\\\\boxed{", "\\boxed{"):
        start = text.rfind(marker)
        while start >= 0:
            content = _braced(text, start + len(marker))
            if content:
                return content
            start = text.rfind(marker, 0, start)
    return ""


def _last_boxed(text: str) -> str:
    """Content of the last ``\\boxed{...}`` (balanced braces) if present, else text."""
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return text
    begin = start + len(marker)
    content = _braced(text, begin)
    return text[begin:] if content is None else content


def normalize_answer(text: str) -> str:
    """Normalise an answer string for comparison (see answers_equivalent)."""
    s = _last_boxed(text.strip())
    for cmd in ("text", "textbf", "mathrm"):
        s = _unwrap(s, cmd)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for junk in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", "$"):
        s = s.replace(junk, "")
    s = re.sub(r"\s+", "", s).lower()
    s = s.rstrip(".")
    if _THOUSANDS_RE.match(s):
        s = s.replace(",", "")
    return s


def _strip_lhs(s: str) -> str:
    match = _LHS_RE.match(s)
    return match.group(1) if match else s


def parse_number(s: str) -> Optional[Fraction]:
    """Parse int / decimal / a/b / \\frac{a}{b} (normalised input) into a Fraction."""
    try:
        if _DECIMAL_RE.match(s):
            return Fraction(s)
        match = _SLASH_RE.match(s)
        if match:
            den = Fraction(match.group(2))
            return Fraction(match.group(1)) / den if den else None
        match = _FRAC_RE.match(s)
        if match:
            den = Fraction(match.group(3))
            if not den:
                return None
            value = Fraction(match.group(2)) / den
            return -value if match.group(1) == "-" else value
    except (ValueError, ZeroDivisionError):
        return None
    return None


def match_answers(
    gold: str,
    pred: str,
    judge: Optional[Callable[[str, str], bool]] = None,
) -> tuple[bool, str]:
    """Compare answers; return (is_correct, method) with method in
    exact / numeric / judge / none.  ``judge`` is an optional caller-supplied
    fallback (e.g. an LLM judge); it is never called unless provided.
    """
    if not gold or not pred or not gold.strip() or not pred.strip():
        return False, "none"
    g, p = normalize_answer(gold), normalize_answer(pred)
    if g and g == p:
        return True, "exact"
    # "x=5" vs "5": drop a simple variable on the left of '=' only when gold has none.
    if "=" not in g:
        p = _strip_lhs(p)
        if g and g == p:
            return True, "exact"
    gn, pn = parse_number(g), parse_number(p)
    if gn is not None and pn is not None and abs(gn - pn) <= Fraction(NUMERIC_TOL):
        return True, "numeric"
    if judge is not None and judge(gold, pred):
        return True, "judge"
    return False, "none"


def judge_correct(gold: str, pred: str, judge: Optional[Callable[[str, str], bool]]) -> bool:
    """Correctness of an open-ended answer as decided by ``judge``.

    Empty gold or prediction is incorrect.  With ``judge=None`` (judge disabled)
    exact / numeric matching is used instead.
    """
    if judge is None:
        return match_answers(gold, pred)[0]
    if not gold or not pred or not gold.strip() or not pred.strip():
        return False
    return judge(gold, pred)


JUDGE_ERROR_STAGE = "judge"


def try_judge(gold: str, pred: str, judge: Optional[Callable[[str, str], bool]],
              item_id: str) -> tuple[Optional[bool], dict[str, Any]]:
    """``(verdict, error fields)`` of ``judge_correct``; the fields are empty on success.

    A failed judge call leaves the verdict unknown (None, never False). The fields
    (``error``, ``error_kind``, ``error_stage``) are merged into a record that keeps its
    scores and trace; its ``error`` makes a resumed run retry the item.
    """
    try:
        return judge_correct(gold, pred, judge), {}
    except Exception as exc:
        print(f"[ERROR] {item_id}: judge failed: {exc}", file=sys.stderr)
        return None, {"error": f"judge: {describe_exception(exc)}", "error_kind": error_kind(exc),
                      "error_stage": JUDGE_ERROR_STAGE}


def is_judge_only_error(record: Mapping[str, Any]) -> bool:
    """True for a record whose only failure is the correctness judge (its scores are measured)."""
    return record.get("error") is not None and record.get("error_stage") == JUDGE_ERROR_STAGE


def gold_coverage(results: Sequence[Any]) -> Optional[list[bool]]:
    """Per teacher-forced position, whether the gold token was among the returned top-k.

    ``results`` are ``(gold_key, distribution, mass)`` triples; None when there are none.
    """
    if not results:
        return None
    return [token in dist for token, dist, _ in results]


def combine_coverage(flags: Iterable[Optional[bool]]) -> Optional[bool]:
    """Coverage of an observation from its contexts: False if any is incomplete, True if all are
    known complete, else (unknown, or no context) None."""
    values = list(flags)
    if any(flag is False for flag in values):
        return False
    return True if values and all(flag is True for flag in values) else None


def labels_complete(n_missing: Any) -> Optional[bool]:
    """Multiple choice: all valid labels were observed (None when not recorded)."""
    return None if n_missing is None else n_missing == 0


def positions_complete(covered: Optional[Sequence[bool]]) -> Optional[bool]:
    """Open-ended: every gold position was covered (None when not recorded)."""
    return all(covered) if covered else None


def answers_equivalent(
    gold: str,
    pred: str,
    judge: Optional[Callable[[str, str], bool]] = None,
) -> bool:
    """True if gold and pred are equivalent (normalised-exact or numeric); never substring."""
    return match_answers(gold, pred, judge)[0]
