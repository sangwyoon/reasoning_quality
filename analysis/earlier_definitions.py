"""The "Earlier" metric definitions used by ``analysis/current_vs_earlier.py``.

These are the definitions of the runners at commit d767d2c (``run_kl_mask10_gpqa.py`` for
multiple choice, ``run_math_test.py`` for open-ended answers):

* Multiple choice. Distribution over the letters (default A-D): each returned token is
  stripped and a trailing ``.`` removed; a letter takes the largest probability among its
  matching tokens; the letters are renormalized over the observed letters only (unobserved
  letters get 0); no observed letter gives the uniform distribution.
  NLL = -log(max(p_gold, 1e-10)). JS sums over the letters, each probability floored at 1e-10
  (the floored values are not renormalized).
* Open-ended. Per gold position, NLL = -log p if the gold token was returned, otherwise
  -log(max(max(1e-10, 1 - mass) / max(1, V - k), 1e-30)), where k is the number of returned
  tokens. JS sums over the union of the two returned top-k sets only; a token missing from one
  side gets ``max(1e-10, 1 - mass) / max(1, V - k)`` of that side; vocabulary outside the union
  contributes nothing. Scores are averaged over gold positions.
* Correctness. Lower-cased substring match ``gold.strip().lower() in answer.lower()``
  (``substring_correct``); other runners of that commit used a judge, whose label is taken as
  stored.

The ``Current`` definitions are those of ``measures.py`` (completed top-k distribution,
no floors, JS including the residual vocabulary).
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

FLOOR = 1e-10
OPEN_NLL_FLOOR = 1e-30
LETTERS = ('A', 'B', 'C', 'D')


def _pairs(top_logprobs: Iterable[Any]) -> list[tuple[str, float]]:
    out = []
    for entry in top_logprobs:
        if isinstance(entry, Mapping):
            out.append((entry['token'], float(entry['logprob'])))
        elif isinstance(entry, (tuple, list)):
            out.append((entry[0], float(entry[1])))
        else:
            out.append((entry.token, float(entry.logprob)))
    return out


def choice_distribution(top_logprobs: Iterable[Any], labels: Sequence[str] = LETTERS) -> dict:
    probs = {label: 0.0 for label in labels}
    for token, logprob in _pairs(top_logprobs):
        label = token.strip().rstrip('.')
        if label in probs:
            probs[label] = max(probs[label], math.exp(logprob))
    total = sum(probs.values())
    if total > 0:
        return {k: v / total for k, v in probs.items()}
    return {k: 1 / len(probs) for k in probs}


def choice_nll(dist: Mapping[str, float], gold: str) -> float:
    return -math.log(max(dist.get(gold, FLOOR), FLOOR))


def choice_js(dist_p: Mapping[str, float], dist_q: Mapping[str, float],
              labels: Sequence[str] = LETTERS) -> float:
    js = 0.0
    for label in labels:
        pv = max(dist_p.get(label, FLOOR), FLOOR)
        qv = max(dist_q.get(label, FLOOR), FLOOR)
        mv = 0.5 * (pv + qv)
        js += 0.5 * pv * math.log(pv / mv) + 0.5 * qv * math.log(qv / mv)
    return max(js, 0.0)


def _fill(dist: Mapping[str, float], mass: float, vocab_size: int) -> float:
    return max(FLOOR, 1.0 - mass) / max(1, vocab_size - len(dist))


def open_nll(gold_token: str, dist: Mapping[str, float], mass: float, vocab_size: int) -> float:
    if gold_token in dist and dist[gold_token] > 0:
        return -math.log(dist[gold_token])
    return -math.log(max(_fill(dist, mass, vocab_size), OPEN_NLL_FLOOR))


def open_js(dist_p: Mapping[str, float], mass_p: float, dist_q: Mapping[str, float],
            mass_q: float, vocab_size: int) -> float:
    p_def, q_def = _fill(dist_p, mass_p, vocab_size), _fill(dist_q, mass_q, vocab_size)
    kl_pm = kl_qm = 0.0
    for token in set(dist_p) | set(dist_q):
        pv, qv = dist_p.get(token, p_def), dist_q.get(token, q_def)
        mv = 0.5 * (pv + qv)
        if pv > 0 and mv > 0:
            kl_pm += pv * math.log(pv / mv)
        if qv > 0 and mv > 0:
            kl_qm += qv * math.log(qv / mv)
    return max(0.5 * kl_pm + 0.5 * kl_qm, 0.0)


def substring_correct(gold: str, answer: str) -> bool:
    return bool(gold) and gold.strip().lower() in (answer or '').lower()


def _positions(measurement: Mapping[str, Any]) -> list:
    if not measurement or 'positions' not in measurement:
        raise ValueError('earlier definitions need the raw top-k of every gold position; '
                         'multiple-choice records store only the completed label distribution')
    return measurement['positions']


def _mean_nll(measurement, vocab_size) -> float:
    positions = _positions(measurement)
    return sum(open_nll(p['gold_token'], p['distribution'], p['mass'], vocab_size)
               for p in positions) / len(positions)


def _mean_js(left, right, vocab_size) -> float:
    a, b = _positions(left), _positions(right)
    if [p['gold_token'] for p in a] != [p['gold_token'] for p in b]:
        raise ValueError('teacher-forced gold prefixes do not match')
    return sum(open_js(p['distribution'], p['mass'], q['distribution'], q['mass'], vocab_size)
               for p, q in zip(a, b)) / len(a)


def open_ended_record(record: Mapping[str, Any]) -> dict:
    """Earlier necessity/robustness of one open-ended ``run_paper_evaluation`` record, from the
    stored per-position top-k (direct, intact and mask probes)."""
    vocab = record.get('vocab_size')
    _positions(record.get('intact'))
    if not isinstance(vocab, int) or vocab < 1:
        raise ValueError('record lacks a positive integer vocab_size')
    probes = [p['measurement'] for p in record.get('probes') or []]
    if not probes:
        raise ValueError('record has no mask probes')
    intact = record['intact']
    return {'necessity': _mean_nll(record['direct'], vocab) - _mean_nll(intact, vocab),
            'robustness': -sum(_mean_js(intact, p, vocab) for p in probes) / len(probes)}


def choice_record(direct_top: Iterable[Any], intact_top: Iterable[Any],
                  probe_tops: Sequence[Iterable[Any]], gold: str,
                  labels: Sequence[str] = LETTERS) -> dict:
    """Earlier necessity/robustness of one multiple-choice item from raw returned top-k lists."""
    if not probe_tops:
        raise ValueError('at least one mask probe is required')
    direct = choice_distribution(direct_top, labels)
    intact = choice_distribution(intact_top, labels)
    probes = [choice_distribution(t, labels) for t in probe_tops]
    return {'necessity': choice_nll(direct, gold) - choice_nll(intact, gold),
            'robustness': -sum(choice_js(intact, p, labels) for p in probes) / len(probes)}
