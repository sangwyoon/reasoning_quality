"""Deterministic per-benchmark question sample (default 100 questions, seed 0, >= 5 per subtask).

The subtask field must be named explicitly (``--subtask-field``), for example the MMLU
``subject``, the MMLU-Pro ``category``, the MATH ``type`` or the Omni-MATH ``domain``. Every row
needs a nonempty value; there is no fallback subtask.

Algorithm (``ALGORITHM``). Every draw is a ranking by
``sha256(json([seed, benchmark, purpose, value]))``, so the sample depends only on the set of
rows, not on file order, Python version or a random-number generator:

1. Subtasks with fewer than ``min_per_subtask`` questions are excluded.
2. The remaining subtasks are ranked by hash (purpose ``subtask``); the first
   ``floor(n / min_per_subtask)`` are included (all of them when there are fewer).
3. In each included subtask the questions are ranked by hash of their ID (purpose
   ``question``) and the first ``min_per_subtask`` are taken.
4. The other ``n - included * min_per_subtask`` slots are filled with the best-ranked remaining
   questions of the included subtasks (same question ranking), pooled across subtasks.

The included subtasks therefore each have at least ``min_per_subtask`` questions; questions of
excluded subtasks are never sampled. Fewer than ``n`` questions in the included subtasks is an
error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_N = 100
DEFAULT_SEED = 0
DEFAULT_MIN_PER_SUBTASK = 5
ALGORITHM = ('exclude subtasks with < min questions; include the first floor(n/min) subtasks by '
             'sha256 rank; take the min best-ranked questions per included subtask; fill the rest '
             'with the best-ranked remaining questions of the included subtasks')


def _rank(seed: int, benchmark: str, purpose: str, value: str) -> str:
    payload = json.dumps([seed, benchmark, purpose, value], ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def sample(rows: Sequence[Mapping[str, Any]], *, benchmark: str, id_field: str, subtask_field: str,
           n: int = DEFAULT_N, seed: int = DEFAULT_SEED,
           min_per_subtask: int = DEFAULT_MIN_PER_SUBTASK) -> dict:
    if n < 1 or min_per_subtask < 1:
        raise ValueError('n and min_per_subtask must be positive')
    groups, seen = defaultdict(list), set()
    for index, row in enumerate(rows):
        if id_field not in row or row[id_field] is None or not str(row[id_field]).strip():
            raise ValueError(f'row {index} lacks the question ID field {id_field!r}')
        if subtask_field not in row or row[subtask_field] is None or not str(row[subtask_field]).strip():
            raise ValueError(f'row {index} lacks a nonempty subtask field {subtask_field!r}')
        qid = str(row[id_field])
        if qid in seen:
            raise ValueError(f'duplicate question ID {qid!r}')
        seen.add(qid)
        groups[str(row[subtask_field])].append(qid)
    small = sorted(s for s, q in groups.items() if len(q) < min_per_subtask)
    eligible = sorted((s for s in groups if s not in small), key=lambda s: _rank(seed, benchmark, 'subtask', s))
    included = eligible[:n // min_per_subtask]
    not_drawn = sorted(eligible[n // min_per_subtask:])

    def ranked(qids):
        return sorted(qids, key=lambda q: _rank(seed, benchmark, 'question', q))

    selected, rest = [], []
    for subtask in included:
        order = ranked(groups[subtask])
        selected += [(q, subtask) for q in order[:min_per_subtask]]
        rest += [(q, subtask) for q in order[min_per_subtask:]]
    remaining = n - len(selected)
    if len(rest) < remaining:
        raise ValueError(f'fewer than {n} questions in the included subtasks')
    selected += sorted(rest, key=lambda e: _rank(seed, benchmark, 'question', e[0]))[:remaining]
    selected.sort(key=lambda e: (e[1], _rank(seed, benchmark, 'question', e[0])))
    return {'benchmark': benchmark, 'n': n, 'seed': seed, 'min_per_subtask': min_per_subtask,
            'id_field': id_field, 'subtask_field': subtask_field, 'algorithm': ALGORITHM,
            'n_rows': len(seen), 'included_subtasks': sorted(included),
            'excluded_subtasks': {'fewer_than_minimum': small, 'not_drawn': not_drawn},
            'selected': [{'question_id': q, 'subtask': s} for q, s in selected]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True, help='benchmark rows as JSONL')
    p.add_argument('--benchmark', required=True)
    p.add_argument('--id-field', required=True)
    p.add_argument('--subtask-field', required=True)
    p.add_argument('--n', type=int, default=DEFAULT_N)
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    p.add_argument('--min-per-subtask', type=int, default=DEFAULT_MIN_PER_SUBTASK)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    lines = Path(a.rows).read_text(encoding='utf-8').split('\n')
    rows = [json.loads(line) for line in lines if line.strip()]
    try:
        result = sample(rows, benchmark=a.benchmark, id_field=a.id_field, subtask_field=a.subtask_field,
                        n=a.n, seed=a.seed, min_per_subtask=a.min_per_subtask)
    except ValueError as exc:
        p.error(str(exc))
    Path(a.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
