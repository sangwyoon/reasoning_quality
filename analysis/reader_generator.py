"""Paired reader/generator differences with question-bootstrap intervals.

Input: ``run_reader_generator.py`` records (any number of files). A cell is one
(family, benchmark, reader_role, generator_role). Four comparisons are reported, each a
per-question difference ``middle/middle cell - other cell`` of necessity and robustness:

* fixed trace (middle generator), middle - small reader; middle - large reader;
* fixed reader (middle reader), middle - small generator; middle - large generator.

Fixed-trace pairs must hold identical intact and masked traces (``trace_sha256`` and
``probe_trace_sha256``); the analysis refuses them otherwise.

Aggregation: the mean difference of the questions present in both cells of one
(family, benchmark) is averaged with equal weight over the benchmarks of each family, then
with equal weight over families. Interval: percentile 95% interval of a question bootstrap.
In each replicate the question IDs of each benchmark (the union over families and cells) are
resampled with replacement once and shared by all families and comparisons; a cell's
replicate mean weights its paired questions by their bootstrap counts. A replicate in which a
cell receives no paired question is dropped and counted (``n_boot_dropped``).

Records with an ``error`` or a non-finite necessity/robustness are excluded and counted;
two usable records for one cell and question are refused.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import measures
from analysis.jsonutil import dumps_strict, read_jsonl_counted

MIDDLE = 'middle'
OUTCOMES = ('necessity', 'robustness')
COMPARISONS = {
    'fixed_trace_middle_minus_small_reader': (('middle', 'middle'), ('small', 'middle')),
    'fixed_trace_middle_minus_large_reader': (('middle', 'middle'), ('large', 'middle')),
    'fixed_reader_middle_minus_small_generator': (('middle', 'middle'), ('middle', 'small')),
    'fixed_reader_middle_minus_large_generator': (('middle', 'middle'), ('middle', 'large')),
}
WEIGHTING = ('equal weight over benchmarks within family, then equal weight over families; '
             'within a (family, benchmark) the mean over paired questions')


def _usable(record) -> bool:
    if record.get('error') is not None:
        return False
    return all(isinstance(record.get(k), (int, float)) and math.isfinite(record[k]) for k in OUTCOMES)


def index_records(records):
    """{(family, benchmark): {(reader_role, generator_role): {question_id: record}}}, excluded count."""
    cells = defaultdict(lambda: defaultdict(dict))
    excluded = 0
    role_models = {}
    for record in records:
        if not _usable(record):
            excluded += 1
            continue
        for side in ('reader', 'generator'):
            role_key = (str(record['family']), record[f'{side}_role'])
            model = role_models.setdefault(role_key, record[f'{side}_model'])
            if model != record[f'{side}_model']:
                raise ValueError(f'{role_key} is assigned to two checkpoints: {model!r} and '
                                 f"{record[f'{side}_model']!r}")
        key = (str(record['family']), str(record['benchmark']))
        roles = (record['reader_role'], record['generator_role'])
        qid = str(record['question_id'])
        if qid in cells[key][roles]:
            raise ValueError(f'duplicate usable record for {key} {roles} question {qid}')
        cells[key][roles][qid] = record
    usable = [r for by_roles in cells.values() for by_q in by_roles.values() for r in by_q.values()]
    measures.require_single_mask_unit((measures.mask_unit_of(r) for r in usable), 'reader/generator records')
    by_generator = defaultdict(set)
    for r in usable:
        by_generator[str(r['generator_model'])].add(r.get('mask_tokenizer'))
    mixed = {g: sorted(map(str, t)) for g, t in by_generator.items() if len(t) > 1}
    if mixed:
        raise ValueError(f'readers of one generator were masked with different tokenizers: {mixed}')
    return cells, excluded


def _pairs(cells, name):
    """{(family, benchmark): (question_ids, differences[n, 2])} for one comparison."""
    first, second = COMPARISONS[name]
    fixed_trace = name.startswith('fixed_trace')
    out = {}
    for key, by_roles in sorted(cells.items()):
        a, b = by_roles.get(first, {}), by_roles.get(second, {})
        qids = sorted(set(a) & set(b))
        if not qids:
            continue
        for q in qids:
            if fixed_trace and (a[q].get('trace_sha256') != b[q].get('trace_sha256')
                                or a[q].get('probe_trace_sha256') != b[q].get('probe_trace_sha256')):
                raise ValueError(f'{name}: readers of {key} question {q} did not receive identical '
                                 'intact and masked traces')
        diffs = np.array([[a[q][o] - b[q][o] for o in OUTCOMES] for q in qids], dtype=float)
        out[key] = (qids, diffs)
    return out


def _aggregate(cell_means):
    """Equal-weight mean over benchmarks within family, then over families."""
    by_family = defaultdict(list)
    for (family, _), value in cell_means.items():
        by_family[family].append(value)
    return np.mean([np.mean(v, axis=0) for v in by_family.values()], axis=0)


def analyze(records, *, n_boot: int, seed: int) -> dict:
    if n_boot < 1:
        raise ValueError('n_boot must be positive')
    cells, excluded = index_records(records)
    pairs = {name: _pairs(cells, name) for name in COMPARISONS}
    universe = defaultdict(set)
    for by_cell in pairs.values():
        for (_, benchmark), (qids, _) in by_cell.items():
            universe[benchmark].update(qids)
    universe = {b: sorted(q) for b, q in sorted(universe.items())}
    position = {b: {q: i for i, q in enumerate(qs)} for b, qs in universe.items()}
    rng = np.random.default_rng(seed)
    replicates = {name: [] for name in COMPARISONS}
    dropped = 0
    for _ in range(n_boot):
        counts = {b: np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs))
                  for b, qs in universe.items()}
        values, ok = {}, True
        for name, by_cell in pairs.items():
            if not by_cell:
                continue
            means = {}
            for key, (qids, diffs) in by_cell.items():
                weights = counts[key[1]][[position[key[1]][q] for q in qids]]
                if weights.sum() == 0:
                    ok = False
                    break
                means[key] = weights @ diffs / weights.sum()
            if not ok:
                break
            values[name] = _aggregate(means)
        if not ok:
            dropped += 1
            continue
        for name, value in values.items():
            replicates[name].append(value)
    rows = []
    for name, by_cell in pairs.items():
        row = {'comparison': name, 'n_cells': len(by_cell),
               'cells': [{'family': f, 'benchmark': b, 'n_questions': len(q),
                          **{o: float(d[:, i].mean()) for i, o in enumerate(OUTCOMES)}}
                         for (f, b), (q, d) in by_cell.items()]}
        if not by_cell:
            row.update({o: {'estimate': None, 'ci95': None} for o in OUTCOMES})
        else:
            estimate = _aggregate({k: d.mean(axis=0) for k, (_, d) in by_cell.items()})
            reps = np.array(replicates[name])
            for i, o in enumerate(OUTCOMES):
                ci = ([float(np.percentile(reps[:, i], 2.5)), float(np.percentile(reps[:, i], 97.5))]
                      if len(reps) else None)
                row[o] = {'estimate': float(estimate[i]), 'ci95': ci}
        rows.append(row)
    return {'comparisons': rows, 'weighting': WEIGHTING, 'difference': 'middle/middle cell minus other cell',
            'outcome_units': 'necessity in nats; robustness = -mean JS in nats (raw, not normalized)',
            'bootstrap': {'n_boot': n_boot, 'seed': seed, 'n_boot_dropped': dropped,
                          'resampling_unit': 'question ID within benchmark, shared across families',
                          'interval': 'percentile 2.5/97.5'},
            'n_excluded_error_records': excluded}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('records', nargs='+')
    p.add_argument('--n-boot', required=True, type=int)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    records = []
    for path in a.records:
        rows, skipped = read_jsonl_counted(Path(path))
        if skipped:
            p.error(f'{path}: {skipped} undecodable line(s)')
        records.extend(rows)
    report = analyze(records, n_boot=a.n_boot, seed=a.seed)
    Path(a.out).write_text(dumps_strict(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
