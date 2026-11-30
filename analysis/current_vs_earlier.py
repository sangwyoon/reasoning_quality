"""Compare paired item records scored under the Current and the Earlier definitions.

Inputs are item-level JSONL records with ``model, family, scale_b, benchmark, subtask,
question_id, necessity, robustness`` and a correctness label (``--correct-field``, default
``correct_intact``); ``trace_sha256`` is compared when both sides carry it. Records are paired
on (model, benchmark, question_id); family, scale_b and subtask must agree. Records with an
``error`` are not paired. Unpaired usable records are an error unless ``--allow-unpaired``.
``analysis/earlier_definitions.py`` holds the Earlier definitions and converters.

Outputs (JSON):

* ``coefficients``: per family and per record set, the quadratic coefficient ``beta2`` on log
  scale of the subtask-mean mixed model of ``analysis.inference`` (``subtask_means`` with
  ``--min-valid`` questions per cell, then ``mixed_fit``) for necessity and robustness.
* ``mean_absolute_difference`` and ``correctness_label_agreement``: the comparison target is
  stated in ``difference_target``. Without ``--reference`` it is ``current_vs_earlier`` (one
  column: |current - earlier|, and the share of equal labels). With ``--reference FILE
  --reference-label NAME`` both sets are compared with that reference
  (``current_vs_reference`` and ``earlier_vs_reference``); the reference is paired the same way.
* ``examples``: for each ``--example`` JSON file, NLL and JS of one example under both
  definitions (see ``example_metrics``).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

import measures
from analysis import earlier_definitions as earlier
from analysis.jsonutil import dumps_strict, read_jsonl_counted

KEY = ('model', 'benchmark', 'question_id')
IDENTITY = ('family', 'scale_b', 'subtask')
OUTCOMES = ('necessity', 'robustness')
DEFAULT_CORRECT_FIELD = 'correct_intact'
DEFAULT_MIN_VALID = 5


def _key(record) -> tuple:
    return tuple(str(record[k]) for k in KEY)


def _index(records, name):
    out = {}
    for record in records:
        if record.get('error') is not None:
            continue
        missing = [k for k in (*KEY, *IDENTITY, *OUTCOMES) if record.get(k) is None]
        if missing:
            raise ValueError(f'{name} record {record.get("question_id")!r} lacks {missing}')
        key = _key(record)
        if key in out:
            raise ValueError(f'{name}: duplicate usable record {key}')
        out[key] = record
    return out


def pair(left, right, names, *, allow_unpaired=False):
    a, b = _index(left, names[0]), _index(right, names[1])
    keys = sorted(set(a) & set(b))
    unpaired = {f'{names[0]}_only': len(set(a) - set(b)), f'{names[1]}_only': len(set(b) - set(a))}
    if any(unpaired.values()) and not allow_unpaired:
        raise ValueError(f'unpaired records {unpaired}; pass allow_unpaired to report them')
    for key in keys:
        for field in IDENTITY:
            if str(a[key][field]) != str(b[key][field]):
                raise ValueError(f'{key}: {field} differs between {names[0]} and {names[1]}')
        ta, tb = a[key].get('trace_sha256'), b[key].get('trace_sha256')
        if ta is not None and tb is not None and ta != tb:
            raise ValueError(f'{key}: trace differs between {names[0]} and {names[1]}')
    return [(a[k], b[k]) for k in keys], unpaired


def _differences(pairs, correct_field):
    out = {o: sum(abs(float(x[o]) - float(y[o])) for x, y in pairs) / len(pairs) for o in OUTCOMES}
    labelled = [(x.get(correct_field), y.get(correct_field)) for x, y in pairs]
    labelled = [(bool(u), bool(v)) for u, v in labelled if u is not None and v is not None]
    agreement = sum(u == v for u, v in labelled) / len(labelled) if labelled else None
    return out, agreement, len(labelled)


def family_coefficients(records, min_valid=DEFAULT_MIN_VALID) -> dict:
    from analysis.inference import mixed_fit, subtask_means
    frame = pd.DataFrame([{k: r[k] for k in ('family', 'benchmark', 'subtask', 'question_id', 'scale_b', *OUTCOMES)}
                          for r in records])
    frame['scale_b'] = frame['scale_b'].astype(float)
    out = {}
    for family, part in frame.groupby('family', sort=True):
        out[family] = {}
        for outcome in OUTCOMES:
            try:
                fit = mixed_fit(subtask_means(part, outcome, min_valid), outcome)
            except ValueError as exc:
                fit = {'error': str(exc)}
            out[family][outcome] = ({'error': fit['error']} if 'error' in fit else
                                    {'beta2': fit['beta2'], 'se_beta2': fit['se_beta2'],
                                     'specification': fit['specification'], 'n_cells': fit['n_cells']})
    return out


def _choice_side(example, key):
    tops = [SimpleNamespace(token=t, logprob=float(lp)) for t, lp in example[key]]
    current, _ = measures.choice_distribution(tops, example['labels'], int(example['vocab_size']))
    return current, earlier.choice_distribution(tops, example['labels'])


def _open_side(side):
    dist = {str(k): float(v) for k, v in side['distribution'].items()}
    return dist, float(side.get('mass', math.fsum(dist.values())))


def example_metrics(example: Mapping[str, Any]) -> dict:
    """NLL of the gold answer under the reference context and JS(reference, perturbed).

    ``kind: choice``: ``labels``, ``gold``, ``vocab_size``, ``reference_top_logprobs`` and
    ``perturbed_top_logprobs`` as ``[token, logprob]`` lists. ``kind: open`` (one position):
    ``gold_token``, ``vocab_size``, ``reference`` and ``perturbed`` with ``distribution``
    (token -> probability) and optional ``mass`` (default: the sum of the distribution).
    """
    vocab = int(example['vocab_size'])
    if example.get('kind') == 'choice':
        cur_ref, old_ref = _choice_side(example, 'reference_top_logprobs')
        cur_per, old_per = _choice_side(example, 'perturbed_top_logprobs')
        gold, labels = example['gold'], example['labels']
        current = {'nll_reference': -math.log(cur_ref[gold]) if cur_ref[gold] > 0 else None,
                   'js': measures.js_choice(cur_ref, cur_per, labels),
                   'distribution_reference': cur_ref, 'distribution_perturbed': cur_per}
        old = {'nll_reference': earlier.choice_nll(old_ref, gold),
               'js': earlier.choice_js(old_ref, old_per, labels),
               'distribution_reference': old_ref, 'distribution_perturbed': old_per}
        return {'kind': 'choice', 'current': current, 'earlier': old}
    if example.get('kind') == 'open':
        (dp, mp), (dq, mq) = _open_side(example['reference']), _open_side(example['perturbed'])
        token = str(example['gold_token'])
        p_gold = measures.completed_token_prob(dp, mp, token, vocab)
        current = {'nll_reference': -math.log(p_gold) if p_gold > 0 else None,
                   'js': measures.js_open_ended(dp, mp, dq, mq, vocab)}
        old = {'nll_reference': earlier.open_nll(token, dp, mp, vocab),
               'js': earlier.open_js(dp, mp, dq, mq, vocab)}
        return {'kind': 'open', 'current': current, 'earlier': old}
    raise ValueError("example kind must be 'choice' or 'open'")


def compare(current: Sequence[Mapping], earlier_records: Sequence[Mapping], *,
            reference: Optional[Sequence[Mapping]] = None, reference_label: Optional[str] = None,
            correct_field: str = DEFAULT_CORRECT_FIELD, min_valid: int = DEFAULT_MIN_VALID,
            allow_unpaired: bool = False, examples: Sequence[Mapping] = ()) -> dict:
    pairs, unpaired = pair(current, earlier_records, ('current', 'earlier'), allow_unpaired=allow_unpaired)
    if not pairs:
        raise ValueError('no paired records')
    paired_current = [c for c, _ in pairs]
    paired_earlier = [e for _, e in pairs]
    coefficients = {}
    for name, rows in (('current', paired_current), ('earlier', paired_earlier)):
        for family, fit in family_coefficients(rows, min_valid).items():
            coefficients.setdefault(family, {})[name] = fit
    report = {'n_paired': len(pairs), 'unpaired': unpaired, 'pairing_key': list(KEY),
              'correct_field': correct_field, 'coefficient_model': 'analysis.inference mixed_fit beta2 '
              f'on subtask means (min_valid={min_valid})', 'coefficients': coefficients,
              'mean_absolute_difference': {}, 'correctness_label_agreement': {},
              'n_correctness_labels': {}}
    if reference is None:
        if reference_label is not None:
            raise ValueError('reference_label given without reference records')
        targets = {'current_vs_earlier': pairs}
        report['difference_target'] = 'current_vs_earlier'
    else:
        if not reference_label:
            raise ValueError('a reference requires a nonempty reference_label naming its source')
        report['difference_target'] = f'reference:{reference_label}'
        targets = {}
        for name, rows in (('current', paired_current), ('earlier', paired_earlier)):
            ref_pairs, ref_unpaired = pair(rows, reference, (name, 'reference'), allow_unpaired=allow_unpaired)
            targets[f'{name}_vs_reference'] = ref_pairs
            report['unpaired'][f'{name}_vs_reference'] = ref_unpaired
            for family, fit in family_coefficients([r for _, r in ref_pairs], min_valid).items():
                coefficients.setdefault(family, {}).setdefault('reference', fit)
    for name, target_pairs in targets.items():
        diff, agreement, n_labels = _differences(target_pairs, correct_field)
        report['mean_absolute_difference'][name] = diff
        report['correctness_label_agreement'][name] = agreement
        report['n_correctness_labels'][name] = n_labels
    report['examples'] = [example_metrics(e) for e in examples]
    return report


def _read(path, parser):
    rows, skipped = read_jsonl_counted(Path(path))
    if skipped:
        parser.error(f'{path}: {skipped} undecodable line(s)')
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--current', required=True)
    p.add_argument('--earlier', required=True)
    p.add_argument('--reference')
    p.add_argument('--reference-label')
    p.add_argument('--correct-field', default=DEFAULT_CORRECT_FIELD)
    p.add_argument('--min-valid', type=int, default=DEFAULT_MIN_VALID)
    p.add_argument('--allow-unpaired', action='store_true')
    p.add_argument('--example', action='append', default=[], help='example JSON file (repeatable)')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if (a.reference is None) != (a.reference_label is None):
        p.error('--reference and --reference-label go together')
    try:
        report = compare(_read(a.current, p), _read(a.earlier, p),
                         reference=_read(a.reference, p) if a.reference else None,
                         reference_label=a.reference_label, correct_field=a.correct_field,
                         min_valid=a.min_valid, allow_unpaired=a.allow_unpaired,
                         examples=[json.loads(Path(e).read_text()) for e in a.example])
    except ValueError as exc:
        p.error(str(exc))
    Path(a.out).write_text(dumps_strict(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
