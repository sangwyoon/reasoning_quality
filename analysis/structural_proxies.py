"""Appendix C descriptive proxies from canonical evaluation records.

ell_KL = mean KL(P^S || P^0), sigma_prob = question-only gold probability
(geometric mean token probability for open answers), r_acc = accuracy with
trace minus direct accuracy, u_JS = 1 - mean masking JS / ln(2).

Each benchmark first averages model/item observations. Pooled checkpoint
summaries weight benchmark means equally. These descriptive proxies do not
identify structural mixture parameters; no b/d fitting, smoothing, derivative
or single-crossing claim is produced. The 10% masking rate must be recorded
inline or in the referenced run configuration, never inferred from filenames.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import measures
from analysis.paper_diagnostics import event_pair, valid_records
from analysis.jsonutil import dumps_strict, read_jsonl_counted

PROXIES = ('ell_KL', 'sigma_prob', 'r_acc', 'u_JS')


def _mask_ratio(record):
    inline = record.get('mask_ratio')
    saved = None
    if record.get('run_config'):
        path = Path(record['run_config'])
        if path.exists():
            saved = json.loads(path.read_text()).get('mask_ratio')
    if inline is not None and saved is not None and inline != saved:
        raise ValueError('record and run configuration disagree on masking rate')
    ratio = inline if inline is not None else saved
    if ratio is None:
        raise ValueError('10% masking must be documented by mask_ratio or an accessible run_config')
    if not math.isclose(float(ratio), .1, abs_tol=1e-12, rel_tol=0):
        raise ValueError('Appendix C u_JS requires 10% token-masking probes')
    return float(ratio)


def _correct(record, condition, top_field):
    value = record[condition].get('correct', record.get(top_field))
    if value is None and 'generation' in (record.get('step_errors') or {}):
        if record.get(top_field) is not None:
            raise ValueError('nested and top-level correctness verdicts disagree')
        return None
    if not isinstance(value, (bool, int)) or value not in (0, 1):
        raise ValueError(f'{condition} correctness must be a recorded binary verdict')
    if top_field in record and record[top_field] != value:
        raise ValueError('nested and top-level correctness verdicts disagree')
    return int(value)


def _kl_choice(p, q):
    if set(p) != set(q):
        raise ValueError('intact and direct choice supports must match')
    measures.js_choice(p, q)  # Validate normalized, nonnegative distributions.
    terms = []
    for label, probability in p.items():
        if not probability:
            continue
        if q[label] == 0:
            return math.inf
        terms.append(probability*(math.log(probability)-math.log(q[label])))
    return max(0.0, math.fsum(terms))


def item_proxies(record):
    ratio = _mask_ratio(record)
    scale = float(record['scale_b'])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('positive finite scale_b required')
    intact, direct = record['intact'], record['direct']
    if 'distribution' in intact:
        p, q = intact['distribution'], direct['distribution']
        kl = _kl_choice(p, q)
        if record['ground_truth'] not in q:
            raise ValueError('gold choice missing from direct support')
        sigma = q[record['ground_truth']]
        if sigma <= 0:
            raise ValueError('canonical necessity requires positive direct gold probability')
        direct_nll = -math.log(sigma)
        scope = 'multiple_choice_answer_distribution'
    else:
        left, right = intact['positions'], direct['positions']
        if not left or [p['gold_token'] for p in left] != [q['gold_token'] for q in right]:
            raise ValueError('intact and direct gold-prefix positions must match and be nonempty')
        vocab = record['vocab_size']
        kl = math.fsum(measures.kl_open_ended(p['distribution'], p['mass'],
                       q['distribution'], q['mass'], vocab) for p, q in zip(left, right))/len(left)
        direct_nll = math.fsum(measures.gold_token_nll(q['gold_token'], q['distribution'],
                                      q['mass'], vocab) for q in right)/len(right)
        sigma = math.exp(-direct_nll)
        scope = 'mean_gold_prefix_token_distribution'
    if 'gold_nll' in direct and not math.isclose(direct['gold_nll'], direct_nll, abs_tol=1e-9, rel_tol=1e-7):
        raise ValueError('stored direct NLL differs from the probability records')
    probes = record.get('probes', [])
    if not probes:
        raise ValueError('u_JS requires at least one masking probe')
    penalties = []
    for probe in probes:
        _, penalty, _ = event_pair(intact, probe['measurement'], record['ground_truth'],
                                   vocab_size=record.get('vocab_size'))
        if not math.isclose(probe['js'], penalty, abs_tol=1e-9, rel_tol=1e-7):
            raise ValueError('stored masking JS differs from recomputed JS')
        penalties.append(penalty)
    mean_js = math.fsum(penalties)/len(penalties)
    if not math.isclose(-record['robustness'], mean_js, abs_tol=1e-9, rel_tol=1e-7):
        raise ValueError('robustness differs from negative mean probe JS')
    accuracy_intact = _correct(record, 'intact', 'correct_intact')
    accuracy_direct = _correct(record, 'direct', 'correct_qonly')
    judged = accuracy_intact is not None and accuracy_direct is not None
    return {**{key: record[key] for key in ('model', 'family', 'benchmark', 'question_id')},
        'scale_b': scale, 'scope': scope, 'mask_ratio': ratio, 'n_probes': len(probes),
        'ell_KL': kl if math.isfinite(kl) else None,
        'ell_KL_status': 'finite' if math.isfinite(kl) else 'positive_infinity',
        'sigma_prob': sigma, 'r_acc': accuracy_intact-accuracy_direct if judged else None,
        'u_JS': 1-mean_js/math.log(2), 'mean_js': mean_js,
        'accuracy_intact': accuracy_intact if judged else None,
        'accuracy_direct': accuracy_direct if judged else None}


def _mean(values):
    values = [value for value in values if value is not None]
    return math.fsum(values)/len(values) if values else None


def _means(rows):
    infinite = any(row['ell_KL_status'] == 'positive_infinity' for row in rows)
    result = {metric: _mean(row[metric] for row in rows) for metric in ('sigma_prob', 'u_JS', 'mean_js')}
    judged = [row for row in rows if row['r_acc'] is not None]
    result.update({metric: _mean(row[metric] for row in judged)
                   for metric in ('r_acc', 'accuracy_intact', 'accuracy_direct')})
    result['ell_KL'] = None if infinite else math.fsum(row['ell_KL'] for row in rows)/len(rows)
    result['ell_KL_status'] = 'positive_infinity' if infinite else 'finite'
    return result


def build_report(records):
    records, failures = valid_records(records)
    items = [item_proxies(record) for record in records]
    metadata = defaultdict(set)
    cells = defaultdict(list)
    for row in items:
        metadata[row['model']].add((row['family'], row['scale_b']))
        cells[(row['model'], row['benchmark'])].append(row)
    if any(len(values) != 1 for values in metadata.values()):
        raise ValueError('each checkpoint must have one family and parameter count')
    benchmark_rows = []
    for (model, benchmark), rows in sorted(cells.items()):
        scopes = {row['scope'] for row in rows}
        if len(scopes) != 1:
            raise ValueError('a benchmark cell mixes choice and open-answer measurement scopes')
        benchmark_rows.append(dict(model=model, benchmark=benchmark, family=rows[0]['family'],
            scale_b=rows[0]['scale_b'], scope=rows[0]['scope'], n_model_items=len(rows),
            n_infinite_kl=sum(row['ell_KL_status'] == 'positive_infinity' for row in rows),
            n_without_verdict=sum(row['r_acc'] is None for row in rows), **_means(rows)))
    pooled = []
    for model in sorted(metadata):
        rows = [row for row in benchmark_rows if row['model'] == model]
        pooled.append(dict(model=model, family=rows[0]['family'], scale_b=rows[0]['scale_b'],
            n_benchmarks=len(rows), benchmarks=[row['benchmark'] for row in rows],
            n_model_items=sum(row['n_model_items'] for row in rows),
            n_infinite_kl=sum(row['n_infinite_kl'] for row in rows),
            n_without_verdict=sum(row['n_without_verdict'] for row in rows), **_means(rows)))
    return dict(definitions={
        'ell_KL': 'Mean KL(P_intact || P_direct); open answers average token KL on common gold prefixes.',
        'sigma_prob': 'Mean direct gold-choice probability, or mean per-answer geometric token probability.',
        'r_acc': 'Mean intact correctness minus mean direct correctness; may be negative.',
        'u_JS': '1 - mean 10% masking JS / natural_log(2).'},
        weighting='Equal items within each benchmark; equal benchmark means within each checkpoint.',
        infinite_kl='Positive intact probability with zero direct probability gives infinite KL; serialized as null plus positive_infinity status, never dropped.',
        scope='Descriptive proxies only; no mixture-parameter identification or single-crossing diagnostic.',
        n_successful_records=len(items), failures=failures,
        benchmark_summaries=benchmark_rows, pooled_equal_benchmark_summaries=pooled, items=items)


def load_records(paths, skipped=None):
    """Records of the jsonl files; undecodable lines are skipped and counted in ``skipped[basename]``."""
    records = []
    for source in paths:
        source = Path(source)
        rows, n_skipped = read_jsonl_counted(source)
        if skipped is not None:
            skipped[source.name] = skipped.get(source.name, 0) + n_skipped
        for row in rows:
            if row.get('run_config'):
                path = Path(row['run_config'])
                if not path.is_absolute():
                    row['run_config'] = str((source.parent/path).resolve())
            records.append(row)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True, help='canonical evaluation JSONL files')
    parser.add_argument('--out', required=True, help='JSON report path')
    args = parser.parse_args(argv)
    skipped = {}
    report = build_report(load_records(args.input, skipped))
    report['skipped_lines'] = skipped
    target = Path(args.out); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps_strict(report)+'\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
