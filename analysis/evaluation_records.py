"""Convert run_paper_evaluation JSONL to analysis inputs without benchmark sampling.

Open-ended maximum-answer probability and answer-distribution entropy are not
defined in the manuscript. Import those observed fields only through a table
with a nonempty definition column; never substitute gold-prefix probabilities.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

import measures
from analysis.jsonutil import dumps_strict, read_jsonl_counted


def load_jsonl(path, skipped=None):
    """Records of a jsonl file; undecodable lines are skipped and their count added to ``skipped[basename]``."""
    source=Path(path)
    rows,n_skipped=read_jsonl_counted(source)
    if skipped is not None:
        skipped[source.name]=skipped.get(source.name,0)+n_skipped
    for row in rows:
        if row.get('run_config') and not Path(row['run_config']).is_absolute():
            row['run_config']=str((source.parent/row['run_config']).resolve())
    return rows


def _measurement_coverage(measurement):
    """All labels observed (multiple choice) / every gold position in the top-k (open-ended);
    None when the measurement does not hold the information."""
    if not measurement:
        return None
    if 'distribution' in measurement:
        return measures.labels_complete(measurement.get('n_missing'))
    positions = measurement.get('positions') or []
    if not positions or any('gold_token' not in p or 'distribution' not in p for p in positions):
        return None
    return all(p['gold_token'] in p['distribution'] for p in positions)


def record_coverage(record, perturbed=None):
    """Coverage over the contexts behind one observation: direct, intact and every mask probe
    (or the ``perturbed`` measurements given)."""
    if perturbed is None:
        perturbed = [p.get('measurement') for p in record.get('probes') or []]
    contexts = [record.get('direct'), record.get('intact'), *(perturbed or [None])]
    return measures.combine_coverage(_measurement_coverage(m) for m in contexts)


def convert(records, validation_draw=None, open_features=None):
    features = {}
    if open_features is not None:
        columns = ['model','benchmark','question_id','p_intact_max','p_q_max','entropy_intact','definition']
        missing = set(columns)-set(open_features.columns)
        if missing:
            raise ValueError(f'open feature table missing {sorted(missing)}')
        if open_features[columns].isna().any().any() or open_features['definition'].str.strip().eq('').any():
            raise ValueError('open features require observed values and their definition')
        for row in open_features.to_dict('records'):
            key = tuple(str(row[c]) for c in columns[:3])
            if key in features:
                raise ValueError(f'duplicate open feature row {key}')
            features[key] = row
    from analysis.paper_diagnostics import draw_flags, error_kind_counts, error_kind_of, valid_records
    records, failed = valid_records(records)
    items, predictions, unresolved, step_failures, edit_failures = [], [], [], [], []
    for record in records:
        key = tuple(str(record.get(c,'')) for c in ('model','benchmark','question_id'))
        if record.get('error') is not None:
            step_failures.append({'key': key, 'error': record['error'],
                                  'error_kind': error_kind_of(record)})
        base = {c: record[c] for c in ('model','family','benchmark','question_id','scale_b',
            'necessity','robustness','logp_gold_q','logp_gold_intact','log_trace_len',
            'correct_intact','correct_qonly','agree_rate')}
        base.update(complete_coverage=record_coverage(record))
        base.update(subtask=record.get('subtask'), leakage=record.get('leakage'),
                    necessity_without_last_step=record.get('necessity_without_last_step'),
                    last_step_defined=record.get('last_step_defined'))
        items.append(base)
        # A failed validation edit or its generation leaves y unobserved; never encode it as no failure.
        if 'validation_edits' in record.get('step_errors', {}):
            edit_failures.append({'key': key, 'error': record['step_errors']['validation_edits']})
            continue
        if validation_draw is None:
            continue
        from analysis.structural_proxies import _mask_ratio
        _mask_ratio(record)  # Main predictive experiment specifies 10% masking probes.
        edits = record.get('validation_edits', [])
        if validation_draw >= len(edits) or validation_draw < 0:
            raise ValueError(f'{key}: missing validation draw {validation_draw}')
        draw = edits[validation_draw]
        edit_fraction = draw.get('edit_fraction')
        _, full_edit = draw_flags(draw)  # same derivation as the intervention table
        # Extra columns let a sensitivity analysis drop rows whose validation edit rewrote every sentence.
        row = dict(base, N=base['necessity'], R=base['robustness'],
                   log_size=math.log(base['scale_b']), y=draw['failure'],
                   edit_fraction=edit_fraction, n_sentences=draw.get('n_sentences'),
                   full_edit=full_edit)
        if 'distribution' in record['intact']:
            row.update(p_intact_max=record['intact']['max_probability'],
                p_q_max=record['direct']['max_probability'], entropy_intact=record['intact']['entropy'])
        elif key in features:
            row.update({c: features[key][c] for c in ('p_intact_max','p_q_max','entropy_intact')})
        else:
            unresolved.append(key); continue
        predictions.append(row)
    return pd.DataFrame(items), pd.DataFrame(predictions), {
        'failed_items': failed, 'error_kind_counts': error_kind_counts(failed),
        'items_with_step_errors': step_failures,
        'open_items_requiring_defined_probability_features': unresolved,
        'validation_edit_failures': edit_failures,
        'validation_draw': validation_draw}


def intervention_tables(records):
    """Expose each matched semantic strategy to the existing scale regression CLI."""
    from analysis.paper_diagnostics import valid_records, event_pair, draw_flags
    records, _ = valid_records(records)
    tables = {name: [] for name in ('paraphrase','meaning_breaking','delete')}
    keys = ('model','family','benchmark','question_id','scale_b','subtask','necessity',
            'logp_gold_q','log_trace_len','correct_intact','correct_qonly','leakage')
    for record in records:
        edits = record.get('validation_edits',[])
        if not edits:
            continue
        for name in tables:
            penalties, n_empties, n_full = [], 0, 0
            for edit in edits:
                empties, full = draw_flags(edit)
                n_empties += empties; n_full += full
                value = edit[name]
                _, penalty, _ = event_pair(record['intact'],value['measurement'],
                    record['ground_truth'],vocab_size=record.get('vocab_size'))
                if not math.isclose(value['js'],penalty,abs_tol=1e-9,rel_tol=1e-7):
                    raise ValueError('stored semantic JS differs from measured distributions')
                penalties.append(penalty)
            row = dict({k:record.get(k) for k in keys},
                robustness=-sum(penalties)/len(penalties),  # edits is non-empty here; emptied draws are retained
                intervention=name,n_edit_draws=len(edits),n_full_edit_draws=n_full,
                complete_coverage=record_coverage(record,[edit[name]['measurement'] for edit in edits]))
            if name == 'delete':
                row.update(n_delete_empties_trace=n_empties,delete_empties_trace=n_empties>0)
            tables[name].append(row)
    return {name:pd.DataFrame(rows) for name,rows in tables.items()}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, nargs='+'); p.add_argument('--out', required=True)
    p.add_argument('--validation-draw', type=int); p.add_argument('--open-features')
    a=p.parse_args(argv)
    skipped={}
    records=[r for path in a.input for r in load_jsonl(path,skipped)]
    extra=pd.read_csv(a.open_features, dtype={'question_id':str}) if a.open_features else None
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):
        p.error('use an empty output directory to avoid mixing analysis runs')
    items,predictive,report=convert(records,a.validation_draw,extra)
    interventions=intervention_tables(records)
    report['skipped_lines']=skipped
    report['n_delete_empties_trace']=int(interventions['delete'].get('n_delete_empties_trace',pd.Series(dtype=int)).sum())
    report['n_full_edit_draws']=int(interventions['paraphrase'].get('n_full_edit_draws',pd.Series(dtype=int)).sum())
    out.mkdir(parents=True,exist_ok=True)
    items.to_csv(out/'items.csv',index=False)
    for name, frame in interventions.items():
        if not frame.empty:
            frame.to_csv(out/f'intervention_{name}.csv',index=False)
    # Never silently publish a four-benchmark prediction table as seven-benchmark output.
    if (a.validation_draw is not None and not report['open_items_requiring_defined_probability_features']
            and not report['validation_edit_failures']):
        predictive.to_csv(out/'predictive_value.csv',index=False)
    (out/'assembly.json').write_text(dumps_strict(report))
    for model, by_benchmark in report['error_kind_counts'].items():
        for benchmark, kinds in by_benchmark.items():
            print(f'{model} {benchmark}: error-only items by error_kind {kinds}', file=sys.stderr)
    # Edit failures only block the prediction table, which exists only when a draw was requested.
    return 2 if (report['open_items_requiring_defined_probability_features']
                 or (a.validation_draw is not None and report['validation_edit_failures'])) else 0


if __name__=='__main__':
    raise SystemExit(main())
