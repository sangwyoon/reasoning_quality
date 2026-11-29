"""Convert run_paper_evaluation JSONL to analysis inputs without benchmark sampling.

Open-ended maximum-answer probability and answer-distribution entropy are not
defined in the manuscript. Import those observed fields only through a table
with a nonempty definition column; never substitute gold-prefix probabilities.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd


def load_jsonl(path):
    source=Path(path)
    rows=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    for row in rows:
        if row.get('run_config') and not Path(row['run_config']).is_absolute():
            row['run_config']=str((source.parent/row['run_config']).resolve())
    return rows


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
    from analysis.paper_diagnostics import valid_records
    records, failed = valid_records(records)
    items, predictions, unresolved, step_failures = [], [], [], []
    for record in records:
        key = tuple(str(record.get(c,'')) for c in ('model','benchmark','question_id'))
        if record.get('error'):
            step_failures.append({'key': key, 'error': record['error']})
        base = {c: record[c] for c in ('model','family','benchmark','question_id','scale_b',
            'necessity','robustness','logp_gold_q','logp_gold_intact','log_trace_len',
            'correct_intact','correct_qonly','agree_rate')}
        base.update(subtask=record.get('subtask'), leakage=record.get('leakage'),
                    necessity_without_last_step=record.get('necessity_without_last_step'))
        items.append(base)
        if validation_draw is None:
            continue
        from analysis.structural_proxies import _mask_ratio
        _mask_ratio(record)  # Main predictive experiment specifies 10% masking probes.
        edits = record.get('validation_edits', [])
        if not edits and 'validation_edits' in record.get('step_errors', {}):
            continue
        if validation_draw >= len(edits) or validation_draw < 0:
            raise ValueError(f'{key}: missing validation draw {validation_draw}')
        row = dict(base, N=base['necessity'], R=base['robustness'],
                   log_size=math.log(base['scale_b']), y=edits[validation_draw]['failure'])
        if 'distribution' in record['intact']:
            row.update(p_intact_max=record['intact']['max_probability'],
                p_q_max=record['direct']['max_probability'], entropy_intact=record['intact']['entropy'])
        elif key in features:
            row.update({c: features[key][c] for c in ('p_intact_max','p_q_max','entropy_intact')})
        else:
            unresolved.append(key); continue
        predictions.append(row)
    return pd.DataFrame(items), pd.DataFrame(predictions), {
        'failed_items': failed, 'items_with_step_errors': step_failures,
        'open_items_requiring_defined_probability_features': unresolved,
        'validation_draw': validation_draw}


def intervention_tables(records):
    """Expose each matched semantic strategy to the existing scale regression CLI."""
    from analysis.paper_diagnostics import valid_records, event_pair
    records, _ = valid_records(records)
    tables = {name: [] for name in ('paraphrase','meaning_breaking','delete')}
    keys = ('model','family','benchmark','question_id','scale_b','subtask','necessity',
            'logp_gold_q','log_trace_len','correct_intact','correct_qonly','leakage')
    for record in records:
        edits = record.get('validation_edits',[])
        if not edits:
            continue
        for name in tables:
            penalties = []
            for edit in edits:
                value = edit[name]
                _, penalty, _ = event_pair(record['intact'],value['measurement'],
                    record['ground_truth'],vocab_size=record.get('vocab_size'))
                if not math.isclose(value['js'],penalty,abs_tol=1e-9,rel_tol=1e-7):
                    raise ValueError('stored semantic JS differs from measured distributions')
                penalties.append(penalty)
            tables[name].append(dict({k:record.get(k) for k in keys},
                robustness=-sum(penalties)/len(penalties),intervention=name,n_edit_draws=len(edits)))
    return {name:pd.DataFrame(rows) for name,rows in tables.items()}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, nargs='+'); p.add_argument('--out', required=True)
    p.add_argument('--validation-draw', type=int); p.add_argument('--open-features')
    a=p.parse_args(argv)
    records=[r for path in a.input for r in load_jsonl(path)]
    extra=pd.read_csv(a.open_features, dtype={'question_id':str}) if a.open_features else None
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):
        p.error('use an empty output directory to avoid mixing analysis runs')
    items,predictive,report=convert(records,a.validation_draw,extra)
    interventions=intervention_tables(records)
    out.mkdir(parents=True,exist_ok=True)
    items.to_csv(out/'items.csv',index=False)
    for name, frame in interventions.items():
        if not frame.empty:
            frame.to_csv(out/f'intervention_{name}.csv',index=False)
    # Never silently publish a four-benchmark prediction table as seven-benchmark output.
    if a.validation_draw is not None and not report['open_items_requiring_defined_probability_features']:
        predictive.to_csv(out/'predictive_value.csv',index=False)
    (out/'assembly.json').write_text(json.dumps(report,indent=2))
    return 2 if report['open_items_requiring_defined_probability_features'] else 0


if __name__=='__main__':
    raise SystemExit(main())
