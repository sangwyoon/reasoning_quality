"""Analysis readers tolerate a truncated JSONL line like measures.read_jsonl and report the count."""
import json

import pandas as pd
import pytest

import paper_protocol as pp
from analysis import assemble, evaluation_records, human_ratings, paper_diagnostics, structural_proxies
from analysis.jsonutil import read_jsonl_counted
from test_paper_diagnostics import record as diag_record
from test_paper_protocol import editor, item, mc_evaluator, stored

TRUNCATED = '{"question_id": "cut", "mo'


def _write(path, rows):
    """truncated record, newline, good records (a hard kill followed by a resumed append)."""
    path.write_text(TRUNCATED + '\n' + ''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return path


def test_read_jsonl_counted_skips_and_counts(tmp_path):
    path = _write(tmp_path / 'a.jsonl', [{'x': 1}, {'x': 2}])
    assert read_jsonl_counted(path) == ([{'x': 1}, {'x': 2}], 1)


def test_evaluation_records_cli_reports_skipped_lines(tmp_path):
    rec = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor, n_validation_edits=1))
    source = _write(tmp_path / 'r.jsonl', [rec])
    out = tmp_path / 'out'
    assert evaluation_records.main(['--input', str(source), '--out', str(out), '--validation-draw', '0']) == 0
    assert json.loads((out / 'assembly.json').read_text())['skipped_lines'] == {'r.jsonl': 1}


def test_paper_diagnostics_cli_reports_skipped_lines(tmp_path):
    source = _write(tmp_path / 'r.jsonl', [diag_record()])
    out = tmp_path / 'o.json'
    paper_diagnostics.main(['--input', str(source), '--out', str(out), '--median-ties', 'low'])
    assert json.loads(out.read_text())['skipped_lines'] == {'r.jsonl': 1}


def test_structural_proxies_cli_reports_skipped_lines(tmp_path):
    rec = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1))
    source = _write(tmp_path / 'r.jsonl', [rec])
    out = tmp_path / 'o.json'
    assert structural_proxies.main(['--input', str(source), '--out', str(out)]) == 0
    assert json.loads(out.read_text())['skipped_lines'] == {'r.jsonl': 1}


def test_human_ratings_cli_reports_skipped_lines(tmp_path):
    from test_human_ratings import ratings
    frame = ratings()
    source = tmp_path / 'r.jsonl'
    source.write_text(TRUNCATED + '\n' + ''.join(json.dumps(r) + '\n' for r in frame.to_dict('records')))
    out = tmp_path / 'o.json'
    assert human_ratings.main(['--input', str(source), '--out', str(out), '--icc-type', 'ICC3_1',
                               '--ci-level', '.95', '--sd-unit', 'individual_ratings', '--sd-ddof', '1',
                               '--expected-steps', '4']) == 0
    assert json.loads(out.read_text())['skipped_lines'] == 1


def test_assemble_read_records_tolerates_truncated_line_and_reports_it(tmp_path):
    folder = tmp_path / 'kl'
    folder.mkdir()
    _write(folder / 'a.jsonl', [{'question_id': 'q', 'error': None}])
    assemble.SKIPPED_LINES.clear()
    good, failed = assemble.read_records(folder)
    assert set(good) == {'q'} and not failed
    assert dict(assemble.SKIPPED_LINES) == {'kl/a.jsonl': 1}


# ---- evaluation_records value tests ---------------------------------------------------------
def _stored(**kw):
    return stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor,
                              n_validation_edits=2, **kw))


def test_undefined_y_stays_missing_not_zero():
    rec = _stored()
    rec['validation_edits'][0]['failure'] = None
    rec['validation_edits'][0]['edit_fraction'] = None
    _, predictions, _ = evaluation_records.convert([rec], validation_draw=0)
    assert predictions.loc[0, 'y'] is None or pd.isna(predictions.loc[0, 'y'])
    assert not predictions.loc[0, 'y'] == 0
    rec['validation_edits'][1]['failure'] = 0
    _, predictions, _ = evaluation_records.convert([rec], validation_draw=1)
    assert predictions.loc[0, 'y'] == 0


def test_full_edit_derives_from_the_selection_like_the_intervention_table():
    rec = _stored()
    draw = rec['validation_edits'][0]
    draw.pop('edit_fraction', None)                  # older draw: no stored fraction
    draw['indices'] = list(range(draw['n_sentences']))
    _, predictions, _ = evaluation_records.convert([rec], validation_draw=0)
    assert bool(predictions.loc[0, 'full_edit']) is True
    draw['indices'] = draw['indices'][:1]
    _, predictions, _ = evaluation_records.convert([rec], validation_draw=0)
    assert bool(predictions.loc[0, 'full_edit']) is False


def test_cli_report_counts_empty_deletions_and_full_edits(tmp_path):
    first, second = _stored(), _stored()
    second['question_id'] = 'q2'
    for rec, flags in ((first, [(True, 1.0), (False, 0.5)]), (second, [(True, 1.0), (True, 1.0)])):
        for draw, (empties, fraction) in zip(rec['validation_edits'], flags):
            draw['delete_empties_trace'], draw['edit_fraction'] = empties, fraction
    source = tmp_path / 'r.jsonl'
    source.write_text(''.join(json.dumps(r) + '\n' for r in (first, second)))
    out = tmp_path / 'out'
    assert evaluation_records.main(['--input', str(source), '--out', str(out), '--validation-draw', '0']) == 0
    report = json.loads((out / 'assembly.json').read_text())
    assert report['n_delete_empties_trace'] == 3 and report['n_full_edit_draws'] == 3
