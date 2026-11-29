import json

import numpy as np
import pandas as pd
import pytest

from analysis import flagging, predictive_value as pv, regimes
from test_analysis_predictive_value import FAST, make_records


def flagged_records(n_q=60):
    df = make_records('r_indep', n_q=n_q)
    overlap = (df.question_id.str[1:].astype(int) % 5 == 0)
    empties = (df.question_id.str[1:].astype(int) % 7 == 0)
    return df.assign(overlapping_selection=overlap, delete_empties_trace=empties)


def test_prepare_counts_flagged_rows_and_keeps_them_by_default():
    df = flagged_records()
    data, info = pv.prepare(df)
    defined = df[df.y.notna()]
    assert info['rows_overlapping_selection'] == int(defined.overlapping_selection.sum()) > 0
    assert info['rows_delete_empties_trace'] == int(defined.delete_empties_trace.sum()) > 0
    assert info['drop_overlapping'] is False and info['rows_dropped_overlapping'] == 0
    assert info['rows_used'] == len(defined)


def test_prepare_drop_overlapping_removes_only_overlapping_rows():
    df = flagged_records()
    defined = df[df.y.notna()]
    data, info = pv.prepare(df, drop_overlapping=True)
    assert info['drop_overlapping'] is True
    assert info['rows_dropped_overlapping'] == int(defined.overlapping_selection.sum())
    assert info['rows_used'] == len(data) == int((~defined.overlapping_selection).sum())
    assert info['rows_delete_empties_trace'] == int(defined.delete_empties_trace.sum())


def test_prepare_without_flag_columns_reports_unavailable_and_rejects_drop_nothing():
    data, info = pv.prepare(make_records('r_indep', n_q=30))
    assert info['rows_overlapping_selection'] is None and info['rows_delete_empties_trace'] is None
    assert info['drop_overlapping'] is False
    with pytest.raises(ValueError, match='overlapping_selection'):
        pv.prepare(make_records('r_indep', n_q=30), drop_overlapping=True)


def test_string_flags_from_csv_are_parsed(tmp_path):
    path = tmp_path / 'r.csv'
    flagged_records(40).to_csv(path, index=False)
    _, info = pv.prepare(pv.load_records(path))
    assert info['rows_overlapping_selection'] > 0


def test_report_and_markdown_disclose_overlap_counts_and_setting():
    data, info = pv.prepare(flagged_records(120), drop_overlapping=False)
    report, _ = pv.build_report(data, info, FAST, skip_refit=True)
    assert report['settings']['drop_overlapping'] is False
    assert report['data']['rows_overlapping_selection'] == info['rows_overlapping_selection']
    text = pv.render_markdown(report)
    assert 'overlapping_selection' in text and 'delete_empties_trace' in text
    assert str(info['rows_overlapping_selection']) in text


def test_cli_flag_default_off_and_recorded(tmp_path):
    source = tmp_path / 'in.csv'
    flagged_records(120).to_csv(source, index=False)
    for name, module, extra in (('pv', pv, ['--skip-refit', '--n-boot', '20']),
                                ('fl', flagging, ['--n-boot', '20']),
                                ('rg', regimes, ['--n-boot', '20', '--c-grid', '1', '--inner-folds', '3'])):
        outputs = {}
        for flag in ([], ['--drop-overlapping']):
            out = tmp_path / f'{name}{len(flag)}'
            argv = ['--input', str(source), '--out', str(out), *extra, *flag]
            if name == 'pv':
                argv += ['--n-knots', '4', '--c-grid', '1', '--inner-folds', '3']
            assert module.main(argv) == 0
            outputs[bool(flag)] = out
        files = {'pv': 'report.json', 'fl': 'flagging.json', 'rg': 'report.json'}
        reports = {k: json.loads((v / files[name]).read_text()) for k, v in outputs.items()}
        key = 'preparation' if name == 'rg' else 'data'
        assert reports[False][key]['drop_overlapping'] is False
        assert reports[True][key]['drop_overlapping'] is True
        assert reports[True][key]['rows_used'] < reports[False][key]['rows_used']
