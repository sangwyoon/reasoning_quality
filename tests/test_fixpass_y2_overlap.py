import json

import numpy as np
import pytest

from analysis import flagging, predictive_value as pv, regimes
from test_analysis_predictive_value import FAST, make_records
from test_fixpass_y_overlap import flagged_records


def _with_missing_flags(n_q=60):
    df = flagged_records(n_q)
    df['overlapping_selection'] = df['overlapping_selection'].astype(object)
    qnum = df.question_id.str[1:].astype(int)
    df.loc[qnum % 11 == 0, 'overlapping_selection'] = np.nan
    return df


def test_missing_overlap_flags_are_counted_and_not_silently_kept_when_dropping():
    df = _with_missing_flags()
    defined = df[df.y.notna()]
    n_missing = int(defined.overlapping_selection.isna().sum())
    assert n_missing > 0
    _, info = pv.prepare(df)
    assert info['rows_overlap_flag_missing'] == n_missing
    with pytest.raises(ValueError, match='rows_overlap_flag_missing'):
        pv.prepare(df, drop_overlapping=True)


def test_absent_overlap_column_reports_none_for_missing_count():
    _, info = pv.prepare(make_records('r_indep', n_q=30))
    assert info['rows_overlap_flag_missing'] is None


def test_question_universe_with_and_without_drop_is_recorded():
    df = flagged_records(60)
    # Make every row of one question overlapping so the drop removes a whole question.
    df.loc[df.question_id == 'q1', 'overlapping_selection'] = True
    _, kept = pv.prepare(df)
    _, dropped = pv.prepare(df, drop_overlapping=True)
    for info in (kept, dropped):
        assert info['questions_without_drop'] == kept['questions_used']
        assert info['questions_with_drop'] == dropped['questions_used']
    assert dropped['questions_used'] <= kept['questions_used']
    assert dropped['question_universe_changed_by_drop'] == (dropped['questions_used'] != kept['questions_used'])


def test_predictive_value_markdown_discloses_universe_and_split_note():
    data, info = pv.prepare(flagged_records(120), drop_overlapping=True)
    report, _ = pv.build_report(data, info, FAST, skip_refit=True)
    text = pv.render_markdown(report)
    assert 'question universe' in text and 'split' in text
    assert f"{info['questions_without_drop']}" in text and f"{info['questions_with_drop']}" in text


def test_flagging_uses_a_dedicated_bootstrap_seed_and_reports_it(tmp_path):
    df = flagged_records(120)
    data, info = pv.prepare(df, drop_overlapping=True)
    report = flagging.build_report(data, info, seed=3, n_boot=20)
    cfg = report['config']
    assert cfg['bootstrap_seed'] == 3 + flagging.BOOTSTRAP_SEED_OFFSET != 3
    assert cfg['bootstrap_seed_offset'] == flagging.BOOTSTRAP_SEED_OFFSET


def test_flagging_markdown_shows_rows_dropped_by_drop_overlapping(tmp_path):
    path = tmp_path / 'r.csv'
    flagged_records(120).to_csv(path, index=False)
    assert flagging.main(['--input', str(path), '--out', str(tmp_path / 'o'), '--n-boot', '20',
                          '--drop-overlapping']) == 0
    report = json.loads((tmp_path / 'o' / 'flagging.json').read_text())
    n = report['data']['rows_dropped_overlapping']
    assert n > 0
    text = (tmp_path / 'o' / 'flagging.md').read_text()
    assert f'dropped by --drop-overlapping: {n}' in text and 'question universe' in text


def test_regimes_preparation_carries_overlap_diagnostics(tmp_path):
    path = tmp_path / 'r.csv'
    _with_missing_flags(120).to_csv(path, index=False)
    assert regimes.main(['--input', str(path), '--out', str(tmp_path / 'o'), '--n-boot', '20',
                         '--c-grid', '1', '--inner-folds', '3']) == 0
    prep = json.loads((tmp_path / 'o' / 'report.json').read_text())['preparation']
    assert prep['rows_overlap_flag_missing'] > 0 and 'questions_without_drop' in prep
