"""JSONL readers split on newline only: U+2028/U+2029/U+0085 inside strings are data."""
import json

import pytest

from analysis import evaluation_records, human_ratings, paper_diagnostics, structural_proxies

SEPARATORS = [' ', ' ', '\u0085']


def _write(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    return path


@pytest.mark.parametrize('sep', SEPARATORS)
def test_evaluation_records_load_jsonl_keeps_separator(tmp_path, sep):
    path = _write(tmp_path/'a.jsonl', [{'question_id': f'a{sep}b'}, {'question_id': 'c'}])
    assert [r['question_id'] for r in evaluation_records.load_jsonl(path)] == [f'a{sep}b', 'c']


@pytest.mark.parametrize('sep', SEPARATORS)
def test_structural_proxies_load_records_keeps_separator(tmp_path, sep):
    path = _write(tmp_path/'a.jsonl', [{'question_id': f'a{sep}b'}, {'question_id': 'c'}])
    assert [r['question_id'] for r in structural_proxies.load_records([path])] == [f'a{sep}b', 'c']


@pytest.mark.parametrize('sep', SEPARATORS)
def test_paper_diagnostics_cli_reads_separator(tmp_path, monkeypatch, sep):
    path = _write(tmp_path/'a.jsonl', [{'question_id': f'a{sep}b'}, {'question_id': 'c'}])
    seen = {}
    monkeypatch.setattr(paper_diagnostics, 'build_report',
                        lambda records, **kw: seen.setdefault('records', records) and {})
    paper_diagnostics.main(['--input', str(path), '--out', str(tmp_path/'o.json'), '--median-ties', 'low'])
    assert [r['question_id'] for r in seen['records']] == [f'a{sep}b', 'c']


@pytest.mark.parametrize('sep', SEPARATORS)
def test_human_ratings_cli_reads_separator(tmp_path, monkeypatch, sep):
    path = _write(tmp_path/'a.jsonl', [{'step_id': f'a{sep}b'}, {'step_id': 'c'}])
    seen = {}
    monkeypatch.setattr(human_ratings, 'build_report',
                        lambda frame, **kw: seen.setdefault('frame', frame) is not None and {})
    human_ratings.main(['--input', str(path), '--out', str(tmp_path/'o.json'), '--icc-type', human_ratings.ICC_TYPES[0],
                        '--ci-level', '0.95', '--sd-unit', human_ratings.SD_UNITS[0], '--sd-ddof', '1'])
    assert list(seen['frame']['step_id']) == [f'a{sep}b', 'c']
