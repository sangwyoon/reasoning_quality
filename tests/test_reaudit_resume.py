"""Manifest-bound resume checks without network or model inference."""
import json

import pytest

from test_fixpass_b_protocol import runner, _args
from test_paper_protocol import item


def _forbid_client(*args, **kwargs):
    raise AssertionError('invalid input must be rejected before creating a client')


@pytest.mark.parametrize(('field', 'replacement'), [
    ('ground_truth', 'B'),
    ('reasoning', 'Step 1: a changed fact.\nStep 2: a changed implication.'),
    ('direct_prompt', 'Changed direct prompt. Answer only.'),
])
def test_resume_refuses_changed_manifest_at_same_filename(
        runner, monkeypatch, tmp_path, field, replacement):
    assert runner.main(_args()) == 0
    output = tmp_path / 'run/a.jsonl'
    before = output.read_bytes()
    (tmp_path / 'items.jsonl').write_text(json.dumps(item(**{field: replacement})) + '\n')
    monkeypatch.setattr(runner, 'create_client', _forbid_client)
    with pytest.raises(SystemExit, match='2'):
        runner.main(_args())
    assert output.read_bytes() == before


def test_resume_refuses_different_contents_under_same_basename(
        runner, monkeypatch, tmp_path):
    assert runner.main(_args()) == 0
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'items.jsonl').write_text(json.dumps(item(ground_truth='B')) + '\n')
    monkeypatch.setattr(runner, 'create_client', _forbid_client)
    with pytest.raises(SystemExit, match='2'):
        runner.main(_args(items=str(other / 'items.jsonl')))


def test_resume_accepts_identical_manifest_at_portable_alternate_path(
        runner, monkeypatch, tmp_path):
    assert runner.main(_args()) == 0
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'items.jsonl').write_bytes((tmp_path / 'items.jsonl').read_bytes())
    monkeypatch.setattr(runner, 'run_item', _forbid_client)
    assert runner.main(_args(items=str(other / 'items.jsonl'))) == 0
    assert len((tmp_path / 'run/a.jsonl').read_text().splitlines()) == 1


def test_resume_refuses_changed_source_under_old_provenance(runner, monkeypatch, tmp_path):
    assert runner.main(_args()) == 0
    before = (tmp_path / 'run/a.jsonl').read_bytes()
    monkeypatch.setattr(runner.measures, 'source_identity', lambda: {'source_sha256': 'changed'})
    monkeypatch.setattr(runner, 'create_client', _forbid_client)
    with pytest.raises(SystemExit, match='2'):
        runner.main(_args())
    assert (tmp_path / 'run/a.jsonl').read_bytes() == before


def test_latest_retryable_error_after_success_is_rerun(runner, monkeypatch, tmp_path):
    assert runner.main(_args()) == 0
    output = tmp_path / 'run/a.jsonl'
    retry = dict(model='toy-1b', benchmark='mmlu', question_id='001',
                 error='transient connection failure', error_kind=None)
    with output.open('a') as stream:
        stream.write(json.dumps(retry) + '\n')
    original = runner.run_item
    calls = []

    def counted(record, *args, **kwargs):
        calls.append(record['question_id'])
        return original(record, *args, **kwargs)

    monkeypatch.setattr(runner, 'run_item', counted)
    assert runner.main(_args()) == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert calls == ['001']
    assert len(rows) == 3
    assert rows[-1]['error'] is None


@pytest.mark.parametrize('field', ['prompt', 'direct_prompt', 'followup', 'reasoning', 'ground_truth'])
def test_null_text_rejected_before_client(runner, monkeypatch, tmp_path, field):
    (tmp_path / 'items.jsonl').write_text(json.dumps(item(**{field: None})) + '\n')
    monkeypatch.setattr(runner, 'create_client', _forbid_client)
    with pytest.raises(ValueError, match='nonempty'):
        runner.main(_args())
    assert not (tmp_path / 'run/a.jsonl').exists()
