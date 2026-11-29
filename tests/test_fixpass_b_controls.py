"""Fix-pass B: run_protocol_controls resume guard, clean_response preamble rule, exclusion manifest,
and duplicate-CoT-record detection (no network)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import run_protocol_controls as R
import semantic_edits

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / 'additional_experiments' / 'semantic_and_structural'


# ---- 5. controls resume ----------------------------------------------------------------------

@pytest.fixture
def controls_main(monkeypatch, tmp_path):
    import llm_client
    monkeypatch.setattr(llm_client, 'create_client', lambda *a: None)
    monkeypatch.setattr(llm_client, 'check_reasoning_support', lambda *a, **k: None)
    items = tmp_path / 'items.jsonl'
    items.write_text(json.dumps({'question_id': 'q', 'prompt': 'P', 'reasoning': 'R', 'ground_truth': 'A'}) + '\n')

    def fake_run(client, model, items_, out_path, *a, **k):
        with open(out_path, 'a') as f:
            f.write(json.dumps({'question_id': 'q', 'error': None}) + '\n')
        return []
    monkeypatch.setattr(R, 'run', fake_run)

    def call(*extra):
        R.main(['--items', str(items), '--model', 'm', '--out', str(tmp_path / 'o.jsonl'),
                '--vocab_size', '100', *extra])
    return call


def test_resume_refuses_changed_seed_or_placeholder(controls_main):
    controls_main('--seed', '1', '--placeholder', 'x')
    controls_main('--seed', '1', '--placeholder', 'x')  # same settings resume fine
    with pytest.raises(SystemExit):
        controls_main('--seed', '2', '--placeholder', 'x')
    with pytest.raises(SystemExit):
        controls_main('--seed', '1', '--placeholder', 'y')


def test_stored_config_is_not_overwritten_by_a_refused_resume(controls_main, tmp_path):
    controls_main('--seed', '1')
    before = (tmp_path / 'o.jsonl.provenance' / 'run_config.json').read_text()
    with pytest.raises(SystemExit):
        controls_main('--seed', '2')
    assert (tmp_path / 'o.jsonl.provenance' / 'run_config.json').read_text() == before


# ---- 3. clean_response -------------------------------------------------------------------------

def test_content_with_colon_first_line_is_kept():
    text = 'Here are the two scenarios to consider:\nCase A gives 3 and Case B gives 4.'
    assert semantic_edits.clean_response(text, source='Consider two scenarios.') == text
    assert semantic_edits.clean_response(text) == text


def test_real_preamble_is_still_stripped():
    assert semantic_edits.clean_response('Here is the paraphrase:\nThe force equals mass times a.') \
        == 'The force equals mass times a.'
    assert semantic_edits.clean_response('Sure:\n"Quoted text."') == 'Quoted text.'


def test_preamble_not_stripped_when_source_starts_the_same_way():
    source = 'Here is the revised sentence: add, then subtract.'
    text = 'Here is the revised sentence:\nFirst we add, then we subtract.'
    assert semantic_edits.clean_response(text, source=source) == text
    assert semantic_edits.clean_response(text, source='Add, then subtract.') == 'First we add, then we subtract.'


def test_preamble_kept_when_nothing_follows_or_it_is_long():
    assert semantic_edits.clean_response('Here is the paraphrase:\n') == 'Here is the paraphrase:'
    long_line = 'Here is ' + 'a very long introduction ' * 8 + 'to the result:\nBody.'
    assert semantic_edits.clean_response(long_line) == long_line


def test_edit_passes_source_sentence_to_cleaning():
    edit = semantic_edits.paraphrase_edit(lambda p: 'Here is the revised sentence:\nFirst add.')
    assert edit('Here is the revised sentence: add.') == 'Here is the revised sentence:\nFirst add.'
    assert edit('Add.') == 'First add.'


# ---- 6. exclusion manifest ---------------------------------------------------------------------

def _manifest(base):
    return subprocess.run([sys.executable, str(SCRIPTS / 'make_exclusion_manifest.py'), '--base', str(base)],
                          capture_output=True, text=True, cwd=ROOT)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join((r if isinstance(r, str) else json.dumps(r)) + '\n' for r in rows))


def test_manifest_lists_skipped_combinations_and_counts_bad_lines(tmp_path):
    full = [{'question_id': f'q{i}', 'error': None} for i in range(100)]
    _write(tmp_path / 'exp1_cot_gpqa_big' / 'g.jsonl', full)
    _write(tmp_path / 'exp1_cot_gpqa_small' / 'g.jsonl', full[:10])
    _write(tmp_path / 'abl_sent_gpqa_big' / 'a.jsonl', [*full[:90], 'not json {'])
    result = _manifest(tmp_path)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((tmp_path / 'excluded_questions.json').read_text())
    skipped = manifest['_skipped_combinations']
    assert sorted(skipped, key=lambda e: e['tag']) == [
        {'dataset': 'gpqa', 'tag': 'big', 'phase': 'kl', 'directory': f'{tmp_path}/kl_mask10_gpqa_big',
         'reason': 'missing_output_directory'},
        {'dataset': 'gpqa', 'tag': 'small', 'n_cot': 10, 'max_n_cot': 100,
         'reason': 'cot_coverage_below_99pct'}]
    assert manifest['_unreadable_lines'] == 1
    assert manifest['abl/gpqa/big']['n_present'] == 90
    assert 'skipped' in result.stdout.lower() and 'unreadable' in result.stdout.lower()


def test_manifest_lists_missing_output_directories_with_reason(tmp_path):
    full = [{'question_id': f'q{i}', 'error': None} for i in range(10)]
    _write(tmp_path / 'exp1_cot_gpqa_m' / 'g.jsonl', full)
    result = _manifest(tmp_path)
    assert result.returncode == 0, result.stderr
    skipped = json.loads((tmp_path / 'excluded_questions.json').read_text())['_skipped_combinations']
    assert {(e['phase'], e['reason']) for e in skipped} == {('abl', 'missing_output_directory'),
                                                            ('kl', 'missing_output_directory')}
    assert 'missing' in result.stdout.lower()
