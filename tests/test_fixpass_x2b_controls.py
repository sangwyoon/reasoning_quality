"""Fix-pass X2b: run_protocol_controls per-output provenance, resume guard and exit status."""
import json

import pytest

import run_protocol_controls as R


@pytest.fixture
def setup(monkeypatch, tmp_path):
    import llm_client
    import measures
    monkeypatch.setattr(measures, 'MC_TOP_LOGPROBS', measures.MC_TOP_LOGPROBS)  # main() sets it
    monkeypatch.setattr(measures, '_MAX_FINAL_REJECTION_RATE', measures._MAX_FINAL_REJECTION_RATE)
    monkeypatch.setattr(llm_client, 'create_client', lambda *a: None)
    monkeypatch.setattr(llm_client, 'check_reasoning_support', lambda *a, **k: None)
    state = {'error': None}

    def fake_process(client, model, item, seed, *a, **k):
        return {'question_id': item['question_id'], 'error': state['error'], 'model': model, 'seed': seed}
    monkeypatch.setattr(R, 'process_item', fake_process)
    items = tmp_path / 'items.jsonl'
    items.write_text(json.dumps({'question_id': 'q', 'prompt': 'P', 'reasoning': 'R', 'ground_truth': 'A'}) + '\n')

    def call(out='o.jsonl', model='m', items_path=items, *extra):
        R.main(['--items', str(items_path), '--model', model, '--out', str(tmp_path / out),
                '--vocab_size', '100', *extra])
    return call, state, items, tmp_path


def test_two_outputs_in_one_directory_do_not_share_provenance(setup):
    call, _, _, tmp = setup
    call('a.jsonl', 'm', setup[2], '--seed', '1')
    call('b.jsonl', 'm', setup[2], '--seed', '2')
    with pytest.raises(SystemExit):
        call('a.jsonl', 'm', setup[2], '--seed', '2')  # wrong seed for a.jsonl
    call('b.jsonl', 'm', setup[2], '--seed', '2')
    assert (tmp / 'a.jsonl.provenance' / 'run_config.json').exists()
    assert json.loads((tmp / 'a.jsonl.provenance' / 'run_config.json').read_text())['seed'] == 1


def test_resume_with_another_model_is_refused_and_keeps_the_config(setup):
    call, _, items, tmp = setup
    call('o.jsonl', 'm1', items)
    before = (tmp / 'o.jsonl.provenance' / 'run_config.json').read_text()
    with pytest.raises(SystemExit) as exc:
        call('o.jsonl', 'm2', items)
    assert exc.value.code not in (0, None)
    assert (tmp / 'o.jsonl.provenance' / 'run_config.json').read_text() == before


def test_resume_with_changed_items_is_refused(setup):
    call, _, items, tmp = setup
    call('o.jsonl', 'm', items)
    other = tmp / 'other.jsonl'
    other.write_text(json.dumps({'question_id': 'q', 'prompt': 'P', 'reasoning': 'CHANGED',
                                 'ground_truth': 'A'}) + '\n')
    with pytest.raises(SystemExit):
        call('o.jsonl', 'm', other)


def test_resume_with_changed_top_logprobs_is_refused(setup):
    call, _, items, _ = setup
    call('o.jsonl', 'm', items, '--top_logprobs', '50')
    with pytest.raises(SystemExit):
        call('o.jsonl', 'm', items, '--top_logprobs', '60')


def test_output_without_provenance_is_refused(setup):
    call, _, items, tmp = setup
    (tmp / 'o.jsonl').write_text('{"question_id": "z", "error": null}\n')
    with pytest.raises(SystemExit):
        call('o.jsonl', 'm', items)


def test_condition_errors_make_the_run_exit_nonzero(setup):
    call, state, items, _ = setup
    state['error'] = 'failed conditions: filler'
    with pytest.raises(SystemExit) as exc:
        call('o.jsonl', 'm', items)
    assert exc.value.code == 1


def test_each_record_carries_the_seed(monkeypatch):
    import measures
    seen = {}

    class C:
        pass
    monkeypatch.setattr(R, 'query_condition', lambda *a, **k: {
        'dist': {}, 'predicted': 'A', 'info': {}, 'logp_gold': -1.0, 'error': None})
    rec = R.process_item(C(), 'm', {'question_id': 'q', 'prompt': 'P', 'reasoning': 'some trace',
                                   'ground_truth': 'A'}, 13, 10, '', 100)
    assert rec['seed'] == 13
    empty = R.process_item(C(), 'm', {'question_id': 'q', 'prompt': 'P', 'reasoning': ' ',
                                     'ground_truth': 'A'}, 13, 10, '', 100)
    assert empty['seed'] == 13


# ---- final-rejection rate argument and the new final kinds -----------------------------------

@pytest.mark.parametrize('kind', ['trace_truncated', 'no_valid_choice_label'])
def test_paper_evaluation_stores_new_final_kinds_as_final(monkeypatch, tmp_path, kind):
    import measures
    import run_paper_evaluation as r
    monkeypatch.setattr(measures, '_MAX_FINAL_REJECTION_RATE', measures._MAX_FINAL_REJECTION_RATE)
    from test_paper_protocol import item, mc_evaluator
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(r, 'create_client', lambda *a: mc_evaluator().client)
    monkeypatch.setattr(r.measures, 'openai_judge', lambda *a: None)
    monkeypatch.setattr(r, 'run_item', lambda *a, **k: {
        'question_id': '001', 'step_errors': {'generation': 'x'}, 'step_error_kinds': {'generation': kind}})
    (tmp_path / 'items.jsonl').write_text(json.dumps(item()) + '\n')
    argv = ['--items', 'items.jsonl', '--out', 'a.jsonl', '--model', 'toy-1b', '--vocab-size', '1000',
            '--seed', '7', '--n-probes', '1', '--n-validation-edits', '0']
    r.main(argv)
    record = json.loads((tmp_path / 'a.jsonl').read_text().splitlines()[0])
    assert record['error_kind'] == kind and measures_is_final(record)


def measures_is_final(record):
    import measures
    return measures.is_final_error(record)


def test_both_runners_accept_and_apply_max_final_rejection_rate(monkeypatch, setup):
    import measures
    import run_paper_evaluation as r
    from test_paper_protocol import item
    seen = []
    monkeypatch.setattr(measures, 'set_max_final_rejection_rate', lambda rate: seen.append(rate))
    call, _, items, tmp = setup
    call('o.jsonl', 'm', items, '--max_final_rejection_rate', '0.2')
    assert seen == [0.2]
    monkeypatch.chdir(tmp)
    (tmp / 'p.jsonl').write_text(json.dumps(item()) + '\n{broken')
    with pytest.raises(json.JSONDecodeError):  # argparse accepted the flag; the bad manifest fails later
        r.main(['--items', 'p.jsonl', '--out', 'x.jsonl', '--model', 'toy-1b', '--vocab-size', '1000',
                '--seed', '1', '--n-probes', '1', '--n-validation-edits', '0',
                '--max_final_rejection_rate', '0.3'])
    assert seen == [0.2, 0.3]
