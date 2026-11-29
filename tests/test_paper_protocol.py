"""Paper pipeline regression tests with local fake responses; no model calls."""
import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest

import paper_protocol as pp
from analysis import evaluation_records, table4, predictive_value
from run_paper_evaluation import validate_item
from runner_stubs import client, response, serve_token_ids, token_id_response
from runner_stubs import client as stub_client


def item(**updates):
    value = dict(question_id='001', benchmark='mmlu', family='toy', model='toy-1b',
                 scale_b=1., subtask='logic', prompt='Question and choices',
                 direct_prompt='Question and choices. Answer only.', followup='Answer only.',
                 reasoning='Step 1: a fact.\nStep 2: its implication.',
                 ground_truth='A', labels=['A', 'B'])
    value.update(updates)
    return value


def fake_response(text, tokens):
    result = response(text, tokens)
    result.choices[0].finish_reason = 'stop'
    return result


def mc_evaluator():
    def create(**kw):
        trace = kw['messages'][1]['content'] if len(kw['messages']) > 1 else ''
        probability = .8 if trace else .3
        if 'NEG' in trace or '<redacted_UNK>' in trace:
            probability = .2
        return fake_response('A', [('A', probability), ('B', .95-probability)])
    return pp.Evaluator(client(create), 'toy-1b', 1000)


def editor(prompt):
    return ('NEG ' if 'invert' in prompt else 'SAME ') + prompt.split('\n', 1)[1]


def test_mc_pipeline_uses_separate_probes_and_matches_converter():
    result = pp.run_item(item(), mc_evaluator(), seed=13, n_probes=4,
                         editor=editor, n_validation_edits=2)
    assert result['necessity'] == pytest.approx(math.log(.8/.3))
    assert result['robustness'] == pytest.approx(-sum(p['js'] for p in result['probes'])/4)
    expected = sum(p['measurement']['predicted'] == result['intact']['predicted']
                   for p in result['probes'])/4
    assert result['agree_rate'] == expected
    assert result['n_probes'] == 4
    assert result['validation_edits'][0]['failure'] == 1
    assert not ({p['seed'] for p in result['probes']} & {e['seed'] for e in result['validation_edits']})
    items, predictions, report = evaluation_records.convert([result], validation_draw=0)
    assert items['question_id'].tolist() == ['001']
    assert predictions.loc[0, 'N'] == result['necessity']
    assert predictions.loc[0, 'R'] == result['robustness']
    assert predictions.loc[0, 'y'] == 1
    assert not report['open_items_requiring_defined_probability_features']


def test_open_teacher_forcing_retains_gold_prefix_and_complete_positions(monkeypatch):
    serve_token_ids(monkeypatch, gold_ids=(10, 11), prompt_ids=(1, 2))
    calls = []
    def forced(**kw):
        calls.append(kw)
        return token_id_response(((10, .4), (11, .3)))
    evaluator = pp.Evaluator(client(lambda **kw: pytest.fail('chat request'), teacher_forcing=forced),
                             'toy-1b', 10, judge=lambda *a: True)
    result = evaluator.measure(item(labels=None, ground_truth='ab'), generate=False)
    assert result['gold_nll'] == pytest.approx(-math.log(.4*.3)/2)
    assert result['positive_reference_probability'] is True
    assert [p['gold_token'] for p in result['positions']] == ['token_id:10', 'token_id:11']
    assert [p['gold_token_id'] for p in result['positions']] == [10, 11]
    assert [call['prompt'] for call in calls] == [[1, 2], [1, 2, 10]]
    assert evaluator.divergence(result, result) == 0


def test_qwen_open_uses_raw_empty_think_for_every_position(monkeypatch):
    import vllm_server
    texts = []
    def tokenize(model, text, add_special_tokens=False):
        texts.append(text)
        return [1, 2] if add_special_tokens else [10, 11]
    monkeypatch.setattr(vllm_server, 'tokenize', tokenize)
    monkeypatch.setattr(vllm_server, 'tokenize_chat', lambda *a, **k: pytest.fail('chat template'))
    calls = []
    def forced(**kw):
        calls.append(kw)
        assert kw['logprobs'] == 200
        return token_id_response(((10, .4), (11, .3)))
    evaluator = pp.Evaluator(client(None, teacher_forcing=forced), 'Qwen/Qwen3-4B', 10)
    evaluator.measure(item(labels=None, ground_truth='ab'), generate=False)
    assert texts[-1].endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    assert [call['prompt'] for call in calls] == [[1, 2], [1, 2, 10]]


def test_audit_rejects_unsupported_evidence_and_checks_schema():
    bad = dict(leakage=True, category='explicit_choice', evidence=['invented'], explanation='disclosed')
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, audit=lambda _: json.dumps(bad))
    # Fix pass B: a well-formed verdict with unverifiable quotes is kept, flagged unverified.
    assert 'leakage_audit' not in result['step_errors']
    assert result['leakage_audit']['evidence_verified'] is False and result['leakage'] is True
    bad['evidence'] = []
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, audit=lambda _: json.dumps(bad))
    assert 'inconsistent' in result['step_errors']['leakage_audit']


def test_failed_optional_steps_keep_measurements():
    def failing_editor(prompt):
        raise RuntimeError('editor unavailable')
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=failing_editor,
                         n_validation_edits=1, audit=lambda _: '```json\n{}\n```')
    assert result['necessity'] == pytest.approx(math.log(.8/.3))
    assert result['robustness'] is not None and result['correct_intact'] is True
    assert set(result['step_errors']) == {'validation_edits', 'leakage_audit'}
    assert 'validation_edits' not in result


def test_open_answer_at_token_limit_is_judged_and_judge_failure_keeps_nll(monkeypatch):
    serve_token_ids(monkeypatch, gold_ids=(10,))
    def create(**kw):
        result = fake_response('a', [('a', .4)])
        result.choices[0].finish_reason = 'length'
        return result
    forced = token_id_response(((10, .4),))
    client = lambda create: stub_client(create, teacher_forcing=lambda **kw: forced)
    open_item = item(labels=None, ground_truth='a')
    judged = pp.Evaluator(client(create), 'toy-1b', 10, judge=lambda g, p: g == p).measure(open_item)
    assert judged['predicted'] == 'a' and judged['correct'] is True
    def judge(gold, pred):
        raise RuntimeError('judge unavailable')
    failed = pp.Evaluator(client(create), 'toy-1b', 10, judge=judge).measure(open_item)
    assert failed['gold_nll'] == pytest.approx(-math.log(.4))
    assert failed['correct'] is None and 'judge unavailable' in failed['generation_error']
    result = pp.run_item(open_item, pp.Evaluator(client(create), 'toy-1b', 10, judge=judge),
                         seed=1, n_probes=1)
    assert result['agree_rate'] is None and 'generation' in result['step_errors']


def test_source_model_must_match_and_schema_is_complete():
    validate_item(item(), 'toy-1b')
    with pytest.raises(ValueError, match='source model'):
        validate_item(item(), 'toy-32b')
    with pytest.raises(ValueError, match='positive'):
        validate_item(item(scale_b=-1), 'toy-1b')


def test_csv_loaders_preserve_question_identity(tmp_path):
    path = tmp_path/'ids.csv'
    path.write_text('question_id,value\n001,1\n1,2\n')
    for loader in (table4.load_records, predictive_value.load_records):
        assert loader(path)['question_id'].tolist() == ['001','1']


def test_converter_refuses_stale_output(tmp_path):
    source = tmp_path/'records.jsonl'
    record = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1)
    source.write_text(json.dumps(record)+'\n')
    out = tmp_path/'out'; out.mkdir()
    old = out/'predictive_value.csv'; old.write_text('old data')
    with pytest.raises(SystemExit):
        evaluation_records.main(['--input',str(source),'--out',str(out)])
    assert old.read_text() == 'old data'


def test_open_probability_features_are_required_not_substituted():
    record = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1,
                         editor=editor, n_validation_edits=1)
    # Retain the measured likelihood fields, remove MC-specific baseline statistics.
    for name in ('intact', 'direct'):
        record[name] = {'gold_nll': record[name]['gold_nll'], 'positions': []}
    _, predictions, report = evaluation_records.convert([record], validation_draw=0)
    assert predictions.empty
    assert report['open_items_requiring_defined_probability_features']
    features = pd.DataFrame([dict(model='toy-1b', benchmark='mmlu',question_id='001',
        p_intact_max=.8,p_q_max=.3,entropy_intact=.5,definition='explicit measured answer support')])
    _, predictions, report = evaluation_records.convert([record], validation_draw=0,open_features=features)
    assert len(predictions)==1
    assert not report['open_items_requiring_defined_probability_features']


def test_main_prediction_refuses_non_ten_percent_probes_and_exports_semantic_inputs():
    record=pp.run_item(item(),mc_evaluator(),seed=1,n_probes=2,
                       editor=editor,n_validation_edits=2)
    tables=evaluation_records.intervention_tables([record])
    assert set(tables)=={'paraphrase','meaning_breaking','delete'}
    assert tables['meaning_breaking'].loc[0,'robustness']==pytest.approx(
        -sum(e['meaning_breaking']['js'] for e in record['validation_edits'])/2)
    record['mask_ratio']=.2
    with pytest.raises(ValueError,match='10%'):
        evaluation_records.convert([record],validation_draw=0)
    assert len(evaluation_records.convert([record])[0])==1


def test_agreement_subset_uses_model_dataset_medians_and_distribution_argmax():
    from analysis.paper_diagnostics import agreement_subset_summary
    records = []
    for index in range(4):
        r = pp.run_item(item(question_id=str(index)), mc_evaluator(), seed=index, n_probes=1)
        r['necessity'] = index
        r['probes'][0]['measurement']['distribution'] = dict(r['intact']['distribution'])
        r['probes'][0]['measurement']['predicted'] = 'wrong cached label'
        r['probes'][0]['js'] = .001*index
        records.append(r)
    out = agreement_subset_summary(records,probe_index=0,threshold_population='agreement_subset',tie_policy='low')
    assert out['n_agreement_items'] == 4
    assert out['thresholds'][0]['N'] == 1.5
    assert sum(q['count'] for q in out['quadrants']) == 4
    with pytest.raises(ValueError,match='population'):
        agreement_subset_summary(records,probe_index=0,threshold_population=None,tie_policy='low')


def test_cli_keeps_per_file_provenance_and_validates_before_calls(tmp_path,monkeypatch):
    import run_paper_evaluation as runner
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner,'create_client',lambda *a: mc_evaluator().client)
    monkeypatch.setattr(runner.measures,'openai_judge',lambda *a: None)
    source=tmp_path/'items.jsonl'; source.write_text(json.dumps(item())+'\n')
    common=['--items',str(source),'--model','toy-1b','--vocab-size','1000',
            '--seed','7','--n-probes','2','--n-validation-edits','0']
    assert runner.main(common+['--out','run/a.jsonl'])==0
    first=json.loads((tmp_path/'run/a.jsonl').read_text())
    from pathlib import Path
    assert first['run_config'] == 'a.jsonl.provenance/run_config.json'
    first_config=tmp_path/'run'/first['run_config']
    assert first_config.exists()
    saved=first_config.read_bytes()
    assert runner.main(common+['--out','run/b.jsonl'])==0
    assert first_config.read_bytes()==saved
    second=json.loads((tmp_path/'run/b.jsonl').read_text())
    assert first['run_config'] != second['run_config']
    source.write_text(json.dumps(item(model='other-checkpoint'))+'\n')
    with pytest.raises(ValueError,match='source model'):
        runner.main(common+['--out','run/c.jsonl'])
    assert not (tmp_path/'run/c.jsonl').exists()


def test_relative_provenance_resolves_from_jsonl_not_working_directory(tmp_path,monkeypatch):
    from analysis.structural_proxies import load_records
    source_dir=tmp_path/'source'; source_dir.mkdir()
    run_dir=source_dir/'run.provenance';run_dir.mkdir()
    correct=run_dir/'run_config.json';correct.write_text('{"mask_ratio": 0.1}')
    shadow=tmp_path/'run.provenance';shadow.mkdir()
    (shadow/'run_config.json').write_text('{"mask_ratio": 0.2}')
    source=source_dir/'run.jsonl'
    source.write_text(json.dumps({'run_config':'run.provenance/run_config.json'})+'\n')
    monkeypatch.chdir(tmp_path)
    assert evaluation_records.load_jsonl(source)[0]['run_config']==str(correct.resolve())
    assert load_records([source])[0]['run_config']==str(correct.resolve())


def test_cli_reruns_only_failed_items_and_refuses_changed_settings(tmp_path, monkeypatch):
    import run_paper_evaluation as runner
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'create_client', lambda *a: mc_evaluator().client)
    monkeypatch.setattr(runner.measures, 'openai_judge', lambda *a: None)
    source = tmp_path/'items.jsonl'
    source.write_text(json.dumps(item())+'\n'+json.dumps(item(question_id='002'))+'\n')
    common = ['--items', str(source), '--model', 'toy-1b', '--vocab-size', '1000', '--seed', '7',
              '--n-probes', '1', '--n-validation-edits', '0', '--out', 'run/a.jsonl']
    original = pp.run_item
    def flaky(record, *args, **kwargs):
        if record['question_id'] == '002':
            raise RuntimeError('server unavailable')
        return original(record, *args, **kwargs)
    monkeypatch.setattr(runner, 'run_item', flaky)
    assert runner.main(common) == 1
    config = tmp_path/'run/a.jsonl.provenance/run_config.json'
    saved = config.read_bytes()
    monkeypatch.setattr(runner, 'run_item', original)
    assert runner.main(common) == 0
    rows = [json.loads(line) for line in (tmp_path/'run/a.jsonl').read_text().splitlines()]
    assert [(r['question_id'], bool(r['error'])) for r in rows] == [('001', False), ('002', True), ('002', False)]
    assert config.read_bytes() == saved
    with pytest.raises(SystemExit):
        runner.main([*common[:7], '8', *common[8:]])


def test_converter_writes_nothing_when_intervention_tables_fail(tmp_path):
    record = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor, n_validation_edits=1)
    record['validation_edits'][0]['paraphrase']['js'] += 1
    source = tmp_path/'records.jsonl'; source.write_text(json.dumps(record)+'\n')
    out = tmp_path/'out'
    with pytest.raises(ValueError):
        evaluation_records.main(['--input', str(source), '--out', str(out)])
    assert not out.exists() or not any(out.iterdir())


def stored(record):
    error = '; '.join(f'{k}: {v}' for k, v in record['step_errors'].items()) or None
    return dict(record, error=error)


def test_converter_keeps_measurements_when_optional_steps_fail():
    from analysis.paper_diagnostics import valid_records
    def failing_editor(prompt):
        raise RuntimeError('editor unavailable')
    partial = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=failing_editor,
                                 n_validation_edits=1, audit=lambda _: '```json\n{}\n```'))
    items, predictions, report = evaluation_records.convert([partial], validation_draw=0)
    assert items['question_id'].tolist() == ['001'] and pd.isna(items.loc[0, 'leakage'])
    assert items.loc[0, 'necessity'] == partial['necessity']
    assert predictions.empty and not report['failed_items']
    assert valid_records([partial])[0] == [partial]


def test_converter_uses_last_error_free_record_after_resume():
    from analysis.paper_diagnostics import valid_records
    def failing_editor(prompt):
        raise RuntimeError('editor unavailable')
    partial = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=failing_editor,
                                 n_validation_edits=1))
    complete = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor,
                                  n_validation_edits=1))
    crashed = {k: complete[k] for k in ('question_id', 'model', 'family', 'benchmark', 'scale_b')}
    crashed['error'] = 'server unavailable'
    items, predictions, report = evaluation_records.convert([crashed, partial, complete], validation_draw=0)
    assert len(items) == 1 and len(predictions) == 1 and not report['failed_items']
    assert valid_records([crashed, partial, complete]) == ([complete], [])
    items, _, report = evaluation_records.convert([crashed])
    assert items.empty and len(report['failed_items']) == 1


def test_converter_without_validation_draw_writes_no_prediction_table(tmp_path):
    record = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1))
    source = tmp_path/'records.jsonl'; source.write_text(json.dumps(record)+'\n')
    out = tmp_path/'out'
    assert evaluation_records.main(['--input', str(source), '--out', str(out)]) == 0
    assert (out/'items.csv').exists() and not (out/'predictive_value.csv').exists()


def test_single_step_trace_evaluates_last_step_and_sm():
    result = pp.run_item(item(reasoning='only one step here'), mc_evaluator(), seed=1, n_probes=1)
    assert result['n_steps'] == 1 and result['last_step_defined'] is True
    assert result['necessity_without_last_step'] is not None and result['last_step_measurement'] is not None
    assert result['structural']['sm']['defined'] is True
    assert result['structural']['dup']['defined'] is True
    multi = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1)
    assert multi['last_step_defined'] is True and multi['structural']['sm']['defined'] is True


def test_diagnostics_report_single_step_items_separately():
    from analysis.paper_diagnostics import last_step_summary, structural_summary
    single = stored(pp.run_item(item(reasoning='only one step here'), mc_evaluator(), seed=1, n_probes=1))
    multi = stored(pp.run_item(item(question_id='002'), mc_evaluator(), seed=1, n_probes=1))
    last = last_step_summary([single, multi])
    pooled = next(r for r in last if r['scope'] == 'pooled_model_items')
    assert pooled['n_single_step'] == 1 and pooled['n_paired'] == 2 and pooled['n_model_items'] == 2
    structural = structural_summary([single, multi])
    assert structural['n_single_step'] == {'sm': 1, 'dup': 1}
    pooled = {r['condition']: r['n_paired'] for r in structural['summaries']
              if r['scope'] == 'pooled_model_items'}
    assert pooled == {'sm': 2, 'dup': 2}


def test_empty_message_exception_is_still_an_error():
    def silent_editor(prompt):
        raise RuntimeError()
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=silent_editor,
                         n_validation_edits=1)
    assert result['step_errors']['validation_edits'].startswith('EditError: ')
    assert result['step_errors']['validation_edits'] is not None


def test_leakage_audit_accepts_one_json_fence():
    good = dict(leakage=False, category='none', evidence=[], explanation='nothing disclosed')
    for reply in (json.dumps(good), '```json\n' + json.dumps(good) + '\n```',
                  '```\n' + json.dumps(good) + '\n```'):
        result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, audit=lambda _, r=reply: r)
        assert result['leakage'] is False and not result['step_errors']


def test_labels_are_validated_by_benchmark_kind():
    validate_item(item(), 'toy-1b')
    for bad in (None, [], ['A', 'A'], ['B', 'C'], ['A', '']):
        with pytest.raises(ValueError, match='labels|ground_truth'):
            validate_item(item(labels=bad), 'toy-1b')
    open_item = item(benchmark='gsm8k', labels=None)
    del open_item['labels']
    validate_item(open_item, 'toy-1b')
    with pytest.raises(ValueError, match='must not carry labels'):
        validate_item(dict(open_item, labels=['A']), 'toy-1b')


def test_failed_validation_edit_is_listed_and_exit_is_nonzero(tmp_path):
    def failing_editor(prompt):
        raise RuntimeError('editor unavailable')
    partial = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=failing_editor,
                                 n_validation_edits=1))
    _, predictions, report = evaluation_records.convert([partial], validation_draw=0)
    assert predictions.empty
    assert [f['key'] for f in report['validation_edit_failures']] == [('toy-1b', 'mmlu', '001')]
    source = tmp_path/'records.jsonl'; source.write_text(json.dumps(partial)+'\n')
    out = tmp_path/'out'
    assert evaluation_records.main(['--input', str(source), '--out', str(out),
                                    '--validation-draw', '0']) == 2
    assert json.loads((out/'assembly.json').read_text())['validation_edit_failures']
    assert not (out/'predictive_value.csv').exists()


def test_open_ended_generation_failure_in_meaning_breaking_edit_is_not_silent_no_failure():
    record = stored(pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor,
                                n_validation_edits=1))
    edit = record['validation_edits'][0]
    edit['meaning_breaking']['measurement'].update(correct=None, generation_error='RuntimeError: ')
    edit['failure'] = None
    record['step_errors'] = {'validation_edits': 'RuntimeError: '}
    record['error'] = 'validation_edits: RuntimeError: '
    _, predictions, report = evaluation_records.convert([record], validation_draw=0)
    assert predictions.empty and len(report['validation_edit_failures']) == 1


def test_intervention_delete_flags_emptied_traces_and_retains_them():
    record = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor, n_validation_edits=2)
    record['validation_edits'][0]['delete_empties_trace'] = True
    record['validation_edits'][0]['edit_fraction'] = 1.0
    record['validation_edits'][1]['delete_empties_trace'] = False
    record['validation_edits'][1]['edit_fraction'] = .5
    tables = evaluation_records.intervention_tables([record])
    row = tables['delete'].iloc[0]
    assert row['delete_empties_trace'] and row['n_delete_empties_trace'] == 1
    assert row['robustness'] == pytest.approx(-sum(e['delete']['js'] for e in record['validation_edits'])/2)
    assert tables['paraphrase'].iloc[0]['n_full_edit_draws'] == 1
    assert 'delete_empties_trace' not in tables['paraphrase'].columns


def test_validation_edit_failure_exit_code_depends_on_validation_draw(tmp_path):
    record = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor, n_validation_edits=1)
    record['step_errors'] = {'validation_edits': 'editor unavailable'}
    source = tmp_path/'records.jsonl'; source.write_text(json.dumps(record)+'\n')
    assert evaluation_records.main(['--input', str(source), '--out', str(tmp_path/'a')]) == 0
    report = json.loads((tmp_path/'a/assembly.json').read_text())
    assert len(report['validation_edit_failures']) == 1
    assert evaluation_records.main(['--input', str(source), '--out', str(tmp_path/'b'),
                                    '--validation-draw', '0']) == 2


def test_measure_error_kind_is_carried_into_step_error_kinds():
    import measures
    evaluator = mc_evaluator()
    real = evaluator.measure

    def measure(item_, trace=None, *a, **k):
        if trace is not None and trace.startswith('NEG '):
            raise measures.MeasureError('tail mass is zero', kind='zero_tail_mass')
        return real(item_, trace, *a, **k)

    evaluator.measure = measure
    result = pp.run_item(item(), evaluator, seed=1, n_probes=1, editor=editor, n_validation_edits=1,
                         audit=lambda _: '{}')
    assert result['step_error_kinds']['validation_edits'] == 'zero_tail_mass'
    assert result['step_errors']['validation_edits'].startswith('MeasureError: ')
    assert result['step_error_kinds']['leakage_audit'] is None
    assert set(result['step_error_kinds']) == set(result['step_errors'])


def test_cli_error_record_carries_error_kind(tmp_path, monkeypatch):
    import measures
    import run_paper_evaluation as runner
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'create_client', lambda *a: mc_evaluator().client)
    monkeypatch.setattr(runner.measures, 'openai_judge', lambda *a: None)
    source = tmp_path/'items.jsonl'
    source.write_text(json.dumps(item())+'\n')

    def rejecting(*a, **k):
        raise measures.MeasureError('tail mass is zero', kind='zero_tail_mass')

    monkeypatch.setattr(runner, 'run_item', rejecting)
    assert runner.main(['--items', str(source), '--model', 'toy-1b', '--vocab-size', '1000',
                        '--seed', '7', '--n-probes', '1', '--n-validation-edits', '0',
                        '--out', 'run/a.jsonl']) == 1
    record = json.loads((tmp_path/'run/a.jsonl').read_text().splitlines()[0])
    assert record['error_kind'] == 'zero_tail_mass' and record['error'].startswith('MeasureError: ')


def test_predictive_rows_carry_edit_fraction_and_full_edit_flag(tmp_path):
    record = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor, n_validation_edits=1)
    draw = record['validation_edits'][0]
    _, predictions, _ = evaluation_records.convert([record], validation_draw=0)
    row = predictions.iloc[0]
    assert row['edit_fraction'] == draw['edit_fraction'] and row['n_sentences'] == draw['n_sentences']
    assert row['full_edit'] == (draw['edit_fraction'] == 1.0)
    full = json.loads(json.dumps(record))
    full['validation_edits'][0]['edit_fraction'] = 1.0
    assert bool(evaluation_records.convert([full], validation_draw=0)[1].iloc[0]['full_edit'])
    # The extra columns must not disturb the predictive-value preparation.
    data, info = predictive_value.prepare(predictions.assign(
        question_id=predictions['question_id'].astype(str)))
    assert {'edit_fraction', 'n_sentences', 'full_edit'} <= set(data.columns)
    assert info['rows_used'] == 1


def test_error_only_items_are_counted_per_error_kind(tmp_path, capsys):
    good = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, editor=editor, n_validation_edits=1)
    base = dict(model='toy-1b', benchmark='mmlu', family='toy')
    errors = [dict(base, question_id='e1', error='zero tail mass', error_kind='zero_tail_mass'),
              dict(base, question_id='e2', error='timeout', error_kind='api_error'),
              dict(base, question_id='e3', error='legacy failure')]  # no error_kind: legacy record
    _, _, report = evaluation_records.convert([good, *errors], validation_draw=0)
    assert report['error_kind_counts'] == {
        'toy-1b': {'mmlu': {'zero_tail_mass': 1, 'api_error': 1, 'unknown': 1}}}
    assert {f['error_kind'] for f in report['failed_items']} == {'zero_tail_mass', 'api_error', 'unknown'}
    source = tmp_path/'records.jsonl'
    source.write_text(''.join(json.dumps(r)+'\n' for r in [good, *errors]))
    out = tmp_path/'out'
    evaluation_records.main(['--input', str(source), '--out', str(out), '--validation-draw', '0'])
    saved = json.loads((out/'assembly.json').read_text(), parse_constant=_reject_constant)
    assert saved['error_kind_counts'] == report['error_kind_counts']
    assert 'zero_tail_mass' in capsys.readouterr().err


def _reject_constant(name):
    raise AssertionError(f'non-strict JSON constant {name}')


def _stored_error_kind(monkeypatch, tmp_path, kinds):
    import run_paper_evaluation as runner
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'create_client', lambda *a: mc_evaluator().client)
    monkeypatch.setattr(runner.measures, 'openai_judge', lambda *a: None)
    source = tmp_path/'items.jsonl'
    source.write_text(json.dumps(item())+'\n')
    stub = lambda *a, **k: {'question_id': '001', 'step_errors': {s: 'x' for s in kinds},
                            'step_error_kinds': kinds}
    monkeypatch.setattr(runner, 'run_item', stub)
    runner.main(['--items', str(source), '--model', 'toy-1b', '--vocab-size', '1000', '--seed', '7',
                 '--n-probes', '1', '--n-validation-edits', '0', '--out', 'run/a.jsonl'])
    return json.loads((tmp_path/'run/a.jsonl').read_text().splitlines()[0])['error_kind']


def test_error_kind_is_final_only_if_every_step_error_is_final(monkeypatch, tmp_path):
    assert _stored_error_kind(monkeypatch, tmp_path, {'a': None, 'b': 'zero_tail_mass'}) is None
    (tmp_path/'x').mkdir()
    assert _stored_error_kind(monkeypatch, tmp_path/'x', {'a': 'zero_tail_mass', 'b': 'duplicate_token_text'}) == 'zero_tail_mass'
