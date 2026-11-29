"""Paper pipeline regression tests with local fake responses; no model calls."""
import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest

import paper_protocol as pp
from analysis import evaluation_records, table4, predictive_value
from run_paper_evaluation import validate_item
from runner_stubs import client, response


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
    monkeypatch.setattr(pp.vllm_server, 'tokenize', lambda *a: [10, 11])
    monkeypatch.setattr(pp.vllm_server, 'detokenize', lambda *a: ['a', 'b'])
    calls = []
    def create(**kw):
        calls.append(kw)
        return fake_response('ab', [('a', .4), ('b', .3)])
    evaluator = pp.Evaluator(client(create), 'toy-1b', 10, judge=lambda *a: True)
    result = evaluator.measure(item(labels=None, ground_truth='ab'), generate=False)
    assert result['gold_nll'] == pytest.approx(-math.log(.4*.3)/2)
    assert result['positive_reference_probability'] is True
    assert [p['gold_token'] for p in result['positions']] == ['a', 'b']
    assert calls[1]['messages'][-1] == {'role':'assistant', 'content':'a'}
    assert calls[1]['extra_body']['continue_final_message'] is True
    assert evaluator.divergence(result, result) == 0


def test_qwen_open_uses_raw_empty_think_for_every_position(monkeypatch):
    monkeypatch.setattr(pp.vllm_server, 'tokenize', lambda *a: [10, 11])
    monkeypatch.setattr(pp.vllm_server, 'detokenize', lambda *a: ['a', 'b'])
    prefixes = []
    def raw(c, model, context, prefix, depth, vocab_size):
        prefixes.append(prefix)
        assert depth == 200
        return {'a': .4, 'b': .3}, .7
    monkeypatch.setattr(pp, 'raw_teacher_force_step', raw)
    evaluator = pp.Evaluator(None, 'Qwen/Qwen3-4B', 10)
    evaluator.measure(item(labels=None, ground_truth='ab'), generate=False)
    assert prefixes == ['', 'a']


def test_audit_rejects_unsupported_evidence_and_checks_schema():
    bad = dict(leakage=True, category='explicit_choice', evidence=['invented'], explanation='disclosed')
    result = pp.run_item(item(), mc_evaluator(), seed=1, n_probes=1, audit=lambda _: json.dumps(bad))
    assert 'verbatim' in result['step_errors']['leakage_audit'] and 'leakage' not in result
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
    monkeypatch.setattr(pp.vllm_server, 'tokenize', lambda *a: [10])
    monkeypatch.setattr(pp.vllm_server, 'detokenize', lambda *a: ['a'])
    def create(**kw):
        result = fake_response('a', [('a', .4)])
        result.choices[0].finish_reason = 'length'
        return result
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
