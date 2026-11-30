"""Reader/generator experiment: role config, masking identity, runner guards, paired analysis."""
import json
import math

import numpy as np
import pytest

import paper_protocol as pp
import reader_generator as rg
import run_reader_generator as runner
from analysis import reader_generator as arg
from runner_stubs import client, response

ROLES = {'families': {'toy': {
    'small': {'model': 'toy-1b', 'scale_b': 1.0},
    'middle': {'model': 'toy-4b', 'scale_b': 4.0},
    'large': {'model': 'toy-12b', 'scale_b': 12.0}}}}


def item(**updates):
    value = dict(question_id='q1', benchmark='gpqa', family='toy', model='toy-4b', scale_b=4.0,
                 subtask='physics', prompt='Question and choices', direct_prompt='Question. Answer only.',
                 followup='Answer only.', reasoning='Step 1: alpha beta gamma.\nStep 2: delta epsilon.',
                 ground_truth='A', labels=['A', 'B', 'C', 'D'])
    value.update(updates)
    return value


def mc_client(seen=None, strength=.8):
    def create(**kw):
        trace = kw['messages'][1]['content'] if len(kw['messages']) > 1 else ''
        if seen is not None:
            seen.append((kw['model'], trace))
        p = strength if trace else .3
        if '<redacted_UNK>' in trace:
            p -= .1
        r = response('A', [('A', p), ('B', .9 - p)])
        r.choices[0].finish_reason = 'stop'
        return r
    return client(create)


def write_roles(tmp_path, roles=ROLES):
    path = tmp_path / 'roles.json'
    path.write_text(json.dumps(roles))
    return path


# ---- role configuration ----

def test_roles_require_all_three_roles_and_increasing_scale(tmp_path):
    loaded = rg.load_roles(write_roles(tmp_path))
    assert loaded.role_of('toy-12b') == ('toy', 'large')
    broken = json.loads(json.dumps(ROLES))
    del broken['families']['toy']['large']
    with pytest.raises(ValueError, match='small, middle and large'):
        rg.load_roles(write_roles(tmp_path, broken))
    broken = json.loads(json.dumps(ROLES))
    broken['families']['toy']['small']['scale_b'] = 20.0
    with pytest.raises(ValueError, match='increase'):
        rg.load_roles(write_roles(tmp_path, broken))


def test_example_config_with_placeholders_is_refused():
    from pathlib import Path
    example = Path(rg.__file__).resolve().parent / 'configs' / 'reader_generator_roles.example.json'
    with pytest.raises(ValueError, match='example|placeholder'):
        rg.load_roles(example)
    data = json.loads(example.read_text())
    data.pop('example', None)
    with pytest.raises(ValueError, match='placeholder'):
        rg.parse_roles(data)


def test_role_pair_must_include_the_middle_checkpoint(tmp_path):
    roles = rg.load_roles(write_roles(tmp_path))
    assert roles.pair('toy-1b', 'toy-4b') == ('toy', 'small', 'middle')
    assert roles.pair('toy-4b', 'toy-12b') == ('toy', 'middle', 'large')
    with pytest.raises(ValueError, match='middle'):
        roles.pair('toy-1b', 'toy-12b')
    with pytest.raises(ValueError, match='not listed'):
        roles.pair('other', 'toy-4b')


# ---- masking identity ----

def test_mask_seed_depends_on_question_and_trace_not_reader():
    a = rg.mask_seed(0, 'gpqa', 'q1', 'trace one', 0)
    assert a == rg.mask_seed(0, 'gpqa', 'q1', 'trace one', 0)
    assert a != rg.mask_seed(0, 'gpqa', 'q1', 'trace two', 0)
    assert a != rg.mask_seed(0, 'gpqa', 'q2', 'trace one', 0)
    assert a != rg.mask_seed(0, 'gpqa', 'q1', 'trace one', 1)
    assert 'reader' not in rg.mask_seed.__code__.co_varnames


def test_readers_receive_identical_masked_traces_and_own_direct_baseline():
    seen_small, seen_middle = [], []
    small = pp.Evaluator(mc_client(seen_small, strength=.5), 'toy-1b', 1000)
    middle = pp.Evaluator(mc_client(seen_middle, strength=.8), 'toy-4b', 1000)
    rs = rg.measure_reader_item(item(), small, seed=3, n_probes=3, mask_ratio=.5)
    rm = rg.measure_reader_item(item(), middle, seed=3, n_probes=3, mask_ratio=.5)
    assert [p['trace'] for p in rs['probes']] == [p['trace'] for p in rm['probes']]
    assert rs['probe_trace_sha256'] == rm['probe_trace_sha256']
    assert rs['trace_sha256'] == rm['trace_sha256']
    assert {m for m, _ in seen_small} == {'toy-1b'} and {m for m, _ in seen_middle} == {'toy-4b'}
    # direct baseline is each reader's own (direct prompt, empty trace)
    assert rs['necessity'] == pytest.approx(math.log(.5 / .3))
    assert rm['necessity'] == pytest.approx(math.log(.8 / .3))
    assert rm['robustness'] == pytest.approx(-sum(p['js'] for p in rm['probes']) / 3)


# ---- runner ----

def run_cli(tmp_path, monkeypatch, items, reader, extra=()):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'create_client', lambda *a: mc_client())
    monkeypatch.setattr(runner, 'check_reasoning_support', lambda *a, **k: None)
    source = tmp_path / 'items.jsonl'
    source.write_text(''.join(json.dumps(i) + '\n' for i in items))
    args = ['--items', str(source), '--reader-model', reader, '--roles', str(write_roles(tmp_path)),
            '--vocab-size', '1000', '--seed', '0', '--n-probes', '2', '--out', 'run/out.jsonl', *extra]
    return runner.main(args)


def test_runner_accepts_other_reader_and_records_roles(tmp_path, monkeypatch):
    assert run_cli(tmp_path, monkeypatch, [item()], 'toy-1b') == 0
    record = json.loads((tmp_path / 'run/out.jsonl').read_text())
    assert (record['reader_model'], record['reader_role']) == ('toy-1b', 'small')
    assert (record['generator_model'], record['generator_role']) == ('toy-4b', 'middle')
    assert record['error'] is None and math.isfinite(record['necessity'])


def test_runner_refuses_non_middle_pairs_and_other_benchmarks(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_cli(tmp_path, monkeypatch, [item(model='toy-12b', scale_b=12.0)], 'toy-1b')
    with pytest.raises(SystemExit):
        run_cli(tmp_path, monkeypatch, [item(benchmark='mmlu')], 'toy-1b')
    with pytest.raises(SystemExit):
        run_cli(tmp_path, monkeypatch, [item(scale_b=5.0)], 'toy-1b')
    assert not (tmp_path / 'run/out.jsonl').exists()


def test_runner_resumes_only_failed_items_and_refuses_changed_settings(tmp_path, monkeypatch):
    original = rg.measure_reader_item

    def flaky(record, *a, **k):
        if record['question_id'] == 'q2':
            raise RuntimeError('server unavailable')
        return original(record, *a, **k)
    monkeypatch.setattr(runner, 'measure_reader_item', flaky)
    items = [item(), item(question_id='q2')]
    assert run_cli(tmp_path, monkeypatch, items, 'toy-1b') == 1
    monkeypatch.setattr(runner, 'measure_reader_item', original)
    assert run_cli(tmp_path, monkeypatch, items, 'toy-1b') == 0
    rows = [json.loads(l) for l in (tmp_path / 'run/out.jsonl').read_text().splitlines()]
    assert [(r['question_id'], r['error'] is None) for r in rows] == [('q1', True), ('q2', False), ('q2', True)]
    with pytest.raises(SystemExit):
        run_cli(tmp_path, monkeypatch, items, 'toy-1b', extra=['--mask-ratio', '0.2'])


# ---- analysis ----

def cell_record(family, benchmark, qid, reader, generator, n, r, trace='t', probes=('m1',)):
    return dict(family=family, benchmark=benchmark, question_id=qid, reader_role=reader,
                generator_role=generator, reader_model=f'{family}-{reader}',
                generator_model=f'{family}-{generator}', necessity=n, robustness=r, error=None,
                trace_sha256=trace + generator, probe_trace_sha256=[p + generator for p in probes])


def synthetic(families=('f1', 'f2'), benchmarks=('gpqa', 'math_t'), n_q=6):
    rows = []
    for fi, fam in enumerate(families):
        for bi, bench in enumerate(benchmarks):
            for q in range(n_q):
                base = q * .01
                rows += [cell_record(fam, bench, str(q), 'middle', 'middle', 1 + base + fi + bi, -.01),
                         cell_record(fam, bench, str(q), 'small', 'middle', .8 + base + fi + bi, -.02),
                         cell_record(fam, bench, str(q), 'large', 'middle', .9 + base + fi + bi, -.005),
                         cell_record(fam, bench, str(q), 'middle', 'small', .7 + base + fi + bi, -.03),
                         cell_record(fam, bench, str(q), 'middle', 'large', .95 + base + fi + bi, -.012)]
    return rows


def test_paired_differences_are_equal_weight_means_with_bootstrap_ci():
    report = arg.analyze(synthetic(), n_boot=200, seed=0)
    est = {row['comparison']: row for row in report['comparisons']}
    small = est['fixed_trace_middle_minus_small_reader']
    assert small['necessity']['estimate'] == pytest.approx(.2)
    assert small['robustness']['estimate'] == pytest.approx(.01)
    assert small['necessity']['ci95'][0] <= .2 <= small['necessity']['ci95'][1]
    assert est['fixed_reader_middle_minus_small_generator']['necessity']['estimate'] == pytest.approx(.3)
    assert est['fixed_reader_middle_minus_large_generator']['robustness']['estimate'] == pytest.approx(.002)
    assert report['weighting'].startswith('equal')


def test_equal_weighting_ignores_question_counts():
    rows = [r for r in synthetic(families=('f1',), n_q=6)
            if not (r['benchmark'] == 'math_t' and int(r['question_id']) > 1)]
    # make the gpqa difference 0.2 and the math difference 0.4
    for r in rows:
        if r['benchmark'] == 'math_t' and r['reader_role'] == 'small':
            r['necessity'] -= .2
    est = {row['comparison']: row for row in arg.analyze(rows, n_boot=50, seed=0)['comparisons']}
    assert est['fixed_trace_middle_minus_small_reader']['necessity']['estimate'] == pytest.approx(.3)


def test_fixed_trace_comparison_refuses_different_masked_traces():
    rows = synthetic(families=('f1',), benchmarks=('gpqa',), n_q=2)
    rows[1]['probe_trace_sha256'] = ['different']
    with pytest.raises(ValueError, match='identical'):
        arg.analyze(rows, n_boot=10, seed=0)


def test_duplicate_valid_records_and_errored_records():
    rows = synthetic(families=('f1',), benchmarks=('gpqa',), n_q=3)
    with pytest.raises(ValueError, match='duplicate'):
        arg.analyze(rows + [dict(rows[0])], n_boot=10, seed=0)
    errored = dict(rows[0], error='boom', necessity=None)
    report = arg.analyze(rows + [errored], n_boot=10, seed=0)
    assert report['n_excluded_error_records'] == 1


def test_one_checkpoint_per_family_role():
    rows = synthetic(families=('f1',), benchmarks=('gpqa',), n_q=2)
    rows[1] = dict(rows[1], reader_model='another-small')
    with pytest.raises(ValueError, match='two checkpoints'):
        arg.analyze(rows, n_boot=10, seed=0)


def test_bootstrap_is_deterministic_given_seed():
    a = arg.analyze(synthetic(), n_boot=100, seed=5)
    b = arg.analyze(synthetic(), n_boot=100, seed=5)
    assert a == b
    assert np.isfinite(a['comparisons'][0]['necessity']['ci95']).all()
