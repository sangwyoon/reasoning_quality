"""Deterministic per-benchmark question sampler."""
import json
import random
from collections import Counter

import pytest

import sample_questions as sq


def rows(sizes, field='subject'):
    return [{'id': f'{s}-{i}', field: s} for s, n in sizes.items() for i in range(n)]


def test_hundred_questions_at_least_five_per_included_subtask():
    data = rows({f's{k}': 3 + k for k in range(30)})  # 30 subtasks, the first two too small
    result = sq.sample(data, benchmark='mmlu', id_field='id', subtask_field='subject')
    counts = Counter(r['subtask'] for r in result['selected'])
    assert len(result['selected']) == 100
    assert len({r['question_id'] for r in result['selected']}) == 100
    assert min(counts.values()) >= 5
    assert set(counts) == set(result['included_subtasks'])
    assert len(result['included_subtasks']) == 20  # floor(100 / 5)
    assert {'s0', 's1'} <= set(result['excluded_subtasks']['fewer_than_minimum'])


def test_sample_is_independent_of_input_order_and_deterministic():
    data = rows({'algebra': 40, 'geometry': 30, 'number_theory': 50, 'prealgebra': 20})
    first = sq.sample(data, benchmark='math_t', id_field='id', subtask_field='subject')
    shuffled = list(data)
    random.Random(1).shuffle(shuffled)
    second = sq.sample(shuffled, benchmark='math_t', id_field='id', subtask_field='subject')
    assert first == second
    other_seed = sq.sample(data, benchmark='math_t', id_field='id', subtask_field='subject', seed=1)
    assert other_seed['selected'] != first['selected']
    assert first['seed'] == 0


def test_all_small_subtasks_fit_when_few_subtasks():
    data = rows({'a': 5, 'b': 200})
    result = sq.sample(data, benchmark='x', id_field='id', subtask_field='subject')
    counts = Counter(r['subtask'] for r in result['selected'])
    assert counts['a'] == 5 and counts['b'] == 95


def test_subtask_field_is_required_and_values_nonempty():
    data = rows({'a': 200})
    with pytest.raises(ValueError, match='subtask'):
        sq.sample(data, benchmark='x', id_field='id', subtask_field='missing')
    data[0]['subject'] = ''
    with pytest.raises(ValueError, match='subtask'):
        sq.sample(data, benchmark='x', id_field='id', subtask_field='subject')


def test_duplicate_ids_and_too_few_questions_are_refused():
    with pytest.raises(ValueError, match='duplicate'):
        sq.sample(rows({'a': 200}) + [{'id': 'a-0', 'subject': 'a'}], benchmark='x',
                  id_field='id', subtask_field='subject')
    with pytest.raises(ValueError, match='fewer'):
        sq.sample(rows({'a': 50, 'b': 40}), benchmark='x', id_field='id', subtask_field='subject')


def test_cli_requires_subtask_field_and_writes_manifest(tmp_path):
    source = tmp_path / 'rows.jsonl'
    source.write_text(''.join(json.dumps(r) + '\n' for r in rows({'a': 60, 'b': 60})))
    with pytest.raises(SystemExit):
        sq.main(['--rows', str(source), '--benchmark', 'x', '--id-field', 'id', '--out', str(tmp_path / 'o.json')])
    assert sq.main(['--rows', str(source), '--benchmark', 'x', '--id-field', 'id',
                    '--subtask-field', 'subject', '--out', str(tmp_path / 'o.json')]) == 0
    manifest = json.loads((tmp_path / 'o.json').read_text())
    assert manifest['n'] == 100 and manifest['min_per_subtask'] == 5 and manifest['algorithm']
    assert manifest['subtask_field'] == 'subject'
