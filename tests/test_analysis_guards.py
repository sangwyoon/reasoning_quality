"""Guards for single-line faults in analysis code (logs, field mapping, checks, estimands)."""
import math

import numpy as np
import pandas as pd
import pytest

import measures
from analysis import assemble, evaluation_records
from analysis import paper_diagnostics as diagnostics


def eval_record(**over):
    p, q = {'A': .8, 'B': .2}, {'A': .4, 'B': .6}
    js = measures.js_choice(p, q)
    base = dict(model='m', family='fam', benchmark='bench', question_id='q1', scale_b=7.0,
                necessity=1., robustness=-js, logp_gold_q=-1., logp_gold_intact=-.2,
                log_trace_len=3., correct_intact=1, correct_qonly=0, agree_rate=1.,
                ground_truth='A', vocab_size=4, mask_ratio=.1, error=None,
                intact={'distribution': p, 'max_probability': .8, 'entropy': .5},
                direct={'distribution': q, 'max_probability': .3, 'entropy': 1.2},
                probes=[{'measurement': {'distribution': q}, 'js': js}],
                validation_edits=[{'failure': 1, 'indices': [0], 'n_sentences': 3}])
    base.update(over)
    return base


# ---- evaluation_records ----

def test_converter_uses_natural_log_of_scale():
    _, predictions, _ = evaluation_records.convert([eval_record()], validation_draw=0)
    assert predictions.loc[0, 'log_size'] == pytest.approx(math.log(7.0))


def test_converter_takes_confidence_columns_from_the_right_condition():
    _, predictions, _ = evaluation_records.convert([eval_record()], validation_draw=0)
    row = predictions.iloc[0]
    assert row['p_intact_max'] == .8 and row['entropy_intact'] == .5 and row['p_q_max'] == .3


@pytest.mark.parametrize('draw', [1, 5, -1])
def test_converter_rejects_a_validation_draw_that_does_not_exist(draw):
    with pytest.raises(ValueError, match='missing validation draw'):
        evaluation_records.convert([eval_record()], validation_draw=draw)


# ---- assemble ----

def test_intact_columns_use_natural_logs():
    record = {'is_correct_orig': True, 'is_correct_neg': False, 'n_trace_tokens': 100,
              'kl_oh_orig': .25, 'top_probs_orig': {'A': .5, 'B': .5}}
    columns = assemble.intact_columns(record, 'mmlu')
    assert columns['log_trace_len'] == pytest.approx(math.log(100))
    assert columns['entropy_intact'] == pytest.approx(math.log(2))
    assert columns['logp_gold_intact'] == -.25 and columns['y'] == 1


def test_correct_tail_mass_becomes_the_tail_mass_of_its_condition():
    rows = assemble._mass_rows({'correct_tail_mass': .2}, 'intact')
    assert rows == [{'condition': 'intact', 'tail_mass': .2}]
    assert assemble._mass_rows({'correct_tail_mass': None}, 'intact') == []


def test_mass_table_reads_correct_tail_mass_from_cot_records(tmp_path):
    folder = tmp_path / 'exp1_cot_mmlu_m'
    folder.mkdir()
    (folder / 'x.jsonl').write_text('{"question_id": "q", "error": null, "correct_tail_mass": 0.2}\n')
    table = assemble.mass_table(tmp_path, {'m': {'family': 'f', 'size_b': 1}}, ['mmlu'])
    assert table.loc[0, 'condition'] == 'intact' and table.loc[0, 'tail_mass'] == .2


# ---- paper_diagnostics ----

def test_error_kind_counts_count_every_error_only_item():
    failures = [{'model': 'm', 'benchmark': 'b', 'error_kind': 'zero_tail_mass'} for _ in range(3)]
    failures += [{'model': 'm', 'benchmark': 'b', 'error_kind': 'api_error'}]
    failures += [{'model': 'm2', 'benchmark': 'b'}]
    assert diagnostics.error_kind_counts(failures) == {
        'm': {'b': {'zero_tail_mass': 3, 'api_error': 1}}, 'm2': {'b': {'unknown': 1}}}


def test_without_an_error_free_record_the_last_measured_one_is_kept():
    first = eval_record(error='late failure', necessity=1., robustness=-.1)
    last = eval_record(error='later failure', necessity=2., robustness=-.2)
    no_measurement = {'model': 'm', 'benchmark': 'bench', 'question_id': 'q1', 'error': 'x',
                      'necessity': None, 'robustness': None}
    valid, failures = diagnostics.valid_records([first, last, no_measurement])
    assert [r['necessity'] for r in valid] == [2.] and failures == []


def _two_probe_record():
    p = {'A': .8, 'B': .2}
    qs = [{'A': .7, 'B': .3}, {'A': .1, 'B': .9}]
    js = [measures.js_choice(p, q) for q in qs]
    record = eval_record(robustness=-sum(js) / 2, intact={'distribution': p},
                         probes=[{'measurement': {'distribution': q}, 'js': j} for q, j in zip(qs, js)])
    return record, js


def test_bound_of_mean_js_differs_from_mean_of_pair_bounds():
    record, js = _two_probe_record()
    row = diagnostics.bound_diagnostics([record])['expected_over_probes'][0]
    mean_js = sum(js) / 2
    assert row['mean_js'] == pytest.approx(mean_js)
    assert row['bound_of_mean_js'] == pytest.approx(math.sqrt(2 * mean_js))
    assert row['mean_pair_bound'] == pytest.approx(sum(math.sqrt(2 * j) for j in js) / 2)
    assert row['mean_pair_bound'] < row['bound_of_mean_js']  # Jensen: they must not be conflated
    assert row['slack'] == pytest.approx(row['bound_of_mean_js'] - row['mean_delta'])


def _semantic_records(n=8):
    rows = []
    for i in range(n):
        rows.append(eval_record(question_id=f'q{i}', robustness=-.05, validation_edits=[
            {'indices': [0], 'n_sentences': 3, 'paraphrase': {'js': .01 * (i + 1)},
             'meaning_breaking': {'js': .05 + .02 * i}, 'delete': {'js': .02}}]))
    return rows


def test_semantic_interval_is_the_percentile_interval_of_the_cluster_bootstrap():
    records = _semantic_records()
    result = diagnostics.semantic_summary(records, interval_method='question_cluster_percentile',
                                          n_boot=400, seed=11, level=.9)
    summary = result['summaries'][0]
    items = result['items']
    values = np.array([it['paraphrase_minus_breaking_robustness'] for it in items])
    rng = np.random.default_rng(11)
    estimates = []
    for _ in range(400):
        draw = rng.integers(0, len(values), len(values))
        estimates.append(values[draw].mean())
    expected = np.quantile(estimates, [.05, .95])
    assert summary['ci'] == pytest.approx(expected.tolist())
    wide = diagnostics.semantic_summary(records, interval_method='question_cluster_percentile',
                                        n_boot=400, seed=11, level=.99)['summaries'][0]['ci']
    assert wide[0] < summary['ci'][0] and wide[1] > summary['ci'][1]


def test_agreement_subset_robustness_is_negative_js():
    """Higher JS must mean lower robustness: R = -JS puts the larger-JS item in the low-R quadrants."""
    p = {'A': .8, 'B': .2}
    records = []
    for i, q in enumerate(({'A': .78, 'B': .22}, {'A': .6, 'B': .4}, {'A': .51, 'B': .49})):
        js = measures.js_choice(p, q)
        records.append(eval_record(question_id=f'q{i}', necessity=float(i), robustness=-js,
                                   intact={'distribution': p},
                                   probes=[{'measurement': {'distribution': q}, 'js': js}]))
    result = diagnostics.agreement_subset_summary(records, probe_index=0,
                                                  threshold_population='all_mc', tie_policy='high')
    # N = 0, 1, 2 (median 1); R = -js decreases with i (median at i = 1)
    cells = {(c['necessity'], c['robustness']): c['count'] for c in result['quadrants']}
    assert cells == {('high', 'high'): 1, ('high', 'low'): 1, ('low', 'high'): 1, ('low', 'low'): 0}
    thresholds = result['thresholds'][0]
    assert thresholds['R'] < 0
