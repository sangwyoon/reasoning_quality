import json

import numpy as np
import pandas as pd
import pytest

from analysis import predictive_value as pv
from analysis import regimes


def raw_records(n_questions=80):
    rng = np.random.default_rng(95)
    rows = []
    for question in range(n_questions):
        for model in range(2):
            p0, ps = rng.uniform(.1, .8), rng.uniform(.5, .99)
            rows.append(dict(question_id=f'q{question:03}', model=f'm{model}',
                family='family', benchmark='benchmark', log_size=float(model),
                log_trace_len=2+question/80, N=np.log(ps)-np.log(p0), R=-rng.uniform(0, .2),
                p_intact_max=ps, p_q_max=p0, entropy_intact=rng.uniform(.1, 1),
                correct_intact=1., correct_qonly=float(question % 2),
                logp_gold_intact=np.log(ps), logp_gold_q=np.log(p0),
                agree_rate=rng.uniform(0, 1), y=float((question+model) % 2)))
    return pd.DataFrame(rows)


def prepared():
    return pv.prepare(raw_records())[0]


FAST = pv.Config(seed=13, n_knots=3, degree=2, c_grid=(.2, .8),
                 inner_folds=2, n_boot=30, n_splits=0)


def test_cutpoints_and_medians_never_use_heldout_scores():
    data = prepared()
    train_ids, heldout_ids = pv.split_questions(data.question_id, FAST.seed, FAST.test_frac)
    result = regimes.heldout_quintile_grid(data, cfg=FAST)
    train = data.loc[data.question_id.isin(train_ids)]
    for metric in ('N', 'R'):
        np.testing.assert_allclose(result['cutpoints_from_train'][metric],
                                   train[metric].quantile([.2, .4, .6, .8]).to_numpy())
    shifted = data.copy()
    shifted.loc[shifted.question_id.isin(heldout_ids), ['N', 'R']] = 1e9
    changed = regimes.heldout_quintile_grid(shifted, cfg=FAST)
    assert changed['cutpoints_from_train'] == result['cutpoints_from_train']
    assert changed['split'] == result['split']
    assert changed['cells'][-1]['n_heldout_rows'] == changed['n_heldout_rows']
    before = regimes.adjusted_failure_by_regime(data, cfg=FAST)
    after = regimes.adjusted_failure_by_regime(shifted, cfg=FAST)
    assert after['thresholds_from_train'] == before['thresholds_from_train']
    # Regime intervention averages over the same controls, so shifting only N/R
    # does not change standardized predictions or fitted-predictor intervals.
    for label in regimes.REGIME_LABELS.values():
        assert after['regimes'][label]['adjusted_failure_prob'] == before['regimes'][label]['adjusted_failure_prob']
        assert after['regimes'][label]['ci95'] == before['regimes'][label]['ci95']


def test_quintile_cells_partition_all_heldout_rows_and_count_failures():
    data = prepared()
    result = regimes.heldout_quintile_grid(data, cfg=FAST)
    test = data.loc[data.question_id.isin(result['split']['heldout_question_ids'])]
    assert len(result['cells']) == 25
    assert sum(c['n_heldout_rows'] for c in result['cells']) == len(test)
    assert sum(c['n_failures'] for c in result['cells']) == int(test.y.sum())
    assert result['cells'][0]['robustness_quintile'] == 1
    assert result['cells'][0]['necessity_quintile'] == 1
    for cell in result['cells']:
        if cell['n_heldout_rows']:
            assert cell['failure_rate'] == cell['n_failures']/cell['n_heldout_rows']
        else:
            assert cell['failure_rate'] is None


def test_duplicate_cutpoints_leave_empty_cells_and_ties_go_low():
    data = prepared().assign(N=1., R=-.1)
    result = regimes.heldout_quintile_grid(data, cfg=FAST)
    assert result['cutpoints_from_train'] == {'N': [1.]*4, 'R': [-.1]*4}
    assert result['cells'][0]['n_heldout_rows'] == result['n_heldout_rows']
    assert all(cell['failure_rate'] is None for cell in result['cells'][1:])
    np.testing.assert_array_equal(regimes.quintile_codes([-.1, 0, .1, 1], [0, 0, 0, 0]), [1, 1, 5, 5])
    with pytest.raises(ValueError, match='nondecreasing'):
        regimes.quintile_codes([1], [1, 3, 2, 4])


def test_custom_config_reaches_selection_and_final_fit(monkeypatch):
    seen = []
    original = pv._make_pipeline

    def capture(spline, linear, categorical, C, cfg):
        seen.append((C, cfg))
        return original(spline, linear, categorical, C, cfg)

    monkeypatch.setattr(pv, '_make_pipeline', capture)
    out = regimes.adjusted_failure_by_regime(prepared(), cfg=FAST)
    assert seen and all(config == FAST for _, config in seen)
    assert all(C in FAST.c_grid for C, _ in seen)
    assert out['chosen_c'] in FAST.c_grid
    assert out['config']['n_knots'] == 3
    assert out['config']['degree'] == 2
    assert out['config']['inner_folds'] == 2
    assert out['config']['n_boot'] == 30
    assert 'no refitting' in out['ci_note']


def test_shared_question_split_and_json_outputs(tmp_path):
    data = prepared()
    report = regimes.build_report(data, FAST, {'rows_used': len(data)})
    regimes.write_outputs(report, tmp_path)
    saved = json.loads((tmp_path/'report.json').read_text())
    split = json.loads((tmp_path/'split.json').read_text())
    assert saved['panel_c_heldout_quintiles']['split'] == saved['panel_d_adjusted_regimes']['split']
    train_ids, test_ids = split['train_question_ids'], split['heldout_question_ids']
    assert not set(train_ids) & set(test_ids)
    assert set(train_ids) | set(test_ids) == set(data.question_id)
    assert all(q.startswith('benchmark:') for q in train_ids+test_ids)
    assert saved['config']['c_grid'] == list(FAST.c_grid)
    assert (tmp_path/'quintile_grid.csv').exists()
    assert len(pd.read_csv(tmp_path/'quintile_grid.csv')) == 25
    assert len(pd.read_csv(tmp_path/'adjusted_regimes.csv')) == 4


def test_cli_records_explicit_model_and_bootstrap_settings(tmp_path):
    source = tmp_path/'input.csv'; target = tmp_path/'output'
    raw_records().to_csv(source, index=False)
    result = regimes.main(['--input', str(source), '--out', str(target),
        '--seed', '13', '--n-knots', '3', '--degree', '2', '--c-grid', '.2', '.8',
        '--inner-folds', '2', '--n-boot', '30'])
    assert result == 0
    report = json.loads((target/'report.json').read_text())
    assert report['config'] == dict(seed=13, test_frac=.2, n_knots=3, degree=2,
                                   c_grid=[.2, .8], inner_folds=2, n_boot=30, n_splits=0)
    assert report['preparation']['rows_used'] == 160
    assert report['panel_d_adjusted_regimes']['counts']['heldout_rows'] == 32
    assert report['panel_d_adjusted_regimes']['bootstrap_seed'] == 13+104729
    assert report['panel_d_adjusted_regimes']['baseline'] == 'B'
    assert report['panel_d_adjusted_regimes']['baseline_role'] == 'manuscript_panel_d'
    assert 'extrapolate' not in report['panel_d_adjusted_regimes']['ci_note']


def test_cli_accepts_explicit_probability_extension():
    args = regimes.parse_args(['--input', 'input.csv', '--out', 'output', '--baseline', 'B*'])
    assert args.baseline == 'B*'


def test_legacy_overrides_and_invalid_inputs():
    data = prepared()
    out = regimes.adjusted_failure_by_regime(data, seed=7, n_boot=10, cfg=FAST)
    assert out['config']['seed'] == 7 and out['config']['n_boot'] == 10
    assert out['config']['n_knots'] == FAST.n_knots
    with pytest.raises(ValueError, match='test_frac'):
        regimes.heldout_quintile_grid(data, test_frac=1.)
    with pytest.raises(ValueError, match='finite'):
        regimes.heldout_quintile_grid(data.assign(N=np.nan))
    with pytest.raises(ValueError, match='binary'):
        regimes.heldout_quintile_grid(data.assign(y=.5))
    with pytest.raises(ValueError, match='both failure outcomes'):
        regimes.adjusted_failure_by_regime(data.assign(y=0), cfg=FAST)


def test_reports_usable_inner_folds_from_select_c_not_configured_count(monkeypatch):
    def fake_select_c(train, spec, cfg, details=None):
        details['inner_folds_usable'] = 1
        return cfg.c_grid[0]

    monkeypatch.setattr(pv, 'select_c', fake_select_c)
    out = regimes.adjusted_failure_by_regime(prepared(), cfg=FAST)
    assert out['inner_folds_usable'] == 1 and FAST.inner_folds == 2
    assert 'inner_folds_used' not in out


def test_inner_folds_usable_is_reported_in_real_run():
    out = regimes.adjusted_failure_by_regime(prepared(), cfg=FAST)
    assert 1 <= out['inner_folds_usable'] <= FAST.inner_folds
