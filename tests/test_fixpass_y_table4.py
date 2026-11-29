import json

from analysis import table4
from test_analysis_table4 import make_records


def test_single_scale_question_is_counted_once_as_incomplete_no_range():
    df = make_records(n_q=12, n_sub=4, noise=0.0)
    # q0 is observed at one scale only: incomplete AND range-free; it must be counted once,
    # in the exclusive incomplete_no_range bucket (it is excluded from the means).
    df = df[~((df.question_id == 'q0') & (df.scale_b != 1.0))]
    tab = table4.build_table(df, n_boot=20, seed=0)
    nec = tab[tab.measure == 'necessity']
    assert (nec['n_questions_incomplete'] == 0).all()
    assert (nec['n_questions_incomplete_no_range'] == 1).all()
    assert (nec['n_questions_constant'] == 0).all()


def test_constant_complete_question_still_counts_as_constant():
    df = make_records(n_q=12, n_sub=4, noise=0.0)
    df.loc[df.question_id == 'q1', 'necessity'] = 0.3
    nec = table4.build_table(df, n_boot=20, seed=0).query("measure == 'necessity'")
    assert (nec['n_questions_constant'] == 1).all() and (nec['n_questions_incomplete'] == 0).all()


def test_config_records_normal_method_minimum_clusters(tmp_path):
    source = tmp_path / 'in.csv'
    make_records(n_q=12, n_sub=4).to_csv(source, index=False)
    assert table4.main(['--input', str(source), '--out', str(tmp_path / 'o'), '--n-boot', '20']) == 0
    config = json.loads((tmp_path / 'o' / 'table4.json').read_text())['config']
    assert config['min_clusters_normal'] == 2
