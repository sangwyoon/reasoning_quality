import json

import numpy as np
import pandas as pd

from analysis import table4
from test_analysis_table4 import make_records

SCALES3 = [1.0, 2.0, 4.0]


def _rows(qid, subtask, scales, values):
    return [dict(family='fam', scale_b=s, benchmark='b0', subtask=subtask, question_id=qid,
                 necessity=v, robustness=v) for s, v in zip(scales, values)]


def _synthetic():
    rows, k = [], 0
    def add(n, scales, values):
        nonlocal k
        for _ in range(n):
            rows.extend(_rows(f'q{k}', f't{k % 5}', scales, values(k))); k += 1
    add(40, SCALES3, lambda k: [0.1, 0.5 + 0.01*k, 0.9])    # complete varying
    add(3, SCALES3, lambda k: [0.3, 0.3, 0.3])              # complete constant
    add(5, SCALES3[:1], lambda k: [0.4])                    # single scale
    add(7, SCALES3[:2], lambda k: [0.2, 0.2])               # two-scale constant
    add(4, SCALES3[:2], lambda k: [0.1, 0.7])               # two-scale varying
    return pd.DataFrame(rows)


def test_excluded_and_normalized_incomplete_counts_are_exact():
    tab = table4.build_table(_synthetic(), n_boot=10, seed=0)
    nec = tab[tab.measure == 'necessity']
    assert (nec['n_questions_constant'] == 3).all()
    assert (nec['n_questions_incomplete_no_range'] == 12).all()
    assert (nec['n_questions_excluded_no_range'] == 15).all()
    assert (nec['n_questions_incomplete'] == 4).all()
    assert (nec['n_questions_total'] == 59).all()


def test_empty_row_has_new_count_columns():
    df = make_records(n_q=12, n_sub=4)
    df['necessity'] = np.nan
    nec = table4.build_table(df, n_boot=10, seed=0).query("measure == 'necessity'")
    for c in ('n_questions_incomplete_no_range', 'n_questions_excluded_no_range', 'n_questions_total'):
        assert c in nec.columns


def test_legend_and_docstring_state_exclusion_exactly():
    md = table4.render_markdown(table4.build_table(_synthetic(), n_boot=10, seed=0), 99.0)
    assert 'incomplete_no_range' in md and 'excluded' in md
    assert 'still normalized over available scales' not in md or 'with a range' in md
    assert 'n_questions_incomplete_no_range' in table4.__doc__


def test_small_cluster_anticonservative_note_in_markdown_and_config(tmp_path):
    md = table4.render_markdown(table4.build_table(make_records(), n_boot=10, seed=0), 99.0)
    for text in ('anti-conservative', '76%', '88%', '92%', '97%', '--ci-method t_cluster'):
        assert text in md
    source = tmp_path / 'in.csv'
    make_records(n_q=12, n_sub=4).to_csv(source, index=False)
    assert table4.main(['--input', str(source), '--out', str(tmp_path / 'o')]) == 0
    config = json.loads((tmp_path / 'o' / 'table4.json').read_text())['config']
    assert 'anti-conservative' in config['normal_reference_note'] and 't_cluster' in config['normal_reference_note']
