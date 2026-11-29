"""Printed native summaries retain valid JS even when gold NLL is undefined."""
import ast
from pathlib import Path

import pytest

import measures


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = (
    'run_kl_mask10_gpqa.py', 'run_mmlu_full.py', 'run_mmlu_qwen3.py',
    'run_math_test.py', 'run_math_qwen3.py',
    'additional_experiments/benchmarks/run_agieval.py',
    'additional_experiments/benchmarks/run_mmlu_pro.py',
    'additional_experiments/benchmarks/run_gsm8k.py',
    'additional_experiments/benchmarks/run_omnimath_kl.py',
)


def row(condition, original, masked, js, zero_conditions=()):
    return {
        f'kl_oh_{condition}': original,
        f'kl_oh_{condition}_m': masked,
        f'js_{condition}_{condition}m': js,
        'reference_probability_status': {
            key: measures.reference_probability_status([0.]) for key in zero_conditions
        },
    }


def test_zero_gold_keeps_all_pairs_and_does_not_print_finite_subset_mean(capsys):
    records = [row('dup', 1., 2., .1), row('dup', None, None, .3, ('dup', 'dup_m'))]
    measures.print_paired_metric_summary(records)
    text = capsys.readouterr().out
    assert 'Dup ' in text and 'n=2' in text and 'JS=0.2000' in text
    assert text.count('infinite (zero gold probability)') == 2
    assert 'Δ=n/a' in text
    assert 'KL(oh∥orig)=1.0000' not in text


def test_masked_zero_probe_is_infinite_and_primary_cot_js_retained(capsys):
    records = [row('cot', 1., None, .3, ('cot_m_1',)), row('cot', 3., 2., .1)]
    measures.print_paired_metric_summary(records)
    text = capsys.readouterr().out
    assert 'n=2' in text and 'JS=0.2000' in text
    assert 'KL(oh∥orig)=2.0000' in text
    assert 'KL(oh∥masked)=infinite (zero gold probability)' in text


def test_unknown_nll_is_not_assumed_zero_and_unmeasured_js_skipped(capsys):
    records = [row('dup', None, 2., .4), row('sm', None, None, None)]
    measures.print_paired_metric_summary(records)
    text = capsys.readouterr().out
    assert 'n=1' in text and 'JS=0.4000' in text
    assert 'KL(oh∥orig)=n/a' in text and 'Δ=n/a' in text
    assert 'infinite' not in text and 'SM ' not in text


def test_finite_means_and_difference_still_use_same_pairs(capsys):
    measures.print_paired_metric_summary([row('cot', 1., 2., .1), row('cot', 3., 6., .3)])
    text = capsys.readouterr().out
    assert 'KL(oh∥orig)=2.0000' in text and 'KL(oh∥masked)=4.0000' in text
    assert 'Δ=+2.0000' in text and 'JS=0.2000' in text


@pytest.mark.parametrize('path', RUNNERS)
def test_native_main_executes_shared_summary_on_full_record_list(path, capsys):
    """Execute the actual main's summary call without network/data setup."""
    tree = ast.parse((ROOT / path).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'print_paired_metric_summary']
    assert len(calls) == 1
    assert isinstance(calls[0].args[0], ast.Name) and calls[0].args[0].id == 'records'
    expression = ast.Expression(body=calls[0])
    records = [row('cot', 1., None, .3, ('cot_m',)), row('cot', 1., 1., .1)]
    eval(compile(expression, str(ROOT / path), 'eval'), {'measures': measures, 'records': records})
    text = capsys.readouterr().out
    assert 'n=2' in text and 'JS=0.2000' in text
    assert 'KL(oh∥masked)=infinite (zero gold probability)' in text
