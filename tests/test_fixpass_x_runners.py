"""Final-review fixes in the runners: empty CoT reasoning is a retryable error record."""
import importlib
import json
import sys

import pytest

import measures
from runner_stubs import client, response
from test_fixpass_a_runners import MC_RUNNERS, MC_TOKENS, _gold_b, _load

OPEN_ROWS = {"run_math_test": {"problem": "p", "answer": "1/2"},
             "run_math_qwen3": {"problem": "p", "answer": "1/2"},
             "run_gsm8k": {"question": "p", "answer": "#### 1/2"},
             "run_omnimath": {"problem": "p", "answer": "1/2"},
             "run_omnimath_kl": {"problem": "p", "answer": "1/2"}}


@pytest.fixture(autouse=True)
def _clean_tracking(monkeypatch):
    monkeypatch.setattr(measures, "_TRACKED_OUTPUTS", {})


@pytest.mark.parametrize("content", ["", "  \n ", None])
@pytest.mark.parametrize("name", MC_RUNNERS)
def test_mc_cot_with_empty_reasoning_is_a_retryable_error(tmp_path, monkeypatch, name, content):
    module = _load(name, monkeypatch)
    out = tmp_path / "o.jsonl"
    rec = _gold_b(module, "cot", client(lambda **kw: response(content, MC_TOKENS)), out)
    assert rec["error"] and "empty" in rec["error"]
    assert rec["error_kind"] is None
    assert not measures.is_completed_record(rec)
    assert not measures.is_completed_record(json.loads(out.read_text()))


@pytest.mark.parametrize("name", sorted(OPEN_ROWS))
def test_open_cot_with_empty_reasoning_is_a_retryable_error(tmp_path, monkeypatch, name):
    module = importlib.import_module(name)
    for attr, value in (("VOCAB_SIZE", 1000), ("JUDGE", None), ("THINKING_MODEL", False)):
        monkeypatch.setattr(module, attr, value, raising=False)
    monkeypatch.setattr(module, "teacher_force", lambda *a, **k: [], raising=False)
    rec = module.process_cot(client(lambda **kw: response("  ", (("5", 0.9),))),
                             OPEN_ROWS[name], 0, tmp_path / "o.jsonl")
    assert rec["error"] and "empty" in rec["error"]
    assert not measures.is_completed_record(rec)


def test_non_empty_reasoning_is_still_error_free(tmp_path, monkeypatch):
    module = _load("run_mmlu_full", monkeypatch)
    rec = _gold_b(module, "cot", client(lambda **kw: response("reasoning", MC_TOKENS)), tmp_path / "o.jsonl")
    assert rec["error"] is None


def test_legacy_empty_reasoning_skip_hint_does_not_tell_to_rerun_the_cot_phase(monkeypatch, capsys):
    monkeypatch.setattr(measures, "_COT_SKIPS", {})
    measures.report_cot_skips(["q"], {"q": {"error": None, "reasoning": ""}})
    capsys.readouterr()
    with pytest.raises(SystemExit):
        measures.exit_on_failures([])
    err = capsys.readouterr().err
    assert "cot_empty_reasoning" in err and "delete" in err


# ---- single-step traces: SM empties the trace, so its JS is ~0 by construction ----
from test_review_fixes_runners import ALL_KL_RUNNERS, SEED_TRACE, _run_kl  # noqa: E402


@pytest.mark.parametrize("name", ALL_KL_RUNNERS)
def test_kl_record_flags_single_step_trace(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    rec = _run_kl(name, module, tmp_path, monkeypatch, trace="only one step here")
    assert rec["n_steps"] == 1 and rec["sm_empties_trace"] is True


@pytest.mark.parametrize("name", ALL_KL_RUNNERS)
def test_kl_record_does_not_flag_multi_step_trace(name, tmp_path, monkeypatch):
    module = importlib.import_module(name)
    rec = _run_kl(name, module, tmp_path, monkeypatch, trace=SEED_TRACE)
    assert rec["n_steps"] >= 2 and rec["sm_empties_trace"] is False


def test_all_nine_kl_runners_covered():
    assert len(ALL_KL_RUNNERS) >= 9


def _sm_row(empties, js):
    row = {"error": None, "kl_oh_sm": 1.0, "kl_oh_sm_m": 1.0, "js_sm_smm": js}
    if empties is not None:
        row["sm_empties_trace"] = empties
    return row


def test_sm_summary_excludes_empties_trace_records_and_reports_count(capsys):
    rows = [_sm_row(False, 0.4), _sm_row(True, 0.0), _sm_row(True, 0.0), _sm_row(None, 0.2)]
    measures.print_paired_metric_summary(rows)
    out = capsys.readouterr().out
    sm_line = next(line for line in out.splitlines() if line.strip().startswith("SM "))
    assert "n=2" in sm_line and "JS=0.3000" in sm_line
    assert "SM: 2 single-step record(s) excluded" in out


# ---- run_paper_evaluation: writers, readers, resume ----------------------------------------
from test_fixpass_b_protocol import _args  # noqa: E402,F401
from test_fixpass_b_protocol import runner  # noqa: E402,F401


def test_paper_evaluation_record_is_strict_json(runner, monkeypatch, tmp_path):
    stub = lambda *a, **k: {'question_id': '001', 'step_errors': {}, 'step_error_kinds': {},
                            'robustness': float('nan'), 'x': float('inf')}
    monkeypatch.setattr(runner, 'run_item', stub)
    assert runner.main(_args()) == 0
    text = (tmp_path / 'run/a.jsonl').read_text()
    assert 'NaN' not in text and 'Infinity' not in text
    json.loads(text.splitlines()[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_paper_evaluation_resume_reads_truncated_tail_and_appends_readable(runner, monkeypatch, tmp_path):
    calls = []

    def ok(item_, *a, **k):
        calls.append(item_['question_id'])
        return {'question_id': item_['question_id'], 'benchmark': 'mmlu', 'step_errors': {}, 'step_error_kinds': {}}

    monkeypatch.setattr(runner, 'run_item', lambda *a, **k: {'question_id': '001', 'benchmark': 'mmlu', 'step_errors': {'generation': 'x'},
                                                              'step_error_kinds': {'generation': None}})
    assert runner.main(_args()) == 1  # retryable error record
    out = tmp_path / 'run/a.jsonl'
    out.write_text(out.read_text() + '{"benchmark": "mmlu", "question_id": "0')  # hard kill fragment
    monkeypatch.setattr(runner, 'run_item', ok)
    assert runner.main(_args()) == 0  # resume: fragment skipped, retry appended on its own line
    records = measures.read_jsonl(out)
    assert [r['question_id'] for r in records] == ['001', '001'] and records[-1].get('error') is None
    assert calls == ['001']


# ---- L7 ---------------------------------------------------------------------------------------

def test_any_validation_edits_error_makes_record_retryable(runner, monkeypatch, tmp_path):
    stub = lambda *a, **k: {'question_id': '001', 'step_errors': {'generation': 'y', 'validation_edits': 'x'},
                            'step_error_kinds': {'generation': 'zero_tail_mass',
                                                 'validation_edits': 'zero_tail_mass'}}
    monkeypatch.setattr(runner, 'run_item', stub)
    runner.main(_args())
    record = json.loads((tmp_path / 'run/a.jsonl').read_text().splitlines()[0])
    assert record['error_kind'] is None and not measures.is_completed_record(record)


# ---- L4: requested top-k reaches topk_distribution ------------------------------------------

def test_paper_protocol_passes_requested_to_topk_distribution(monkeypatch):
    import paper_protocol as pp
    from test_paper_protocol import fake_response, item
    seen = []
    real = measures.topk_distribution

    def spy(items, vocab_size, requested=None):
        seen.append(requested)
        return real(items, vocab_size, requested)

    monkeypatch.setattr(measures, 'topk_distribution', spy)
    from runner_stubs import serve_token_ids, token_id_response
    serve_token_ids(monkeypatch, gold_ids=(10,))
    ev = pp.Evaluator(client(lambda **kw: fake_response('5', [('5', .9), ('6', .05)]),
                             teacher_forcing=lambda **kw: token_id_response(((10, .9), (11, .05)))),
                      'toy-1b', 1000, top_logprobs=7)
    ev.measure(item(benchmark='math', labels=None, ground_truth='5', reasoning='Step 1: a.'),
               'Step 1: a.', generate=False)
    assert seen and set(seen) == {7}


def test_js_cot_direct_passes_requested_to_topk_distribution(monkeypatch):
    import run_js_cot_direct as js
    seen = []
    monkeypatch.setattr(js, 'TOP_LOGPROBS', 11)
    monkeypatch.setattr(js, 'VOCAB_SIZE', 1000)
    monkeypatch.setattr(measures, 'topk_distribution',
                        lambda items, vocab, requested=None: seen.append(requested) or ({}, 0.0))
    js.extract_distribution([type('P', (), {'top_logprobs': []})()])
    assert seen == [11]


# ---- run_protocol_controls: global cap and strict writer -------------------------------------

def test_protocol_controls_sets_measures_top_logprobs_from_flag(monkeypatch, tmp_path):
    import run_protocol_controls as R
    import llm_client
    monkeypatch.setattr(measures, 'MC_TOP_LOGPROBS', measures.MC_TOP_LOGPROBS)
    monkeypatch.setattr(llm_client, 'create_client', lambda *a: None)
    monkeypatch.setattr(llm_client, 'check_reasoning_support', lambda *a, **k: None)
    monkeypatch.setattr(R, 'run', lambda *a, **k: [])
    items = tmp_path / 'items.jsonl'
    items.write_text(json.dumps({'question_id': 'q', 'prompt': 'P', 'reasoning': 'R', 'ground_truth': 'A'}) + '\n')
    R.main(['--items', str(items), '--model', 'm', '--out', str(tmp_path / 'o.jsonl'),
            '--vocab_size', '100', '--top_logprobs', '37'])
    assert measures.MC_TOP_LOGPROBS == 37


def test_protocol_controls_writer_is_strict_json(monkeypatch, tmp_path):
    import run_protocol_controls as R
    monkeypatch.setattr(R, 'process_item', lambda *a, **k: {'question_id': 'q', 'error': None,
                                                           'v': float('nan')})
    out = tmp_path / 'o.jsonl'
    R.run(None, 'm', [{'question_id': 'q'}], out, vocab_size=100)
    assert 'NaN' not in out.read_text()


# ---- L5: run_js_cot_direct counts skipped items and exits nonzero -----------------------------

def _js_main(monkeypatch, tmp_path, cot_records_):
    import run_js_cot_direct as js
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(measures, "_TRACKED_OUTPUTS", {})
    monkeypatch.setattr(measures, "_COT_SKIPS", {})
    for name, value in (("MODEL", "m"), ("PROVIDER", "vllm"), ("VOCAB_SIZE", 1000), ("TOP_LOGPROBS", 200)):
        monkeypatch.setattr(js, name, value)
    monkeypatch.setattr(js, "create_client", lambda *a: None)
    monkeypatch.setattr(js, "check_reasoning_support", lambda *a, **k: None)
    monkeypatch.setattr(js, "require_prefix_continuation", lambda *a, **k: None)
    monkeypatch.setattr(js, "load_data", lambda: [{"problem": "p", "answer": "5"}])
    cot_dir = tmp_path / "results" / f"exp1_cot_math_t_{js.make_model_tag('m')}"
    cot_dir.mkdir(parents=True)
    (cot_dir / "math_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cot_records_))
    monkeypatch.setattr(sys, "argv", ["run_js_cot_direct", "--model", "m", "--vocab_size", "1000"])
    return js


@pytest.mark.parametrize("record", [
    {"question_id": "math_t_0", "error": "boom", "error_kind": None, "reasoning": "ERROR: boom"},
    {"question_id": "math_t_0", "error": None, "reasoning": ""},
])
def test_js_cot_direct_unusable_cot_record_exits_nonzero(monkeypatch, tmp_path, record):
    js = _js_main(monkeypatch, tmp_path, [record])
    with pytest.raises(SystemExit) as exc:
        js.main()
    assert exc.value.code == 1


def test_js_cot_direct_missing_cot_record_exits_nonzero(monkeypatch, tmp_path):
    js = _js_main(monkeypatch, tmp_path, [{"question_id": "other", "error": None, "reasoning": "x"}])
    with pytest.raises(SystemExit) as exc:
        js.main()
    assert exc.value.code == 1


def test_js_cot_direct_final_cot_rejection_is_not_a_failure(monkeypatch, tmp_path):
    rec = {"question_id": "math_t_0", "error": "zero", "error_kind": "zero_tail_mass", "reasoning": "ERROR"}
    js = _js_main(monkeypatch, tmp_path, [rec])
    js.main()  # nothing pending, nothing retryable: returns normally
