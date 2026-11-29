import copy
import json
from pathlib import Path

import pytest

import prepare_paper_items as P
from run_paper_evaluation import validate_item


CASES = [
    ("gpqa", "run_kl_mask10_gpqa", {"Question": "science?", "High-level domain": "physics",
       "Correct Answer": "right", "Incorrect Answer 1": "one", "Incorrect Answer 2": "two",
       "Incorrect Answer 3": "three"}),
    ("mmlu", "run_mmlu_full", {"question": "which?", "subject": "formal_logic",
       "choices": ["one", "two", "three", "four"], "answer": 1}),
    ("mmlu", "run_mmlu_qwen3", {"question": "which?", "subject": "formal_logic",
       "choices": ["one", "two", "three", "four"], "answer": 1}),
    ("math_t", "run_math_test", {"problem": "one plus one?", "answer": "2"}),
    ("math_t", "run_math_qwen3", {"problem": "one plus one?", "answer": "2"}),
    ("gsm8k", "run_gsm8k", {"question": "one plus one?", "answer": "worked solution\n#### 2"}),
    ("omni", "run_omnimath_kl", {"problem": "one plus one?", "answer": "2"}),
    ("agie", "run_agieval", {"question_id": "exam_4", "question": "which?", "task": "sat_math",
       "choices": ["one", "two", "three", "four", "five"], "answer": 4}),
    ("mmlupro", "run_mmlu_pro", {"question": "which?", "category": "math",
       "options": [str(i) for i in range(10)], "answer": "J"}),
]


def _build_case(benchmark="mmlu", runner="run_mmlu_full", row=None, rows=None):
    if row is None:
        row = CASES[1][2]
    rows = copy.deepcopy(rows if rows is not None else [row])
    orders = {"gpqa_0": ["two", "right", "three", "one"]} if benchmark == "gpqa" else None
    questions = [P.build_question(benchmark, value, i, source_runner=runner,
                 gpqa_choice_order=(orders or {}).get(P.question_id(benchmark, value, i))) for i, value in enumerate(rows)]
    records = [{"question_id": q["question_id"], "prompt_sha256": q["prompt_sha256"],
                "ground_truth": q["ground_truth"], "reasoning": "  Step 1: unchanged trace.\n", "error": None}
               for q in questions]
    kwargs = dict(model="test/checkpoint", family="explicit-family", scale_b=7,
                  source_runner=runner, source_config={"model": "test/checkpoint",
                      "phase": "exp1_cot" if runner == "run_gpqa" else "cot", "dataset": benchmark},
                  subtasks={q["question_id"]: "explicit-subtask" for q in questions}, gpqa_choice_orders=orders)
    return rows, records, kwargs


@pytest.mark.parametrize("benchmark,runner,row", CASES)
def test_all_seven_benchmarks_and_active_reasoning_runners(benchmark, runner, row):
    rows, records, kwargs = _build_case(benchmark, runner, row)
    items, report = P.prepare_items(benchmark, rows, records, **kwargs)
    assert report["complete"] and report["prepared_count"] == 1
    assert report["raw_row_count"] == report["cot_record_count"] == 1
    assert items[0]["reasoning"] == records[0]["reasoning"]
    assert items[0]["subtask"] == "explicit-subtask"
    assert items[0]["trace_source"]["cot_record_sha256"] == P._digest(records[0])
    validate_item(items[0], "test/checkpoint")
    if benchmark == "gpqa":
        assert items[0]["ground_truth"] == "B"
        assert "A. two\nB. right\nC. three\nD. one" in items[0]["prompt"]
    if benchmark == "mmlupro":
        assert items[0]["labels"] == list("ABCDEFGHIJ")
        assert "I, or J" in items[0]["followup"]
    if benchmark == "agie":
        assert items[0]["question_id"] == "exam_4"
        assert "(sat-math)" in items[0]["prompt"]
    if benchmark == "math_t":
        assert items[0]["question_id"] == "math_t_0"


def test_math_gold_answer_uses_active_boxed_extractor():
    rows, records, kwargs = _build_case("math_t", "run_math_test", {"problem": "q", "solution": r"Hence \boxed{\frac{1}{2}}"})
    items, report = P.prepare_items("math_t", rows, records, **kwargs)
    assert report["complete"]
    assert items[0]["ground_truth"] == r"\frac{1}{2}"


@pytest.mark.parametrize("field,value,expected", [
    ("prompt_sha256", "wrong", "prompt_sha256"),
    ("ground_truth", "D", "reference answer"),
    ("reasoning", " ", "reasoning"),
    ("reasoning", "ERROR: upstream failed", "error placeholder"),
    ("model", "different/checkpoint", "model"),
    ("family", "different-family", "family"),
    ("scale_b", 32, "scale_b"),
])
def test_join_rejects_mismatched_source_fields(field, value, expected):
    rows, records, kwargs = _build_case()
    records[0][field] = value
    items, report = P.prepare_items("mmlu", rows, records, **kwargs)
    assert not items and not report["complete"]
    assert expected in report["items"][0]["reason"]


def test_missing_hash_is_not_inferred_from_row_or_trace():
    rows, records, kwargs = _build_case()
    del records[0]["prompt_sha256"]
    assert P.prepare_items("mmlu", rows, records, **kwargs)[1]["rejected_count"] == 1


def test_reordered_original_rows_cannot_attach_wrong_trace():
    row2 = {**CASES[1][2], "question": "a different question"}
    rows, records, kwargs = _build_case(rows=[CASES[1][2], row2])
    items, report = P.prepare_items("mmlu", rows[::-1], records, **kwargs)
    assert items == [] and report["rejected_count"] == 2
    assert all("prompt_sha256" in entry["reason"] for entry in report["items"])


def test_missing_failed_unmatched_and_malformed_records_are_all_accounted_for():
    rows, records, kwargs = _build_case(rows=[CASES[1][2], CASES[1][2], CASES[1][2]])
    records[1]["error"] = "server failed"
    records.pop(2)
    records.extend([{"question_id": "foreign_0", "error": "bad"}, {"reasoning": "missing ID"}])
    items, report = P.prepare_items("mmlu", rows, records, **kwargs)
    assert len(items) == 1 and report["rejected_count"] == 2
    assert len(report["items"]) == 3
    assert report["items"][1]["failed_attempts"] == [{"record_index": 1, "error": "server failed"}]
    assert report["items"][2]["reason"] == "missing CoT record"
    assert report["unmatched_cot_records"][0]["question_id"] == "foreign_0"
    assert report["malformed_cot_records"][0]["record_index"] == 3


def test_failed_retry_and_identical_successes_are_reported_without_trace_regeneration():
    rows, records, kwargs = _build_case()
    records = [{**records[0], "error": "retry me"}, records[0], copy.deepcopy(records[0])]
    items, report = P.prepare_items("mmlu", rows, records, **kwargs)
    assert report["complete"] and len(items) == 1
    assert report["items"][0]["identical_successful_attempts"] == 2
    assert report["items"][0]["accepted_cot_record_index"] == 1
    assert len(report["items"][0]["failed_attempts"]) == 1


def test_conflicting_successes_never_use_last_record_wins():
    rows, records, kwargs = _build_case()
    records.append({**records[0], "reasoning": "a regenerated trace"})
    items, report = P.prepare_items("mmlu", rows, records, **kwargs)
    assert not items and "conflicting successful" in report["items"][0]["reason"]


def test_explicit_source_model_and_benchmark_config_required():
    rows, records, kwargs = _build_case()
    kwargs["source_config"]["model"] = "other"
    with pytest.raises(ValueError, match="checkpoint"):
        P.prepare_items("mmlu", rows, records, **kwargs)
    kwargs["source_config"]["model"] = kwargs["model"]
    kwargs["source_config"]["phase"] = "direct"
    with pytest.raises(ValueError, match="cot phase"):
        P.prepare_items("mmlu", rows, records, **kwargs)


def test_subtasks_are_never_guessed_and_extraneous_mapping_ids_are_reported():
    rows, records, kwargs = _build_case()
    kwargs["subtasks"] = {"unexpected": "some subtask"}
    items, report = P.prepare_items("mmlu", rows, records, **kwargs)
    assert not items
    assert "explicit subtask" in report["items"][0]["reason"]
    assert report["unexpected_subtask_ids"] == ["unexpected"]


def test_gpqa_recovers_hash_verified_order_and_checks_explicit_option_content():
    benchmark, runner, row = CASES[0]
    rows, records, kwargs = _build_case(benchmark, runner, row)
    kwargs["gpqa_choice_orders"] = None
    items, report = P.prepare_items(benchmark, rows, records, **kwargs)
    assert report["complete"]
    assert items[0]["trace_source"]["choice_order"] == ["two", "right", "three", "one"]
    assert items[0]["trace_source"]["choice_order_source"] == "verified_prompt_hash"
    kwargs["gpqa_choice_orders"] = {"gpqa_0": ["wrong", "right", "three", "one"]}
    assert "original options" in P.prepare_items(benchmark, rows, records, **kwargs)[1]["items"][0]["reason"]


def test_gpqa_recovery_checks_at_most_24_orders_without_random_draws(monkeypatch):
    benchmark, runner, row = CASES[0]
    rows, records, kwargs = _build_case(benchmark, runner, row)
    module = P.importlib.import_module(runner)
    original_builder = module.build_prompt
    calls = []

    def builder(*args):
        calls.append(args)
        return original_builder(*args)

    monkeypatch.setattr(module, "build_prompt", builder)
    monkeypatch.setattr(module, "shuffle_choices", lambda *args: pytest.fail("must not redraw option order"))
    result = P.recover_gpqa_choice_order(rows[0], records[0]["prompt_sha256"])
    assert result == ["two", "right", "three", "one"]
    assert len(calls) == 24
    with pytest.raises(ValueError, match="matches 0 option orders"):
        P.recover_gpqa_choice_order(rows[0], "not-the-recorded-hash")
    with pytest.raises(ValueError, match="prompt_sha256"):
        P.recover_gpqa_choice_order(rows[0], None)


def test_duplicate_original_agieval_ids_reject_both_rows():
    benchmark, runner, row = CASES[7]
    rows, records, kwargs = _build_case(benchmark, runner, row, rows=[row, row])
    items, report = P.prepare_items(benchmark, rows, records, **kwargs)
    assert not items and report["rejected_count"] == 2
    assert all("duplicate original" in x["reason"] for x in report["items"])


def test_agieval_accepts_actual_active_runner_config_dataset_name():
    benchmark, runner, row = CASES[7]
    rows, records, kwargs = _build_case(benchmark, runner, row)
    kwargs["source_config"]["dataset"] = "agieval_en"
    items, report = P.prepare_items(benchmark, rows, records, **kwargs)
    assert len(items) == 1 and report["complete"]


@pytest.mark.parametrize("explicit_order", [True, False])
def test_run_gpqa_uses_its_exact_builder_signature_and_recovers_order(explicit_order):
    import run_gpqa
    row = CASES[0][2]
    order = ["three", "two", "one", "right"]
    prompt = run_gpqa.build_prompt(row, run_gpqa.COT_TEMPLATE, order)
    record = {"question_id": "gpqa_0", "prompt_sha256": P.measures.prompt_sha256(prompt),
              "ground_truth": "D", "reasoning": "the supplied trace", "error": None}
    _, _, kwargs = _build_case("gpqa", "run_gpqa", row)
    kwargs["gpqa_choice_orders"] = {"gpqa_0": order} if explicit_order else None
    items, report = P.prepare_items("gpqa", [row], [record], **kwargs)
    assert report["complete"] and len(items) == 1
    assert items[0]["prompt"] == prompt
    assert items[0]["direct_prompt"] == run_gpqa.build_prompt(row, run_gpqa.DIRECT_TEMPLATE, order)
    assert items[0]["followup"] == run_gpqa.ANSWER_FOLLOWUP
    assert items[0]["trace_source"]["choice_order"] == order
    assert items[0]["trace_source"]["choice_order_source"] == (
        "explicit_mapping" if explicit_order else "verified_prompt_hash")


def test_cli_writes_report_and_nonzero_for_missing_trace_then_refuses_overwrite(tmp_path):
    rows, records, kwargs = _build_case(rows=[CASES[1][2], CASES[1][2]])
    records.pop()
    paths = {name: tmp_path / name for name in ("rows.jsonl", "cot.jsonl", "config.json", "subtasks.json", "out.jsonl", "report.json")}
    for name, values in (("rows.jsonl", rows), ("cot.jsonl", records)):
        paths[name].write_text("".join(json.dumps(value) + "\n" for value in values))
    paths["config.json"].write_text(json.dumps(kwargs["source_config"]))
    paths["subtasks.json"].write_text(json.dumps(kwargs["subtasks"]))
    argv = ["--benchmark", "mmlu", "--source-runner", "run_mmlu_full",
            "--model", kwargs["model"], "--family", kwargs["family"], "--scale-b", "7"]
    for option, name in (("benchmark-rows", "rows.jsonl"), ("cot", "cot.jsonl"),
                         ("cot-config", "config.json"), ("subtasks", "subtasks.json"),
                         ("out", "out.jsonl"), ("report", "report.json")):
        argv += [f"--{option}", str(paths[name])]
    assert P.main(argv) == 1
    assert len(paths["out.jsonl"].read_text().splitlines()) == 1
    assert json.loads(paths["report.json"].read_text())["rejected_count"] == 1
    with pytest.raises(SystemExit):
        P.main(argv)
