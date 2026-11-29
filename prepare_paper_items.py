"""Join complete local benchmark rows to existing active-runner CoT records.

No model calls, dataset downloads, trace regeneration, or benchmark subsampling.
Input benchmark JSONL must retain the exact row order used by the selected
runner. The prompt hash and reference answer independently verify each join.
GPQA uses an explicit per-question choice order or uniquely recovers it by
matching the saved prompt hash against its at most 24 option orders; no shuffle
seed is inferred. Every raw row and every unmatched CoT record is accounted for in
the report. Failed preparation returns exit code 1, while preserving the valid
items and the complete rejection report for inspection.

Example::

    python prepare_paper_items.py --benchmark mmlu --source-runner run_mmlu_full \
      --benchmark-rows data/mmlu_full.jsonl --cot traces/mmlu.jsonl \
      --cot-config traces/run_config.json --subtasks subtasks.json \
      --model CHECKPOINT --family FAMILY --scale-b 7 \
      --out prepared.jsonl --report prepared.report.json

``--subtasks`` is a JSON object mapping every runner question ID to its explicit
subtask. ``--gpqa-choice-orders`` optionally has the same keys and four option texts per
value. Existing artifacts are never overwritten or migrated automatically.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib
from itertools import permutations
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import measures


RUNNERS = {
    "run_gpqa": ("run_gpqa", "gpqa"),
    "run_kl_mask10_gpqa": ("run_kl_mask10_gpqa", "gpqa"),
    "run_mmlu_full": ("run_mmlu_full", "mmlu"),
    "run_mmlu_qwen3": ("run_mmlu_qwen3", "mmlu"),
    "run_math_test": ("run_math_test", "math_t"),
    "run_math_qwen3": ("run_math_qwen3", "math_t"),
    "run_gsm8k": ("additional_experiments.benchmarks.run_gsm8k", "gsm8k"),
    "run_omnimath_kl": ("additional_experiments.benchmarks.run_omnimath_kl", "omni"),
    "run_agieval": ("additional_experiments.benchmarks.run_agieval", "agie"),
    "run_mmlu_pro": ("additional_experiments.benchmarks.run_mmlu_pro", "mmlupro"),
}
BENCHMARKS = ("gpqa", "mmlu", "math_t", "gsm8k", "omni", "agie", "mmlupro")
DATASET_NAMES = {
    "gpqa": {"gpqa"}, "mmlu": {"mmlu"}, "math_t": {"math_test", "math_t"},
    "gsm8k": {"gsm8k"}, "omni": {"omni", "omnimath"},
    "agie": {"agie", "agieval", "agieval_en"}, "mmlupro": {"mmlupro", "mmlu_pro"},
}


def _digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _options(value: Any, minimum: int, maximum: int) -> list[str]:
    if not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise ValueError(f"choice count must lie in [{minimum}, {maximum}]")
    return [_text(option, "choice") for option in value]


def _index(value: Any, size: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < size:
        raise ValueError("answer index is outside valid choices")
    return value


def question_id(benchmark: str, row: Mapping[str, Any], index: int) -> str:
    if benchmark == "agie":
        return _text(row["question_id"], "question_id")
    prefix = {"gpqa": "gpqa", "mmlu": "mmlu", "math_t": "math_t", "gsm8k": "gsm", "omni": "omni",
              "mmlupro": "mmlupro"}[benchmark]
    return f"{prefix}_{index}"


def _gpqa_prompt(runner, source_runner: str, row: Mapping[str, Any], choices: Sequence[str], template: str) -> str:
    """Call the selected active GPQA builder with its original argument order."""
    if source_runner == "run_gpqa":
        return runner.build_prompt(row, template, choices)
    return runner.build_prompt(row, choices, template)


def recover_gpqa_choice_order(row: Mapping[str, Any], prompt_sha256: str, *,
                              source_runner: str = "run_kl_mask10_gpqa") -> list[str]:
    """Recover the unique exact prompt order, without seeds or random draws.

    Only permutations of the four supplied original option texts are checked.
    A missing hash, no exact match, or multiple distinct matches is an error.
    """
    if source_runner not in RUNNERS or RUNNERS[source_runner][1] != "gpqa":
        raise ValueError("source_runner does not implement GPQA")
    _text(prompt_sha256, "recorded GPQA prompt_sha256")
    original = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in range(1, 4)]
    _options(original, 4, 4)
    if original.count(row["Correct Answer"]) != 1:
        raise ValueError("GPQA correct option text is ambiguous")
    runner = importlib.import_module(RUNNERS[source_runner][0])
    orders = sorted(set(permutations(original)))
    matches = [order for order in orders if measures.prompt_sha256(
        _gpqa_prompt(runner, source_runner, row, order, runner.COT_TEMPLATE)) == prompt_sha256]
    if len(matches) != 1:
        raise ValueError(f"GPQA prompt_sha256 matches {len(matches)} option orders; exactly one is required")
    return list(matches[0])


def build_question(benchmark: str, row: Mapping[str, Any], index: int, *, source_runner: str,
                   gpqa_choice_order: Sequence[str] | None = None) -> dict[str, Any]:
    """Build exact active-runner prompts for one original benchmark row.

    This function is also the adapter for rows already loaded into memory by a
    benchmark loader. It never calls the loader itself or reads its data paths.
    """
    if source_runner not in RUNNERS or RUNNERS[source_runner][1] != benchmark:
        raise ValueError("source_runner does not implement the selected benchmark")
    runner = importlib.import_module(RUNNERS[source_runner][0])
    qid = question_id(benchmark, row, index)
    if "runner_question_id" in row and row["runner_question_id"] != qid:
        raise ValueError("explicit runner_question_id differs from original-row ordering")
    result = {"question_id": qid}
    if benchmark == "gpqa":
        _text(row["Question"], "Question")
        _text(row["High-level domain"], "High-level domain")
        original = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in range(1, 4)]
        _options(original, 4, 4)
        if gpqa_choice_order is None:
            raise ValueError("GPQA needs the recorded choice order for this question")
        choices = _options(gpqa_choice_order, 4, 4)
        if Counter(choices) != Counter(original):
            raise ValueError("GPQA choice order does not contain exactly the original options")
        if choices.count(row["Correct Answer"]) != 1:
            raise ValueError("GPQA correct option text is ambiguous")
        result.update(prompt=_gpqa_prompt(runner, source_runner, row, choices, runner.COT_TEMPLATE),
                      direct_prompt=_gpqa_prompt(runner, source_runner, row, choices, runner.DIRECT_TEMPLATE),
                      followup=runner.ANSWER_FOLLOWUP, labels=list("ABCD"),
                      ground_truth=chr(65 + choices.index(row["Correct Answer"])))
    elif benchmark == "mmlu":
        _text(row["question"], "question"); _text(row["subject"], "subject")
        _options(row["choices"], 4, 4)
        result.update(prompt=runner.build_prompt(row, runner.COT_TEMPLATE),
                      direct_prompt=runner.build_prompt(row, runner.DIRECT_TEMPLATE),
                      followup=runner.ANSWER_FOLLOWUP, labels=list("ABCD"),
                      ground_truth=runner.LABEL_MAP[_index(row["answer"], 4)])
    elif benchmark == "agie":
        _text(row["question"], "question"); _text(row["task"], "task")
        options = _options(row["choices"], 2, 5)
        labels = runner.letters_for(row)
        result.update(prompt=runner.build_prompt(row, runner.COT_TEMPLATE),
                      direct_prompt=runner.build_prompt(row, runner.DIRECT_TEMPLATE),
                      followup=runner.ANSWER_FOLLOWUP_TMPL.format(letters_list=runner.letters_list_str(labels)),
                      labels=list(labels), ground_truth=labels[_index(row["answer"], len(options))])
    elif benchmark == "mmlupro":
        _text(row["question"], "question"); _text(row["category"], "category")
        options = _options(row["options"], 3, 10)
        labels = runner.get_labels(len(options))
        if row["answer"] not in labels:
            raise ValueError("MMLU-Pro gold label is outside valid choices")
        result.update(prompt=runner.build_cot_prompt(row), direct_prompt=runner.build_direct_prompt(row),
                      followup=runner.build_followup(row), labels=list(labels), ground_truth=row["answer"])
    else:
        problem = _text(row["question" if benchmark == "gsm8k" else "problem"], "problem")
        if benchmark == "gsm8k":
            gold = runner.extract_gsm8k_answer(_text(row["answer"], "answer"))
        elif benchmark == "math_t":
            gold = row.get("answer", runner.extract_boxed_answer(row.get("solution", "")))
        else:
            gold = str(row["answer"]).strip()
        _text(gold, "reference answer")
        result.update(prompt=runner.COT_TEMPLATE.format(problem=problem),
                      direct_prompt=runner.DIRECT_TEMPLATE.format(problem=problem),
                      followup=runner.ANSWER_FOLLOWUP, ground_truth=gold)
    result["prompt_sha256"] = measures.prompt_sha256(result["prompt"])
    return result


def prepare_items(benchmark: str, benchmark_rows: Sequence[Mapping[str, Any]],
                  cot_records: Sequence[Mapping[str, Any]], *, model: str, family: str, scale_b: float,
                  source_runner: str, source_config: Mapping[str, Any],
                  subtasks: Mapping[str, str],
                  gpqa_choice_orders: Mapping[str, Sequence[str]] | None = None) -> tuple[list[dict], dict]:
    """Return prepared items and exhaustive join diagnostics without model calls.

    Only the selected runner's source bytes are read for provenance; benchmark
    rows and CoT records are supplied by the caller.

    Duplicate successful attempts are accepted only when their trace, gold,
    prompt hash and supplied model metadata are identical. Failed retries are
    retained in the report. Conflicting successes reject that question.
    """
    if source_runner not in RUNNERS or RUNNERS[source_runner][1] != benchmark:
        raise ValueError("source_runner does not implement the selected benchmark")
    if not isinstance(subtasks, Mapping) or not isinstance(source_config, Mapping):
        raise ValueError("subtasks and source_config must be mappings")
    if any(not isinstance(key, str) for key in subtasks):
        raise ValueError("subtask mapping keys must be question-ID strings")
    _text(model, "model"); _text(family, "family")
    if isinstance(scale_b, bool) or not math.isfinite(float(scale_b)) or float(scale_b) <= 0:
        raise ValueError("scale_b must be positive and finite")
    if source_config.get("model") != model:
        raise ValueError("source run_config model differs from the requested checkpoint")
    cot_phase = "exp1_cot" if source_runner == "run_gpqa" else "cot"
    if source_config.get("dataset") not in DATASET_NAMES[benchmark] or source_config.get("phase") != cot_phase:
        raise ValueError("source run_config must identify this benchmark's cot phase")
    if not benchmark_rows:
        raise ValueError("benchmark input contains no rows")
    if gpqa_choice_orders is not None and not isinstance(gpqa_choice_orders, Mapping):
        raise ValueError("gpqa_choice_orders must be a mapping")
    if any(not isinstance(key, str) for key in (gpqa_choice_orders or {})):
        raise ValueError("choice-order mapping keys must be question-ID strings")
    runner = importlib.import_module(RUNNERS[source_runner][0])
    provenance = {"model": model, "family": family, "scale_b": float(scale_b), "source_runner": source_runner,
                  "source_runner_sha256": hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
                  "source_config_sha256": _digest(source_config),
                  "source_git_commit": source_config.get("git_commit"),
                  "source_sha256": source_config.get("source_sha256"),
                  "benchmark_rows_sha256": _digest(benchmark_rows), "cot_records_sha256": _digest(cot_records)}
    report = {"benchmark": benchmark, **provenance, "raw_row_count": len(benchmark_rows),
              "cot_record_count": len(cot_records), "items": [], "unmatched_cot_records": [],
              "malformed_cot_records": []}
    grouped = defaultdict(list)
    for pos, record in enumerate(cot_records):
        if not isinstance(record, Mapping) or not isinstance(record.get("question_id"), str) or not record["question_id"].strip():
            report["malformed_cot_records"].append({"record_index": pos, "reason": "missing or invalid question_id"})
            continue
        grouped[record["question_id"]].append((pos, record))
    id_counts = Counter()
    for index, row in enumerate(benchmark_rows):
        try:
            id_counts[question_id(benchmark, row, index)] += 1
        except (ValueError, KeyError, TypeError):
            pass
    prepared, expected = [], set()
    for index, row in enumerate(benchmark_rows):
        entry = {"row_index": index, "status": "rejected"}
        try:
            qid = question_id(benchmark, row, index)
            entry["question_id"] = qid; expected.add(qid)
            attempts = grouped.get(qid, [])
            entry["cot_record_indices"] = [pos for pos, _ in attempts]
            entry["failed_attempts"] = [{"record_index": pos, "error": rec["error"]}
                                       for pos, rec in attempts if rec.get("error") is not None]
            if id_counts[qid] != 1:
                raise ValueError("duplicate original benchmark question_id")
            if not attempts:
                raise ValueError("missing CoT record")
            successes = [(pos, rec) for pos, rec in attempts if rec.get("error") is None]
            if not successes:
                raise ValueError("all CoT attempts failed")
            signatures = {_digest({key: rec.get(key) for key in (
                "reasoning", "ground_truth", "prompt_sha256", "model", "family", "scale_b")}) for _, rec in successes}
            if len(signatures) != 1:
                raise ValueError("conflicting successful CoT records; explicit source selection required")
            pos, record = successes[0]
            choice_order = (gpqa_choice_orders or {}).get(qid)
            choice_order_source = "explicit_mapping"
            if benchmark == "gpqa" and choice_order is None:
                choice_order = recover_gpqa_choice_order(row, record.get("prompt_sha256"), source_runner=source_runner)
                choice_order_source = "verified_prompt_hash"
            item = build_question(benchmark, row, index, source_runner=source_runner, gpqa_choice_order=choice_order)
            subtask = _text(subtasks.get(qid), "explicit subtask mapping")
            if record.get("prompt_sha256") != item["prompt_sha256"]:
                raise ValueError("missing or mismatched CoT prompt_sha256")
            if "ground_truth" not in record or str(record["ground_truth"]).strip() != str(item["ground_truth"]).strip():
                raise ValueError("CoT reference answer differs from the original benchmark")
            for key, expected_value in (("model", model), ("family", family), ("scale_b", float(scale_b))):
                if key in record and record[key] != expected_value:
                    raise ValueError(f"CoT {key} disagrees with explicit checkpoint metadata")
            trace = _text(record.get("reasoning"), "CoT reasoning")
            if trace.lstrip().startswith("ERROR:"):
                raise ValueError("CoT reasoning contains an error placeholder")
            item.update(benchmark=benchmark, model=model, family=family, scale_b=float(scale_b),
                        subtask=subtask, reasoning=trace,
                        trace_source={**provenance, "benchmark_row_index": index,
                                      "benchmark_row_sha256": _digest(row), "cot_record_index": pos,
                                      "cot_record_sha256": _digest(record)})
            if benchmark == "gpqa":
                item["trace_source"].update(choice_order=choice_order, choice_order_source=choice_order_source)
            prepared.append(item)
            entry.update(status="prepared", accepted_cot_record_index=pos,
                         identical_successful_attempts=len(successes))
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            entry["reason"] = str(exc)
        report["items"].append(entry)
    for qid, attempts in grouped.items():
        if qid not in expected:
            report["unmatched_cot_records"].extend({"question_id": qid, "record_index": pos,
                "error": rec.get("error")} for pos, rec in attempts)
    report["unexpected_subtask_ids"] = sorted(set(subtasks) - expected)
    report["unexpected_choice_order_ids"] = sorted(set(gpqa_choice_orders or {}) - expected)
    report["prepared_count"] = len(prepared)
    report["rejected_count"] = len(benchmark_rows) - len(prepared)
    report["complete"] = not (report["rejected_count"] or report["unmatched_cot_records"]
        or report["malformed_cot_records"] or report["unexpected_subtask_ids"] or report["unexpected_choice_order_ids"])
    return prepared, report


def _read_jsonl(path: str) -> list[dict]:
    values = []
    # Split on "\n" only: str.splitlines() also splits on U+2028/U+2029/U+0085 inside JSON strings.
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        values.append(value)
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--source-runner", required=True, choices=tuple(RUNNERS))
    for name in ("benchmark-rows", "cot", "cot-config", "subtasks", "model", "family", "out", "report"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--scale-b", required=True, type=float)
    parser.add_argument("--gpqa-choice-orders")
    args = parser.parse_args(argv)
    out, report_path = Path(args.out), Path(args.report)
    if out.resolve() == report_path.resolve() or out.exists() or report_path.exists():
        parser.error("items/report must be distinct fresh output paths")
    try:
        items, report = prepare_items(args.benchmark, _read_jsonl(args.benchmark_rows), _read_jsonl(args.cot),
            model=args.model, family=args.family, scale_b=args.scale_b, source_runner=args.source_runner,
            source_config=json.loads(Path(args.cot_config).read_text()),
            subtasks=json.loads(Path(args.subtasks).read_text()),
            gpqa_choice_orders=json.loads(Path(args.gpqa_choice_orders).read_text()) if args.gpqa_choice_orders else None)
    except (ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    for path in (out, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
