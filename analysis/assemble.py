"""Assemble the analysis input tables from runner outputs.

Writes ``<out>/{predictive_value,flagging,retained_mass,table4,scale_fits}.csv``,
one row per (model, benchmark, question) except ``retained_mass`` (one row per
item and condition). Records with an ``error`` are not used, except that open-ended
direct records (for ``table4`` / ``scale_fits``) and every ``retained_mass`` source also
use records whose only failure is the correctness judge (``error_stage: judge``: the
scores are measured; counted in ``assembly.json`` as ``judge_failed_records_used``) (``assembly.json`` counts the error-only items per
(model, benchmark) and ``error_kind``); for a question
stored more than once the last error-free record counts.

``table4`` and ``scale_fits`` (``tag`` = model name as used in the output
directory) use only the direct run and the mask-10% run:

* ``necessity``: ``-kl_oh_cot`` of the mask-10% run (gold log-probability with
  the intact trace) minus the gold log-probability of the direct run;
* ``robustness``: ``-js_cot_cotm`` of the mask-10% run;
* ``subtask``: the field of the CoT record named by ``--subtask-field``;
* ``complete_coverage``: True when, in the direct run, the intact trace and every mask
  probe, all valid labels were observed (multiple choice) or every gold position was
  among the returned top-k (open-ended); False when any is not; empty when unknown
  (the records do not hold the information, or there is no direct record).

``retained_mass`` rows of open-ended records that store ``gold_covered`` carry
``n_gold_positions`` and ``n_gold_covered`` (empty for records written without it).

Column definitions of ``predictive_value`` and ``flagging``:

* intact condition: the unedited baseline of the sentence ablation run of
  ``--validation-draw`` (``p_intact_max``, ``entropy_intact`` in nats,
  ``correct_intact``, ``logp_gold_intact``);
* question-only condition: the direct run (``p_q_max``, ``correct_qonly``,
  ``logp_gold_q``);
* ``N`` (``necessity``) = ``logp_gold_intact - logp_gold_q``; for open-ended
  benchmarks both are per-token means from teacher forcing;
* ``y``: for items correct with the intact trace, 1 if the meaning-breaking
  edit of ``--validation-draw`` gives a wrong answer; empty otherwise;
* ``R`` (``robustness``): ``-JS``, so higher means more robust; the JS is chosen
  by ``--robustness``: ``mask10`` is ``js_cot_cotm`` of the mask-10% run;
  ``para``/``neg``/``del``/``mask`` is ``js_<name>`` of the sentence ablation run
  of ``--robustness-draw``, which must differ from the validation draw. For ``del``
  an item whose deletion removed every sentence retains its measured R and a
  ``delete_empties_trace`` flag. Independently sampled edits may overlap; their
  measured R is retained with an ``overlapping_selection`` flag;
* ``log_trace_len``: natural log of the trace's whitespace-token count;
* ``family``, ``scale_b`` (billions of parameters) and ``log_size``
  (natural log of ``scale_b``): from ``--models``;
* ``agree_rate``: share of the mask probes of the mask-10% run whose predicted
  label equals the intact-trace prediction of that run (with ``--n_probes 1``,
  the runner default, 0 or 1). ``--agree-rate`` supplies a legacy table instead:
  every row then comes from that table, the recorded values are not read, and a
  row without a value there is an error. An item without an error-free mask-10%
  record has an empty ``agree_rate`` (counted under ``agree_rate`` in
  ``assembly.json``; ``predictive_value.prepare`` drops such rows); an error-free
  record lacking the field is an error;
* a multiple-choice direct record whose gold label has no usable probability
  (``MeasureError``, e.g. ``zero_tail_mass``) is an error-only item for the question-only
  columns: they stay empty and the kind is counted under ``direct_predictive`` / ``direct_scale``.

``predictive_value`` and ``flagging`` cover multiple-choice benchmarks only:
``p_intact_max``, ``entropy_intact``, ``p_q_max`` and ``correct_qonly`` are not
defined for open-ended benchmarks.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

import measures
from analysis import predictive_value as pv
from analysis import table4
from analysis.jsonutil import dumps_strict, read_jsonl_counted
from llm_client import make_model_tag

MC_BENCHMARKS = ("gpqa", "mmlu", "agie", "mmlupro")
OPEN_DIRECT = {
    "gsm8k": ("kl_divergence_gsm8k_{tag}", "kl_onehot_direct"),
    "math_t": ("kl_direct_math_t_{tag}", "kl_oh_direct"),
    "omni": ("kl_direct_omni_{tag}", "kl_oh_direct"),
}
BENCHMARKS = MC_BENCHMARKS + tuple(OPEN_DIRECT)
CONFIDENCE_TABLES = ("predictive_value", "flagging")
SCALE_TABLES = ("table4", "scale_fits")
TABLES = CONFIDENCE_TABLES + ("retained_mass",) + SCALE_TABLES
VARIANTS = ("para", "neg", "del", "mask")
ROBUSTNESS = ("mask10",) + VARIANTS


UNKNOWN_ERROR_KIND = "unknown"
NO_RECORD_KIND = "no_record"
# Undecodable (e.g. truncated) jsonl lines skipped by ``read_records``, "folder/file" -> count;
# reset by ``build_tables`` and written to ``assembly.json``.
SKIPPED_LINES: Counter = Counter()
# Records whose only failure is the judge, used for their scores, "folder" -> count; same lifetime.
JUDGE_FAILED_USED: Counter = Counter()
# Masking unit of every masked-trace folder read ("folder" -> "token" | "word"); same lifetime.
# Folders written before the unit was recorded are word-masked. One assembly takes one unit.
MASK_UNITS: dict = {}
MASKED_FOLDER_PREFIXES = ("kl_mask10_", "abl_sent_")


def note_mask_unit(directory: Path, records) -> None:
    """Record the masking unit of a masked-trace folder; its records and run_config must agree."""
    if not directory.name.startswith(MASKED_FOLDER_PREFIXES):
        return
    config_path = directory / "run_config.json"
    units = {measures.mask_unit_of(record) for record in records}
    if config_path.exists():
        units.add(measures.mask_unit_of(json.loads(config_path.read_text())))
    try:
        MASK_UNITS[directory.name] = measures.require_single_mask_unit(units, str(directory))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def assembled_mask_unit():
    """The one masking unit of the folders read since ``build_tables`` started."""
    try:
        return measures.require_single_mask_unit(MASK_UNITS.values(), "the assembled results")
    except ValueError as exc:
        raise SystemExit(f"{exc} ({dict(sorted(MASK_UNITS.items()))})") from exc


def read_records(directory: Path, use_judge_failed: bool = False) -> tuple[dict, dict]:
    """(question_id -> last error-free record, {id: error_kind} of ids that only have
    error records; the kind is that of the last error record, ``unknown`` for legacy
    records without ``error_kind``).

    Several error-free records of one item (reruns) must agree on ground_truth and
    prompt_sha256 when both carry them; a conflict raises instead of picking one.

    With ``use_judge_failed`` (readers that use scores only, never correctness) an item
    without an error-free record takes its last record whose only error is the judge."""
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no runner output in {directory}")
    good, failed, unjudged = {}, {}, {}
    for path in files:
        rows, n_skipped = read_jsonl_counted(path)
        SKIPPED_LINES[f"{directory.name}/{path.name}"] += n_skipped
        for record in rows:
            if record.get("error") is None:
                previous = good.get(record["question_id"])
                if previous is not None:
                    for key in ("ground_truth", "prompt_sha256"):
                        if key in previous and key in record and previous[key] != record[key]:
                            raise SystemExit(f"{path}: {record['question_id']} has error-free "
                                             f"records that disagree on {key}")
                good[record["question_id"]] = record
            else:
                failed[record["question_id"]] = record.get("error_kind") or UNKNOWN_ERROR_KIND
                if use_judge_failed and measures.is_judge_only_error(record):
                    unjudged[record["question_id"]] = record
    note_mask_unit(directory, good.values())
    used = {q: record for q, record in unjudged.items() if q not in good}
    if used:
        JUDGE_FAILED_USED[directory.name] = len(used)
        good.update(used)
    return good, {q: kind for q, kind in failed.items() if q not in good}


def ablation_dir(results: Path, benchmark: str, tag: str, draw: int) -> Path:
    suffix = f"_draw{draw}" if draw else ""
    return results / f"abl_sent_{benchmark}_{tag}{suffix}"


def load_models(path: str) -> dict:
    models = json.loads(Path(path).read_text())
    for name, meta in models.items():
        if not meta.get("family") or not float(meta.get("size_b", 0)) > 0:
            raise SystemExit(f"--models: {name!r} needs 'family' and a positive 'size_b'")
    return models


def known_coverage(flag) -> dict:
    """``coverage_q`` entry of a question-only record; absent when unknown."""
    return {} if flag is None else {"coverage_q": flag}


def question_only(results: Path, benchmark: str, tag: str, rejected: Counter | None = None,
                  failed: dict | None = None) -> dict:
    """question_id -> question-only columns from the direct run.

    A multiple-choice record whose gold label has no usable probability (a
    ``MeasureError``, e.g. ``zero_tail_mass``) is an error-only item: it is left
    out and its ``kind`` is added to ``rejected``. Error-only items of the direct run itself
    (``{id: error_kind}``) are added to ``failed``."""
    if benchmark in OPEN_DIRECT:
        folder, key = OPEN_DIRECT[benchmark]
        records, direct_failed = read_records(results / folder.format(tag=tag), use_judge_failed=True)
        if failed is not None:
            failed.update(direct_failed)
        out = {}
        for q, r in records.items():
            covered = r.get("gold_covered")
            if isinstance(covered, dict):  # gsm8k: one record holds both conditions
                covered = covered.get("direct")
            out[q] = {"logp_gold_q": -r[key],
                      **known_coverage(measures.positions_complete(covered))}
        return out
    records, direct_failed = read_records(results / f"exp2_direct_{benchmark}_{tag}")
    if failed is not None:
        failed.update(direct_failed)
    out = {}
    for q, r in records.items():
        try:
            logp_gold_q = -measures.kl_onehot_choice(r["top_probs"], r["ground_truth"])
        except measures.MeasureError as exc:
            if rejected is not None:
                rejected[exc.kind] += 1
            continue
        out[q] = {"ground_truth": r["ground_truth"],
                  "p_q_max": max(r["top_probs"].values()),
                  "correct_qonly": int(r["predicted"] == r["ground_truth"]),
                  "logp_gold_q": logp_gold_q,
                  **known_coverage(measures.labels_complete(r.get("n_choices_missing")))}
    return out


def mask_coverage(record: dict, benchmark: str) -> list:
    """Coverage flags of the intact trace and every mask probe of one mask-10% record."""
    keys = ["cot"] + measures.probe_keys("cot_m", int(record.get("n_probes") or
                                                      len(record.get("predicted_probes") or [None])))
    if benchmark in MC_BENCHMARKS:
        missing = record.get("n_choices_missing") or {}
        return [measures.labels_complete(missing.get(k)) for k in keys]
    covered = record.get("gold_covered") or {}
    return [measures.positions_complete(covered.get(k)) for k in keys]


def negate(value):
    return None if value is None else -value


def deletion_empties_trace(record: dict) -> bool:
    """True when the deletion removed every sentence (flag, else all sentences selected)."""
    flag = record.get("delete_empties_trace")
    if flag is not None:
        return bool(flag)
    n = record.get("n_sentences")
    return bool(n) and record.get("n_sent_perturbed") == n


def robustness_values(results: Path, benchmark: str, tag: str, args, failed: dict | None = None) -> dict:
    """question_id -> (R = -JS, selected sentence indices or None, deletion emptied the
    trace). R is retained in every case; the emptied flag only applies to ``--robustness
    del`` and is carried as the ``delete_empties_trace`` column."""
    if args.robustness == "mask10":
        records, run_failed = read_records(results / f"kl_mask10_{benchmark}_{tag}")
        if failed is not None:
            failed.update(run_failed)
        return {q: (negate(r["js_cot_cotm"]), None, False) for q, r in records.items()}
    records, run_failed = read_records(ablation_dir(results, benchmark, tag, args.robustness_draw))
    if failed is not None:
        failed.update(run_failed)
    return {q: (negate(r[f"js_{args.robustness}"]), r["sel_indices"],
                args.robustness == "del" and deletion_empties_trace(r))
            for q, r in records.items()}


def intact_columns(record: dict, benchmark: str) -> dict:
    if "is_correct_orig" not in record:
        raise SystemExit("sentence ablation records lack 'is_correct_orig'; re-run the ablation")
    columns = {
        "log_trace_len": math.log(record["n_trace_tokens"]),
        "correct_intact": int(record["is_correct_orig"]),
        "logp_gold_intact": -record["kl_oh_orig"],
        "y": int(not record["is_correct_neg"]) if record["is_correct_orig"] else None,
    }
    if benchmark in MC_BENCHMARKS:
        probs = record["top_probs_orig"].values()
        columns["p_intact_max"] = max(probs)
        columns["entropy_intact"] = -sum(p * math.log(p) for p in probs if p > 0)
    return columns


def note_failures(failures, source: str, model: str, benchmark: str, failed: dict) -> None:
    """Add the ``error_kind`` of error-only items to ``failures[(source, model, benchmark)]``.

    Items permanently excluded by a deterministic rejection (zero_tail_mass,
    duplicate_token_text) and transient failures stay distinguishable."""
    if failures is not None:
        failures.setdefault((source, model, benchmark), Counter()).update(failed.values())


def note_counts(failures, source: str, model: str, benchmark: str, counts: Counter,
                always: bool = False) -> None:
    """Add ``counts`` (kind -> n) under ``source``; ``always`` records an empty entry too."""
    if failures is not None and (counts or always):
        failures.setdefault((source, model, benchmark), Counter()).update(counts)


def failure_report(failures: dict) -> list:
    return [dict(source=source, model=model, benchmark=benchmark, error_kinds=dict(sorted(c.items())),
                 n_items=sum(c.values()))
            for (source, model, benchmark), c in sorted(failures.items())]


def item_rows(results: Path, model: str, meta: dict, benchmark: str, args, failures=None) -> list:
    """One row per question with an error-free validation-draw record."""
    tag = make_model_tag(model)
    validation, failed = read_records(
        ablation_dir(results, benchmark, tag, args.validation_draw))
    note_failures(failures, "predictive", model, benchmark, failed)
    rejected = Counter()
    direct_failed, robust_failed = {}, {}
    direct = question_only(results, benchmark, tag, rejected, direct_failed)
    note_counts(failures, "direct_predictive", model, benchmark, rejected)
    note_failures(failures, "direct_run", model, benchmark, direct_failed)
    robust = robustness_values(results, benchmark, tag, args, robust_failed)
    note_failures(failures, "robustness_run", model, benchmark, robust_failed)
    # Validation items lacking a direct record / an R, by the kind of the error-only record
    # that explains it (``no_record`` when the run has no record of the item at all).
    no_direct = Counter(direct_failed.get(q, NO_RECORD_KIND) for q in validation if q not in direct)
    no_r = Counter(robust_failed.get(q, NO_RECORD_KIND) for q in validation if q not in robust)
    note_counts(failures, "without_direct_run", model, benchmark, no_direct, always=failures is not None)
    note_counts(failures, "without_r", model, benchmark, no_r, always=failures is not None)
    probes = {}
    if not args.agree_rate:
        probes, _ = read_records(results / f"kl_mask10_{benchmark}_{tag}")
    rows, overlapping = [], 0
    n_no_probe, n_emptied = 0, 0
    for qid, record in validation.items():
        q = dict(direct.get(qid, {}))
        q.pop("coverage_q", None)  # coverage belongs to the scale tables only
        gold = q.pop("ground_truth", record["ground_truth"])
        if gold != record["ground_truth"]:
            raise SystemExit(f"{model} {benchmark} {qid}: direct and ablation runs "
                             "have different ground truth")
        r_value, indices, emptied = robust.get(qid, (None, None, False))
        # Retain measured empty-trace deletions in the matched sample.
        n_emptied += emptied
        # R is retained; the row is flagged when the two draws edited any common sentence,
        # not only all of them (``overlapping_selection``).
        same = indices is not None and bool(set(indices) & set(record["sel_indices"]))
        overlapping += same
        row = {"question_id": qid, "model": model, "family": meta["family"],
               "benchmark": benchmark, "scale_b": float(meta["size_b"]),
               "log_size": math.log(float(meta["size_b"])), "R": r_value,
               "overlapping_selection": same, "delete_empties_trace": emptied,
               **intact_columns(record, benchmark), **q}
        if not args.agree_rate:
            probe_record = probes.get(qid)
            if probe_record is None:
                # No error-free mask-10% record: counted, and prepare drops the empty row.
                n_no_probe += 1
                row["agree_rate"] = None
            elif "agree_rate" not in probe_record:
                raise SystemExit(f"{model} {benchmark} {qid}: mask probes lack agree_rate; "
                                 "rerun masking with --n_probes or supply a legacy --agree-rate table")
            else:
                row["agree_rate"] = probe_record["agree_rate"]
        row["N"] = (row["logp_gold_intact"] - row["logp_gold_q"]
                    if "logp_gold_q" in row else None)
        rows.append(row)
    note_counts(failures, "agree_rate", model, benchmark,
                Counter({"no_error_free_mask10_record": n_no_probe} if n_no_probe else {}),
                always=bool(failures is not None and not args.agree_rate))
    print(f"{model} {benchmark}: {len(rows)} items; {len(failed)} with only error records {dict(Counter(failed.values()))}; "
          f"{sum(q not in direct for q in validation)} without direct run; "
          f"{sum(q not in robust for q in validation)} without R; "
          f"{overlapping} where the two draws share a selected sentence (measured R retained); "
          f"{n_emptied} where the deletion emptied the trace (measured R retained); "
          f"{n_no_probe} without an error-free mask-10% record (agree_rate left empty)", file=sys.stderr)
    return rows


def scale_rows(results: Path, model: str, meta: dict, benchmark: str, failures=None) -> list:
    """One row per question with an error-free mask-10% record."""
    tag = make_model_tag(model)
    masked, failed = read_records(results / f"kl_mask10_{benchmark}_{tag}")
    note_failures(failures, "scale", model, benchmark, failed)
    rejected = Counter()
    direct_failed = {}
    direct = question_only(results, benchmark, tag, rejected, direct_failed)
    note_counts(failures, "direct_scale", model, benchmark, rejected)
    note_failures(failures, "direct_run_scale", model, benchmark, direct_failed)
    no_direct = Counter(direct_failed.get(q, NO_RECORD_KIND) for q in masked if q not in direct)
    note_counts(failures, "without_direct_run_scale", model, benchmark, no_direct,
                always=failures is not None)
    rows = []
    for qid, record in masked.items():
        q = direct.get(qid, {})
        if "ground_truth" in q and q["ground_truth"] != record["ground_truth"]:
            raise SystemExit(f"{model} {benchmark} {qid}: direct and mask-10% runs "
                             "have different ground truth")
        rows.append({
            "question_id": qid, "model": model, "family": meta["family"],
            "benchmark": benchmark, "scale_b": float(meta["size_b"]),
            "necessity": (-record["kl_oh_cot"] - q["logp_gold_q"] if q else None),
            "robustness": negate(record["js_cot_cotm"]),
            "complete_coverage": measures.combine_coverage(
                [q.get("coverage_q")] + mask_coverage(record, benchmark)),
        })
    print(f"{model} {benchmark} (scale): {len(rows)} items; {len(failed)} with only error "
          f"records {dict(Counter(failed.values()))}; {sum(q not in direct for q in masked)} without direct run",
          file=sys.stderr)
    return rows


def parse_subtask_fields(pairs: list) -> dict:
    fields = {}
    for pair in pairs or []:
        benchmark, sep, field = pair.partition("=")
        if not sep or not field:
            raise SystemExit(f"--subtask-field expects BENCHMARK=FIELD, got {pair!r}")
        fields[benchmark] = field
    return fields


def add_subtasks(frame: pd.DataFrame, results: Path, fields: dict) -> pd.DataFrame:
    values = []
    cache = {}
    for model, benchmark, qid in zip(frame["model"], frame["benchmark"], frame["question_id"]):
        key = (model, benchmark)
        if key not in cache:
            folder = results / f"exp1_cot_{benchmark}_{make_model_tag(model)}"
            cache[key] = read_records(folder)[0]
        field = fields[benchmark]
        value = cache[key].get(qid, {}).get(field)
        if value in (None, ""):
            raise SystemExit(f"--subtask-field: CoT record {qid} of {model} has no {field!r}")
        values.append(value)
    return frame.assign(subtask=values)


def add_agree_rate(frame: pd.DataFrame, path: str) -> pd.DataFrame:
    agree = pv.load_records(path)
    keys = ["model", "benchmark", "question_id"]
    missing = [c for c in keys + ["agree_rate"] if c not in agree.columns]
    if missing:
        raise SystemExit(f"--agree-rate is missing columns {missing}")
    agree = agree[keys + ["agree_rate"]].astype({"question_id": str})
    merged = frame.merge(agree, on=keys, how="left", validate="one_to_one")
    n_missing = int(merged["agree_rate"].isna().sum())
    if n_missing:
        raise SystemExit(f"--agree-rate has no value for {n_missing} rows")
    return merged


def _mass_rows(record: dict, prefix: str) -> list:
    """(condition, choice_mass_observed, tail_mass, n_choices_missing) of one record."""
    found = {}
    for column in ("choice_mass_observed", "tail_mass", "topk_mass", "topk_count", "n_choices_missing",
                   "gold_covered"):
        for key, value in record.items():
            if key == column and isinstance(value, dict):
                for name, v in value.items():
                    found.setdefault(f"{prefix}_{name}", {})[column] = v
            elif key == column or key.startswith(column + "_"):
                name = key[len(column) + 1:]
                condition = f"{prefix}_{name}" if name else prefix
                if value is not None:
                    found.setdefault(condition, {})[column] = value
    if record.get("correct_tail_mass") is not None:
        found.setdefault(prefix, {})["tail_mass"] = record["correct_tail_mass"]
    for values in found.values():
        covered = values.pop("gold_covered", None)
        if covered:
            values.update(n_gold_positions=len(covered), n_gold_covered=sum(covered))
    return [{"condition": c, **v} for c, v in found.items()
            if {"choice_mass_observed", "tail_mass", "n_gold_positions"} & set(v)]


def mass_table(results: Path, models: dict, benchmarks: list) -> pd.DataFrame:
    rows = []
    for model in models:
        tag = make_model_tag(model)
        for benchmark in benchmarks:
            sources = [(f"exp1_cot_{benchmark}_{tag}", "intact"),
                       (f"exp2_direct_{benchmark}_{tag}", "question_only"),
                       (f"kl_mask10_{benchmark}_{tag}", "mask10"),
                       (f"abl_sent_{benchmark}_{tag}", "sent")]
            sources += [(p.name, "sent") for p in
                        sorted(results.glob(f"abl_sent_{benchmark}_{tag}_draw*"))]
            if benchmark in OPEN_DIRECT:  # open-ended question-only / teacher-forced direct run
                sources.append((OPEN_DIRECT[benchmark][0].format(tag=tag),
                                "kldiv" if benchmark == "gsm8k" else "question_only"))
            for folder, prefix in sources:
                if not (results / folder).is_dir():
                    continue
                _, sep, draw = folder.rpartition(f"{tag}_draw")
                for qid, record in read_records(results / folder, use_judge_failed=True)[0].items():
                    for row in _mass_rows(record, prefix):
                        if sep:
                            row["condition"] += f"_draw{draw}"
                        rows.append({"model": model, "family": models[model]["family"],
                                     "benchmark": benchmark, "question_id": qid, **row})
    if not rows:
        raise SystemExit(f"no retained-mass fields found under {results}")
    columns = ["model", "family", "benchmark", "condition", "question_id",
               "choice_mass_observed", "tail_mass", "topk_mass", "topk_count", "n_choices_missing",
               "n_gold_positions", "n_gold_covered"]
    return pd.DataFrame(rows).reindex(columns=columns)


def check_arguments(args) -> dict:
    """Fail before reading anything when a needed definition was not given."""
    confidence = [t for t in args.tables if t in CONFIDENCE_TABLES]
    fields = parse_subtask_fields(args.subtask_field)
    if confidence:
        if args.validation_draw is None or args.robustness is None:
            raise SystemExit(f"{confidence} need --validation-draw and --robustness")
        if args.robustness != "mask10":
            if args.robustness_draw is None:
                raise SystemExit(f"--robustness {args.robustness} needs --robustness-draw")
            if args.robustness_draw == args.validation_draw:
                raise SystemExit("--robustness-draw must be a different draw "
                                 "from --validation-draw")
    if confidence:
        open_ended = [b for b in args.benchmarks if b in OPEN_DIRECT]
        if open_ended:
            raise SystemExit(f"{confidence}: p_intact_max, entropy_intact, p_q_max and "
                             f"correct_qonly are not defined for {open_ended}")
    if any(t in SCALE_TABLES for t in args.tables):
        missing = [b for b in args.benchmarks if b not in fields]
        if missing:
            raise SystemExit(f"pass --subtask-field BENCHMARK=FIELD for {missing}")
    return fields


def build_tables(args, failures=None) -> dict:
    fields = check_arguments(args)
    SKIPPED_LINES.clear()
    JUDGE_FAILED_USED.clear()
    MASK_UNITS.clear()
    results, models = Path(args.results), load_models(args.models)
    tables = {}
    if "retained_mass" in args.tables:
        tables["retained_mass"] = mass_table(results, models, args.benchmarks)
    cells = [(model, meta, benchmark) for model, meta in models.items()
             for benchmark in args.benchmarks]
    confidence = [t for t in args.tables if t in CONFIDENCE_TABLES]
    if confidence:
        frame = pd.DataFrame([row for cell in cells for row in item_rows(results, *cell, args, failures)])
        records = add_agree_rate(frame, args.agree_rate) if args.agree_rate else frame
        # Independent draws may select the same sentence. Preserve measured
        # robustness and record overlap/empty deletion without dropping rows.
        records = records.reindex(columns=list(pv.REQUIRED_COLUMNS) +
            ['overlapping_selection', 'delete_empties_trace'])
        # Constant columns that record how R was defined; prepare echoes them into the reports.
        records = records.assign(robustness_kind=args.robustness,
                                 robustness_draw=args.robustness_draw if args.robustness != "mask10" else None,
                                 validation_draw=args.validation_draw)
        tables.update({t: records for t in confidence})
    scale = [t for t in args.tables if t in SCALE_TABLES]
    if scale:
        if args.robustness not in (None, "mask10"):
            print(f"{scale}: robustness is from the mask-10% run; --robustness "
                  f"{args.robustness} does not apply", file=sys.stderr)
        frame = pd.DataFrame([row for cell in cells for row in scale_rows(results, *cell, failures)])
        long = add_subtasks(frame, results, fields).reindex(
            columns=list(table4.REQUIRED) + ["complete_coverage"])
        tables.update({t: long for t in scale})
    assembled_mask_unit()
    return tables


def argument_record(args) -> dict:
    """Parsed arguments that define R, the intact baseline and y, for ``assembly.json``
    (file arguments as basenames, so the report holds no absolute or home directory)."""
    confidence = any(t in CONFIDENCE_TABLES for t in args.tables)
    return {"tables": list(args.tables), "benchmarks": list(args.benchmarks),
            "models": Path(args.models).name, "robustness_kind": args.robustness,
            "robustness_draw": args.robustness_draw if args.robustness != "mask10" else None,
            "validation_draw": args.validation_draw,
            "agree_rate_source": (Path(args.agree_rate).name if args.agree_rate else
                                  "mask10_run_record" if confidence else None),
            "subtask_field": list(args.subtask_field or [])}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results", help="directory of runner outputs")
    p.add_argument("--models", required=True,
                   help='JSON: {"<model>": {"family": str, "size_b": number}}')
    p.add_argument("--benchmarks", nargs="+", required=True, choices=BENCHMARKS)
    p.add_argument("--out", required=True)
    p.add_argument("--tables", nargs="+", choices=TABLES, default=list(TABLES))
    p.add_argument("--validation-draw", type=int, default=None,
                   help="sentence ablation draw that gives the intact baseline and y")
    p.add_argument("--robustness", choices=ROBUSTNESS, default=None,
                   help="which perturbation's JS gives R = -JS (predictive tables)")
    p.add_argument("--robustness-draw", type=int, default=None,
                   help="sentence ablation draw used for R (not for mask10)")
    p.add_argument("--agree-rate", default=None,
                   help="csv/parquet: model, benchmark, question_id, agree_rate")
    p.add_argument("--subtask-field", nargs="+", default=None, metavar="BENCHMARK=FIELD",
                   help="CoT record field used as subtask, per benchmark")
    return p.parse_args(argv)


def refuse_stale_outputs(out: Path) -> None:
    """Stop when ``out`` holds a file this CLI writes: a table not rewritten now would stay
    beside the new ones as if it belonged to this run."""
    existing = [name for name in [f"{t}.csv" for t in TABLES] + ["assembly.json"]
                if (out / name).exists()]
    if existing:
        raise SystemExit(f"--out {out} already holds {existing}; use a new directory")


def main(argv=None) -> int:
    args = parse_args(argv)
    refuse_stale_outputs(Path(args.out))
    failures = {}
    MASK_UNITS.clear()
    tables = build_tables(args, failures)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "assembly.json").write_text(dumps_strict(
        {"arguments": argument_record(args),
         "error_only_items_by_error_kind": failure_report(failures),
         "skipped_lines": dict(sorted(SKIPPED_LINES.items())),
         "judge_failed_records_used": dict(sorted(JUDGE_FAILED_USED.items())),
         "mask_unit": assembled_mask_unit(),
         "mask_units_by_folder": dict(sorted(MASK_UNITS.items())),
         "note": "items with only error records, by the error_kind of their last error record "
                 f"({' / '.join(sorted(measures.FINAL_ERROR_KINDS))} are permanent rejections; "
                 "other kinds are transient failures; records without error_kind count as unknown); "
                 "without_direct_run / without_r / without_direct_run_scale count the items lacking "
                 "that value by the error_kind of the explaining error-only record (no_record: none); "
                 "skipped_lines counts undecodable (truncated) jsonl lines per file"}))
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
        print(f"{out / (name + '.csv')}: {len(frame)} rows", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
