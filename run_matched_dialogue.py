"""Matched-dialogue controls: gold-answer log-likelihood with the assistant turn replaced.

Every item is scored by one checkpoint under these conditions:

  own      [user: reasoning request][assistant: the checkpoint's own trace][user: follow-up]
  empty    same three messages, assistant turn = ``--placeholder`` (default: empty string)
  neutral  same three messages, assistant turn = a Wikipedia passage from ``--wiki_corpus``
           with exactly the trace's whitespace-word count (``wiki_passages.select_passage``)
  direct   single user turn with the item's direct prompt
  filler / shuffled   optional (``--extra_conditions``): the existing ``controls`` baselines

The reasoning request (``prompt``), the follow-up (``followup``) and the direct prompt
(``direct_prompt``) are taken from the item as written by ``prepare_paper_items.py``, i.e. the
source runner's ``COT_TEMPLATE``, ``ANSWER_FOLLOWUP`` and ``DIRECT_TEMPLATE``.

Gold-answer log-likelihood ``logp_gold``:

* multiple choice (item has ``labels``): one single-token chat call, log of the gold label's
  probability renormalized over the valid labels (``run_protocol_controls.query_condition``);
* open-ended (no ``labels``): ``llm_client.teacher_force_gold`` scores the gold answer's token
  ids; ``logp_gold`` is the mean over gold tokens of the log completed-token probability
  (the negative of the runners' ``kl_oh_*`` convention); ``logp_gold_sum`` is the sum.

Per-item contrasts (null when either condition failed)::

  own_minus_direct   own_minus_empty   own_minus_neutral   empty_minus_direct
  own_minus_filler / own_minus_shuffled   (when requested)

Input (``--items``): JSONL from ``prepare_paper_items.py`` for this checkpoint's own CoT
records.  Required fields: question_id, benchmark, model, family, scale_b, subtask, prompt,
direct_prompt, followup, reasoning, ground_truth (+ labels for multiple choice).  ``model``
must equal ``--model`` (own-trace condition).

Before any model call the runner checks every item and that the corpus has a passage long
enough for every trace.  Output (``--out``) is one JSONL record per item; ``run_config.json``
in ``<out>.provenance/`` records the settings including the corpus SHA-256, and a resume with
different settings is refused.  Exit status follows ``measures.exit_on_failures``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import controls
import llm_client
import measures
import run_protocol_controls
import wiki_passages

BASE_CONDITIONS = ("own", "empty", "neutral", "direct")
EXTRA_CONDITIONS = ("filler", "shuffled")
CONTRASTS = (("own_minus_direct", "own", "direct"), ("own_minus_empty", "own", "empty"),
             ("own_minus_neutral", "own", "neutral"), ("empty_minus_direct", "empty", "direct"),
             ("own_minus_filler", "own", "filler"), ("own_minus_shuffled", "own", "shuffled"))
REQUIRED_FIELDS = ("question_id", "benchmark", "model", "family", "scale_b", "subtask", "prompt",
                   "direct_prompt", "followup", "reasoning", "ground_truth")

write_lock = threading.Lock()
Messages = List[Dict[str, str]]


def task_of(item: Dict[str, Any]) -> str:
    return "mcq" if item.get("labels") else "open"


def validate_item(item: Dict[str, Any], model: str) -> None:
    """ValueError naming the first problem with an item."""
    qid = item.get("question_id")
    for field in REQUIRED_FIELDS:
        value = item.get(field)
        if field == "scale_b":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{qid}: scale_b must be a positive number")
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{qid}: {field} must be a nonempty string")
    if item["model"] != model:
        raise ValueError(f"{qid}: trace comes from {item['model']!r}, not the scored checkpoint "
                         f"{model!r}; this runner scores the checkpoint's own trace")


def condition_messages(item: Dict[str, Any], corpus: wiki_passages.Corpus, seed: int, placeholder: str,
                       extra: Sequence[str] = ()) -> Tuple[Dict[str, Messages], wiki_passages.Selection]:
    """Messages per condition and the selected neutral passage."""
    prompt, trace, followup = item["prompt"], item["reasoning"], item["followup"]
    n = controls.count_tokens(trace)
    selection = wiki_passages.select_passage(corpus, seed, item["question_id"], n)
    msgs = {
        "own": controls.trace_messages(prompt, trace, followup),
        "empty": controls.matched_template_messages(prompt, followup, placeholder),
        "neutral": controls.trace_messages(prompt, selection.text, followup),
        "direct": [{"role": "user", "content": item["direct_prompt"]}],
    }
    int_seed = int.from_bytes(hashlib.sha256(f"{seed}_{item['question_id']}".encode()).digest()[:8], "big")
    for kind in extra:
        if kind not in EXTRA_CONDITIONS:
            raise ValueError(f"unknown extra condition {kind!r}")
        text = controls.uninformative_text(n, int_seed, kind, trace=trace if kind == "shuffled" else None)
        msgs[kind] = controls.trace_messages(prompt, text, followup)
    return msgs, selection


def _error(exc: Exception) -> Dict[str, Any]:
    print(f"[ERROR] condition failed: {exc}", file=sys.stderr)
    return {"logp_gold": None, "error": measures.describe_exception(exc), "error_kind": measures.error_kind(exc)}


def score_open(client: Any, model: str, messages: Messages, gold: str, top_logprobs: int,
               vocab_size: int, thinking_model: bool = False) -> Dict[str, Any]:
    """Teacher-forced gold token ids; mean and sum of gold-token log probabilities."""
    try:
        results = llm_client.teacher_force_gold(client, model, messages, gold, top_logprobs,
                                                vocab_size, thinking_model)
        if not results:
            raise ValueError("no teacher-forcing tokens (empty gold answer)")
        probs = [measures.completed_token_prob(d, m, t, vocab_size) for t, d, m in results]
        nll = measures.mean_reference_nll(probs)  # rejects a zero probability (no floor)
        return {"logp_gold": -nll, "logp_gold_sum": math.fsum(math.log(p) for p in probs),
                "n_gold_tokens": len(results), "gold_covered": measures.gold_coverage(results),
                "mean_tail_mass": measures.mean_tail_mass(results), "error": None, "error_kind": None}
    except Exception as exc:  # recorded, never replaced by a value
        return _error(exc)


def score_condition(client: Any, model: str, item: Dict[str, Any], messages: Messages, top_logprobs: int,
                    vocab_size: int, thinking_model: bool) -> Dict[str, Any]:
    if task_of(item) == "mcq":
        return run_protocol_controls.query_condition(
            client, model, messages, tuple(item["labels"]), top_logprobs, item["ground_truth"], vocab_size)
    return score_open(client, model, messages, item["ground_truth"], top_logprobs, vocab_size, thinking_model)


def process_item(client: Any, model: str, item: Dict[str, Any], corpus: wiki_passages.Corpus, seed: int,
                 top_logprobs: int, placeholder: str, vocab_size: int, *, extra: Sequence[str] = (),
                 thinking_model: bool = False) -> Dict[str, Any]:
    """Every condition, the contrasts and the neutral-passage provenance for one item."""
    msgs, selection = condition_messages(item, corpus, seed, placeholder, extra)
    record: Dict[str, Any] = {
        "question_id": item["question_id"], "benchmark": item["benchmark"], "subtask": item["subtask"],
        "family": item["family"], "scale_b": item["scale_b"], "model": model, "task": task_of(item),
        "ground_truth": item["ground_truth"], "seed": seed, "placeholder": placeholder,
        "n_trace_words": controls.count_tokens(item["reasoning"]),
        "prompt_sha256": measures.prompt_sha256(item["prompt"]),
        "neutral_passage": selection.to_record(), "conditions": {}, "contrasts": {},
        "error": None, "error_kind": None,
    }
    for name, messages in msgs.items():
        record["conditions"][name] = score_condition(client, model, item, messages, top_logprobs,
                                                     vocab_size, thinking_model)
    for key, left, right in CONTRASTS:
        if left in msgs and right in msgs:
            a, b = record["conditions"][left]["logp_gold"], record["conditions"][right]["logp_gold"]
            record["contrasts"][key] = a - b if a is not None and b is not None else None
    failed = [n for n, c in record["conditions"].items() if c["error"] is not None]
    if failed:
        record["error"] = "failed conditions: " + ", ".join(failed)
        kinds = [record["conditions"][n].get("error_kind") for n in failed]
        # Final only if every failed condition is a deterministic rejection.
        record["error_kind"] = next((k for k in kinds if k not in measures.FINAL_ERROR_KINDS), kinds[0])
    return record


def run(client: Any, model: str, items: Sequence[Dict[str, Any]], corpus: wiki_passages.Corpus,
        out_path: Path, *, seed: int = 42, top_logprobs: int = measures.MC_TOP_LOGPROBS, workers: int = 8,
        placeholder: str = "", vocab_size: Optional[int] = None, extra: Sequence[str] = (),
        thinking_model: bool = False) -> List[Dict[str, Any]]:
    """Process items without a completed record, append to ``out_path``, return the new records."""
    vocab_size = measures.resolve_vocab_size(model, vocab_size)
    completed = run_protocol_controls.load_completed_ids(Path(out_path))
    pending = [it for it in items if it["question_id"] not in completed]

    def work(it: Dict[str, Any]) -> Dict[str, Any]:
        rec = process_item(client, model, it, corpus, seed, top_logprobs, placeholder, vocab_size,
                           extra=extra, thinking_model=thinking_model)
        with write_lock:
            with open(out_path, "a") as f:
                f.write(measures.dumps_record(rec) + "\n")
        return rec

    results = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for fut in as_completed([ex.submit(work, it) for it in pending]):
            results.append(fut.result())
    return results


def preflight(items: Sequence[Dict[str, Any]], corpus: wiki_passages.Corpus, model: str, seed: int) -> List[str]:
    """Problems that would make the run invalid, found before any model call."""
    problems, seen = [], set()
    for item in items:
        try:
            validate_item(item, model)
            if item["question_id"] in seen:
                raise ValueError(f"{item['question_id']}: duplicate question_id")
            seen.add(item["question_id"])
            wiki_passages.select_passage(corpus, seed, item["question_id"],
                                         controls.count_tokens(item["reasoning"]))
        except ValueError as exc:
            problems.append(str(exc))
    return problems


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--items", required=True, help="items JSONL from prepare_paper_items.py")
    p.add_argument("--model", required=True)
    p.add_argument("--provider", choices=["openai", "litellm", "vllm"], default="vllm")
    p.add_argument("--out", required=True, help="output JSONL")
    p.add_argument("--wiki_corpus", required=True, help="local JSONL with id/title/text (docs/controls.md)")
    p.add_argument("--top_logprobs", type=int, default=measures.MC_TOP_LOGPROBS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--placeholder", default="", help="assistant-turn text of the empty condition")
    p.add_argument("--vocab_size", type=int, default=None)
    p.add_argument("--extra_conditions", nargs="*", choices=EXTRA_CONDITIONS, default=[])
    p.add_argument("--thinking_model", action="store_true",
                   help="teacher-force open-ended gold with thinking off (Qwen3 / Ministral Reasoning)")
    measures.add_final_rejection_argument(p)
    args = p.parse_args(argv)
    measures.set_max_final_rejection_rate(args.max_final_rejection_rate)
    measures.MC_TOP_LOGPROBS = args.top_logprobs
    vocab_size = measures.resolve_vocab_size(args.model, args.vocab_size)
    extra = tuple(args.extra_conditions)

    items = run_protocol_controls.load_items(Path(args.items))
    if not items:
        p.error("items file is empty")
    try:
        corpus = wiki_passages.load_corpus(args.wiki_corpus)
    except (OSError, ValueError) as exc:
        p.error(f"--wiki_corpus: {exc}")
    problems = preflight(items, corpus, args.model, args.seed)
    if problems:
        p.error(f"{len(problems)} item problem(s); first: " + "; ".join(problems[:5]))

    llm_client.check_reasoning_support(args.model, args.provider, args.thinking_model, generates_trace=False)
    if any(task_of(it) == "open" for it in items):
        llm_client.require_prefix_continuation(args.provider)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config_dir = out_path.parent / (out_path.name + ".provenance")
    config_path = config_dir / "run_config.json"
    items_sha256 = hashlib.sha256(json.dumps(
        list(items), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    settings = {"model": args.model, "provider": args.provider, "vocab_size": vocab_size,
                "items_sha256": items_sha256, "seed": args.seed, "placeholder": args.placeholder,
                "top_logprobs": args.top_logprobs, "wiki_corpus_sha256": corpus.sha256,
                "conditions": [*BASE_CONDITIONS, *extra], "thinking_model": args.thinking_model}
    if config_path.exists():
        stored = json.loads(config_path.read_text())
        changed = [k for k, v in settings.items() if stored.get(k) != v]
        if changed:
            p.error(f"resuming with settings that differ from the stored run: {changed}")
    elif out_path.exists() and out_path.stat().st_size > 0:
        p.error("output exists without <out>.provenance/run_config.json; use a new output")
    else:
        measures.write_run_config(
            config_dir, **settings, items=Path(args.items).name, n_items=len(items),
            wiki_corpus=Path(args.wiki_corpus).name, wiki_corpus_passages=len(corpus.passages),
            wiki_selection="min sha256(seed\\x1fquestion_id\\x1fpassage_id) among passages with "
                           ">= n trace words; first n whitespace words",
            word_count="whitespace-separated tokens (str.split)",
            teacher_forcing=measures.TEACHER_FORCING,
            open_ended_logp="mean over gold token ids of log completed-token probability",
            mcq_logp="log gold-label probability renormalized over valid labels")
    measures.track_output(out_path)
    client = llm_client.create_client(args.provider)
    new = run(client, args.model, items, corpus, out_path, seed=args.seed, top_logprobs=args.top_logprobs,
              workers=args.workers, placeholder=args.placeholder, vocab_size=vocab_size, extra=extra,
              thinking_model=args.thinking_model)
    n_err = sum(1 for r in new if r.get("error") is not None)
    print(f"processed {len(new)} items ({n_err} with errors) -> {out_path}")
    measures.exit_on_failures([])


if __name__ == "__main__":
    main()
