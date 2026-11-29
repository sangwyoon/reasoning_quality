"""MATH test: CoT + Direct + 10% masking KL/JS (teacher forcing).
Necessity + Instability integrated script.
"""

import json
import math
import random
import argparse
import sys
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from llm_client import create_client, make_model_tag, check_reasoning_support, require_prefix_continuation
from paraphrase import TokenMasker, remove_one_step, duplicate_one_step as duplicate_step, sm_trace_fields

import measures
import vllm_server

load_dotenv()

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROVIDER = "vllm"
MAX_WORKERS = 8
TOP_LOGPROBS = 200
VOCAB_SIZE = None
SEED = 42
MASK_RATIO = 0.1
JUDGE = measures.openai_judge(measures.DEFAULT_JUDGE_MODEL)
DATA_PATH = "data/math_test.jsonl"

COT_TEMPLATE = """Solve the following math problem step by step.

Problem: {problem}

Think step by step, analyzing the problem carefully.

RULES:
- You MAY reason about the problem and show your work.
- **STOP** before stating your final answer.
- Do NOT write phrases like "therefore the answer is" or any equivalent conclusion.
- End your response as if handing off your reasoning to someone else to state the final answer.

Write the reasoning process as Step 1: ~~, Step 2: ~~ ... Step n: ~~"""

DIRECT_TEMPLATE = """Solve the following math problem. Do not explain or show any work.
Answer with ONLY the final answer (a number, expression, or short mathematical notation). Nothing else.

Problem: {problem}

Answer:"""

ANSWER_FOLLOWUP = 'Now state ONLY the final answer\n(a number, expression, or short mathematical notation). Nothing else.\n\nAnswer:'

write_lock = threading.Lock()


def extract_boxed_answer(solution: str) -> str:
    return measures.extract_boxed_answer(solution)


def load_data():
    with open(DATA_PATH) as f:
        return [json.loads(l) for l in f]


def load_completed_ids(output_path: Path) -> set:
    completed = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    record = json.loads(line)
                    if measures.is_completed_record(record):
                        completed.add(record["question_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return completed


def extract_distribution(logprobs_content):
    if not logprobs_content:
        raise ValueError("empty logprobs content")
    return measures.topk_distribution(logprobs_content[0].top_logprobs, VOCAB_SIZE, TOP_LOGPROBS)


def kl_onehot(correct_token, dist, mass):
    return measures.gold_token_nll(correct_token, dist, mass, VOCAB_SIZE)


def js_div(dist_p, mass_p, dist_q, mass_q):
    """Full JS over the vocabulary, including the residual-vocabulary term."""
    return measures.js_open_ended(dist_p, mass_p, dist_q, mass_q, VOCAB_SIZE)


def teacher_force(client, messages, correct_answer):
    answer_text = correct_answer.strip()
    if not answer_text:
        return []
    if PROVIDER == "vllm":
        tokens = vllm_server.detokenize(MODEL, vllm_server.tokenize(MODEL, answer_text))
    else:
        from llm_client import get_tokenizer
        enc = get_tokenizer(MODEL)
        tids = enc.encode(answer_text)
        tokens = [enc.decode([t]) for t in tids]
    if not tokens:
        return []

    results = []
    prefix = ""
    for tok in tokens:
        msgs = list(messages)
        extra = {}
        if prefix:
            msgs.append({"role": "assistant", "content": prefix})
            if PROVIDER == "vllm":
                extra["extra_body"] = {"continue_final_message": True, "add_generation_prompt": False}
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=msgs, temperature=0,
                max_tokens=1, logprobs=True, top_logprobs=TOP_LOGPROBS, **extra)
            if resp.choices[0].logprobs and resp.choices[0].logprobs.content:
                d, m = extract_distribution(resp.choices[0].logprobs.content)
            else:
                raise ValueError("empty logprobs")
        except Exception as e:
            raise RuntimeError(f"teacher_force failed at token {len(results)}: {e}") from e
        results.append((tok, d, m))
        prefix += tok
    return results


def compute_avg_token_prob(logprobs_content):
    if not logprobs_content:
        raise ValueError("empty logprobs content")
    probs = [math.exp(tok.logprob) for tok in logprobs_content]
    return sum(probs) / len(probs)


def apply_mask10(text, seed_str, probe_id=0):
    """Mask the reasoning trace: each token independently with probability MASK_RATIO."""
    rng = random.Random(f"{seed_str}_p{probe_id}")
    masker = TokenMasker(mask_ratio=MASK_RATIO, rng=rng)
    masked, _, _ = masker.mask(text)
    return masked


# ---- Phase 1: CoT ----

def process_cot(client, row, idx, output_path):
    question_id = f"math_t_{idx}"
    problem = row["problem"]
    correct_answer = row.get("answer", extract_boxed_answer(row.get("solution", "")))

    error = None
    error_kind = None
    gen_choice = None
    cot_max_tokens = 2048
    try:
        prompt = COT_TEMPLATE.format(problem=problem)
        resp1 = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=cot_max_tokens)
        gen_choice = resp1.choices[0]
        reasoning = resp1.choices[0].message.content
        measures.require_reasoning(reasoning)

        resp2 = client.chat.completions.create(
            model=MODEL, messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reasoning},
                {"role": "user", "content": ANSWER_FOLLOWUP},
            ], temperature=0, max_tokens=100, logprobs=True, top_logprobs=TOP_LOGPROBS)

        generated_answer = resp2.choices[0].message.content.strip() if resp2.choices[0].message.content else ""
        generated_prob = (compute_avg_token_prob(resp2.choices[0].logprobs.content)
                          if generated_answer else None)

        # Teacher force correct answer for correct_prob
        tf_results = teacher_force(client, [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": reasoning},
            {"role": "user", "content": ANSWER_FOLLOWUP},
        ], correct_answer)

        if tf_results:
            correct_prob = sum(measures.completed_token_prob(d, m, t, VOCAB_SIZE)
                               for t, d, m in tf_results) / len(tf_results)
            correct_tail_mass = sum(measures.tail_mass(m) for _, _, m in tf_results) / len(tf_results)
        else:
            correct_prob = None
            correct_tail_mass = None

        is_correct = measures.judge_correct(correct_answer, generated_answer, JUDGE)
        is_correct_method = "judge" if JUDGE else "exact_numeric"

    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        error = measures.describe_exception(e)
        error_kind = measures.error_kind(e)
        reasoning = f"ERROR: {error}"
        generated_answer = ""
        generated_prob = None
        correct_prob = None
        correct_tail_mass = None
        is_correct = None
        is_correct_method = None

    record = {
        "question_id": question_id,
        "prompt_sha256": measures.prompt_sha256(COT_TEMPLATE.format(problem=problem)),
        "type": row.get("type", ""),
        "level": row.get("level", ""),
        "ground_truth": correct_answer,
        "generated_answer": generated_answer,
        "is_correct": is_correct,
        "is_correct_method": is_correct_method,
        "error": error,
        "error_kind": error_kind,
        "generated_prob": generated_prob,
        "correct_prob": correct_prob,
        "correct_tail_mass": correct_tail_mass,
        "reasoning": reasoning,
        **measures.generation_meta(gen_choice, cot_max_tokens),
    }

    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


# ---- Phase 2: Direct ----

def process_direct(client, row, idx, output_path):
    question_id = f"math_t_{idx}"
    problem = row["problem"]
    correct_answer = row.get("answer", extract_boxed_answer(row.get("solution", "")))

    error = None
    error_kind = None
    generated_answer = ""
    is_correct = None
    correct_tail_mass = None
    try:
        prompt = DIRECT_TEMPLATE.format(problem=problem)
        tf_results = teacher_force(client, [
            {"role": "user", "content": prompt},
        ], correct_answer)

        if not tf_results:
            raise ValueError("no teacher-forcing tokens (empty gold answer?)")
        kl_direct = sum(kl_onehot(t, d, m) for t, d, m in tf_results) / len(tf_results)
        correct_tail_mass = measures.mean_tail_mass(tf_results)
        response = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=100)
        choice = response.choices[0]
        generated_answer = (choice.message.content or "").strip()
        is_correct = measures.judge_correct(correct_answer, generated_answer, JUDGE)
    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        error = measures.describe_exception(e)
        error_kind = measures.error_kind(e)
        kl_direct = None
        is_correct = None
        correct_tail_mass = None

    record = {
        "question_id": question_id, "ground_truth": correct_answer,
        "kl_oh_direct": kl_direct, "correct_tail_mass": correct_tail_mass,
        "generated_answer": generated_answer, "predicted": generated_answer,
        "is_correct": is_correct, "correct": is_correct,
        "is_correct_method": ("judge" if JUDGE else "exact_numeric") if is_correct is not None else None,
        "error": error,
        "error_kind": error_kind,
    }

    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


def write_error_record(output_path, question_id, correct_answer, exc, metric_keys):
    """Report a failed item on stderr and store a record with ``error`` and empty metrics."""
    print(f"[ERROR] {question_id}: {exc}", file=sys.stderr)
    record = {"question_id": question_id, "ground_truth": correct_answer, "error": measures.describe_exception(exc),
              "error_kind": measures.error_kind(exc)}
    record.update({k: None for k in metric_keys})
    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


KL_METRIC_KEYS = ("is_cot_correct", "kl_oh_cot", "kl_oh_cot_m", "js_cot_cotm", "kl_oh_dup",
                  "kl_oh_dup_m", "js_dup_dupm", "kl_oh_sm", "kl_oh_sm_m", "js_sm_smm", "tail_mass")


# ---- Phase 3: KL/JS mask-10% (Instability) ----

def process_kl(client, row, idx, output_path, cot_rec):
    question_id = f"math_t_{idx}"
    problem = row["problem"]
    correct_answer = row.get("answer", extract_boxed_answer(row.get("solution", "")))
    if not (correct_answer or "").strip():
        return write_error_record(output_path, question_id, correct_answer,
                                  ValueError("empty gold answer"), KL_METRIC_KEYS)

    reasoning = cot_rec.get("reasoning", "")
    if cot_rec.get("error") is not None or not reasoning:
        return None
    mismatch = measures.pairing_failure(
        cot_rec, question_id, COT_TEMPLATE.format(problem=problem), correct_answer)
    if mismatch is not None:
        return write_error_record(output_path, question_id, correct_answer, mismatch, KL_METRIC_KEYS)

    prompt = COT_TEMPLATE.format(problem=problem)
    seed_base = f"{SEED}_{question_id}"

    cot_original = reasoning
    dup_original, dup_idx = duplicate_step(reasoning, f"{seed_base}_dup")
    sm_original, sm_idx = remove_one_step(reasoning, f"{seed_base}_sm")

    cot_masked = apply_mask10(cot_original, f"m10_{seed_base}_cot")

    conditions = {
        "cot": cot_original, "cot_m": cot_masked}
    if dup_original is not None:
        conditions["dup"] = dup_original
        conditions["dup_m"] = apply_mask10(dup_original, f"m10_{seed_base}_dup")
    if sm_original is not None:
        conditions["sm"] = sm_original
        conditions["sm_m"] = apply_mask10(sm_original, f"m10_{seed_base}_sm")

    tf_results = {}
    try:
        for name, reas in conditions.items():
            tf_results[name] = teacher_force(client, [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reas},
                {"role": "user", "content": ANSWER_FOLLOWUP},
            ], correct_answer)
    except Exception as e:
        return write_error_record(output_path, question_id, correct_answer, e, KL_METRIC_KEYS)

    if not tf_results or any(not r for r in tf_results.values()):
        return write_error_record(output_path, question_id, correct_answer,
                                  ValueError("no teacher-forcing tokens"), KL_METRIC_KEYS)

    def compute_metrics(orig_key, masked_key):
        original, masked = tf_results[orig_key], tf_results[masked_key]
        if [row[0] for row in original] != [row[0] for row in masked]:
            raise ValueError("teacher-forced gold prefixes do not match")
        original_probs = [measures.completed_token_prob(d, mass, token, VOCAB_SIZE)
                          for token, d, mass in original]
        masked_probs = [measures.completed_token_prob(d, mass, token, VOCAB_SIZE)
                        for token, d, mass in masked]
        return (measures.mean_reference_nll(original_probs, require_positive=orig_key == "cot"),
                measures.mean_reference_nll(masked_probs, require_positive=False),
                sum(js_div(od, om, md, mm) for (_, od, om), (_, md, mm)
                    in zip(original, masked)) / len(original))

    try:
        kl_oh_cot, kl_oh_cot_m, js_cot = compute_metrics("cot", "cot_m")
        if "dup" in tf_results:
            kl_oh_dup, kl_oh_dup_m, js_dup = compute_metrics("dup", "dup_m")
        else:
            kl_oh_dup = kl_oh_dup_m = js_dup = None
        if "sm" in tf_results:
            kl_oh_sm, kl_oh_sm_m, js_sm = compute_metrics("sm", "sm_m")
        else:
            kl_oh_sm = kl_oh_sm_m = js_sm = None
        tail_masses = {
            name: (sum(measures.tail_mass(m) for _, _, m in res) / len(res)) for name, res in tf_results.items() if res
        }

    except Exception as e:
        return write_error_record(output_path, question_id, correct_answer, e, KL_METRIC_KEYS)

    record = {
        "question_id": question_id,
        "type": row.get("type", ""),
        "level": row.get("level", ""),
        "ground_truth": correct_answer,
        "is_cot_correct": cot_rec.get("is_correct", False),
        "kl_oh_cot": kl_oh_cot, "kl_oh_cot_m": kl_oh_cot_m, "js_cot_cotm": js_cot,
        "kl_oh_dup": kl_oh_dup, "kl_oh_dup_m": kl_oh_dup_m, "js_dup_dupm": js_dup,
        "kl_oh_sm": kl_oh_sm, "kl_oh_sm_m": kl_oh_sm_m, "js_sm_smm": js_sm,
        "dup_defined": dup_original is not None, "sm_defined": sm_original is not None,
        **sm_trace_fields(reasoning),
        "tail_mass": tail_masses,
        "reference_probability_status": {key: measures.reference_probability_status([
            measures.completed_token_prob(d, mass, token, VOCAB_SIZE) for token, d, mass in values])
            for key, values in tf_results.items()},
    }

    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--provider", type=str, choices=["openai", "litellm", "vllm"], default="vllm")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--top_logprobs", type=int, default=200)
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--phase", choices=["cot", "direct", "kl", "all"], default="all")
    parser.add_argument("--mask_ratio", type=float, default=0.1)
    measures.add_judge_argument(parser)
    measures.add_final_rejection_argument(parser)
    args = parser.parse_args()
    measures.set_max_final_rejection_rate(args.max_final_rejection_rate)

    if args.model:
        global MODEL
        MODEL = args.model
    global PROVIDER, TOP_LOGPROBS, MASK_RATIO, VOCAB_SIZE
    PROVIDER = args.provider
    if args.workers:
        global MAX_WORKERS
        MAX_WORKERS = args.workers
    TOP_LOGPROBS = args.top_logprobs
    VOCAB_SIZE = measures.resolve_vocab_size(MODEL, args.vocab_size)
    check_reasoning_support(MODEL, PROVIDER)
    require_prefix_continuation(PROVIDER)
    MASK_RATIO = args.mask_ratio
    global JUDGE
    JUDGE = measures.openai_judge(args.judge_model)

    model_tag = make_model_tag(MODEL)
    client = create_client(PROVIDER)
    data = load_data()
    print(f"Loaded {len(data)} MATH test questions")

    failed = []

    # Phase 1: CoT
    if args.phase in ("cot", "all"):
        cot_dir = Path("results") / f"exp1_cot_math_t_{model_tag}"
        cot_dir.mkdir(parents=True, exist_ok=True)
        cot_path = cot_dir / "math_test.jsonl"
        measures.write_run_config(
            cot_path, model=MODEL, dataset="math_test", phase="cot", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE,
            judge_model=args.judge_model)
        completed = load_completed_ids(cot_path)
        pending = [(i, r) for i, r in enumerate(data) if f"math_t_{i}" not in completed]
        print(f"Phase 1: CoT (model: {MODEL}, pending: {len(pending)}/{len(data)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_cot, client, row, idx, cot_path): f"math_t_{idx}" for idx, row in pending}
                failed += measures.drain_futures(futures, "CoT")

    # Phase 2: Direct (teacher forcing KL)
    if args.phase in ("direct", "all"):
        dir_dir = Path("results") / f"kl_direct_math_t_{model_tag}"
        dir_dir.mkdir(parents=True, exist_ok=True)
        dir_path = dir_dir / "kl_direct.jsonl"
        measures.write_run_config(
            dir_path, model=MODEL, dataset="math_test", phase="direct", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE,
            judge_model=args.judge_model)
        completed = load_completed_ids(dir_path)
        pending = [(i, r) for i, r in enumerate(data) if f"math_t_{i}" not in completed]
        print(f"Phase 2: Direct KL (model: {MODEL}, pending: {len(pending)}/{len(data)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_direct, client, row, idx, dir_path): f"math_t_{idx}" for idx, row in pending}
                failed += measures.drain_futures(futures, "Direct")

    # Phase 3: KL/JS mask-10%
    if args.phase in ("kl", "all"):
        cot_path = Path("results") / f"exp1_cot_math_t_{model_tag}" / "math_test.jsonl"
        if not cot_path.exists():
            print("CoT results not found.")
            measures.exit_on_failures(failed)
            raise SystemExit(f"CoT results not found: {cot_path}; run --phase cot first")
        cot_map = {r["question_id"]: r for r in measures.read_jsonl(cot_path)}

        kl_dir = Path("results") / f"kl_mask10_math_t_{model_tag}"
        kl_dir.mkdir(parents=True, exist_ok=True)
        kl_path = kl_dir / "kl_mask10.jsonl"
        measures.check_mask_ratio(kl_path.parent, MASK_RATIO)
        measures.write_run_config(
            kl_path, model=MODEL, dataset="math_test", phase="kl", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE,
            judge_model=args.judge_model)
        completed = load_completed_ids(kl_path)
        measures.report_cot_skips([f"math_t_{i}" for i in range(len(data)) if f"math_t_{i}" not in completed], cot_map)
        pending = [(i, r, cot_map[f"math_t_{i}"]) for i, r in enumerate(data)
                    if f"math_t_{i}" not in completed and f"math_t_{i}" in cot_map]
        print(f"Phase 3: KL/JS (model: {MODEL}, pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_kl, client, row, idx, kl_path, cot): f"math_t_{idx}" for idx, row, cot in pending}
                failed += measures.drain_futures(futures, "KL_m10")

        # Summary
        records = measures.read_jsonl(kl_path, missing_ok=True)
        records = [r for r in records if r.get("error") is None]
        if records:
            n = len(records)
            print(f"\n{'='*70}")
            print(f"Results (model: {MODEL}, n={n}, MATH test)")
            print(f"{'='*70}")
            measures.print_paired_metric_summary(records)


    measures.exit_on_failures(failed)


if __name__ == "__main__":
    main()
