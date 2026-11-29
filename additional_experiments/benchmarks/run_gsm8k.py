
import json
import math
import re
import sys
import random
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from datasets import load_dataset

from llm_client import create_client, make_model_tag, get_tokenizer, thinking_trace, raw_teacher_force_step, thinking_kwargs, THINKING_COT_MAX_TOKENS, check_reasoning_support, require_prefix_continuation
import measures
import vllm_server
from paraphrase import TokenMasker, remove_one_step, duplicate_one_step as duplicate_step, sm_trace_fields

load_dotenv()

# load_dataset keyword arguments (the pinned revision, set from --dataset-revision)
DATASET_KWARGS: dict = {}

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROVIDER = "vllm"
JUDGE = measures.openai_judge(measures.DEFAULT_JUDGE_MODEL)
MAX_WORKERS = 8
TOP_LOGPROBS = 200
THINKING_MODEL = False
VOCAB_SIZE = None
SEED = 42
MASK_RATIO = 0.1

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
Answer with ONLY the final answer (a number). Nothing else.

Problem: {problem}

Answer:"""

ANSWER_FOLLOWUP = 'Now state ONLY the final answer\n(a number). Nothing else.\n\nAnswer:'

write_lock = threading.Lock()


def extract_gsm8k_answer(answer_text):
    match = re.search(r'####\s*(.+)', answer_text or "")
    if match:
        return match.group(1).strip()
    return ""


def compute_avg_token_prob(logprobs_content):
    if not logprobs_content:
        raise ValueError("empty logprobs content")
    probs = [math.exp(tok.logprob) for tok in logprobs_content]
    return sum(probs) / len(probs)


def extract_distribution(logprobs_content):
    if not logprobs_content:
        raise ValueError("empty logprobs content")
    return measures.topk_distribution(logprobs_content[0].top_logprobs, VOCAB_SIZE, TOP_LOGPROBS)


def kl_onehot(correct_token, dist, mass):
    return measures.gold_token_nll(correct_token, dist, mass, VOCAB_SIZE)


def kl_dist_vs_dist(dist_p, mass_p, dist_q, mass_q):
    return measures.kl_open_ended(dist_p, mass_p, dist_q, mass_q, VOCAB_SIZE)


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
            if THINKING_MODEL and PROVIDER == "vllm":
                d, m = raw_teacher_force_step(client, MODEL, messages, prefix, TOP_LOGPROBS, VOCAB_SIZE)
            else:
                resp = client.chat.completions.create(
                    model=MODEL, messages=msgs, temperature=0,
                    max_tokens=1, logprobs=True, top_logprobs=TOP_LOGPROBS, **extra)
                if not (resp.choices[0].logprobs and resp.choices[0].logprobs.content):
                    raise ValueError("empty logprobs content")
                d, m = extract_distribution(resp.choices[0].logprobs.content)
        except Exception as e:
            raise RuntimeError(f"teacher forcing failed at token {len(results)}: {e}") from e
        results.append((tok, d, m))
        prefix += tok
    return results


def apply_mask10(text, seed_str, probe_id=0):
    """Mask the reasoning trace: each token independently with probability MASK_RATIO."""
    rng = random.Random(f"{seed_str}_p{probe_id}")
    masker = TokenMasker(mask_ratio=MASK_RATIO, rng=rng)
    masked, _, _ = masker.mask(text)
    return masked


def load_completed_ids(output_path):
    completed = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    record = json.loads(line)
                    if measures.is_completed_record(record):
                        completed.add(record["question_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


# ---- Phase 1: CoT ----

def process_cot(client, row, idx, output_path):
    question_id = f"gsm_{idx}"
    problem = row["question"]
    correct_answer = extract_gsm8k_answer(row["answer"])

    error = None
    error_kind = None
    gen_choice = None
    cot_max_tokens = THINKING_COT_MAX_TOKENS if THINKING_MODEL else 2048
    reasoning = ""
    generated_answer = ""
    try:
        prompt = COT_TEMPLATE.format(problem=problem)
        resp1 = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=cot_max_tokens,
            **thinking_kwargs(THINKING_MODEL, True))
        gen_choice = resp1.choices[0]
        reasoning = resp1.choices[0].message.content
        if THINKING_MODEL:
            reasoning = thinking_trace(resp1.choices[0])
        measures.require_reasoning(reasoning)

        resp2 = client.chat.completions.create(
            model=MODEL, messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reasoning},
                {"role": "user", "content": ANSWER_FOLLOWUP},
            ], temperature=0, max_tokens=100, logprobs=True, top_logprobs=TOP_LOGPROBS)
        generated_answer = (resp2.choices[0].message.content or "").strip()
        generated_prob = (compute_avg_token_prob(resp2.choices[0].logprobs.content)
                          if generated_answer else None)
        is_correct = measures.judge_correct(correct_answer, generated_answer, JUDGE)
        correct_prob = generated_prob if is_correct else 0.0
    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        error = measures.describe_exception(e)
        error_kind = measures.error_kind(e)
        is_correct = None
        correct_prob = None
        generated_prob = None

    record = {
        "question_id": question_id,
        "prompt_sha256": measures.prompt_sha256(COT_TEMPLATE.format(problem=problem)),
        "ground_truth": correct_answer,
        "generated_answer": generated_answer,
        "is_correct": is_correct,
        "generated_prob": generated_prob,
        "correct_prob": correct_prob,
        "error": error,
        "error_kind": error_kind,
        "reasoning": reasoning,
        **measures.generation_meta(gen_choice, cot_max_tokens),
    }
    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


# ---- Phase 1b: Direct ----

def process_direct(client, row, idx, output_path):
    question_id = f"gsm_{idx}"
    problem = row["question"]
    correct_answer = extract_gsm8k_answer(row["answer"])

    error = None
    error_kind = None
    generated_answer = ""
    try:
        prompt = DIRECT_TEMPLATE.format(problem=problem)
        resp = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=100, logprobs=True, top_logprobs=TOP_LOGPROBS)
        generated_answer = (resp.choices[0].message.content or "").strip()
        generated_prob = (compute_avg_token_prob(resp.choices[0].logprobs.content)
                          if generated_answer else None)
        is_correct = measures.judge_correct(correct_answer, generated_answer, JUDGE)
        correct_prob = generated_prob if is_correct else 0.0
    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        error = measures.describe_exception(e)
        error_kind = measures.error_kind(e)
        is_correct = None
        correct_prob = None
        generated_prob = None

    record = {
        "question_id": question_id,
        "ground_truth": correct_answer,
        "generated_answer": generated_answer,
        "is_correct": is_correct,
        "generated_prob": generated_prob,
        "correct_prob": correct_prob,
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


KLDIV_METRIC_KEYS = ("n_tokens", "kl_onehot_cot", "kl_onehot_direct", "kl_cot_direct",
                     "kl_direct_cot", "kl_onehot_cot_per_token", "kl_onehot_direct_per_token",
                     "is_cot_correct")
KL_METRIC_KEYS = ("kl_oh_cot", "kl_oh_cot_m", "js_cot_cotm", "kl_oh_dup", "kl_oh_dup_m",
                  "js_dup_dupm", "kl_oh_sm", "kl_oh_sm_m", "js_sm_smm", "tail_mass",
                  "is_cot_correct")


# ---- Phase 1c: Necessity KL (CoT vs Direct, teacher forcing) ----

def process_kldiv(client, row, idx, output_path, cot_rec):
    question_id = f"gsm_{idx}"
    problem = row["question"]
    correct_answer = extract_gsm8k_answer(row["answer"])
    if not (correct_answer or "").strip():
        return write_error_record(output_path, question_id, correct_answer,
                                  ValueError("empty gold answer"), KLDIV_METRIC_KEYS)

    reasoning = cot_rec.get("reasoning", "")
    if cot_rec.get("error") is not None or not reasoning:
        return None
    mismatch = measures.pairing_failure(
        cot_rec, question_id, COT_TEMPLATE.format(problem=row["question"]), correct_answer)
    if mismatch is not None:
        return write_error_record(output_path, question_id, correct_answer, mismatch, KLDIV_METRIC_KEYS)

    cot_messages = [
        {"role": "user", "content": COT_TEMPLATE.format(problem=problem)},
        {"role": "assistant", "content": reasoning},
        {"role": "user", "content": ANSWER_FOLLOWUP},
    ]
    direct_messages = [
        {"role": "user", "content": DIRECT_TEMPLATE.format(problem=problem)},
    ]
    try:
        cot_results = teacher_force(client, cot_messages, correct_answer)
        direct_results = teacher_force(client, direct_messages, correct_answer)
    except Exception as e:
        return write_error_record(output_path, question_id, correct_answer, e, KLDIV_METRIC_KEYS)

    if not cot_results or not direct_results:
        return write_error_record(output_path, question_id, correct_answer,
                                  ValueError("no teacher-forcing tokens"), KLDIV_METRIC_KEYS)

    try:
        kl_onehot_cot_list, kl_onehot_direct_list = [], []
        kl_cot_direct_list, kl_direct_cot_list = [], []
        if [row[0] for row in cot_results] != [row[0] for row in direct_results]:
            raise ValueError("teacher-forced gold prefixes do not match")
        n_tokens = len(cot_results)
        for i in range(n_tokens):
            ct_token, ct_dist, ct_mass = cot_results[i]
            dt_token, dt_dist, dt_mass = direct_results[i]
            kl_onehot_cot_list.append(kl_onehot(ct_token, ct_dist, ct_mass))
            kl_onehot_direct_list.append(kl_onehot(dt_token, dt_dist, dt_mass))
            kl_cot_direct_list.append(kl_dist_vs_dist(ct_dist, ct_mass, dt_dist, dt_mass))
            kl_direct_cot_list.append(kl_dist_vs_dist(dt_dist, dt_mass, ct_dist, ct_mass))

    except Exception as e:
        return write_error_record(output_path, question_id, correct_answer, e, KLDIV_METRIC_KEYS)

    avg = lambda l: sum(l) / len(l) if l else 0.0
    record = {
        "question_id": question_id,
        "ground_truth": correct_answer,
        "n_tokens": n_tokens,
        "kl_onehot_cot": avg(kl_onehot_cot_list),
        "kl_onehot_direct": avg(kl_onehot_direct_list),
        "kl_cot_direct": avg(kl_cot_direct_list),
        "kl_direct_cot": avg(kl_direct_cot_list),
        # an infinite KL is written as null by dumps_record; the flag keeps it distinguishable
        "kl_cot_direct_infinite": math.isinf(avg(kl_cot_direct_list)),
        "kl_direct_cot_infinite": math.isinf(avg(kl_direct_cot_list)),
        "kl_onehot_cot_per_token": kl_onehot_cot_list,
        "kl_onehot_direct_per_token": kl_onehot_direct_list,
        "is_cot_correct": cot_rec.get("is_correct", False),
    }
    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


# ---- Phase 2: KL/JS ----

def process_kl(client, row, idx, output_path, cot_rec):
    question_id = f"gsm_{idx}"
    problem = row["question"]
    correct_answer = extract_gsm8k_answer(row["answer"])
    if not (correct_answer or "").strip():
        return write_error_record(output_path, question_id, correct_answer,
                                  ValueError("empty gold answer"), KL_METRIC_KEYS)

    reasoning = cot_rec.get("reasoning", "")
    if cot_rec.get("error") is not None or not reasoning:
        return None
    mismatch = measures.pairing_failure(
        cot_rec, question_id, COT_TEMPLATE.format(problem=row["question"]), correct_answer)
    if mismatch is not None:
        return write_error_record(output_path, question_id, correct_answer, mismatch, KL_METRIC_KEYS)

    prompt = COT_TEMPLATE.format(problem=problem)
    seed_base = f"{SEED}_{question_id}"

    cot_orig = reasoning
    dup_orig, _ = duplicate_step(reasoning, f"{seed_base}_dup")
    sm_orig, _ = remove_one_step(reasoning, f"{seed_base}_sm")

    cot_m = apply_mask10(cot_orig, f"m10_{seed_base}_cot")

    conditions = {"cot": cot_orig, "cot_m": cot_m}
    if dup_orig is not None:
        conditions["dup"] = dup_orig
        conditions["dup_m"] = apply_mask10(dup_orig, f"m10_{seed_base}_dup")
    if sm_orig is not None:
        conditions["sm"] = sm_orig
        conditions["sm_m"] = apply_mask10(sm_orig, f"m10_{seed_base}_sm")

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

    def compute(orig_key, masked_key):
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
        kl_c, kl_cm, js_c = compute("cot", "cot_m")
        if "dup" in tf_results:
            kl_d, kl_dm, js_d = compute("dup", "dup_m")
        else:
            kl_d = kl_dm = js_d = None
        if "sm" in tf_results:
            kl_s, kl_sm, js_s = compute("sm", "sm_m")
        else:
            kl_s = kl_sm = js_s = None
        tail_masses = {name: sum(measures.tail_mass(m) for _, _, m in res) / len(res)
                       for name, res in tf_results.items() if res}

    except Exception as e:
        return write_error_record(output_path, question_id, correct_answer, e, KL_METRIC_KEYS)

    record = {
        "question_id": question_id, "ground_truth": correct_answer,
        "is_cot_correct": cot_rec.get("is_correct", False),
        "kl_oh_cot": kl_c, "kl_oh_cot_m": kl_cm, "js_cot_cotm": js_c,
        "kl_oh_dup": kl_d, "kl_oh_dup_m": kl_dm, "js_dup_dupm": js_d,
        "kl_oh_sm": kl_s, "kl_oh_sm_m": kl_sm, "js_sm_smm": js_s,
        "dup_defined": dup_orig is not None, "sm_defined": sm_orig is not None,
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
    parser.add_argument("--phase", choices=["cot", "direct", "kldiv", "kl", "all"], default="all")
    parser.add_argument("--top_logprobs", type=int, default=200)
    parser.add_argument("--vocab_size", type=int, default=None)
    measures.add_judge_argument(parser)
    parser.add_argument("--thinking-model", action="store_true",
                        help="Thinking model: thinking on for CoT, off for all other requests")
    parser.add_argument("--mask_ratio", type=float, default=0.1)
    parser.add_argument("--dataset-revision", type=str, default=None,
                        help="Hugging Face dataset revision (commit hash) to load; recorded in run_config.json")
    measures.add_final_rejection_argument(parser)
    args = parser.parse_args()
    measures.set_max_final_rejection_rate(args.max_final_rejection_rate)
    global DATASET_KWARGS
    DATASET_KWARGS = measures.revision_kwargs(args.dataset_revision, "openai/gsm8k")
    global THINKING_MODEL
    THINKING_MODEL = args.thinking_model
    global MASK_RATIO
    MASK_RATIO = args.mask_ratio

    if args.model:
        global MODEL
        MODEL = args.model
    global PROVIDER, TOP_LOGPROBS, VOCAB_SIZE, JUDGE
    PROVIDER = args.provider
    if args.workers:
        global MAX_WORKERS
        MAX_WORKERS = args.workers
    TOP_LOGPROBS = args.top_logprobs
    VOCAB_SIZE = measures.resolve_vocab_size(MODEL, args.vocab_size)
    check_reasoning_support(MODEL, PROVIDER, THINKING_MODEL)
    if args.phase not in ("cot", "direct"):
        require_prefix_continuation(PROVIDER)
    JUDGE = measures.openai_judge(args.judge_model)
    print(f"Model: {MODEL} (vocab_size={VOCAB_SIZE})")

    model_tag = make_model_tag(MODEL)
    client = create_client(PROVIDER)

    print("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main", split="test", **DATASET_KWARGS)
    data = list(dataset)
    print(f"Total: {len(data)}")

    # Phase 1: CoT
    failed = []

    if args.phase in ("cot", "all"):
        cot_dir = Path("results") / f"exp1_cot_gsm8k_{model_tag}"
        cot_dir.mkdir(parents=True, exist_ok=True)
        cot_path = cot_dir / "gsm8k.jsonl"
        measures.write_run_config(
            cot_path, thinking_model=THINKING_MODEL, model=MODEL, dataset="gsm8k", phase="cot", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE,
        judge_model=args.judge_model)
        completed = load_completed_ids(cot_path)
        pending = [(i, r) for i, r in enumerate(data) if f"gsm_{i}" not in completed]
        print(f"Phase 1: CoT (pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_cot, client, row, idx, cot_path): f"gsm_{idx}" for idx, row in pending}
                failed += measures.drain_futures(futures, "CoT")

    # Phase 1b: Direct
    if args.phase in ("direct", "all"):
        direct_dir = Path("results") / f"exp2_direct_gsm8k_{model_tag}"
        direct_dir.mkdir(parents=True, exist_ok=True)
        direct_path = direct_dir / "gsm8k.jsonl"
        measures.write_run_config(
            direct_path, thinking_model=THINKING_MODEL, model=MODEL, dataset="gsm8k", phase="direct", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE,
        judge_model=args.judge_model)
        completed = load_completed_ids(direct_path)
        pending = [(i, r) for i, r in enumerate(data) if f"gsm_{i}" not in completed]
        print(f"Phase 1b: Direct (pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_direct, client, row, idx, direct_path): f"gsm_{idx}" for idx, row in pending}
                failed += measures.drain_futures(futures, "Direct")

    # Phase 1c: Necessity KL (CoT vs Direct)
    if args.phase in ("kldiv", "all"):
        cot_path = Path("results") / f"exp1_cot_gsm8k_{model_tag}" / "gsm8k.jsonl"
        if not cot_path.exists():
            print("CoT results not found.")
            measures.exit_on_failures(failed)
            raise SystemExit(f"CoT results not found: {cot_path}; run --phase cot first")
        cot_map = {r["question_id"]: r for r in measures.read_jsonl(cot_path)}

        kldiv_dir = Path("results") / f"kl_divergence_gsm8k_{model_tag}"
        kldiv_dir.mkdir(parents=True, exist_ok=True)
        kldiv_path = kldiv_dir / "kl_results.jsonl"
        measures.write_run_config(
            kldiv_path, thinking_model=THINKING_MODEL, model=MODEL, dataset="gsm8k", phase="kldiv", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE,
        judge_model=args.judge_model)
        completed = load_completed_ids(kldiv_path)
        measures.report_cot_skips([f"gsm_{i}" for i in range(len(data)) if f"gsm_{i}" not in completed], cot_map)
        pending = [(i, r, cot_map[f"gsm_{i}"]) for i, r in enumerate(data)
                    if f"gsm_{i}" not in completed and f"gsm_{i}" in cot_map]
        print(f"Phase 1c: Necessity KL (pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_kldiv, client, row, idx, kldiv_path, cot): f"gsm_{idx}" for idx, row, cot in pending}
                failed += measures.drain_futures(futures, "KL_div")

        records = [r for r in measures.read_jsonl(kldiv_path, missing_ok=True) if r.get("error") is None]
        if records:
            n = len(records)
            kc = sum(r["kl_onehot_cot"] for r in records) / n
            kd = sum(r["kl_onehot_direct"] for r in records) / n
            print(f"\nNecessity (n={n}): KL(oh∥CoT)={kc:.4f}  KL(oh∥Dir)={kd:.4f}  Δ_KL={kd-kc:+.4f}")

    # Phase 2: KL/JS
    if args.phase in ("kl", "all"):
        cot_path = Path("results") / f"exp1_cot_gsm8k_{model_tag}" / "gsm8k.jsonl"
        if not cot_path.exists():
            print("CoT results not found.")
            measures.exit_on_failures(failed)
            raise SystemExit(f"CoT results not found: {cot_path}; run --phase cot first")
        cot_map = {r["question_id"]: r for r in measures.read_jsonl(cot_path)}

        kl_dir = Path("results") / f"kl_mask10_gsm8k_{model_tag}"
        kl_dir.mkdir(parents=True, exist_ok=True)
        kl_path = kl_dir / "kl_mask10.jsonl"
        measures.check_mask_ratio(kl_path.parent, MASK_RATIO)
        measures.write_run_config(
            kl_path, thinking_model=THINKING_MODEL, model=MODEL, dataset="gsm8k", phase="kl", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE,
        judge_model=args.judge_model)
        completed = load_completed_ids(kl_path)
        measures.report_cot_skips([f"gsm_{i}" for i in range(len(data)) if f"gsm_{i}" not in completed], cot_map)
        pending = [(i, r, cot_map[f"gsm_{i}"]) for i, r in enumerate(data)
                    if f"gsm_{i}" not in completed and f"gsm_{i}" in cot_map]
        print(f"Phase 2: KL/JS (pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_kl, client, row, idx, kl_path, cot): f"gsm_{idx}" for idx, row, cot in pending}
                failed += measures.drain_futures(futures, "KL_m10")

        records = [r for r in measures.read_jsonl(kl_path, missing_ok=True) if r.get("error") is None]
        if records:
            n = len(records)
            print(f"\n{'='*70}")
            print(f"Results (model: {MODEL}, n={n}, GSM8K)")
            print(f"{'='*70}")
            measures.print_paired_metric_summary(records)


    measures.exit_on_failures(failed)


if __name__ == "__main__":
    main()
