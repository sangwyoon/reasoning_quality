
import sys
import json
import math
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from tqdm import tqdm

from llm_client import create_client, make_model_tag, check_reasoning_support, require_prefix_continuation
import cot_records
import measures
import vllm_server

load_dotenv()

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROVIDER = "vllm"
MAX_WORKERS = 8
TOP_LOGPROBS = 200
VOCAB_SIZE = None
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


def gold_answer(row):
    return row.get("answer", extract_boxed_answer(row.get("solution", "")))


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
                    continue
    return completed


def load_cot_results(model_tag):
    path = Path("results") / f"exp1_cot_math_t_{model_tag}" / "math_test.jsonl"
    m = {}
    for record in measures.read_jsonl(path, missing_ok=True):
        cot_records.add_cot_record(m, record)
    return m


def extract_distribution(logprobs_content):
    """Top-k distribution of the first position; duplicate token text raises (final rejection)."""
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
            if not (resp.choices[0].logprobs and resp.choices[0].logprobs.content):
                raise ValueError("empty logprobs content")
            d, m = extract_distribution(resp.choices[0].logprobs.content)
        except Exception as e:
            raise RuntimeError(f"teacher forcing failed at token {len(results)}: {e}") from e
        results.append((tok, d, m))
        prefix += tok
    return results


ITEM_METRIC_KEYS = ('n_tokens', 'js_cot_direct', 'kl_onehot_cot', 'kl_onehot_direct', 'js_cot_direct_per_token', 'kl_onehot_cot_per_token', 'kl_onehot_direct_per_token', 'tail_mass', 'is_cot_correct',)


def process_item(client, row, idx, output_path, cot_rec):
    """Compute and store one item; a failure is reported and stored as an ``error`` record."""
    try:
        return _compute_item(client, row, idx, output_path, cot_rec)
    except Exception as e:
        question_id = f"math_t_{idx}"
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        record = {"question_id": question_id, "type": row.get("type", ""),
                  "ground_truth": gold_answer(row),
                  "error": measures.describe_exception(e), "error_kind": measures.error_kind(e)}
        record.update({k: None for k in ITEM_METRIC_KEYS})
        with write_lock:
            with open(output_path, "a") as f:
                f.write(measures.dumps_record(record) + "\n")
        return record


def _compute_item(client, row, idx, output_path, cot_rec):
    question_id = f"math_t_{idx}"
    problem = row["problem"]
    correct_answer = gold_answer(row)
    if not correct_answer.strip():
        raise ValueError("empty gold answer")
    measures.check_pairing(cot_rec, question_id, COT_TEMPLATE.format(problem=problem), correct_answer)

    if measures.classify_cot_record(cot_rec) is not None:  # errored, empty or whitespace-only trace
        return None
    reasoning = cot_rec["reasoning"]

    # CoT condition
    cot_res = teacher_force(client, [
        {"role": "user", "content": COT_TEMPLATE.format(problem=problem)},
        {"role": "assistant", "content": reasoning},
        {"role": "user", "content": ANSWER_FOLLOWUP},
    ], correct_answer)

    # Direct condition
    direct_res = teacher_force(client, [
        {"role": "user", "content": DIRECT_TEMPLATE.format(problem=problem)},
    ], correct_answer)

    if not cot_res or not direct_res:
        raise ValueError("no teacher-forcing tokens")

    nt = min(len(cot_res), len(direct_res))

    js_per_token = []
    kl_oh_cot_per_token = []
    kl_oh_dir_per_token = []

    for i in range(nt):
        tok, cd, cm = cot_res[i]
        _, dd, dm = direct_res[i]
        js_per_token.append(js_div(cd, cm, dd, dm))
        kl_oh_cot_per_token.append(kl_onehot(tok, cd, cm))
        kl_oh_dir_per_token.append(kl_onehot(tok, dd, dm))

    avg = lambda l: sum(l) / len(l) if l else 0

    record = {
        "question_id": question_id,
        "type": row.get("type", ""),
        "level": row.get("level", ""),
        "ground_truth": correct_answer,
        "is_cot_correct": cot_rec.get("is_correct"),  # None: no judge result
        "n_tokens": nt,
        "js_cot_direct": avg(js_per_token),
        "kl_onehot_cot": avg(kl_oh_cot_per_token),
        "kl_onehot_direct": avg(kl_oh_dir_per_token),
        "js_cot_direct_per_token": js_per_token,
        "kl_onehot_cot_per_token": kl_oh_cot_per_token,
        "kl_onehot_direct_per_token": kl_oh_dir_per_token,
        "tail_mass": {"cot": measures.mean_tail_mass(cot_res), "direct": measures.mean_tail_mass(direct_res)},
    }

    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


def split_by_correctness(records):
    """(correct, wrong, n_unjudged): a missing / None judge result belongs to neither bucket."""
    correct = [r for r in records if r.get("is_cot_correct") is True]
    wrong = [r for r in records if r.get("is_cot_correct") is False]
    return correct, wrong, len(records) - len(correct) - len(wrong)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--provider", type=str, choices=["openai", "litellm", "vllm"], default="vllm")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--top_logprobs", type=int, default=200)
    parser.add_argument("--vocab_size", type=int, default=None)
    args = parser.parse_args()

    if args.model:
        global MODEL
        MODEL = args.model
    global PROVIDER, TOP_LOGPROBS, VOCAB_SIZE
    PROVIDER = args.provider
    if args.workers:
        global MAX_WORKERS
        MAX_WORKERS = args.workers
    TOP_LOGPROBS = args.top_logprobs
    VOCAB_SIZE = measures.resolve_vocab_size(MODEL, args.vocab_size)
    check_reasoning_support(MODEL, PROVIDER)
    require_prefix_continuation(PROVIDER)

    model_tag = make_model_tag(MODEL)
    client = create_client(PROVIDER)

    cot_map = load_cot_results(model_tag)
    if not cot_map:
        print(f"No CoT results: exp1_cot_math_t_{model_tag}")
        measures.exit_on_failures([])
        raise SystemExit(f"CoT results not found: exp1_cot_math_t_{model_tag}; run --phase cot first")
    print(f"Loaded {len(cot_map)} CoT records")

    output_dir = Path("results") / f"js_cot_direct_math_t_{model_tag}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "js_results.jsonl"
    measures.write_run_config(
        output_path, model=MODEL, dataset="math_test", phase="js_results", seed=None,
        mask_ratio=None, n_probes=1, top_logprobs=TOP_LOGPROBS, vocab_size=VOCAB_SIZE)

    data = load_data()
    completed = load_completed_ids(output_path)

    # Items whose CoT record is missing, an error or empty are counted; a retryable one makes the
    # run exit nonzero (a final CoT rejection does not).
    measures.report_cot_skips([f"math_t_{i}" for i in range(len(data)) if f"math_t_{i}" not in completed],
                              cot_map)
    pending = []
    for idx, row in enumerate(data):
        qid = f"math_t_{idx}"
        if qid in completed or measures.classify_cot_record(cot_map.get(qid)) is not None:
            continue
        pending.append((idx, row, cot_map[qid]))

    print(f"Running JS(CoT, Direct) experiment (model: {MODEL})")
    print(f"  Total: {len(data)}, Done: {len(completed)}, Pending: {len(pending)}")

    if not pending:
        print("All done.")
        measures.exit_on_failures([])
        return

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_item, client, row, idx, output_path, cot): f"math_t_{idx}"
                   for idx, row, cot in pending}
        failed = measures.drain_futures(futures, "JS_cd")

    # Summary
    records = [r for r in measures.read_jsonl(output_path) if r.get("error") is None]
    if records:
        n = len(records)
        correct, wrong, n_unjudged = split_by_correctness(records)
        if n_unjudged:
            print(f"  {n_unjudged} record(s) without a CoT judge result are in 'all' but in neither "
                  f"the correct nor the wrong bucket")
        print(f"\n{'='*60}")
        print(f"Results (model: {MODEL}, n={n})")
        print(f"{'='*60}")
        print(f"  all:   JS(CoT,Dir)={sum(r['js_cot_direct'] for r in records)/n:.4f}  "
              f"KL(oh∥CoT)={sum(r['kl_onehot_cot'] for r in records)/n:.4f}  "
              f"KL(oh∥Dir)={sum(r['kl_onehot_direct'] for r in records)/n:.4f}")
        if correct:
            nc = len(correct)
            print(f"  correct({nc:>3}): JS(CoT,Dir)={sum(r['js_cot_direct'] for r in correct)/nc:.4f}  "
                  f"KL(oh∥CoT)={sum(r['kl_onehot_cot'] for r in correct)/nc:.4f}  "
                  f"KL(oh∥Dir)={sum(r['kl_onehot_direct'] for r in correct)/nc:.4f}")
        if wrong:
            nw = len(wrong)
            print(f"  wrong({nw:>3}): JS(CoT,Dir)={sum(r['js_cot_direct'] for r in wrong)/nw:.4f}  "
                  f"KL(oh∥CoT)={sum(r['kl_onehot_cot'] for r in wrong)/nw:.4f}  "
                  f"KL(oh∥Dir)={sum(r['kl_onehot_direct'] for r in wrong)/nw:.4f}")
    measures.exit_on_failures(failed)


if __name__ == "__main__":
    main()
