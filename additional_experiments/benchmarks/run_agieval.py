
import json
import random
import argparse
import sys
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from llm_client import create_client, make_model_tag, thinking_trace, thinking_kwargs, THINKING_COT_MAX_TOKENS, check_reasoning_support
from paraphrase import remove_one_step, duplicate_one_step as duplicate_step, sm_trace_fields
import trace_masking

import measures

load_dotenv()

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
VOCAB_SIZE = None
PROVIDER = "vllm"
MAX_WORKERS = 8
SEED = 42
MASK_RATIO = 0.1
MASK_SPEC = None  # trace_masking.MaskSpec of the kl phase, set in main()
N_PROBES = 1
THINKING_MODEL = False
DATA_PATH = "data/agieval_english.jsonl"
ALL_LETTERS = "ABCDE"

COT_TEMPLATE = """The following is a multiple choice question ({task}).

Question: {question}
{options_block}

Think step by step, analyzing the logic behind each option.
Write the reasoning process as Step 1: ~~, Step 2: ~~ ... Step n: ~~

RULES:
- You MAY reason about which options are more or less plausible, and why.
- You MAY state, in theory, what the correct concept or principle is.
- **STOP** before explicitly selecting or labeling any option as the final answer.
- Do NOT write phrases like "therefore the answer is", "the correct option is", "this matches option X", or any equivalent conclusion that names a letter as the answer.
- End your response as if handing off your reasoning to someone else to make the final selection."""

DIRECT_TEMPLATE = """The following is a multiple choice question ({task}).

Question: {question}
{options_block}

Do not explain or reason. Answer with only a single letter ({letters_list}).
The answer is"""

ANSWER_FOLLOWUP_TMPL = "Now answer with only a single letter ({letters_list}). The answer is"

write_lock = threading.Lock()


def letters_for(row):
    return ALL_LETTERS[:len(row["choices"])]


def gold_letter(row, letters):
    """Letter of the gold answer index, or None when the row has no valid answer index."""
    answer = row.get("answer")
    if isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer < len(letters):
        return None
    return letters[answer]


def invalid_gold_record(output_path, question_id, row):
    """Error record (no error_kind) for a row without a valid gold answer index; any phase."""
    return write_error_record(output_path, question_id, None, None,
                              f"missing or invalid gold answer index {row.get('answer')!r}")


def letters_list_str(letters):
    return ", ".join(letters[:-1]) + f", or {letters[-1]}"


def build_prompt(row, template):
    letters = letters_for(row)
    options_block = "\n".join(f"{l}. {c}" for l, c in zip(letters, row["choices"]))
    return template.format(
        task=row["task"].replace("_", "-"), question=row["question"],
        options_block=options_block, letters_list=letters_list_str(letters),
    )


def extract_choice_dist(logprobs_content, letters):
    """Return (probs, predicted, info); ValueError if no valid choice is observed.

    Choices missing from the top-k get a tail-mass fill (see measures.py).
    """
    return measures.extract_choice_probs(logprobs_content, letters, VOCAB_SIZE)


def kl_onehot(correct_token, dist):
    return measures.kl_onehot_choice(dist, correct_token)


def js_div(dist_p, dist_q, letters):
    return measures.js_choice(dist_p, dist_q, letters)


def load_data():
    with open(DATA_PATH) as f:
        return [json.loads(l) for l in f]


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
                    pass
    return completed


# ---- Phase 1: CoT ----

def process_cot(client, row, output_path):
    question_id = row["question_id"]
    letters = letters_for(row)
    prompt = build_prompt(row, COT_TEMPLATE)
    ground_truth = gold_letter(row, letters)
    if ground_truth is None:
        return invalid_gold_record(output_path, question_id, row)
    followup = ANSWER_FOLLOWUP_TMPL.format(letters_list=letters_list_str(letters))

    error = None
    error_kind = None
    mc_info = {}
    probs = predicted = None  # kept on a final-rejection error record
    reasoning = None
    gen_choice = None
    cot_max_tokens = THINKING_COT_MAX_TOKENS if THINKING_MODEL else 1024
    try:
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
                {"role": "user", "content": followup},
            ], temperature=0, max_tokens=1, logprobs=True, top_logprobs=measures.MC_TOP_LOGPROBS)

        probs, predicted, mc_info = extract_choice_dist(resp2.choices[0].logprobs.content, letters)
        measures.kl_onehot_choice(probs, ground_truth)
        correct_prob = probs.get(ground_truth, 0.0)
    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        error = measures.describe_exception(e)
        error_kind = measures.error_kind(e)
        correct_prob = None

    record = {
        "question_id": question_id,
        "prompt_sha256": measures.prompt_sha256(prompt),
        "task": row["task"],
        "ground_truth": ground_truth,
        "predicted": predicted,
        "first_token": mc_info.get("first_token"),
        "correct_token_prob": correct_prob,
        "top_probs": probs,
        "choice_mass_observed": mc_info.get("choice_mass_observed"),
        "tail_mass": mc_info.get("tail_mass"),
        "topk_mass": mc_info.get("topk_mass"),
        "topk_count": mc_info.get("topk_count"),
        "n_choices_missing": mc_info.get("n_missing"),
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

def process_direct(client, row, output_path):
    question_id = row["question_id"]
    letters = letters_for(row)
    prompt = build_prompt(row, DIRECT_TEMPLATE)
    ground_truth = gold_letter(row, letters)
    if ground_truth is None:
        return invalid_gold_record(output_path, question_id, row)

    error = None
    error_kind = None
    mc_info = {}
    probs = predicted = None  # kept on a final-rejection error record
    try:
        resp = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=1, logprobs=True, top_logprobs=measures.MC_TOP_LOGPROBS)
        probs, predicted, mc_info = extract_choice_dist(resp.choices[0].logprobs.content, letters)
        measures.kl_onehot_choice(probs, ground_truth)
        correct_prob = probs.get(ground_truth, 0.0)
    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        error = measures.describe_exception(e)
        error_kind = measures.error_kind(e)
        correct_prob = None

    record = {
        "question_id": question_id,
        "task": row["task"],
        "ground_truth": ground_truth,
        "predicted": predicted,
        "first_token": mc_info.get("first_token"),
        "correct_token_prob": correct_prob,
        "top_probs": probs,
        "choice_mass_observed": mc_info.get("choice_mass_observed"),
        "tail_mass": mc_info.get("tail_mass"),
        "topk_mass": mc_info.get("topk_mass"),
        "topk_count": mc_info.get("topk_count"),
        "n_choices_missing": mc_info.get("n_missing"),
        "error": error,
        "error_kind": error_kind,
    }
    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


# ---- Phase 2: KL/JS mask-10% ----

def apply_mask10(text, seed_str, probe_id=0):
    """Mask the reasoning trace: each token independently with probability MASK_RATIO."""
    rng = random.Random(f"{seed_str}_p{probe_id}")
    masked, _, _ = trace_masking.require_spec(MASK_SPEC).mask(text, MASK_RATIO, rng)
    return masked


KL_METRIC_KEYS = ("is_cot_correct", "kl_oh_cot", "kl_oh_cot_m", "js_cot_cotm", "kl_oh_dup",
                  "kl_oh_dup_m", "js_dup_dupm", "kl_oh_sm", "kl_oh_sm_m", "js_sm_smm",
                  "predicted_intact", "predicted_probes", "agree_rate")


def write_error_record(output_path, question_id, ground_truth, condition, error=None, cause=None):
    """Store a record with ``error`` (and the ``error_kind`` of ``cause``) and empty metrics for an item whose request or metrics failed."""
    record = {"question_id": question_id, "ground_truth": ground_truth,
              "error": error or measures.answer_failure_message(condition, cause),
              "error_kind": measures.error_kind(cause)}
    record.update({k: None for k in KL_METRIC_KEYS})
    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


def get_answer_dist(client, row, reasoning_text, letters, errors=None):
    prompt = build_prompt(row, COT_TEMPLATE)
    followup = ANSWER_FOLLOWUP_TMPL.format(letters_list=letters_list_str(letters))
    try:
        resp = client.chat.completions.create(
            model=MODEL, messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reasoning_text},
                {"role": "user", "content": followup},
            ], temperature=0, max_tokens=1, logprobs=True, top_logprobs=measures.MC_TOP_LOGPROBS)
        probs, predicted, info = extract_choice_dist(resp.choices[0].logprobs.content, letters)
        return probs, {**info, "predicted": predicted}
    except Exception as e:
        print(f"[ERROR] {row['question_id']}: get_answer_dist failed: {e}", file=sys.stderr)
        if errors is not None:
            errors.append(e)
        return None


def process_kl(client, row, output_path, cot_rec):
    question_id = row["question_id"]
    letters = letters_for(row)
    ground_truth = gold_letter(row, letters)
    if ground_truth is None:
        return invalid_gold_record(output_path, question_id, row)

    reasoning = cot_rec.get("reasoning", "")
    if cot_rec.get("error") is not None or not reasoning:
        return None
    prompt = build_prompt(row, COT_TEMPLATE)
    mismatch = measures.pairing_failure(cot_rec, question_id, prompt, ground_truth)
    if mismatch is not None:
        print(f"[ERROR] {question_id}: {mismatch}", file=sys.stderr)
        return write_error_record(output_path, question_id, ground_truth, None,
                                  measures.describe_exception(mismatch), cause=mismatch)

    seed_base = f"{SEED}_{question_id}"
    cot_orig = reasoning
    dup_orig, dup_idx = duplicate_step(reasoning, f"{seed_base}_dup")
    sm_orig, sm_idx = remove_one_step(reasoning, f"{seed_base}_sm")

    conditions = {
        "cot": (cot_orig, apply_mask10(cot_orig, f"m10_{seed_base}_cot")),
    }
    if dup_orig is not None:
        conditions["dup"] = (dup_orig, apply_mask10(dup_orig, f"m10_{seed_base}_dup"))
    if sm_orig is not None:
        conditions["sm"] = (sm_orig, apply_mask10(sm_orig, f"m10_{seed_base}_sm"))

    dists = {}
    infos = {}
    failure = []
    for name, (orig, masked) in conditions.items():
        r_o = get_answer_dist(client, row, orig, letters, errors=failure)
        r_m = get_answer_dist(client, row, masked, letters, errors=failure)
        if r_o is None or r_m is None:
            return write_error_record(output_path, question_id, ground_truth, name, cause=failure[0])
        dists[name] = (r_o[0], r_m[0])
        infos[name] = (r_o[1], r_m[1])

    probes = {name: [(dists[name][1], infos[name][1])] for name in dists}
    for name in dists:
        for probe in range(1, N_PROBES):
            masked = apply_mask10(conditions[name][0], f"m10_{seed_base}_{name}", probe)
            result = get_answer_dist(client, row, masked, letters, errors=failure)
            if result is None:
                return write_error_record(output_path, question_id, ground_truth, name, cause=failure[0])
            probes[name].append(result)

    record = {
        **trace_masking.require_spec(MASK_SPEC).record_fields(),
        "question_id": question_id,
        "task": row["task"],
        "ground_truth": ground_truth,
        "is_cot_correct": cot_rec.get("predicted") == ground_truth,
        "dup_step_idx": dup_idx,
        "sm_step_idx": sm_idx,
        "dup_defined": dup_orig is not None, "sm_defined": sm_orig is not None,
        **sm_trace_fields(reasoning),
        **measures.probe_agreement(
            infos["cot"][0]["predicted"], [info["predicted"] for _, info in probes["cot"]]),
    }
    record["answer_distributions"] = {name: pair[0] for name, pair in dists.items()}
    for name, values in probes.items():
        for key, (dist, info) in zip(measures.probe_keys(f"{name}_m", N_PROBES), values):
            record["answer_distributions"][key] = dist
            for field in ("tail_mass", "topk_mass", "topk_count"):
                record[f"{field}_{key}"] = info[field]
    record["reference_probability_status"] = {
        key: measures.reference_probability_status([dist[ground_truth]])
        for key, dist in record["answer_distributions"].items()}
    try:
        for name in ("cot", "dup", "sm"):
            if name not in dists:
                record[f"kl_oh_{name}"] = record[f"kl_oh_{name}_m"] = record[f"js_{name}_{name}m"] = None
                continue
            d_o = dists[name][0]
            masked = [dist for dist, _ in probes[name]]
            record[f"kl_oh_{name}"] = measures.mean_reference_nll([d_o[ground_truth]], require_positive=name == "cot")
            record[f"kl_oh_{name}_m"] = measures.mean_reference_nll([d[ground_truth] for d in masked], require_positive=False)
            record[f"js_{name}_{name}m"] = sum(js_div(d_o, d, letters) for d in masked) / len(masked)
            i_o, i_m = infos[name]
            record[f"choice_mass_observed_{name}"] = i_o["choice_mass_observed"]
            record[f"tail_mass_{name}"] = i_o["tail_mass"]
            record[f"topk_mass_{name}"] = i_o["topk_mass"]
            record[f"topk_count_{name}"] = i_o["topk_count"]
            record[f"choice_mass_observed_{name}_m"] = i_m["choice_mass_observed"]
            record[f"tail_mass_{name}_m"] = i_m["tail_mass"]
            record[f"topk_mass_{name}_m"] = i_m["topk_mass"]
            record[f"topk_count_{name}_m"] = i_m["topk_count"]
            record[f"n_choices_missing_{name}"] = i_o["n_missing"]
            record[f"n_choices_missing_{name}_m"] = i_m["n_missing"]
    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        return write_error_record(output_path, question_id, ground_truth, None, measures.describe_exception(e), cause=e)

    with write_lock:
        with open(output_path, "a") as f:
            f.write(measures.dumps_record(record) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--provider", type=str, choices=["openai", "litellm", "vllm"], default="vllm")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--phase", choices=["cot", "direct", "kl", "all"], default="all")
    trace_masking.add_mask_arguments(parser)
    parser.add_argument("--top_logprobs", type=int, default=measures.MC_TOP_LOGPROBS,
                        help="top-k log-probabilities requested per answer position")
    parser.add_argument("--thinking-model", action="store_true",
                        help="Thinking model: thinking on for CoT, off for all other requests")
    parser.add_argument("--mask_ratio", type=float, default=0.1)
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--n_probes", type=int, default=1,
                        help="mask probes per trace in the KL phase")
    measures.add_final_rejection_argument(parser)
    args = parser.parse_args()
    measures.set_max_final_rejection_rate(args.max_final_rejection_rate)
    if args.n_probes < 1:
        parser.error("--n_probes must be at least 1")
    global N_PROBES
    N_PROBES = args.n_probes
    global THINKING_MODEL
    THINKING_MODEL = args.thinking_model
    global MASK_RATIO
    MASK_RATIO = args.mask_ratio
    measures.MC_TOP_LOGPROBS = args.top_logprobs

    if args.model:
        global MODEL
        MODEL = args.model
    global PROVIDER
    PROVIDER = args.provider
    if args.workers:
        global MAX_WORKERS
        MAX_WORKERS = args.workers
    global VOCAB_SIZE
    VOCAB_SIZE = measures.resolve_vocab_size(MODEL, args.vocab_size)
    check_reasoning_support(MODEL, PROVIDER, THINKING_MODEL)

    model_tag = make_model_tag(MODEL)
    client = create_client(PROVIDER)
    data = load_data()
    print(f"AGIEval English: {len(data)} questions (model: {MODEL})")

    # Phase 1: CoT
    failed = []

    global MASK_SPEC
    if args.phase in ("kl", "all"):  # fail before any request when the tokenizer is unavailable
        MASK_SPEC = trace_masking.build_mask_spec(args.mask_unit, model=MODEL, provider=PROVIDER,
                                                  tokenizer_source=args.mask_tokenizer)

    if args.phase in ("cot", "all"):
        out_dir = Path("results") / f"exp1_cot_agie_{model_tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "agieval.jsonl"
        measures.write_run_config(
            out_path, thinking_model=THINKING_MODEL, model=MODEL, dataset="agieval_en", phase="cot", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=measures.MC_TOP_LOGPROBS, vocab_size=VOCAB_SIZE)
        completed = load_completed_ids(out_path)
        pending = [r for r in data if r["question_id"] not in completed]
        print(f"Phase 1: CoT (pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_cot, client, row, out_path): row["question_id"] for row in pending}
                failed += measures.drain_futures(futures, "CoT")

    # Phase 1b: Direct
    if args.phase in ("direct", "all"):
        out_dir = Path("results") / f"exp2_direct_agie_{model_tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "agieval.jsonl"
        measures.write_run_config(
            out_path, thinking_model=THINKING_MODEL, model=MODEL, dataset="agieval_en", phase="direct", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=measures.MC_TOP_LOGPROBS, vocab_size=VOCAB_SIZE)
        completed = load_completed_ids(out_path)
        pending = [r for r in data if r["question_id"] not in completed]
        print(f"Phase 1b: Direct (pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_direct, client, row, out_path): row["question_id"] for row in pending}
                failed += measures.drain_futures(futures, "Direct")

    # Phase 2: KL/JS
    if args.phase in ("kl", "all"):
        cot_path = Path("results") / f"exp1_cot_agie_{model_tag}" / "agieval.jsonl"
        if not cot_path.exists():
            print("CoT results not found.")
            measures.exit_on_failures(failed)
            raise SystemExit(f"CoT results not found: {cot_path}; run --phase cot first")
        cot_map = {r["question_id"]: r for r in measures.read_jsonl(cot_path)}

        out_dir = Path("results") / f"kl_mask10_agie_{model_tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "kl_mask10.jsonl"
        measures.check_mask_ratio(out_path.parent, MASK_RATIO, N_PROBES, mask_config=MASK_SPEC.config())
        measures.write_run_config(
            out_path, thinking_model=THINKING_MODEL, model=MODEL, dataset="agieval_en", phase="kl", **MASK_SPEC.config(), seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=N_PROBES, top_logprobs=measures.MC_TOP_LOGPROBS, vocab_size=VOCAB_SIZE)
        completed = load_completed_ids(out_path)
        measures.report_cot_skips(
            [r["question_id"] for r in data if r["question_id"] not in completed], cot_map)
        pending = [(r, cot_map[r["question_id"]]) for r in data
                   if r["question_id"] not in completed and r["question_id"] in cot_map]
        print(f"Phase 2: KL/JS (pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_kl, client, row, out_path, cot): row["question_id"] for row, cot in pending}
                failed += measures.drain_futures(futures, "KL_m10")

        records = [r for r in measures.read_jsonl(out_path, missing_ok=True) if r.get("error") is None] \
            if out_path.exists() else []
        if records:
            n = len(records)
            print(f"\n{'='*70}\nResults (model: {MODEL}, n={n}, AGIEval-EN)\n{'='*70}")
            measures.print_paired_metric_summary(records)


    measures.exit_on_failures(failed)


if __name__ == "__main__":
    main()
