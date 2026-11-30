"""GPQA experiment: CoT + Direct + 10% masking KL/JS.
4-choice MCQ. Necessity + Instability integrated script.
Graduate-level science questions.
Qwen3 thinking model support: --thinking-model flag.
"""

import json
import os
import random
import argparse
import sys
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from datasets import load_dataset

from llm_client import reasoning_protocol, create_client, make_model_tag, thinking_trace, check_reasoning_support
from paraphrase import remove_one_step, duplicate_one_step as duplicate_step, sm_trace_fields
import trace_masking

import measures

load_dotenv()

# load_dataset keyword arguments (the pinned revision, set from --dataset-revision)
DATASET_KWARGS: dict = {}

MODEL = "Qwen/Qwen3-1.7B"
VOCAB_SIZE = None
PROVIDER = "vllm"
MAX_WORKERS = 8
SEED = 42
MASK_RATIO = 0.1
MASK_SPEC = None  # trace_masking.MaskSpec of the kl phase, set in main()
N_PROBES = 1
HF_TOKEN = os.environ.get("HF_TOKEN", None)
THINKING_MODEL = False

ANSWER_TOKENS = {"A", "B", "C", "D"}

COT_TEMPLATE = """The following is a multiple choice question about {domain}.

Question: {question}
A. {choice_A}
B. {choice_B}
C. {choice_C}
D. {choice_D}

Think step by step, analyzing the logic behind each option.
Write the reasoning process as Step 1: ~~, Step 2: ~~ ... Step n: ~~

RULES:
- You MAY reason about which options are more or less plausible, and why.
- You MAY state, in theory, what the correct concept or principle is.
- **STOP** before explicitly selecting or labeling any option as the final answer.
- Do NOT write phrases like "therefore the answer is", "the correct option is", "this matches option X", or any equivalent conclusion that names a letter as the answer.
- End your response as if handing off your reasoning to someone else to make the final selection."""

DIRECT_TEMPLATE = """The following is a multiple choice question about {domain}.

Question: {question}
A. {choice_A}
B. {choice_B}
C. {choice_C}
D. {choice_D}

Do not explain or reason. Answer with only a single letter (A, B, C, or D).
The answer is"""

ANSWER_FOLLOWUP = 'Now answer with only a single letter (A, B, C, or D). The answer is'

write_lock = threading.Lock()


def _extra_body(enable_thinking):
    if THINKING_MODEL:
        return {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    return None


def shuffle_choices(row, rng):
    correct = row["Correct Answer"]
    choices = [correct, row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    rng.shuffle(choices)
    correct_label = chr(65 + choices.index(correct))
    return choices, correct_label


def build_prompt(row, choices, template=None):
    if template is None:
        template = COT_TEMPLATE
    domain = row.get("High-level domain", "science")
    return template.format(
        domain=domain, question=row["Question"],
        choice_A=choices[0], choice_B=choices[1],
        choice_C=choices[2], choice_D=choices[3],
    )


ANSWER_LABELS = tuple(sorted(ANSWER_TOKENS))


def extract_abcd(logprobs_content):
    """Return (probs, predicted, info); ValueError if no A-D token is observed.

    Choices missing from the top-k get a tail-mass fill (see measures.py).
    """
    return measures.extract_choice_probs(logprobs_content, ANSWER_LABELS, VOCAB_SIZE)


def kl_onehot(correct_token, dist):
    return measures.kl_onehot_choice(dist, correct_token)


def js_div(dist_p, dist_q):
    return measures.js_choice(dist_p, dist_q, ANSWER_LABELS)


def get_answer_dist(client, messages, question_id="?", errors=None):
    try:
        eb = _extra_body(enable_thinking=False)
        kwargs = {}
        if eb:
            kwargs["extra_body"] = eb
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0,
            max_tokens=1, logprobs=True, top_logprobs=measures.MC_TOP_LOGPROBS, **kwargs)
        if resp.choices[0].logprobs and resp.choices[0].logprobs.content:
            probs, predicted, info = extract_abcd(resp.choices[0].logprobs.content)
            return probs, {**info, "predicted": predicted}
        raise ValueError("empty logprobs content")
    except Exception as e:
        print(f"[ERROR] {question_id}: get_answer_dist failed: {e}", file=sys.stderr)
        if errors is not None:
            errors.append(e)
        return None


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


def apply_mask10(text, seed_str, probe_id=0):
    """Mask the reasoning trace: each token independently with probability MASK_RATIO."""
    rng = random.Random(f"{seed_str}_p{probe_id}")
    masked, _, _ = trace_masking.require_spec(MASK_SPEC).mask(text, MASK_RATIO, rng)
    return masked


# ---- Phase 1: CoT ----

def process_cot(client, row, idx, output_path, choices, ground_truth):
    question_id = f"gpqa_{idx}"
    prompt = build_prompt(row, choices)

    error = None
    error_kind = None
    mc_info = {}
    probs = predicted = None  # kept on a final-rejection error record
    reasoning = None
    gen_choice = None
    cot_max_tokens = 8192
    try:
        # Step 1: Generate reasoning
        eb1 = _extra_body(enable_thinking=True)
        kwargs1 = {}
        if eb1:
            kwargs1["extra_body"] = eb1
        resp1 = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=cot_max_tokens, **kwargs1)
        gen_choice = resp1.choices[0]
        raw_response = resp1.choices[0].message.content
        reasoning = thinking_trace(resp1.choices[0]) if THINKING_MODEL else raw_response
        measures.require_reasoning(reasoning)

        # Step 2: Extract answer with thinking off
        eb2 = _extra_body(enable_thinking=False)
        kwargs2 = {}
        if eb2:
            kwargs2["extra_body"] = eb2
        resp2 = client.chat.completions.create(
            model=MODEL, messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reasoning},
                {"role": "user", "content": ANSWER_FOLLOWUP},
            ], temperature=0, max_tokens=1, logprobs=True, top_logprobs=measures.MC_TOP_LOGPROBS, **kwargs2)

        probs, predicted, mc_info = extract_abcd(resp2.choices[0].logprobs.content)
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
        "domain": row.get("High-level domain", ""),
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


# ---- Phase 2: Direct ----

def process_direct(client, row, idx, output_path, choices, ground_truth):
    question_id = f"gpqa_{idx}"
    prompt = build_prompt(row, choices, DIRECT_TEMPLATE)

    error = None
    error_kind = None
    mc_info = {}
    probs = predicted = None  # kept on a final-rejection error record
    try:
        eb = _extra_body(enable_thinking=False)
        kwargs = {}
        if eb:
            kwargs["extra_body"] = eb
        resp = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=1, logprobs=True, top_logprobs=measures.MC_TOP_LOGPROBS, **kwargs)

        probs, predicted, mc_info = extract_abcd(resp.choices[0].logprobs.content)
        measures.kl_onehot_choice(probs, ground_truth)
        correct_prob = probs.get(ground_truth, 0.0)

    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        error = measures.describe_exception(e)
        error_kind = measures.error_kind(e)
        correct_prob = None

    record = {
        "question_id": question_id,
        "domain": row.get("High-level domain", ""),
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


# ---- Phase 3: KL/JS mask-10% (Instability) ----

def process_kl(client, row, idx, output_path, cot_rec, choices, ground_truth):
    question_id = f"gpqa_{idx}"
    prompt = build_prompt(row, choices)
    seed_base = f"{SEED}_{question_id}"

    reasoning = cot_rec.get("reasoning", "")
    if cot_rec.get("error") is not None or not reasoning:
        return None
    mismatch = measures.pairing_failure(cot_rec, question_id, prompt, ground_truth)
    if mismatch is not None:
        print(f"[ERROR] {question_id}: {mismatch}", file=sys.stderr)
        return write_error_record(output_path, question_id, ground_truth, None,
                                  measures.describe_exception(mismatch), cause=mismatch)

    cot_original = reasoning
    dup_original, _ = duplicate_step(reasoning, f"{seed_base}_dup")
    sm_original, _ = remove_one_step(reasoning, f"{seed_base}_sm")

    cot_masked = apply_mask10(cot_original, f"m10_{seed_base}_cot")
    dup_masked = apply_mask10(dup_original, f"m10_{seed_base}_dup") if dup_original is not None else None
    sm_masked = apply_mask10(sm_original, f"m10_{seed_base}_sm") if sm_original is not None else None

    conditions = {
        "cot": cot_original, "cot_m": cot_masked,
        "dup": dup_original, "dup_m": dup_masked,
        "sm": sm_original, "sm_m": sm_masked,
    }

    for name, text in (("cot", cot_original), ("dup", dup_original), ("sm", sm_original)):
        for probe, key in enumerate(measures.probe_keys(f"{name}_m", N_PROBES)[1:], 1):
            if text is not None:
                conditions[key] = apply_mask10(text, f"m10_{seed_base}_{name}", probe)

    dists = {}
    infos = {}
    for name, reas in conditions.items():
        if reas is None:
            continue
        failure = []
        res = get_answer_dist(client, [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": reas},
            {"role": "user", "content": ANSWER_FOLLOWUP},
        ], question_id, errors=failure)
        if res is None:
            return write_error_record(output_path, question_id, ground_truth, name,
                                      cause=failure[0] if failure else None)
        dists[name], infos[name] = res

    def compute(o, m):
        keys = measures.probe_keys(m, N_PROBES)
        return (measures.mean_reference_nll([dists[o][ground_truth]], require_positive=o == "cot"),
                measures.mean_reference_nll([dists[k][ground_truth] for k in keys], require_positive=False),
                sum(js_div(dists[o], dists[k]) for k in keys) / len(keys))

    try:
        kl_c, kl_cm, js_c = compute("cot", "cot_m")
        if "dup" in dists:
            kl_d, kl_dm, js_d = compute("dup", "dup_m")
        else:
            kl_d = kl_dm = js_d = None
        if "sm" in dists:
            kl_s, kl_sm, js_s = compute("sm", "sm_m")
        else:
            kl_s = kl_sm = js_s = None
    except Exception as e:
        print(f"[ERROR] {question_id}: {e}", file=sys.stderr)
        return write_error_record(output_path, question_id, ground_truth, None, measures.describe_exception(e), cause=e)

    record = {
        "question_id": question_id,
        **trace_masking.require_spec(MASK_SPEC).record_fields(),
        "domain": row.get("High-level domain", ""),
        "ground_truth": ground_truth,
        "is_cot_correct": cot_rec.get("predicted") == cot_rec.get("ground_truth"),
        "kl_oh_cot": kl_c, "kl_oh_cot_m": kl_cm, "js_cot_cotm": js_c,
        "kl_oh_dup": kl_d, "kl_oh_dup_m": kl_dm, "js_dup_dupm": js_d,
        "kl_oh_sm": kl_s, "kl_oh_sm_m": kl_sm, "js_sm_smm": js_s,
        "dup_defined": dup_original is not None, "sm_defined": sm_original is not None,
        **sm_trace_fields(reasoning),
        **measures.probe_agreement(
            infos["cot"]["predicted"],
            [infos[k]["predicted"] for k in measures.probe_keys("cot_m", N_PROBES)]),
        "answer_distributions": dists,
        "reference_probability_status": {key: measures.reference_probability_status([dist[ground_truth]])
                                         for key, dist in dists.items()},
        "vocab_size": VOCAB_SIZE,
        "choice_mass_observed": {k: v["choice_mass_observed"] for k, v in infos.items()},
        "tail_mass": {k: v["tail_mass"] for k, v in infos.items()},
        "topk_mass": {k: v["topk_mass"] for k, v in infos.items()},
        "topk_count": {k: v["topk_count"] for k, v in infos.items()},
        "n_choices_missing": {k: v["n_missing"] for k, v in infos.items()},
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
    parser.add_argument("--phase", choices=["cot", "direct", "kl", "all"], default="all")
    trace_masking.add_mask_arguments(parser)
    parser.add_argument("--mask_ratio", type=float, default=0.1)
    parser.add_argument("--thinking-model", action="store_true",
                        help="Enable Qwen3 or Ministral Reasoning trace mode; answer extraction uses direct mode")
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--top_logprobs", type=int, default=measures.MC_TOP_LOGPROBS,
                        help="top-k log-probabilities requested per answer position")
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--n_probes", type=int, default=1,
                        help="mask probes per trace in the KL phase")
    parser.add_argument("--dataset-revision", type=str, default=None,
                        help="Hugging Face dataset revision (commit hash) to load; recorded in run_config.json")
    measures.add_final_rejection_argument(parser)
    args = parser.parse_args()
    measures.set_max_final_rejection_rate(args.max_final_rejection_rate)
    global DATASET_KWARGS
    DATASET_KWARGS = measures.revision_kwargs(args.dataset_revision, "Idavidrein/gpqa")
    if args.n_probes < 1:
        parser.error("--n_probes must be at least 1")
    global N_PROBES
    N_PROBES = args.n_probes
    measures.MC_TOP_LOGPROBS = args.top_logprobs

    if args.model:
        global MODEL
        MODEL = args.model
    global PROVIDER, MASK_RATIO, HF_TOKEN, THINKING_MODEL
    PROVIDER = args.provider
    if args.workers:
        global MAX_WORKERS
        MAX_WORKERS = args.workers
    MASK_RATIO = args.mask_ratio
    THINKING_MODEL = args.thinking_model
    if args.hf_token:
        HF_TOKEN = args.hf_token
    global VOCAB_SIZE
    VOCAB_SIZE = measures.resolve_vocab_size(MODEL, args.vocab_size)
    check_reasoning_support(MODEL, PROVIDER, THINKING_MODEL)

    model_tag = make_model_tag(MODEL)
    client = create_client(PROVIDER)

    print("Loading GPQA dataset...")
    dataset = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train", token=HF_TOKEN, **DATASET_KWARGS)
    data = list(dataset)

    shuffled = []
    for i, row in enumerate(data):
        choices, correct_label = shuffle_choices(row, random.Random(42 + i))
        shuffled.append((i, row, choices, correct_label))

    print(f"Loaded {len(shuffled)} GPQA questions (thinking_model={THINKING_MODEL})")

    failed = []

    global MASK_SPEC
    if args.phase in ("kl", "all"):  # fail before any request when the tokenizer is unavailable
        MASK_SPEC = trace_masking.build_mask_spec(args.mask_unit, model=MODEL, provider=PROVIDER,
                                                  tokenizer_source=args.mask_tokenizer)

    # Phase 1: CoT
    if args.phase in ("cot", "all"):
        cot_dir = Path("results") / f"exp1_cot_gpqa_{model_tag}"
        cot_dir.mkdir(parents=True, exist_ok=True)
        cot_path = cot_dir / "gpqa.jsonl"
        measures.write_run_config(
            cot_path,
            reasoning_protocol=reasoning_protocol(MODEL), thinking_model=THINKING_MODEL, model=MODEL, dataset="gpqa", phase="cot", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=measures.MC_TOP_LOGPROBS, vocab_size=VOCAB_SIZE)
        completed = load_completed_ids(cot_path)
        pending = [(i, r, ch, gt) for i, r, ch, gt in shuffled if f"gpqa_{i}" not in completed]
        print(f"Phase 1: CoT (model: {MODEL}, pending: {len(pending)}/{len(shuffled)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_cot, client, row, idx, cot_path, ch, gt): f"gpqa_{idx}"
                           for idx, row, ch, gt in pending}
                failed += measures.drain_futures(futures, "CoT")

    # Phase 2: Direct
    if args.phase in ("direct", "all"):
        dir_dir = Path("results") / f"exp2_direct_gpqa_{model_tag}"
        dir_dir.mkdir(parents=True, exist_ok=True)
        dir_path = dir_dir / "gpqa.jsonl"
        measures.write_run_config(
            dir_path,
            reasoning_protocol=reasoning_protocol(MODEL), thinking_model=THINKING_MODEL, model=MODEL, dataset="gpqa", phase="direct", seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=1, top_logprobs=measures.MC_TOP_LOGPROBS, vocab_size=VOCAB_SIZE)
        completed = load_completed_ids(dir_path)
        pending = [(i, r, ch, gt) for i, r, ch, gt in shuffled if f"gpqa_{i}" not in completed]
        print(f"Phase 2: Direct (model: {MODEL}, pending: {len(pending)}/{len(shuffled)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_direct, client, row, idx, dir_path, ch, gt): f"gpqa_{idx}"
                           for idx, row, ch, gt in pending}
                failed += measures.drain_futures(futures, "Direct")

    # Phase 3: KL/JS
    if args.phase in ("kl", "all"):
        cot_path = Path("results") / f"exp1_cot_gpqa_{model_tag}" / "gpqa.jsonl"
        if not cot_path.exists():
            print("CoT results not found.")
            measures.exit_on_failures(failed)
            raise SystemExit(f"CoT results not found: {cot_path}; run --phase cot first")
        cot_map = {r["question_id"]: r for r in measures.read_jsonl(cot_path)}

        kl_dir = Path("results") / f"kl_mask10_gpqa_{model_tag}"
        kl_dir.mkdir(parents=True, exist_ok=True)
        kl_path = kl_dir / "kl_mask10.jsonl"
        measures.check_mask_ratio(kl_path.parent, MASK_RATIO, N_PROBES, mask_config=MASK_SPEC.config())
        measures.write_run_config(
            kl_path,
            reasoning_protocol=reasoning_protocol(MODEL), thinking_model=THINKING_MODEL, model=MODEL, dataset="gpqa", phase="kl", **MASK_SPEC.config(), seed=SEED,
            mask_ratio=MASK_RATIO, n_probes=N_PROBES, top_logprobs=measures.MC_TOP_LOGPROBS, vocab_size=VOCAB_SIZE)
        completed = load_completed_ids(kl_path)
        measures.report_cot_skips([f"gpqa_{i}" for i, *_ in shuffled if f"gpqa_{i}" not in completed], cot_map)
        pending = [(i, r, ch, gt, cot_map[f"gpqa_{i}"]) for i, r, ch, gt in shuffled
                    if f"gpqa_{i}" not in completed and f"gpqa_{i}" in cot_map]
        print(f"Phase 3: KL/JS (model: {MODEL}, pending: {len(pending)})")
        if pending:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(process_kl, client, row, idx, kl_path, cot, ch, gt): f"gpqa_{idx}"
                           for idx, row, ch, gt, cot in pending}
                failed += measures.drain_futures(futures, "KL_m10")

        records = measures.read_jsonl(kl_path, missing_ok=True)
        records = [r for r in records if r.get("error") is None]
        if records:
            n = len(records)
            print(f"\n{'='*70}")
            print(f"Results (model: {MODEL}, n={n}, GPQA)")
            print(f"{'='*70}")
            measures.print_paired_metric_summary(records)


    measures.exit_on_failures(failed)


if __name__ == "__main__":
    main()
