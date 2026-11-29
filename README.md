# reasoning_quality
Reasoning Is Most Fragile When It Matters Most

## Setup

```
pip install -r requirements.txt
```

`--provider litellm` additionally needs `litellm`. Set `OPENAI_API_KEY` for OpenAI models and the judge, `ANTHROPIC_API_KEY` for the sentence editor, `HF_TOKEN` for gated datasets (GPQA), and `VLLM_API_BASE` for a vLLM server (default `http://localhost:8000/v1`). A `.env` file is read.

## Running experiments

Run from the repository root; outputs go under `results/`.

```
vllm serve <model> --max-logprobs 200
python run_kl_mask10_gpqa.py --model <model> --provider vllm --phase all
python run_mmlu_full.py      --model <model> --provider vllm --phase all
python run_math_test.py      --model <model> --provider vllm --phase all
```

- Input files: some runners read local JSONL files (`data/math_test.jsonl`, `data/mmlu_full.jsonl`). These files and the scripts that build them are not included.
- Phase order: the `kl` phase reads the CoT output of the same model.
- Answer judging: open-ended correctness is decided by an OpenAI judge (`--judge_model`, default `gpt-4.1-nano`; `none` uses exact and numeric matching instead). The judge needs `OPENAI_API_KEY`; a failed judge call stores the item as an error.
- Vocabulary size: runners that complete open-ended top-k distributions over the vocabulary know the Gemma 2/3, Llama 3 and Mistral/Ministral families; for other models (including the Qwen defaults) pass `--vocab_size`.
- Tokenizer: teacher forcing uses the vLLM server's tokenizer under `--provider vllm` and tiktoken otherwise; a model unknown to tiktoken is an error.
- Thinking models: pass `--thinking-model` to `run_kl_mask10_gpqa.py`, `run_math_qwen3.py` or `run_mmlu_qwen3.py`: thinking is on for CoT generation and off for all other requests. Output paths are the same with and without it.
- Masking: `--mask_ratio` (default 0.1) is a per-token probability; `run_math_test.py` records `n_probes=1` in its `run_config.json`.

## Semantic perturbations (`semantic_edits.py`)

Implements the sentence-level protocol of appendix D.5, as a pure module (LLM access is an injected `llm(prompt) -> str` callable; `make_anthropic_editor(client, model, max_tokens)` wraps an Anthropic client).

- `split_sentences(trace)` splits losslessly (`"".join(segments) == trace`); decimals, `e.g.`/`i.e.`, numbered lists, LaTeX math and newlines do not create spurious boundaries.
- `select_sentences(n, rate=0.10, seed=...)` returns sorted indices. Count = `max(1, floor(rate*n + 0.5))` for `n >= 1` (half-up rounding, not Python's banker's `round`; short traces always get at least one sentence), and `[]` for `n == 0`.
- The same indices feed all three edits: `paraphrase` (LLM), `meaning_breaking` (LLM) and `delete` (no LLM). The question and unselected sentences are untouched. An empty or failed LLM response raises `EditError`; the original sentence is never substituted silently.
- `build_draw(trace, seed, llm, draw=0)` returns the three edits of one random selection.
- `build_perturbation_set(trace, seed, llm, rate=0.10, n_samples=1)` is deterministic given `seed` and sample id, and records `n_sentences`, `n_selected`, per-sample seeds/indices and token counts of the edited vs. original trace (the token budget differs from masking; pass a tokenizer's counter via `count_tokens`, default is whitespace words).

## Protocol-matched controls (`controls.py`, `run_protocol_controls.py`)

Necessity compares the with-trace condition (user prompt, assistant trace, user follow-up) with baselines. A single-turn question-only baseline differs from it in dialogue structure as well as in trace content, so the runner also measures baselines with the same three-message structure: `matched_template` (assistant turn holds only a placeholder, default empty), `filler` (neutral sentences cut to the trace's whitespace-token count) and `shuffled` (the trace's own tokens in random order). `direct` (single-turn) is added when an item has `direct_prompt`. For each baseline the output records `necessity_vs_<baseline> = log P_trace(y) - log P_baseline(y)`.

```
python run_protocol_controls.py --items items.jsonl --model M --provider vllm --out out.jsonl
```

Each items line: `{question_id, prompt, reasoning, ground_truth, labels (default A-D), followup?, direct_prompt?}`. The `reasoning` field can come from any source model, so one items file run with different `--model` values feeds one model's traces to other checkpoints (cross-checkpoint trace experiment). Chat templates may treat an empty assistant turn differently from a non-empty one; `--placeholder` sets the text used in the `matched_template` assistant turn. A condition whose call fails is stored with an `error` field and no values; resume re-runs items whose record has an error.

## Log-probability depth (`--top_logprobs`)

Answer distributions use the top-200 log-probabilities at every answer position, with the residual probability mass assigned uniformly (appendix A.5). The default is `measures.MC_TOP_LOGPROBS = 200` for multiple-choice runners and `TOP_LOGPROBS = 200` for open-ended runners; every runner accepts `--top_logprobs` to override it, and the requested value is stored as `top_logprobs_requested` in each `run_config.json`.

The serving stack needs a log-probability limit of at least the requested value (for vLLM, start the server with `--max-logprobs 200`). Hosted APIs may cap the number lower; in that case pass a smaller `--top_logprobs`. The probability mass retained by the returned top-k is recorded per item (`choice_mass_observed`, `tail_mass`).

An item whose request, teacher forcing, sentence or step rewrite, or answer judging fails (in the direct and KL phases also one with no gold answer to teacher-force) is stored with an `error` field and empty metrics and is re-run on resume; no value stands in for a failed call. The KL phase writes nothing for an item whose CoT record has an error. The step-removal condition is undefined for single-step traces and left empty.

Output files are appended to, so a question can have an error record followed by a successful one; use the last error-free record. Do not resume into output directories written with a different version of the code.
