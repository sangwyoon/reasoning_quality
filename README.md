# reasoning_quality
Reasoning Is Most Fragile When It Matters Most

## Setup

```
pip install -r requirements.txt            # experiment runners
pip install -r requirements-analysis.txt   # analysis/
pip install -r requirements-dev.txt        # tests
python -m pytest tests -q
```

`--provider litellm` additionally needs `litellm`. Set `OPENAI_API_KEY` for OpenAI models and the judge, `ANTHROPIC_API_KEY` for the sentence editor, `HF_TOKEN` for gated datasets (GPQA), and `VLLM_API_BASE` for a vLLM server (default `http://localhost:8000/v1`). A `.env` file is read.

## Running experiments

Run from the repository root; outputs go under `results/`.

```
vllm serve <model> --max-logprobs 200
python run_kl_mask10_gpqa.py --model <model> --provider vllm --phase all
python run_mmlu_full.py      --model <model> --provider vllm --phase all
python run_math_test.py      --model <model> --provider vllm --phase all
PYTHONPATH=. python additional_experiments/benchmarks/run_gsm8k.py --model <model> --provider vllm --phase all
```

Other benchmarks and interventions are in `additional_experiments/` (see its README).

- Input files: some runners read local JSONL files (`data/math_test.jsonl`, `data/mmlu_full.jsonl`, `data/agieval_english.jsonl`, `data/mmlu_pro.jsonl`). These files and the scripts that build them are not included.
- Pairing: CoT records store `prompt_sha256`. The sentence ablation and the paraphrase runners stop if a stored prompt hash or gold answer differs from their own question; the `mmlupro` ablation also stops on a CoT record without a hash, because its CoT runner and its input file are separate sources.
- Phase order: later phases and the sentence ablation read the CoT output of the same model. `run_mmlu_pro.py` and `run_omnimath_kl.py` need `--outdir results` for the ablation and assembly steps to find their outputs.
- Answer judging: open-ended correctness is decided by an OpenAI judge (`--judge_model`, default `gpt-4.1-nano`; `none` uses exact and numeric matching instead). The judge needs `OPENAI_API_KEY`; a failed judge call stores the item as an error.
- Vocabulary size: every runner (multiple-choice and open-ended, including `run_protocol_controls.py` and the sentence ablation) completes top-k distributions over the vocabulary. The Gemma 2/3, Llama 3 and Mistral/Ministral families are known; for other models (including the Qwen and OpenAI defaults) pass `--vocab_size`, otherwise the run stops at startup. The value is stored as `vocab_size` in `run_config.json`.
- Open-ended teacher forcing needs `--provider vllm`: it uses the server's tokenizer and continues the gold prefix, which other providers cannot be relied on to do, so the run stops at startup (for `run_gsm8k.py`, the `cot` and `direct` phases are exempt). A gold answer with a token that splits a character is an error. LiteLLM requests keep every parameter; an unsupported one is an error.
- Reasoning models: Qwen3 and Ministral 3 Reasoning use `--provider vllm --thinking-model` for trace generation. Qwen uses `enable_thinking`; Ministral uses a system prompt that switches thinking mode on. Answer extraction and gold-prefix continuation use direct mode with the same checkpoint. The MATH thinking runner is `run_math_qwen3.py`, which also dispatches Ministral to native chat continuation. Raw `<think>` or `[THINK]` blocks must close and be nonempty. A nonempty parser-supplied trace at normal `stop` is accepted without requiring a final answer; empty or unfinished traces are errors.
- Thinking models: pass `--thinking-model` to `run_kl_mask10_gpqa.py`, `run_math_qwen3.py`, `run_mmlu_qwen3.py`, `run_gsm8k.py`, `run_omnimath_kl.py`, `run_agieval.py`, `run_mmlu_pro.py` and the sentence ablation runners: thinking is on for CoT generation and off for all other requests. Output paths are the same with and without it; `run_config.json` of the last five records `thinking_model`.
- Masking: `--mask_ratio` (default 0.1) is a per-token probability. The mask-10% runners for multiple choice (`run_kl_mask10_gpqa.py`, `run_mmlu_full.py`, `run_mmlu_qwen3.py`, `run_agieval.py`, `run_mmlu_pro.py`) accept `--n_probes` (default 1): `js_*` and `kl_oh_*_m` are means over the probes, and each record holds `predicted_intact`, `predicted_probes` and `agree_rate` for the original trace. A run also stops if the directory holds results with another `n_probes`. Other runners use one probe. Output paths of the mask-10% runs do not encode the ratio, so a run stops if the perturbation output directory already holds results recorded with another `mask_ratio` (CoT and direct outputs are reused).

## Sentence ablation

For each dataset (`gpqa`, `mmlu`, `agie`, `mmlupro`, `gsm8k`, `math_t`, `omni`), after its CoT phase:

```
PYTHONPATH=. python additional_experiments/semantic_and_structural/run_sentence_ablation_all.py --dataset mmlu --model <model> --provider vllm --draw 0
PYTHONPATH=. python additional_experiments/semantic_and_structural/run_sentence_ablation_all.py --dataset mmlu --model <model> --provider vllm --draw 1
```

Each run re-measures the unedited trace and four edited versions: `del`, `mask` (token-level masking of the whole trace with probability 0.1), `para` and `neg` (meaning-breaking), using `semantic_edits.py` (`del`, `para` and `neg` share the selected sentences). `para` and `neg` are written by `--editor_model` (default `claude-opus-4-7`) on the Anthropic API, so `ANTHROPIC_API_KEY` is needed whatever model is evaluated; no temperature is sent to the editor or the leakage auditor, because the Anthropic API does not accept a temperature setting for this model (every other request uses temperature 0). A response cut off at 4096 tokens is an error. `--draw` picks an independent random sentence selection; draw 0 writes to `results/abl_sent_<dataset>_<model>/`, draw d to `..._draw<d>/`. Records hold the predicted answer and correctness for every condition; open-ended datasets additionally generate an answer per condition (max 100 tokens) and judge it (`--judge_model`).

## Analysis

Assemble the input tables from `results/`:

```
python -m analysis.assemble --models models.json --benchmarks gpqa mmlu --validation-draw 1 \
    --robustness mask10 --subtask-field gpqa=domain mmlu=subject --out tables
```

`models.json` maps each model name to `{"family": "...", "size_b": <billions of parameters>}`. `--robustness` selects R = -JS (higher is more robust): `mask10`, or `para`/`neg`/`del`/`mask` together with a `--robustness-draw` different from `--validation-draw`; items whose two draws share any selected sentence get an empty R in the predictive tables. The default reads `agree_rate` from the masking records directly. An optional legacy `--agree-rate agree.csv` override has columns `model, benchmark, question_id, agree_rate`; the multiple-choice mask-10% runners record `agree_rate` per item. `--tables` restricts what is written: `retained_mass` needs only `--models`, `--benchmarks` and `--out`; `table4` and `scale_fits` do not need `--agree-rate`; `predictive_value` and `flagging` cover multiple-choice benchmarks only. Column definitions are in the docstring of `analysis/assemble.py`. `assembly.json` in the output directory counts, per model and benchmark, the items with only error records by `error_kind` (`zero_tail_mass` / `duplicate_token_text` are permanent rejections, other kinds are transient failures, records without `error_kind` count as `unknown`); the same counts are printed on stderr, and `analysis.evaluation_records` writes them as `error_kind_counts` in its `assembly.json`. Its `predictive_value.csv` rows also carry `edit_fraction`, `n_sentences` and `full_edit` (`edit_fraction == 1.0`) so a sensitivity analysis can drop full-edit rows; `predictive_value` ignores these extra columns.

```
python -m analysis.predictive_value --input tables/predictive_value.csv --out out/predictive
python -m analysis.flagging         --input tables/flagging.csv         --out out/flagging
python -m analysis.retained_mass    --input tables/retained_mass.csv    --out out/mass
python -m analysis.table4           --input tables/table4.csv           --out out/table4
python -m analysis.scale_fits       --input tables/scale_fits.csv       --out out/fits
```

Input columns are listed in each module (`REQUIRED_COLUMNS` in `predictive_value.py`, the module docstrings elsewhere); `.parquet` input needs a parquet engine such as `pyarrow`. `scale_fits` fits a curve only for families with at least three sizes. `table4` uses a cluster bootstrap-t from 10 clusters and a cluster-robust t interval for 3 to 9 clusters (`min_clusters_t_interval` in `table4.json`); at 3-4 clusters and 99% most t_cluster intervals are clipped to [0, 1] and nearly uninformative. The `pooled_equal_weight` fit averages only the benchmarks present at each scale; its fit and the bootstrap rows carry `benchmarks_by_scale` / `n_benchmarks_by_scale` / `composition_varies`, the markdown marks such rows with `(*)`, and a sensitivity fit `pooled_equal_weight_common_scales` uses only scales shared by every benchmark of the family, because uneven composition alone can create curvature. All analysis JSON is strict (nan/inf written as null; `analysis/jsonutil.py`).

## Semantic perturbations (`semantic_edits.py`)

Implements the sentence-level protocol of appendix D.5, used by the sentence ablation runners, as a pure module (LLM access is an injected `llm(prompt) -> str` callable; `make_anthropic_editor(client, model, max_tokens)` wraps an Anthropic client).

- `split_sentences(trace)` splits losslessly (`"".join(segments) == trace`); decimals, `e.g.`/`i.e.`, numbered lists, LaTeX math and newlines do not create spurious boundaries.
- `select_sentences(n, rate=0.10, seed=...)` returns sorted indices. Count = `max(1, floor(rate*n + 0.5))` for `n >= 1` (half-up rounding, not Python's banker's `round`; one sentence is edited for any trace of 1-14 sentences (more than 10% when n < 10), and a one-sentence trace edits all of it), and `[]` for `n == 0`. Each draw records `n_sentences`, `n_selected` and `edit_fraction`; when every sentence is selected the delete variant is an empty trace and is marked `delete_empties_trace: true`. The semantic summary and `analysis.evaluation_records` count such draws (`n_delete_empties_trace`), leave them out of the delete mean JS and of `intervention_delete.csv`'s pooled robustness (the row is kept and its `delete_empties_trace` column is set; the robustness is empty when every draw emptied the trace), and report how many paraphrase/meaning-breaking draws edited every sentence (`n_full_edit_draws`, `edit_fraction == 1.0`). `analysis.evaluation_records` lists `validation_edit_failures` in `assembly.json` always, but exits with code 2 for them only when `--validation-draw` is given.
- The LLM editor is not seeded (no temperature or seed is sent), so regenerating a draw gives different edits; the stored `sentence_pairs` (original, paraphrase, meaning-breaking per selected sentence) are the artefact of record.
- The same indices feed all three edits: `paraphrase` (LLM), `meaning_breaking` (LLM) and `delete` (no LLM). The question and unselected sentences are untouched. An empty or failed LLM response raises `EditError`; the original sentence is never substituted silently.
- `build_draw(trace, seed, llm, draw=0)` returns the three edits of one random selection; the sentence ablation uses it with a per-question seed.
- `build_perturbation_set(trace, seed, llm, rate=0.10, n_samples=1)` is deterministic given `seed` and sample id, and records `n_sentences`, `n_selected`, per-sample seeds/indices and token counts of the edited vs. original trace (the token budget differs from masking; pass a tokenizer's counter via `count_tokens`, default is whitespace words).

## Protocol-matched controls (`controls.py`, `run_protocol_controls.py`)

In this repository a masking "token" is a whitespace-delimited word (`str.split()`), not a model-tokenizer token, and the equal-length `filler` and `shuffled` controls match whitespace-word counts of the trace, not tokenizer counts.

Step splitting (`paraphrase.split_reasoning_into_steps`) tries `Step N` headers, numbered lists (`1.`), `Statement/Option N` headers and then blank-line paragraphs. Behaviours to know: text before the first marker becomes its own step; the last numbered step absorbs any trailing paragraphs; `Option A` and `1)` style markers do not match and fall through to the next pattern.

Necessity compares the with-trace condition (user prompt, assistant trace, user follow-up) with baselines. A single-turn question-only baseline differs from it in dialogue structure as well as in trace content, so the runner also measures baselines with the same three-message structure: `matched_template` (assistant turn holds only a placeholder, default empty), `filler` (neutral sentences cut to the trace's whitespace-token count) and `shuffled` (the trace's own tokens in random order). `direct` (single-turn) is added when an item has `direct_prompt`. For each baseline the output records `necessity_vs_<baseline> = log P_trace(y) - log P_baseline(y)`.

```
python run_protocol_controls.py --items items.jsonl --model M --provider vllm --out out.jsonl
```

Each items line: `{question_id, prompt, reasoning, ground_truth, labels (default A-D), followup?, direct_prompt?}`. The `reasoning` field can come from any source model, so one items file run with different `--model` values feeds one model's traces to other checkpoints (cross-checkpoint trace experiment). Chat templates may treat an empty assistant turn differently from a non-empty one; `--placeholder` sets the text used in the `matched_template` assistant turn. A condition whose call fails is stored with an `error` field and no values; resume re-runs items whose record has an error.

## Log-probability depth (`--top_logprobs`)

Answer distributions use the top-200 log-probabilities at every answer position, with the residual probability mass assigned uniformly to the unreturned vocabulary (appendix A.5); for multiple choice, a label outside the top-k gets `tail_mass / (vocab_size - number of returned tokens)` before renormalizing over the valid labels. The default is `measures.MC_TOP_LOGPROBS = 200` for multiple-choice runners and `TOP_LOGPROBS = 200` for open-ended runners; every runner accepts `--top_logprobs` to override it, and the requested value is stored as `top_logprobs_requested` in each `run_config.json`.

The serving stack needs a log-probability limit of at least the requested value (for vLLM, start the server with `--max-logprobs 200`). Hosted APIs may cap the number lower; in that case pass a smaller `--top_logprobs`. Full top-k retained mass is `topk_mass` or `1-tail_mass`; `choice_mass_observed` is only the mass of observed valid choices. Smaller top-k overrides and `--judge_model none` are exploratory settings, not the manuscript protocol.

An item whose request, teacher forcing, sentence or step rewrite, or answer judging fails (in the direct, KL and ablation phases also one with no gold answer to teacher-force) is stored with an `error` field and empty metrics and is re-run on resume; no value stands in for a failed call. The KL and ablation phases write nothing for an item whose CoT record has an error (the paraphrase runners store an error record for it). Step duplication and removal edit the raw trace in place, leaving all other characters unchanged. Step removal (SM) and the last-step ablation are undefined for a trace with a single step (`structural.sm.defined` and `last_step_defined` are false, `n_steps > 1` is required); the diagnostics use one predicate for both (`last_step_defined` is false or `n_steps <= 1`), report these items separately (`n_single_step`, in both the last-step and structural summaries) and exclude them from the pooled SM signed effect and necessity without the last step even if a record stores SM as defined. Evaluated JSONL written before this fix can therefore still be analysed: single-step records are excluded by `n_steps`. A single-step trace is duplicated; an originally blank trace has neither structural condition. In `run_gsm8k.py`, `correct_prob` is 0 for a wrong answer.

Resume granularity: `run_paper_evaluation.py` re-evaluates a whole item (all conditions, edits and the audit), not only its failed step. Output files are appended to, so a question can have an error record followed by a successful one; use the last error-free record. Do not resume into output directories written with a different version of the code.

## Disabled command-line paths

These differ from the protocol and exit with a message when run: `run_omnimath.py` (use `run_omnimath_kl.py`), `run_paraphrase_math.py`, `run_paraphrase_omnimath.py`, `run_full_paraphrase_gpqa.py`, `run_kl_paraphrase.py`, `run_kl_dup_para.py`, `run_kl_stepmask_para.py`, `run_kl_duplicate_step.py`, `run_paraphrase.py` (the kl phase of `run_mmlu_full.py` masks MMLU traces), and `--mode rule` / `--mode llm` of `run_paraphrase_gpqa.py`.

## Paper protocol and analysis coverage

`run_paper_evaluation.py` evaluates all supplied original traces, with explicit probe/edit counts and no benchmark subsampling. Each JSONL input item contains `question_id, benchmark, family, model, scale_b, subtask, prompt, direct_prompt, followup, reasoning, ground_truth`; MC items also contain `labels`. The three prompt fields must be the Appendix G prompts used to generate that model's trace. A checkpoint must match the trace source model. The evaluator rejects duplicate items, mixed checkpoint metadata and invalid reference probabilities. A failed generation, judge, validation edit or leakage audit is stored with an `error` field, keeping the measurements that succeeded; rerunning with the same `--out` and settings re-evaluates only items whose record has an error and appends the new records. `analysis.evaluation_records` and `analysis.paper_diagnostics` REJECT several error-free records of one model/benchmark/question (separate intervention runs); for an item without one they use its last record with necessity and robustness (with empty values for the failed step). Items whose validation edit failed are listed under `validation_edit_failures` in `assembly.json`, get no prediction row, and make the converter exit nonzero; `predictive_value.csv` is written only with `--validation-draw`.

Data defects and final rejections. A row with a data defect (invalid or missing gold, or gold outside the label set) is written as a retryable error record. It makes the run exit 1 and adds one more error line on every resume until the data is fixed; this is by design, so the defect is not silently marked done. To count such rows, read `assembly.json` (`error_kind_counts` from `analysis.evaluation_records`, or the per model and benchmark counts of `analysis.assemble`) and look at the items with only error records per `error_kind`. `zero_tail_mass` and `duplicate_token_text` are final: deterministic rejections that are not retried and not re-sent on resume. A record is stored as final only if every one of its step errors is final; one retryable step error keeps it retryable. Because these items drop out of the measurements, report their counts per condition (model, benchmark and each robustness or intervention condition) whenever results are stated.

```sh
python run_paper_evaluation.py --items items.jsonl --out run/evaluated.jsonl \
    --model MODEL --vocab-size VOCAB --seed SEED --n-probes 1 \
    --n-validation-edits 1 --audit-leakage
python -m analysis.evaluation_records --input run/evaluated.jsonl --out tables/new \
    --validation-draw DRAW
python -m analysis.inference --input tables/new/items.csv --out out/inference \
    --endpoint-df DF --spline-df SPLINE_DF
python -m analysis.paper_diagnostics --input run/evaluated.jsonl --out out/diagnostics.json \
    --median-ties low --agreement-probe DRAW --agreement-threshold-population agreement_subset
python -m analysis.structural_proxies --input run/evaluated.jsonl --out out/proxies.json
python -m analysis.regimes --input tables/new/predictive_value.csv --out out/regimes \
    --n-boot REPLICATES
```

Each MCQ trace receives one 10% masking probe and one validation edit. The `analysis.regimes` defaults are the prediction settings: question split seed 0 with 20% held out, cubic B-splines with five uniformly spaced knots, C selected from 0.01, 0.03, 0.1, 0.3, 1, 3 and 10 by five question-grouped training folds. The endpoint-test degrees of freedom, the spline degrees of freedom of the confidence fit and the median tie policy are explicit arguments.

| Paper component | Computation from observed records |
|---|---|
| MC likelihood gain and perturbation stability | `measures.py`, benchmark runners, `paper_protocol.py`; top-200 uniform completion, same valid-choice support and argmax rule |
| Open-ended likelihood gain and stability | Same gold prefixes, mean token NLL and full-tail JS; zero reference probabilities raise, no arbitrary NLL clipping |
| Masking agreement and independent semantic validation | `paper_protocol.py`; separate deterministic seeds, per-probe distributions and independent matched sentence edits |
| Leakage and last-step ablation | Full manuscript audit prompt and last-step measurement in `paper_protocol.py`; counts and alternative explicitly labelled relative-drop summaries in `analysis.paper_diagnostics` |
| Subtask mixed effects and restricted-sample controls | `analysis.inference`; REML L-BFGS, dataset/subtask intercepts, explicit fallback, minimum five questions per cell |
| Confidence and item difficulty | `analysis.inference`; common questions across scales, spline baseline confidence, absorbed item intercepts, question-cluster covariance accounting for absorbed degrees of freedom |
| Descriptive curves, turning points and subtask bootstrap | `analysis.table4`, `analysis.scale_fits`; raw and normalized quantities kept separate |
| Predictive gains | `analysis.predictive_value`; B and gold-probability B* comparisons, grouped question split/CV, exact split IDs, losses/prevalence/counts and paired question-cluster intervals |
| Descriptive theory proxies | `analysis.structural_proxies`; whole-choice or full-tail token KL, gold probability/geometric mean, accuracy difference, normalized JS recoverability; equal benchmark weighting |
| Correctness and paired tests | `analysis.statistical_contrasts`, called by `analysis.inference` and `analysis.paper_diagnostics`; explicit covariance and scale conventions, semantic and event-slack question-cluster tests |
| Human rating summaries | `analysis.human_ratings`; balanced 100-step, three-rater inputs; explicit ICC type, CI level and SD convention; no sample selection |
| Single-crossing conditions | `analysis.single_crossing`; supplied structural curves, b/d and derivative method; no structural-parameter inference from proxies |
| Joint failure profile | `analysis.regimes`; training-only quintiles/medians, held-out rates and common-control adjusted regime predictions |
| Distributional bound, semantic contrasts, structural effects and quadrants | `analysis.paper_diagnostics`; recomputes stored JS, separates MC answer events from open gold-prefix token events, checks signs and records tie/event/interval choices |

Each canonical JSONL has its own `<filename>.provenance/run_config.json`, including actual source hashes and settings. Probability distributions, probe seeds, edited traces, audit evidence, errors and final-answer correctness are retained. `analysis.evaluation_records` refuses nonempty output directories to avoid leaving an old prediction table beside a failed new assembly.

For open-ended prediction baselines, maximum complete-answer probability and answer-distribution entropy are not defined in the paper. Supply actual observed values with a nonempty `definition` column through `analysis.evaluation_records --open-features FILE`; no gold-token surrogate is substituted for them. If those features are missing, the converter emits item-level scale inputs and an explicit unresolved list, returns a nonzero status, and does not publish an incomplete prediction table. Generated-answer agreement itself is recorded as exact stripped answer equality.

The code computes human-rating ICCs and single-crossing conditions from supplied ratings/curves and explicit settings. It does not infer unspecified ICC conventions or structural parameters. Figure PDF layout is not reproduced. Tests exercise code behavior.

`prepare_paper_items.py` connects the ten active benchmark runners (seven benchmarks) to `run_paper_evaluation.py`, using original local question rows, CoT records/configuration, and explicit model/subtask metadata. Prompt hashes and gold answers are checked. GPQA choice order can be recovered only through a unique stored-prompt-hash match over the original choices; no seed is guessed. Missing/error/conflicting records are reported with nonzero exit status. `analysis.evaluation_records` also exports `intervention_paraphrase.csv`, `intervention_meaning_breaking.csv`, and `intervention_delete.csv` for `analysis.inference --outcomes robustness`. All new CLI options are available through `--help`.
