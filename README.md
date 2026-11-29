# reasoning_quality
Reasoning Is Most Fragile When It Matters Most

## Setup

```
pip install -r requirements.txt            # experiment runners
pip install -r requirements-analysis.txt   # analysis/
pip install -r requirements-dev.txt        # tests
python -m pytest tests -q
```

The three requirements files (`requirements.txt`, `requirements-analysis.txt`, `requirements-dev.txt`) are all needed to run the tests; `pyarrow` is needed for parquet inputs and `litellm` for `--provider litellm`. Set `OPENAI_API_KEY` for OpenAI models and the judge, `ANTHROPIC_API_KEY` for the sentence editor, `HF_TOKEN` for gated datasets (GPQA), and `VLLM_API_BASE` for a vLLM server (default `http://localhost:8000/v1`). A `.env` file is read.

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
- Masking: `--mask_ratio` (default 0.1) is a per-token probability. The mask-10% runners for multiple choice (`run_kl_mask10_gpqa.py`, `run_mmlu_full.py`, `run_mmlu_qwen3.py`, `run_agieval.py`, `run_mmlu_pro.py`) accept `--n_probes` (default 1): `js_*` and `kl_oh_*_m` are means over the probes, and each record holds `predicted_intact`, `predicted_probes` and `agree_rate` for the original trace. A run also stops if the directory holds results with another `n_probes`. Other runners use one probe. This is the implementation of "independently selecting a fraction lambda of trace tokens and masking each selected token": each whitespace token is selected by an independent Bernoulli(lambda) draw, so a probe may select zero tokens (its JS is 0 and its agreement 1 by construction). `run_paper_evaluation.py` records `n_selected` per probe and `n_zero_mask_probes` per item; such probes are not resampled. Output paths of the mask-10% runs do not encode the ratio, so a run stops if the perturbation output directory already holds results recorded with another `mask_ratio` (CoT and direct outputs are reused).

## Sentence ablation

For each dataset (`gpqa`, `mmlu`, `agie`, `mmlupro`, `gsm8k`, `math_t`, `omni`), after its CoT phase:

```
PYTHONPATH=. python additional_experiments/semantic_and_structural/run_sentence_ablation_all.py --dataset mmlu --model <model> --provider vllm --draw 0
PYTHONPATH=. python additional_experiments/semantic_and_structural/run_sentence_ablation_all.py --dataset mmlu --model <model> --provider vllm --draw 1
```

Each run re-measures the unedited trace and four edited versions: `del`, `mask` (token-level masking of the whole trace with probability 0.1), `para` and `neg` (meaning-breaking), using `semantic_edits.py` (`del`, `para` and `neg` share the selected sentences). `para` and `neg` are written by `--editor_model` (default `claude-opus-4-7`) on the Anthropic API, so `ANTHROPIC_API_KEY` is needed whatever model is evaluated; no temperature is sent to the editor or the leakage auditor (provider default), while vLLM generation and measurement calls use temperature 0; `run_config.json` records `editor_temperature: null`. A provider rejection is recorded as an error. A response cut off at 4096 tokens is an error. `--draw` picks an independent random sentence selection; draw 0 writes to `results/abl_sent_<dataset>_<model>/`, draw d to `..._draw<d>/`. Records also hold `n_sentences`, `edit_fraction` and `delete_empties_trace` (copied from `semantic_edits.build_draw`). Delete-emptied draws remain in the paired summaries; the metadata flags describe the edit without excluding its measured JS. The canonical runner and analysis converters retain them in the same way. Records hold the predicted answer and correctness for every condition; open-ended datasets additionally generate an answer per condition (max 100 tokens) and judge it (`--judge_model`).

## Analysis

Assemble the input tables from `results/`:

```
python -m analysis.assemble --models models.json --benchmarks gpqa mmlu --validation-draw 1 \
    --robustness mask10 --subtask-field gpqa=domain mmlu=subject --out tables
```

`models.json` maps each model name to `{"family": "...", "size_b": <billions of parameters>}`. `--robustness` selects R = -JS (higher is more robust): `mask10`, or `para`/`neg`/`del`/`mask` together with a `--robustness-draw` different from `--validation-draw`; independent draws can share selected sentences, and their measured R is retained with an overlap flag. The default reads `agree_rate` from the masking records directly. An optional legacy `--agree-rate agree.csv` override has columns `model, benchmark, question_id, agree_rate`; the multiple-choice mask-10% runners record `agree_rate` per item. `--tables` restricts what is written: `retained_mass` needs only `--models`, `--benchmarks` and `--out`; `table4` and `scale_fits` do not need `--agree-rate`; `predictive_value` and `flagging` cover multiple-choice benchmarks only. Column definitions are in the docstring of `analysis/assemble.py`. `assembly.json` in the output directory counts, per model and benchmark, the items with only error records by `error_kind` (`zero_tail_mass` / `duplicate_token_text` are permanent rejections, other kinds are transient failures, records without `error_kind` count as `unknown`); the same counts are printed on stderr, and `analysis.evaluation_records` writes them as `error_kind_counts` in its `assembly.json`. Its `predictive_value.csv` rows also carry `edit_fraction`, `n_sentences` and `full_edit` (`edit_fraction == 1.0`) so a sensitivity analysis can drop full-edit rows; `predictive_value` ignores these extra columns.

```
python -m analysis.predictive_value --input tables/predictive_value.csv --out out/predictive
python -m analysis.flagging         --input tables/flagging.csv         --out out/flagging
python -m analysis.retained_mass    --input tables/retained_mass.csv    --out out/mass
python -m analysis.table4           --input tables/table4.csv           --out out/table4
python -m analysis.scale_fits       --input tables/scale_fits.csv       --out out/fits
```

Input columns are listed in each module (`REQUIRED_COLUMNS` in `predictive_value.py`, the module docstrings elsewhere); `.parquet` input needs a parquet engine such as `pyarrow`. `scale_fits` fits a curve only for families with at least three sizes. `table4` normalizes over available scales and flags incomplete grids. Its default interval is an unbounded normal approximation with a cluster-robust standard error; interval construction is an explicit implementation choice because the manuscript does not specify it. Optional t and studentized methods are recorded in the output. The scale bootstrap separately uses raw subtask means (at least five valid questions per cell), samples subtasks across the family, and gives each sampled subtask equal weight. The `pooled_equal_weight` fit averages only the benchmarks present at each scale; its fit and the bootstrap rows carry `benchmarks_by_scale` / `n_benchmarks_by_scale` / `composition_varies`, the markdown marks such rows with `(*)`, and a sensitivity fit `pooled_equal_weight_common_scales` uses only scales shared by every benchmark of the family, because uneven composition alone can create curvature. All analysis JSON is strict (nan/inf written as null; `analysis/jsonutil.py`).

## Semantic perturbations (`semantic_edits.py`)

Implements the sentence-level protocol of appendix D.5, used by the sentence ablation runners, as a pure module (LLM access is an injected `llm(prompt) -> str` callable; `make_anthropic_editor(client, model, max_tokens)` wraps an Anthropic client).

- `split_sentences(trace)` splits losslessly (`"".join(segments) == trace`); decimals, `e.g.`/`i.e.`, numbered lists, LaTeX math and newlines do not create spurious boundaries.
- `select_sentences(n, rate=0.10, seed=...)` returns sorted indices. Count = `max(1, floor(rate*n + 0.5))` for `n >= 1` (half-up rounding, not Python's banker's `round`; one sentence is edited for any trace of 1-14 sentences (more than 10% when n < 10), and a one-sentence trace edits all of it), and `[]` for `n == 0`. Each draw records `n_sentences`, `n_selected` and `edit_fraction`; when every sentence is selected the delete variant is an empty trace and is marked `delete_empties_trace: true`. The semantic summary and `analysis.evaluation_records` retain these measured draws and report `n_delete_empties_trace` and `n_full_edit_draws` as descriptive counts. `analysis.evaluation_records` lists `validation_edit_failures` in `assembly.json` always, but exits with code 2 for them only when `--validation-draw` is given.
- `clean_response(text, source=None)` strips a preamble line ("Here is the paraphrased sentence:") only when it is one short line about the edit, text follows it, and the source sentence does not itself begin with the same words; content such as "Here are the two scenarios to consider:\nCase A ..." is kept.
- The LLM editor is not seeded (no temperature and no seed are sent), so regenerated edits are not guaranteed identical; the stored `sentence_pairs` (original, paraphrase, meaning-breaking per selected sentence) are the artefact of record.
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

Each items line: `{question_id, prompt, reasoning, ground_truth, labels (default A-D), followup?, direct_prompt?}`. The `reasoning` field can come from any source model, so one items file run with different `--model` values feeds one model's traces to other checkpoints (cross-checkpoint trace experiment). Chat templates may treat an empty assistant turn differently from a non-empty one; `--placeholder` sets the text used in the `matched_template` assistant turn. A condition whose call fails is stored with an `error` field and no values; resume re-runs items whose record has an error, and refuses a changed `--seed` or `--placeholder` (stored in `run_config.json`).

## Log-probability depth (`--top_logprobs`)

Answer distributions use the top-200 log-probabilities at every answer position, with the residual probability mass assigned uniformly to the unreturned vocabulary (appendix A.5); for multiple choice, a label outside the top-k gets `tail_mass / (vocab_size - number of returned tokens)` before renormalizing over the valid labels. The default is `measures.MC_TOP_LOGPROBS = 200` for multiple-choice runners and `TOP_LOGPROBS = 200` for open-ended runners; every runner accepts `--top_logprobs` to override it, and the requested value is stored as `top_logprobs_requested` in each `run_config.json`.

The serving stack needs a log-probability limit of at least the requested value (for vLLM, start the server with `--max-logprobs 200`). Hosted APIs may cap the number lower; in that case pass a smaller `--top_logprobs`. Full top-k retained mass is `topk_mass` or `1-tail_mass`; `choice_mass_observed` is only the mass of observed valid choices. Smaller top-k overrides and `--judge_model none` are exploratory settings, not the manuscript protocol.

An item whose request, teacher forcing, sentence or step rewrite, or answer judging fails (in the direct, KL and ablation phases also one with no gold answer to teacher-force) is stored with an `error` field and empty metrics and is re-run on resume; no value stands in for a failed call. The KL and ablation phases write nothing for an item whose CoT record has an error (the paraphrase runners store an error record for it). Step duplication and removal edit the raw trace in place, leaving all other characters unchanged. Step removal and last-step ablation also evaluate a one-step trace: removing its only step yields an empty assistant trace under the same follow-up prompt. Single-step and full-deletion flags are descriptive and do not exclude observed measurements. A single-step trace is duplicated for Dup. A blank trace is not measured at all: `paper_protocol.run_item` raises for the whole item (`empty reasoning trace`), so it gets an error record and no structural conditions. Structural `signed_effect` is JS(CoT) - JS(variant) (completeness: JS(CoT) - JS(SM); redundancy: JS(CoT) - JS(Dup)), where JS(CoT) is `-robustness`. In `run_gsm8k.py`, `correct_prob` is 0 for a wrong answer.

`run_js_cot_direct.py` (in `additional_experiments/semantic_and_structural/`) measures the open-ended MATH CoT-versus-direct JS and gold NLL; it builds its top-k distributions with `measures.topk_distribution`, so duplicate token text is the final `duplicate_token_text` rejection. The sentence ablation, `run_js_cot_direct.py` and `run_paraphrase_gpqa.py` read CoT records by question id and stop with an error naming the question when two successful records of one question hold different reasoning (identical duplicates are fine).

Resume granularity: `run_paper_evaluation.py` checks content fingerprints of the supplied manifest and source revision, and the latest record per question before re-evaluating a whole item (all conditions, edits and the audit), not only its failed step. A changed manifest or a legacy run without that fingerprint requires a new output. Output files are appended to, so a question can have an error record followed by a successful one; use the last error-free record. Do not resume into output directories written with a different version of the code.

## Resume, error records and disclosures

- Resume refuses a different `top_logprobs`, `vocab_size` or `dataset_revision` (as it already does for the mask ratio and probe count). A truncated last line left by a hard kill is terminated with a newline on the next start and skipped when reading; an undecodable line written during a run counts as a failure.
- Rows with a data defect (invalid or missing gold, gold outside the label set) are written as retryable error records, so a run exits 1 and appends one error line per resume until the data is fixed. `zero_tail_mass` and `duplicate_token_text` are final (deterministic rejections, not retried); report their counts per `error_kind` next to any result (`assembly.json`).
- An empty CoT generation is a retryable error record. `cot_empty_reasoning` skips apply only to legacy error-free records with an empty trace; delete those lines from the CoT jsonl (or use a new output) and rerun the CoT phase.
- Every KL record carries `n_steps` and `sm_empties_trace`. Traces with fewer than two steps are excluded from the printed SM means (the count is reported) because step removal leaves an empty trace and JS is about 0 by construction; the records stay in the jsonl.
- Pooled confidence-adjusted fit: every item must be observed at every scale of the whole family. A benchmark run at fewer scales is excluded from the `pooled` row and its own row reports `no common items across all family scales`. Each row records `required_scales`, `benchmarks_included`, `benchmarks_excluded` (with reason), `n_items_total`, `n_items_dropped_incomplete` and a `note` when anything was excluded.
- Sentence-edit R (`--robustness para|neg|del`): R is retained for overlapping selections and emptied deletions and flagged (`overlapping_selection`, `delete_empties_trace`). `predictive_value`, `regimes` and `flagging` report the counts and accept `--drop-overlapping` (default off). The default `mask10` R is unaffected.
- B* is labelled `reviewer_requested_probability_extension` in both `predictive_value` (headline comparison) and `regimes` (default baseline B). Table 4 incomplete and constant question counts are mutually exclusive (a single-scale question counts as incomplete only); the config records `min_clusters_normal=2`.

## Disabled command-line paths

These differ from the protocol and exit with a message when run: `run_omnimath.py` (use `run_omnimath_kl.py`), `run_paraphrase_math.py`, `run_paraphrase_omnimath.py`, `run_full_paraphrase_gpqa.py`, `run_kl_paraphrase.py`, `run_kl_dup_para.py`, `run_kl_stepmask_para.py`, `run_kl_duplicate_step.py`, `run_paraphrase.py` (the kl phase of `run_mmlu_full.py` masks MMLU traces), and `--mode rule` / `--mode llm` of `run_paraphrase_gpqa.py`.

## Paper protocol and analysis coverage

`run_paper_evaluation.py` evaluates all supplied original traces, with explicit probe/edit counts and no benchmark subsampling. Each JSONL input item contains `question_id, benchmark, family, model, scale_b, subtask, prompt, direct_prompt, followup, reasoning, ground_truth`; MC items also contain `labels`. The three prompt fields must be the Appendix G prompts used to generate that model's trace. A checkpoint must match the trace source model. The evaluator rejects duplicate items, mixed checkpoint metadata and invalid reference probabilities. A failed auxiliary step, generation, judge, validation edit or leakage audit is stored with an `error` field, keeping the measurements that succeeded; rerunning with the same `--out` and settings re-evaluates only items whose record has an error and appends the new records. `analysis.evaluation_records` and `analysis.paper_diagnostics` REJECT several error-free records of one model/benchmark/question (separate intervention runs); for an item without one they use its last record with necessity and robustness (with empty values for the failed step). Items whose validation edit failed are listed under `validation_edit_failures` in `assembly.json`, get no prediction row, and make the converter exit nonzero; `predictive_value.csv` is written only with `--validation-draw`.

Data defects and final rejections. A row with a data defect (invalid or missing gold, or gold outside the label set) is written as a retryable error record. It makes the run exit 1 and adds one more error line on every resume until the data is fixed; this is by design, so the defect is not silently marked done. To count such rows, read `assembly.json` (`error_kind_counts` from `analysis.evaluation_records`, or the per model and benchmark counts of `analysis.assemble`) and look at the items with only error records per `error_kind`. `zero_tail_mass` and `duplicate_token_text` are final: deterministic rejections that are not retried and not re-sent on resume. A record is stored as final only if every one of its step errors is final; one retryable step error keeps it retryable, and a record whose only step errors are `validation_edits` errors is always retryable (the editor is unseeded, so a rerun draws a different edit). The leakage audit record is `{leakage, category, evidence, explanation, evidence_verified}`: a well-formed verdict whose evidence quotes are not verbatim trace excerpts is kept with `evidence_verified` false and a `note`; unparseable JSON remains a `leakage_audit` step error (single-backslash LaTeX in evidence is recovered before giving up). `run_config.json` of `run_paper_evaluation.py` stores `--items` and `--out` as basenames, so no absolute directory is recorded. Report rejected-measurement counts by condition. Zero reference probability rejects a finite necessity comparison; it does not reject a valid intervention distribution or its JS. The canonical evaluator validates supplied items before calls and refuses resuming against a modified manifest; corrected inputs therefore require a new output.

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

Probe and validation-edit counts are explicit run settings; the manuscript does not specify their counts. Panel D in `analysis.regimes` uses the manuscript baseline B by default; `--baseline B*` selects the reviewer-requested probability-control sensitivity analysis. Its fitting defaults are the prediction settings: question split seed 0 with 20% held out, cubic B-splines with five uniformly spaced knots, C selected from 0.01, 0.03, 0.1, 0.3, 1, 3 and 10 by five question-grouped training folds. The endpoint t test requires explicit degrees of freedom. Confidence-fit spline degrees of freedom and median tie policy are recorded configuration choices.

| Paper component | Computation from observed records |
|---|---|
| MC likelihood gain and perturbation stability | `measures.py`, benchmark runners, `paper_protocol.py`; top-200 uniform completion, same valid-choice support and argmax rule |
| Open-ended likelihood gain and stability | Same gold prefixes, mean token NLL and full-tail JS; zero reference probabilities invalidate necessity comparisons, while intervention JS remains defined; no arbitrary NLL clipping |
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
