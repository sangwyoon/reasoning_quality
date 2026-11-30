# Reader/generator experiment, question sampler and Current-vs-Earlier comparison

Three tools, each with its own tests:

| Tool | Files | Tests |
|---|---|---|
| Reader/generator experiment | `reader_generator.py`, `run_reader_generator.py`, `analysis/reader_generator.py`, `configs/reader_generator_roles.example.json` | `tests/test_reader_generator.py` |
| Question sampler | `sample_questions.py` | `tests/test_question_sampler.py` |
| Current-vs-Earlier comparison | `analysis/earlier_definitions.py`, `analysis/current_vs_earlier.py` | `tests/test_current_vs_earlier.py` |

## 1. Reader/generator experiment (GPQA and MATH)

### Roles

Each family has three checkpoints with the roles `small`, `middle` and `large`. The mapping is
read from a role configuration file passed with `--roles`; there is no built-in mapping.
`configs/reader_generator_roles.example.json` shows the format and is refused by the loader
(it carries `"example": true` and `<...>` placeholders):

```json
{"families": {"FAMILY": {
  "small":  {"model": "CHECKPOINT", "scale_b": 1.0},
  "middle": {"model": "CHECKPOINT", "scale_b": 4.0},
  "large":  {"model": "CHECKPOINT", "scale_b": 12.0}}}}
```

The loader requires exactly the three roles per family, distinct checkpoint names and
`scale_b` increasing from small to large.

### Cells

Every measured (reader, generator) pair is in one family and contains the middle checkpoint:

| Condition | Generator | Readers |
|---|---|---|
| Fixed trace | middle | small, middle, large |
| Fixed reader | small, middle, large | middle |

The middle/middle cell is shared by both conditions.

### Measurement (`run_reader_generator.py`)

Input: a `paper_protocol` item manifest of one generator (its `model` field is the generator
checkpoint; benchmark `gpqa` or `math_t`). `--reader-model` is the checkpoint served by vLLM.
`run_paper_evaluation.py` still refuses traces from another checkpoint; this separate runner
allows it after checking the pair against the role configuration and each item's family and
`scale_b` against the generator's entry.

For each item the reader is scored with `paper_protocol.Evaluator`:

* direct baseline: the reader's own answer distribution for `direct_prompt` (no trace);
* intact: the generator's trace as the assistant turn, followed by `followup`;
* `--n-probes` masked copies of the trace (`trace_masking`, per-token probability
  `--mask-ratio`). The units are the GENERATOR's tokenizer tokens (`--mask-unit token`, default),
  loaded from the generator checkpoint id or `--mask-tokenizer`, never the reader's, so every
  reader of a trace receives the identical masked trace; `--mask-unit word` uses whitespace words.
  The served model is the reader, so `/tokenize` confirms the tokenizer only when the reader is
  the generator. Records and `run_config.json` hold `mask_unit` and `mask_tokenizer`; the analysis
  refuses records that mix units (an absent `mask_unit` is unrecorded, a unit of its own), or tokenizers for one generator. A run is not resumed when the stored unit is not recorded; use a new output directory.

`necessity = direct gold NLL - intact gold NLL`, `robustness = -mean JS(intact, masked)`, as in
`run_paper_evaluation.py`. The masking seed is
`sha256([seed, "reader_generator_mask", benchmark, question_id, sha256(trace), draw])`; the reader
does not enter it, so every reader of a trace receives byte-identical masked traces. Each record
stores `trace_sha256` and `probe_trace_sha256` so the analysis can verify this.

Final-answer generation and judging are not run (scores only). Resume, provenance
(`<out>.provenance/run_config.json`, including the role-file SHA-256) and exit status follow
`run_paper_evaluation.py`.

```bash
python run_reader_generator.py --items middle_gpqa_items.jsonl --reader-model SMALL_CHECKPOINT \
  --roles roles.json --vocab-size VOCAB --seed 0 --n-probes 5 --out rg/small_reads_middle_gpqa.jsonl
```

### Analysis (`python -m analysis.reader_generator`)

```bash
python -m analysis.reader_generator rg/*.jsonl --n-boot 2000 --seed 0 --out rg_report.json
```

Comparisons (per question, middle/middle cell minus the other cell):

| Name | Minuend (reader, generator) | Subtrahend |
|---|---|---|
| `fixed_trace_middle_minus_small_reader` | (middle, middle) | (small, middle) |
| `fixed_trace_middle_minus_large_reader` | (middle, middle) | (large, middle) |
| `fixed_reader_middle_minus_small_generator` | (middle, middle) | (middle, small) |
| `fixed_reader_middle_minus_large_generator` | (middle, middle) | (middle, large) |

* Pairing: questions present in both cells of a (family, benchmark). Fixed-trace pairs must have
  equal `trace_sha256` and `probe_trace_sha256`, otherwise the analysis stops.
* Estimate: mean paired difference per (family, benchmark), averaged with equal weight over the
  benchmarks of a family, then with equal weight over families.
* Interval: percentile 95% interval of a question bootstrap. In each replicate the question IDs
  of each benchmark are resampled with replacement once and shared by all families and
  comparisons; replicates in which some cell gets no paired question are dropped and counted.
* Units: raw necessity and robustness (nats), not the normalized Table 4 values.
* Records with an error or non-finite scores are excluded and counted; duplicate usable records
  and two checkpoints for one family role are refused.

## 2. Question sampler (`sample_questions.py`)

```bash
python sample_questions.py --rows mmlu_rows.jsonl --benchmark mmlu --id-field question_id \
  --subtask-field subject --out mmlu_sample.json
```

Defaults: 100 questions, seed 0, at least 5 questions per included subtask. `--subtask-field`
is required (MMLU `subject`, MMLU-Pro `category`, MATH `type`, Omni-MATH `domain`; a benchmark
without subtasks needs an explicit constant field), and every row needs a nonempty value.

Every draw ranks values by `sha256(json([seed, benchmark, purpose, value]))`:

1. subtasks with fewer than 5 questions are excluded;
2. the remaining subtasks are ranked and the first `floor(100 / 5) = 20` are included (all if fewer);
3. the 5 best-ranked questions of each included subtask are taken;
4. the remaining slots are filled with the best-ranked remaining questions of the included
   subtasks, pooled.

The output lists the selected `(question_id, subtask)` pairs, the included subtasks, the excluded
subtasks (too small / not drawn) and the settings. The result depends only on the set of rows.

## 3. Current-vs-Earlier comparison

### Definitions (`analysis/earlier_definitions.py`)

| Quantity | Current (`measures.py`) | Earlier |
|---|---|---|
| MCQ distribution | top-200 completed over the vocabulary, renormalized over all valid labels; tokens of one label summed | letters A-D (configurable); per letter the largest matching token probability; renormalized over the observed letters only (unobserved = 0); none observed = uniform |
| MCQ NLL | `-log p_gold`, no floor | `-log(max(p_gold, 1e-10))` |
| MCQ JS | over the labels, no floor | over the 4 letters, each probability floored at `1e-10` |
| Open-ended NLL | completed probability of each gold token, averaged | returned probability, else `max(1e-10, 1-mass)/max(1, V-k)` (floored at `1e-30`), averaged |
| Open-ended JS | union of returned tokens plus the residual vocabulary | union of returned tokens only; a missing token gets `max(1e-10, 1-mass)/max(1, V-k)`; nothing outside the union |
| Correctness | judge (`measures.judge_correct`) | lower-cased substring match `gold.strip().lower() in answer.lower()` or a stored judge label |

Converters: `open_ended_record` recomputes Earlier necessity/robustness of an open-ended
`run_paper_evaluation` record from its stored per-position top-k. Multiple-choice records store
only the completed label distribution, so Earlier MCQ scores need the raw returned top-k
(`choice_record(direct_top, intact_top, probe_tops, gold)`).

### Tool (`python -m analysis.current_vs_earlier`)

```bash
python -m analysis.current_vs_earlier --current current.jsonl --earlier earlier.jsonl \
  [--reference reported.jsonl --reference-label manuscript] [--example example.json] --out cmp.json
```

* Records: item level with `model, family, scale_b, benchmark, subtask, question_id, necessity,
  robustness` and the correctness field (`--correct-field`, default `correct_intact`). Pairing on
  (model, benchmark, question_id); family, scale_b, subtask and (when present) `trace_sha256`
  must agree. Unpaired records stop the tool unless `--allow-unpaired` (then counted).
* `coefficients`: per family and record set, `beta2` of the `analysis.inference` mixed model on
  subtask means (`--min-valid`, default 5), for necessity and robustness.
* `difference_target` states what the differences and label agreement compare:
  `current_vs_earlier` without a reference; `reference:<label>` with `--reference`, in which case
  both `current_vs_reference` and `earlier_vs_reference` are reported.
* `--example` (repeatable): NLL under the reference context and JS(reference, perturbed) of one
  example under both definitions. Format: `{"kind": "choice", "labels", "gold", "vocab_size",
  "reference_top_logprobs": [[token, logprob], ...], "perturbed_top_logprobs": [...]}` or
  `{"kind": "open", "gold_token", "vocab_size", "reference": {"distribution": {...}, "mass"},
  "perturbed": {...}}`.
