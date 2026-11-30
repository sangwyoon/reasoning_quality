# Matched-dialogue controls

`run_matched_dialogue.py` scores the gold answer of each question under dialogues that differ
only in the assistant turn, and `analysis/matched_dialogue_fit.py` fits a per-family quadratic in
log model size to the per-question contrasts.

## Conditions

| Condition | Messages |
|---|---|
| `own` | `[user: reasoning request] [assistant: the checkpoint's own trace] [user: follow-up]` |
| `empty` | same, assistant turn = `--placeholder` (default `""`) |
| `neutral` | same, assistant turn = a Wikipedia passage with the trace's whitespace-word count |
| `direct` | `[user: direct prompt]` |
| `filler`, `shuffled` | optional (`--extra_conditions filler shuffled`): the `controls.py` baselines |

The reasoning request, follow-up and direct prompt are the item's `prompt`, `followup` and
`direct_prompt`, which `prepare_paper_items.py` builds from the source runner's `COT_TEMPLATE`,
`ANSWER_FOLLOWUP` and `DIRECT_TEMPLATE` (GPQA: `run_gpqa.py` / `run_kl_mask10_gpqa.py`;
MATH: `run_math_test.py` / `run_math_qwen3.py`).

Word count is `len(text.split())`, the same count `controls.py` uses for filler and shuffled text.

## Gold-answer log-likelihood

* Multiple choice (item has `labels`, e.g. GPQA): one single-token chat call at temperature 0;
  `logp_gold` is the log of the gold label's probability renormalized over the valid labels
  (`run_protocol_controls.query_condition`).
* Open-ended (no `labels`, e.g. MATH): `llm_client.teacher_force_gold` appends the gold answer's
  token ids to the rendered prompt ids and scores each position on `/v1/completions`
  (vLLM provider required). `logp_gold` is the mean over gold tokens of the log completed-token
  probability (`measures.completed_token_prob`; the negative of the runners' `kl_oh_*` values);
  `logp_gold_sum` is the sum. A zero gold-token probability is a recorded rejection, not floored.

Contrasts per item (null when either side failed): `own_minus_direct`, `own_minus_empty`,
`own_minus_neutral`, `empty_minus_direct`, and `own_minus_filler` / `own_minus_shuffled` when
requested.

## 1. Items

Build one items file per checkpoint and benchmark from that checkpoint's CoT output with
`prepare_paper_items.py` (see its docstring):

```bash
python prepare_paper_items.py --benchmark gpqa --source-runner run_kl_mask10_gpqa \
  --benchmark-rows data/gpqa.jsonl --cot results/<ckpt>/gpqa_cot.jsonl \
  --cot-config results/<ckpt>/run_config.json --subtasks gpqa_subtasks.json \
  --model <checkpoint> --family <family> --scale-b <billions> \
  --out items/<ckpt>/gpqa.jsonl --report items/<ckpt>/gpqa.report.json

python prepare_paper_items.py --benchmark math_t --source-runner run_math_test \
  --benchmark-rows data/math_test.jsonl --cot results/<ckpt>/math_cot.jsonl \
  --cot-config results/<ckpt>/run_config.json --subtasks math_subtasks.json \
  --model <checkpoint> --family <family> --scale-b <billions> \
  --out items/<ckpt>/math.jsonl --report items/<ckpt>/math.report.json
```

The runner requires each item's `model` to equal `--model` (the trace is the scored
checkpoint's own) and the fields `question_id, benchmark, model, family, scale_b, subtask,
prompt, direct_prompt, followup, reasoning, ground_truth`.

## 2. Wikipedia corpus

`--wiki_corpus` is a local JSONL file, one passage per line:

```json
{"id": "12", "title": "Anarchism", "text": "Anarchism is a political philosophy ..."}
```

`id` must be a unique nonempty string, `title` a string, `text` a nonempty string. One way to
build it from a Wikipedia XML dump with [WikiExtractor](https://github.com/attardi/wikiextractor),
whose `--json` output already has `id`, `title` and `text`:

```bash
python -m wikiextractor.WikiExtractor enwiki-YYYYMMDD-pages-articles.xml.bz2 --json -o extracted
cat extracted/*/wiki_* \
  | python -c 'import sys, json
for line in sys.stdin:
    r = json.loads(line)
    if len(r["text"].split()) >= 300:
        print(json.dumps({"id": r["id"], "title": r["title"], "text": r["text"]}, ensure_ascii=False))' \
  > wiki_corpus.jsonl
```

Keep the dump file name and date alongside the corpus. The run records the corpus file's
SHA-256 (`wiki_corpus_sha256` in `run_config.json` and in each record's `neutral_passage`),
so the exact file must be kept to reproduce a run. Every passage is read into memory and
hashed once per question, so a sample of the dump (for example 10k to 100k articles) keeps
runs fast. The runner stops before any model call if some trace is longer than every passage.

Selection (`wiki_passages.select_passage`): every passage gets the key
`sha256(f"{seed}\x1f{question_id}\x1f{passage_id}")`; among passages with at least `n` words
(`n` = trace word count) the smallest key wins, and its first `n` words are joined by single
spaces. The key uses only the seed, question id and passage id, so the passage does not depend on
the question text, and a question keeps the same passage across checkpoints whenever that
passage is long enough for the trace. Each record stores `passage_id`, `title`, `n_words`,
`text_sha256` and `corpus_sha256`.

## 3. Run

```bash
python run_matched_dialogue.py --items items/<ckpt>/gpqa.jsonl --model <checkpoint> \
  --wiki_corpus wiki_corpus.jsonl --out out/<ckpt>/gpqa_matched.jsonl --seed 42
python run_matched_dialogue.py --items items/<ckpt>/math.jsonl --model <checkpoint> \
  --wiki_corpus wiki_corpus.jsonl --out out/<ckpt>/math_matched.jsonl --seed 42
```

| Option | Default | Meaning |
|---|---|---|
| `--seed` | 42 | passage selection and filler/shuffled seed |
| `--placeholder` | `""` | assistant text of `empty` |
| `--top_logprobs` | 200 | top-k requested per scored position |
| `--extra_conditions` | none | `filler`, `shuffled` |
| `--thinking_model` | off | open-ended teacher forcing with thinking off for Qwen3 / Ministral Reasoning |
| `--vocab_size` | resolved per family | vocabulary size for the completed distribution |

Resume appends only items without a completed record and refuses changed model, provider,
vocabulary size, items, seed, placeholder, top-k, corpus hash, condition list or thinking flag.

## 4. Fit

```bash
python -m analysis.matched_dialogue_fit --records out/*/*_matched.jsonl --out out/fit
```

For each contrast, family and benchmark set (`pooled`, and each benchmark alone) the fit uses
`analysis.inference.subtask_means` and `analysis.inference.mixed_fit` unchanged:

* cells: mean contrast per (family, benchmark, subtask, scale) with at least `--min-valid`
  (default 5) questions;
* model: `value ~ s + s2`, `s = ln(scale_b)`, statsmodels MixedLM, REML, L-BFGS;
* random effects: benchmark and subtask variance components when more than one benchmark is
  present, otherwise a random intercept per subtask; subtask-only fallback;
* reported: `beta2` (coefficient on `s2`), `se_beta2` and the two-sided Wald p-value
  (normal reference; t on the residual df when only one subtask remains).

A row is `not_estimable`, with its reason and no coefficient, when fewer than `--min-scales`
(default 3) scales have cells or when every mixed-model specification fails. With exactly three
scales the fit is reported with `scale_saturated: true`: the quadratic passes through three scale
levels and leaves no lack-of-fit degrees of freedom across scales. `--min-scales 4` marks those
families `not_estimable` instead.

Outputs: `matched_dialogue_fit.json` (model description, settings, rows) and
`matched_dialogue_fit.csv`.
