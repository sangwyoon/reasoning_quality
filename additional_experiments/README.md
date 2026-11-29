# Additional experiments

Scripts for the experiments added after the initial release. They import modules from the repository root, so run them from the root with `PYTHONPATH=.`, e.g. `PYTHONPATH=. python additional_experiments/benchmarks/run_mmlu_pro.py ...`.

- `benchmarks/`: MMLU-Pro, AGIEval, GSM8K, Omni-MATH (CoT / Direct / mask-10% KL-JS).
- `semantic_and_structural/`: paraphrase, meaning-breaking and deletion interventions, step removal and duplication (completeness, redundancy), sentence ablation, exclusion manifest.
  `run_sentence_ablation_all.py` covers all datasets and `run_sentence_ablation.py` is its GPQA entry point (see the root README).
  Some scripts are disabled on the command line because they differ from the protocol (see the root README).
  `run_js_cot_direct.py` is the open-ended MATH CoT-versus-direct JS / gold-NLL runner. It reports skipped CoT items by reason and exits 1 when a CoT record is missing or only has a retryable error; a final CoT rejection (`zero_tail_mass`, `duplicate_token_text`) is reported and exits 0.
  `make_exclusion_manifest.py --base <dir>` (default `results`) lists questions present in the CoT outputs but without an error-free record in the ablation (draw 0) / KL outputs. Combinations with less than 99% of the dataset's largest CoT coverage are not compared; they are listed under `_skipped_combinations` (dataset, tag, `n_cot`, `max_n_cot`) and printed, and lines that are not JSON records with a `question_id` are counted in `_unreadable_lines` and reported instead of ignored silently. `run_mmlu_pro.py` and `run_omnimath_kl.py` write to `ablation_0524/` unless `--outdir results` is given.
  The scripts that call `measures.reject_off_protocol` at entry are disabled and were not hardened (no worker-failure exit codes or `error_kind` records); only the live runners were.
