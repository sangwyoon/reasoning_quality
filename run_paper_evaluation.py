"""Evaluate existing traces under the paper protocol; all input items are processed.

Rerunning with the same --out and settings evaluates only the items without an
error-free or final-rejection record and appends their new records. The exit status
is 1 when a retryable error record is written, or when final rejections exceed
--max_final_rejection_rate of the items processed.

No benchmark subsampling. Probe and validation-edit counts are explicit run
settings; the manuscript does not specify their counts.
Items follow paper_protocol.py's schema.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import measures
import trace_masking
from llm_client import create_client, check_reasoning_support, reasoning_protocol
from paper_protocol import Evaluator, run_item


MULTIPLE_CHOICE_BENCHMARKS = ('gpqa', 'mmlu', 'agie', 'mmlupro')


def _validate_labels(item):
    """Multiple-choice items need distinct labels containing the gold answer; open-ended none."""
    benchmark = str(item['benchmark'])
    labels = item.get('labels')
    if benchmark not in MULTIPLE_CHOICE_BENCHMARKS:
        if 'labels' in item:
            raise ValueError(f'open-ended benchmark {benchmark!r} must not carry labels')
        return
    if (not isinstance(labels, list) or not labels
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError('multiple-choice item needs a nonempty list of distinct labels')
    if item['ground_truth'] not in labels:
        raise ValueError('ground_truth must be one of the labels')


def validate_item(item, model):
    required = ('question_id', 'benchmark', 'family', 'model', 'scale_b', 'subtask',
                'prompt', 'direct_prompt', 'followup', 'reasoning', 'ground_truth')
    missing = [key for key in required if key not in item]
    if missing:
        raise ValueError(f'item missing {missing}')
    if item['model'] != model:
        raise ValueError('trace source model must match the evaluated checkpoint')
    if not math.isfinite(float(item['scale_b'])) or float(item['scale_b']) <= 0:
        raise ValueError('scale_b must be positive and finite')
    if any(item[key] is None or not str(item[key]).strip() for key in required if key != 'scale_b'):
        raise ValueError('item metadata, prompts, trace and gold answer must be nonempty')
    if any(not isinstance(item[key], str) for key in
           ('prompt', 'direct_prompt', 'followup', 'reasoning', 'ground_truth')):
        raise ValueError('prompts, trace and gold answer must be strings')
    _validate_labels(item)


def stored_settings(args):
    """Settings as written to run_config.json: path arguments as basenames, so the file records
    no absolute (home) directory; resume compares this same form."""
    settings = {k: (Path(v).name if k in ('items', 'out') else v) for k, v in vars(args).items()
                if k != 'max_final_rejection_rate'}  # a reporting threshold, not a measurement setting
    # --mask-tokenizer is stored as its source; 'mask_tokenizer' holds the loaded tokenizer's identity
    settings['mask_tokenizer_source'] = trace_masking.stored_tokenizer_argument(settings.pop('mask_tokenizer', None))
    return settings


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--items', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--vocab-size', required=True, type=int)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--n-probes', required=True, type=int)
    p.add_argument('--n-validation-edits', required=True, type=int)
    p.add_argument('--mask-ratio', type=float, default=0.1, choices=[.05,.1,.2,.3])
    trace_masking.add_mask_arguments(p)
    p.add_argument('--judge-model', default=measures.DEFAULT_JUDGE_MODEL)
    p.add_argument('--editor-model', default='claude-opus-4-7')
    p.add_argument('--audit-leakage', action='store_true')
    measures.add_final_rejection_argument(p)
    a = p.parse_args(argv)
    measures.set_max_final_rejection_rate(a.max_final_rejection_rate)
    if a.n_probes < 1 or a.n_validation_edits < 0 or a.vocab_size < 1:
        p.error('positive vocabulary size/probe count and nonnegative edit count required')
    # Validate the entire supplied manifest before any paid inference calls.
    # Split on "\n" only: str.splitlines() also splits on U+2028/U+2029/U+0085 inside JSON strings.
    items = [json.loads(line) for line in Path(a.items).read_text(encoding="utf-8").split("\n") if line.strip()]
    if not items:
        p.error('input contains no items')
    seen = set()
    metadata = set()
    for item in items:
        validate_item(item, a.model)
        key = (str(item['benchmark']), str(item['question_id']))
        if key in seen:
            p.error(f'duplicate item {key}')
        seen.add(key)
        metadata.add((item['family'], float(item['scale_b'])))
    if len(metadata) != 1:
        p.error('one checkpoint must have one family and parameter count')
    manifest_sha256 = hashlib.sha256(json.dumps(
        items, sort_keys=True, ensure_ascii=False, allow_nan=False,
        separators=(',', ':')).encode('utf-8')).hexdigest()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    config_dir = out.parent / (out.name + '.provenance')
    if out.exists() != (config_dir / 'run_config.json').exists():
        p.error('output and provenance must both exist (resume) or both be absent')
    resuming, completed = out.exists(), set()
    if resuming:
        stored = json.loads((config_dir / 'run_config.json').read_text())
        if measures.mask_unit_of(stored) == measures.UNRECORDED_MASK_UNIT:
            p.error('masking unit of the stored run is not recorded; use a new output directory')
        changed = [k for k, v in stored_settings(a).items() if k != 'out' and stored.get(k) != v]
        if changed:
            p.error(f'resuming with settings that differ from the stored run: {changed}')
        if stored.get('manifest_sha256') != manifest_sha256:
            p.error('input manifest changed or stored manifest fingerprint is absent; use a new output')
        if stored.get('source_sha256') != measures.source_identity()['source_sha256']:
            p.error('source revision changed or stored source fingerprint is absent; use a new output')
        for r in measures.read_jsonl(out):
            key = (str(r['benchmark']), str(r['question_id']))
            if key not in seen or r.get('model') != a.model:
                p.error('output contains records outside this checkpoint/input manifest')
            # Any earlier clean (or final) record completes the key, as in the other runners:
            # a rerun after a success would store a second success, which analysis rejects.
            if measures.is_completed_record(r):
                completed.add(key)
    check_reasoning_support(a.model, 'vllm', generates_trace=False)
    mask_spec = trace_masking.build_mask_spec(a.mask_unit, model=a.model, provider='vllm',
                                              tokenizer_source=a.mask_tokenizer)
    if resuming and (measures.mask_unit_of(stored) != mask_spec.unit or
                     measures.mask_tokenizer_key(stored.get('mask_tokenizer')) !=
                     measures.mask_tokenizer_key(mask_spec.config()['mask_tokenizer'])):
        p.error('resuming with another masking unit or tokenizer than the stored run')
    editor = audit = None
    if a.n_validation_edits or a.audit_leakage:
        from anthropic import Anthropic
        from semantic_edits import make_anthropic_editor
        editor = make_anthropic_editor(Anthropic(), a.editor_model, max_tokens=4096)
        audit = editor if a.audit_leakage else None
    evaluator = Evaluator(create_client('vllm'), a.model, a.vocab_size,
                          measures.openai_judge(a.judge_model))
    if resuming:
        config_path = (config_dir / 'run_config.json').relative_to(out.parent)
    else:
        config_path = measures.write_run_config(config_dir, **stored_settings(a), top_logprobs=200,
            manifest_sha256=manifest_sha256,
            reasoning_protocol=reasoning_protocol(a.model),answer_thinking=False,
            mask_tokenizer=mask_spec.config()['mask_tokenizer'], editor_temperature=None,
            agreement_definition='exact stripped final-answer equality').relative_to(out.parent)
    measures.track_output(out)  # terminates a truncated last line before anything is appended
    with out.open('a') as sink:
        for item in items:
            if (str(item['benchmark']), str(item['question_id'])) in completed:
                continue
            try:
                result = run_item(item, evaluator, seed=a.seed, n_probes=a.n_probes, mask_spec=mask_spec,
                    mask_ratio=a.mask_ratio, editor=editor, n_validation_edits=a.n_validation_edits, audit=audit)
                steps = result['step_errors']
                error = '; '.join(f'{k}: {v}' for k, v in steps.items()) or None
                # The semantic editor is unseeded: a rerun draws different edits, so a
                # validation_edits error is never final, whatever its kind or the other steps'.
                kinds = [None if step == 'validation_edits' else result.get('step_error_kinds', {}).get(step)
                         for step in steps]
                # Final only if every step error is final; one retryable error keeps the record retryable.
                error_kind = next((k for k in kinds if k not in measures.FINAL_ERROR_KINDS),
                                  kinds[0] if kinds else None)
                result.update(model=a.model, error=error, error_kind=error_kind,
                              run_config=str(config_path))
            except Exception as exc:
                result = {key: item[key] for key in ('question_id', 'model', 'family', 'benchmark', 'scale_b')}
                result.update(error=measures.describe_exception(exc),
                              error_kind=measures.error_kind(exc), run_config=str(config_path))
            sink.write(measures.dumps_record(result) + '\n'); sink.flush()
    try:
        measures.exit_on_failures([])
    except SystemExit as exc:
        return exc.code
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
