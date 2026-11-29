"""Evaluate existing traces under the paper protocol; all input items are processed.

Rerunning with the same --out and settings evaluates only the items whose last
record has an error and appends their new records.

No benchmark subsampling. The paper uses one 10% masking probe and one
validation edit per MCQ trace (--n-probes 1 --n-validation-edits 1).
Items follow paper_protocol.py's schema.
"""
import argparse
import json
import math
from pathlib import Path

import measures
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
    if any(not str(item[key]).strip() for key in required if key != 'scale_b'):
        raise ValueError('item metadata, prompts, trace and gold answer must be nonempty')
    _validate_labels(item)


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
    p.add_argument('--judge-model', default=measures.DEFAULT_JUDGE_MODEL)
    p.add_argument('--editor-model', default='claude-opus-4-7')
    p.add_argument('--audit-leakage', action='store_true')
    a = p.parse_args(argv)
    if a.n_probes < 1 or a.n_validation_edits < 0 or a.vocab_size < 1:
        p.error('positive vocabulary size/probe count and nonnegative edit count required')
    # Validate the entire supplied manifest before any paid inference calls.
    items = [json.loads(line) for line in Path(a.items).read_text().splitlines() if line.strip()]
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
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    config_dir = out.parent / (out.name + '.provenance')
    if out.exists() != (config_dir / 'run_config.json').exists():
        p.error('output and provenance must both exist (resume) or both be absent')
    resuming, completed = out.exists(), set()
    if resuming:
        stored = json.loads((config_dir / 'run_config.json').read_text())
        changed = [k for k, v in vars(a).items() if k != 'out' and stored.get(k) != v]
        if changed:
            p.error(f'resuming with settings that differ from the stored run: {changed}')
        completed = {(str(r['benchmark']), str(r['question_id']))
                     for r in map(json.loads, filter(str.strip, out.read_text().splitlines()))
                     if measures.is_completed_record(r)}
    check_reasoning_support(a.model, 'vllm', generates_trace=False)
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
        config_path = measures.write_run_config(config_dir, **vars(a), top_logprobs=200,
            reasoning_protocol=reasoning_protocol(a.model),answer_thinking=False,
            masking_unit='whitespace', editor_temperature=None,
            agreement_definition='exact stripped final-answer equality').relative_to(out.parent)
    failed = 0
    with out.open('a') as sink:
        for item in items:
            if (str(item['benchmark']), str(item['question_id'])) in completed:
                continue
            try:
                result = run_item(item, evaluator, seed=a.seed, n_probes=a.n_probes,
                    mask_ratio=a.mask_ratio, editor=editor, n_validation_edits=a.n_validation_edits, audit=audit)
                steps = result['step_errors']
                if steps:
                    failed += 1
                error = '; '.join(f'{k}: {v}' for k, v in steps.items()) or None
                kinds = [result.get('step_error_kinds', {}).get(step) for step in steps]
                # Final only if every step error is final; one retryable error keeps the record retryable.
                error_kind = next((k for k in kinds if k not in measures.FINAL_ERROR_KINDS),
                                  kinds[0] if kinds else None)
                result.update(model=a.model, error=error, error_kind=error_kind,
                              run_config=str(config_path))
            except Exception as exc:
                failed += 1
                result = {key: item[key] for key in ('question_id', 'model', 'family', 'benchmark', 'scale_b')}
                result.update(error=measures.describe_exception(exc),
                              error_kind=measures.error_kind(exc), run_config=str(config_path))
            sink.write(json.dumps(result, ensure_ascii=False) + '\n'); sink.flush()
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
