"""Score one generator's traces with one reader checkpoint (GPQA and MATH).

The items are a ``paper_protocol`` manifest whose ``model`` is the checkpoint that generated
the traces. ``--reader-model`` is the checkpoint served by vLLM; it may differ from the
generator, which ``run_paper_evaluation.py`` refuses. ``--roles`` is a required role
configuration (small/middle/large per family; see ``reader_generator.load_roles``). The pair
must share a family and contain that family's middle checkpoint, and every item's family and
``scale_b`` must match the generator's entry.

Rerunning with the same --out and settings measures only the items without an error-free or
final-rejection record. The exit status is 1 when a retryable error record is written, or when
final rejections exceed --max_final_rejection_rate of the items processed.

Example::

    python run_reader_generator.py --items middle_math_items.jsonl --reader-model SMALL_CHECKPOINT \
      --roles roles.json --vocab-size 151936 --seed 0 --n-probes 5 --out out/small_reads_middle.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import measures
import trace_masking
from llm_client import check_reasoning_support, create_client, reasoning_protocol
from paper_protocol import Evaluator
from reader_generator import BENCHMARKS, load_roles, measure_reader_item, roles_sha256
from run_paper_evaluation import validate_item

MASK_RATIOS = (.05, .1, .2, .3)


def _stored_settings(args) -> dict:
    settings = {k: (Path(v).name if k in ('items', 'out', 'roles') else v) for k, v in vars(args).items()
                if k != 'max_final_rejection_rate'}
    # --mask-tokenizer is stored as its source; 'mask_tokenizer' holds the loaded tokenizer's identity
    settings['mask_tokenizer_source'] = trace_masking.stored_tokenizer_argument(settings.pop('mask_tokenizer', None))
    return settings


def _load_items(path: str, parser) -> list[dict]:
    lines = Path(path).read_text(encoding='utf-8').split('\n')
    items = [json.loads(line) for line in lines if line.strip()]
    if not items:
        parser.error('input contains no items')
    return items


def _validate(items, roles, reader, parser) -> dict:
    generators = {str(i.get('model')) for i in items}
    if len(generators) != 1:
        parser.error('all items must come from one generator checkpoint')
    generator = generators.pop()
    try:
        family, reader_role, generator_role = roles.pair(reader, generator)
    except ValueError as exc:
        parser.error(str(exc))
    seen = set()
    for item in items:
        try:
            validate_item(item, generator)
        except ValueError as exc:
            parser.error(f"item {item.get('question_id')!r}: {exc}")
        if item['benchmark'] not in BENCHMARKS:
            parser.error(f"benchmark {item['benchmark']!r} is not one of {BENCHMARKS}")
        if item['family'] != family:
            parser.error(f"item family {item['family']!r} differs from the configured family {family!r}")
        if float(item['scale_b']) != roles.scale_of(generator):
            parser.error('item scale_b differs from the configured generator scale')
        key = (str(item['benchmark']), str(item['question_id']))
        if key in seen:
            parser.error(f'duplicate item {key}')
        seen.add(key)
    return {'family': family, 'reader_model': reader, 'reader_role': reader_role,
            'reader_scale_b': roles.scale_of(reader), 'generator_model': generator,
            'generator_role': generator_role, 'generator_scale_b': roles.scale_of(generator)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--items', required=True)
    p.add_argument('--reader-model', required=True)
    p.add_argument('--roles', required=True, help='role configuration JSON (no default)')
    p.add_argument('--vocab-size', required=True, type=int, help="the reader's vocabulary size")
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--n-probes', required=True, type=int)
    p.add_argument('--mask-ratio', type=float, default=0.1, choices=MASK_RATIOS)
    trace_masking.add_mask_arguments(p)
    p.add_argument('--out', required=True)
    measures.add_final_rejection_argument(p)
    a = p.parse_args(argv)
    measures.set_max_final_rejection_rate(a.max_final_rejection_rate)
    if a.n_probes < 1 or a.vocab_size < 1:
        p.error('positive vocabulary size and probe count required')
    try:
        roles = load_roles(a.roles)
    except (OSError, ValueError) as exc:
        p.error(f'role configuration: {exc}')
    items = _load_items(a.items, p)
    pair = _validate(items, roles, a.reader_model, p)
    manifest_sha256 = hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    # Every reader of a generator masks with the GENERATOR's tokenizer, so all readers get
    # byte-identical masked traces. The server holds the reader; its /tokenize confirms the
    # tokenizer only when the reader is the generator.
    generator = pair['generator_model']
    try:
        mask_spec = trace_masking.build_mask_spec(
            a.mask_unit, model=generator, provider='vllm', tokenizer_source=a.mask_tokenizer,
            server_check=generator == a.reader_model)
    except (trace_masking.MaskTokenizerError, ValueError) as exc:
        p.error(f'masking tokenizer of generator {generator!r}: {exc}')
    settings = dict(_stored_settings(a), manifest_sha256=manifest_sha256,
                    roles_sha256=roles_sha256(a.roles), **pair,
                    mask_tokenizer=mask_spec.config()['mask_tokenizer'])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config_dir = out.parent / (out.name + '.provenance')
    config_file = config_dir / 'run_config.json'
    if out.exists() != config_file.exists():
        p.error('output and provenance must both exist (resume) or both be absent')
    completed = set()
    if out.exists():
        stored = json.loads(config_file.read_text())
        if measures.mask_unit_of(stored) == measures.UNRECORDED_MASK_UNIT:
            p.error('masking unit of the stored run is not recorded; use a new output directory')
        changed = [k for k, v in settings.items() if k != 'out' and stored.get(k) != v]
        if changed:
            p.error(f'resuming with settings that differ from the stored run: {changed}')
        if stored.get('source_sha256') != measures.source_identity()['source_sha256']:
            p.error('source revision changed or stored source fingerprint is absent; use a new output')
        for r in measures.read_jsonl(out):
            if r.get('reader_model') != a.reader_model:
                p.error('output contains records of another reader')
            if measures.is_completed_record(r):
                completed.add((str(r['benchmark']), str(r['question_id'])))
    check_reasoning_support(a.reader_model, 'vllm', generates_trace=False)
    evaluator = Evaluator(create_client('vllm'), a.reader_model, a.vocab_size)
    if out.exists():
        config_path = config_file.relative_to(out.parent)
    else:
        config_path = measures.write_run_config(config_dir, **settings, top_logprobs=200,
            reasoning_protocol=reasoning_protocol(a.reader_model), answer_thinking=False,
            mask_seed='sha256(seed, benchmark, question_id, trace_sha256, draw)',
            final_answer_generation=False).relative_to(out.parent)
    measures.track_output(out)
    with out.open('a') as sink:
        for item in items:
            key = (str(item['benchmark']), str(item['question_id']))
            if key in completed:
                continue
            base = {'question_id': item['question_id'], 'benchmark': item['benchmark'],
                    'subtask': item['subtask'], **pair}
            try:
                result = measure_reader_item(item, evaluator, seed=a.seed, n_probes=a.n_probes,
                                             mask_ratio=a.mask_ratio, mask_spec=mask_spec)
                result = {**base, **result, 'error': None, 'error_kind': None}
            except Exception as exc:
                result = {**base, 'error': measures.describe_exception(exc),
                          'error_kind': measures.error_kind(exc)}
            result['run_config'] = str(config_path)
            sink.write(measures.dumps_record(result) + '\n')
            sink.flush()
    try:
        measures.exit_on_failures([])
    except SystemExit as exc:
        return exc.code
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
