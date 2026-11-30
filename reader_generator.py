"""Reader/generator measurement: a reader checkpoint scores another checkpoint's trace.

Within each family three checkpoints have the roles ``small``, ``middle`` and ``large``,
given by a role configuration file (see ``configs/reader_generator_roles.example.json``;
there is no built-in mapping). Every evaluated (reader, generator) pair contains the middle
checkpoint: with the middle generator fixed, the readers are small, middle and large; with the
middle reader fixed, the generators are small, middle and large.

For one item (``paper_protocol`` schema; ``model`` is the generator) the reader is measured on

* its own direct baseline (``direct_prompt``, no trace),
* the generator's intact trace,
* ``n_probes`` masked copies of that trace.

Necessity is direct gold NLL minus intact gold NLL and robustness is minus the mean JS
divergence between the intact and masked answer distributions, both computed with
``paper_protocol.Evaluator`` (the same scoring as ``run_paper_evaluation``). The masking seed is a
hash of (seed, benchmark, question_id, trace SHA-256, draw) and the masking units are the
GENERATOR's tokenizer tokens (``mask_spec``, built from the generator checkpoint; whitespace words
with ``--mask-unit word``); the reader is not an input, so all readers of one trace receive
byte-identical masked traces.

Only scores are measured here: final-answer generation and judging are not run
(``generate=False``); for multiple choice the predicted label is the argmax of the distribution.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import measures
import trace_masking
from paper_protocol import Evaluator

ROLES = ('small', 'middle', 'large')
MIDDLE = 'middle'
BENCHMARKS = ('gpqa', 'math_t')
MASK_PURPOSE = 'reader_generator_mask'


@dataclass(frozen=True)
class RoleMap:
    """Checkpoint roles per family: ``families[family][role] = (model, scale_b)``."""
    families: Mapping[str, Mapping[str, tuple[str, float]]]

    def role_of(self, model: str) -> tuple[str, str]:
        for family, roles in self.families.items():
            for role, (name, _) in roles.items():
                if name == model:
                    return family, role
        raise ValueError(f'checkpoint {model!r} is not listed in the role configuration')

    def scale_of(self, model: str) -> float:
        family, role = self.role_of(model)
        return self.families[family][role][1]

    def pair(self, reader: str, generator: str) -> tuple[str, str, str]:
        """(family, reader_role, generator_role); the pair must share a family and contain middle."""
        reader_family, reader_role = self.role_of(reader)
        generator_family, generator_role = self.role_of(generator)
        if reader_family != generator_family:
            raise ValueError('reader and generator must belong to the same family')
        if MIDDLE not in (reader_role, generator_role):
            raise ValueError('every reader/generator pair must contain the middle checkpoint')
        return reader_family, reader_role, generator_role


def _is_placeholder(value: Any) -> bool:
    text = str(value)
    return '<' in text or '>' in text or 'placeholder' in text.lower()


def parse_roles(data: Mapping[str, Any]) -> RoleMap:
    if not isinstance(data, Mapping):
        raise ValueError('role configuration must be a JSON object')
    if data.get('example'):
        raise ValueError('role configuration is the example file; supply a real mapping')
    families = data.get('families')
    if not isinstance(families, Mapping) or not families:
        raise ValueError('role configuration needs a nonempty "families" object')
    parsed, seen = {}, set()
    for family, roles in families.items():
        if _is_placeholder(family):
            raise ValueError(f'placeholder family name {family!r}')
        if not isinstance(roles, Mapping) or set(roles) != set(ROLES):
            raise ValueError(f'family {family!r} must list exactly small, middle and large')
        entries = {}
        for role in ROLES:
            entry = roles[role]
            if not isinstance(entry, Mapping) or set(entry) != {'model', 'scale_b'}:
                raise ValueError(f'{family}/{role} needs exactly "model" and "scale_b"')
            model, scale = entry['model'], entry['scale_b']
            if _is_placeholder(model) or _is_placeholder(scale):
                raise ValueError(f'{family}/{role} still holds a placeholder')
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f'{family}/{role} model must be a nonempty string')
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not scale > 0:
                raise ValueError(f'{family}/{role} scale_b must be a positive number')
            if model in seen:
                raise ValueError(f'checkpoint {model!r} is listed twice')
            seen.add(model)
            entries[role] = (model, float(scale))
        scales = [entries[role][1] for role in ROLES]
        if not scales[0] < scales[1] < scales[2]:
            raise ValueError(f'family {family!r}: scale_b must increase from small to middle to large')
        parsed[str(family)] = entries
    return RoleMap(parsed)


def load_roles(path: Any) -> RoleMap:
    return parse_roles(json.loads(Path(path).read_text(encoding='utf-8')))


def roles_sha256(path: Any) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mask_seed(seed: int, benchmark: str, question_id: str, trace: str, draw: int) -> int:
    """Masking seed from the question and the trace only (never the reader)."""
    payload = json.dumps([seed, MASK_PURPOSE, str(benchmark), str(question_id),
                          measures.prompt_sha256(trace), draw], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], 'big')


def measure_reader_item(item: Mapping[str, Any], evaluator: Evaluator, *, seed: int,
                        n_probes: int, mask_ratio: float,
                        mask_spec: trace_masking.MaskSpec | None = None) -> dict:
    """Direct, intact and masked-trace measurements of ``evaluator``'s model on ``item``'s trace.

    ``mask_spec`` must be built from the generator's tokenizer, never the reader's."""
    mask_spec = trace_masking.require_spec(mask_spec)
    if n_probes < 1:
        raise ValueError('n_probes >= 1 required')
    trace = item['reasoning']
    if not trace.strip():
        raise ValueError('empty reasoning trace')
    direct = evaluator.measure(item, direct=True, generate=False)
    intact = evaluator.measure(item, generate=False)
    probes = []
    for draw in range(n_probes):
        probe_seed = mask_seed(seed, item['benchmark'], item['question_id'], trace, draw)
        masked, selected, total = mask_spec.mask(trace, mask_ratio, random.Random(probe_seed))
        value = evaluator.measure(item, masked, generate=False, require_positive_gold=False)
        probes.append({'seed': probe_seed, 'n_selected': selected, 'n_units': total, 'trace': masked,
                       'measurement': value, 'js': evaluator.divergence(intact, value)})
    return {
        'question_id': item['question_id'], 'benchmark': item['benchmark'],
        'subtask': item.get('subtask'), 'ground_truth': item['ground_truth'],
        'trace_sha256': measures.prompt_sha256(trace),
        'prompt_sha256': measures.prompt_sha256(item['prompt']),
        'probe_trace_sha256': [measures.prompt_sha256(p['trace']) for p in probes],
        'mask_ratio': mask_ratio, **mask_spec.record_fields(), 'vocab_size': evaluator.vocab_size,
        'direct': direct, 'intact': intact, 'probes': probes,
        'n_zero_mask_probes': sum(p['n_selected'] == 0 for p in probes),
        'necessity': direct['gold_nll'] - intact['gold_nll'],
        'robustness': -sum(p['js'] for p in probes) / n_probes,
    }
