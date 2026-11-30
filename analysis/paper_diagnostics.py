"""Recompute manuscript diagnostics from run_paper_evaluation JSONL records.

No benchmark items are sampled or imported. Unspecified analysis choices are
explicit: median ties require a policy; semantic intervals require an explicit
method, seed and replicate count. Descriptive means weight each model/item once
after averaging its available probes or matched semantic draws.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import measures
from analysis.table4 import normalize
from analysis.jsonutil import dumps_strict, read_jsonl_counted

KEY = ('model', 'benchmark', 'question_id')
CONDITIONS = ('paraphrase', 'meaning_breaking', 'delete')


UNKNOWN_ERROR_KIND = 'unknown'


def error_kind_of(record):
    """``error_kind`` of a record; legacy records without one count as ``unknown``."""
    return record.get('error_kind') or UNKNOWN_ERROR_KIND


def error_kind_counts(failures):
    """{model: {benchmark: {error_kind: n_items}}} for error-only items (``valid_records`` failures)."""
    counts = {}
    for failure in failures:
        kinds = counts.setdefault(str(failure.get('model')), {}).setdefault(
            str(failure.get('benchmark')), {})
        kind = error_kind_of(failure)
        kinds[kind] = kinds.get(kind, 0) + 1
    return counts


def valid_records(records):
    """Per model/benchmark/question, keep the single error-free record, else the last
    record whose necessity and robustness were measured; report the rest as failures.

    Two error-free records for one model/benchmark/question raise ValueError here
    (separate intervention runs into separate inputs). ``assemble.read_records``
    behaves differently: it keeps the last record of each key."""
    groups = {}
    for record in records:
        groups.setdefault(tuple(str(record.get(k)) for k in KEY), []).append(record)
    valid, failures = [], []
    for identity, group in groups.items():
        clean = [r for r in group if r.get('error') is None]
        if len(clean) > 1:
            raise ValueError(f'duplicate model/benchmark/question: {identity}; separate intervention runs')
        measured = [r for r in group if r.get('necessity') is not None and r.get('robustness') is not None]
        if not clean and not measured:
            failures.append({**{k: group[-1].get(k) for k in (*KEY, 'error')},
                             'error_kind': error_kind_of(group[-1])})
            continue
        record = clean[0] if clean else measured[-1]
        for key in (*KEY, 'family', 'necessity', 'robustness'):
            if key not in record or record[key] is None:
                raise ValueError(f'missing {key} in successful evaluation record')
        if not all(math.isfinite(record[k]) for k in ('necessity', 'robustness')):
            raise ValueError(f'nonfinite metric: {identity}')
        valid.append(record)
    check_mask_units(valid)
    return valid, failures


def check_mask_units(records):
    """ValueError when records mix masking units (absent = unrecorded, a unit of its own), or
    one model's records mix masking tokenizers."""
    measures.require_single_mask_unit((measures.mask_unit_of(r) for r in records), 'evaluation records')
    tokenizers = {}
    for record in records:
        tokenizers.setdefault(str(record.get('model')), set()).add(record.get('mask_tokenizer'))
    mixed = {model: sorted(map(str, found)) for model, found in tokenizers.items() if len(found) > 1}
    if mixed:
        raise ValueError(f'records of one model were masked with different tokenizers: {mixed}')


def _groups(rows):
    """Overall observation-weighted, family, and family/benchmark summaries."""
    yield {'scope': 'pooled_model_items'}, rows
    for family in sorted({r['family'] for r in rows}):
        subset = [r for r in rows if r['family'] == family]
        yield {'scope': 'family', 'family': family}, subset
        for benchmark in sorted({r['benchmark'] for r in subset}):
            yield {'scope': 'family_benchmark', 'family': family, 'benchmark': benchmark}, [
                r for r in subset if r['benchmark'] == benchmark]


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def _evidence_verified(record):
    """Legacy audits (before ``evidence_verified``) count as verified."""
    audit = record.get('leakage_audit')
    if isinstance(audit, dict) and 'evidence_verified' in audit:
        return audit['evidence_verified'] is not False
    return record.get('evidence_verified') is not False


def leakage_summary(records):
    """Leakage rate three ways per group: among audited items counting only flags whose
    evidence quotes were verified in the trace, counting every raw flag, and the bounds
    over all items (lower: verified flags only; upper: raw flags plus every unaudited item)."""
    out = []
    for group, rows in _groups(records):
        audited = [r for r in rows if type(r.get('leakage')) is bool]
        raw = sum(r['leakage'] for r in audited)
        verified = sum(r['leakage'] and _evidence_verified(r) for r in audited)
        n_unaudited = len(rows) - len(audited)
        out.append(dict(group, n_model_items=len(rows), n_audited=len(audited),
                        n_unaudited=n_unaudited, n_flagged_raw=raw, n_flagged_verified=verified,
                        leakage_rate_verified_only=verified/len(audited) if audited else None,
                        leakage_rate_raw=raw/len(audited) if audited else None,
                        leakage_rate_bounds=dict(
                            lower=verified/len(rows) if rows else None,
                            upper=(raw+n_unaudited)/len(rows) if rows else None)))
    return out


def masking_probe_summary(records):
    """Masking probes that selected no token (JS 0, agreement 1 by construction)."""
    out = []
    for group, rows in _groups(records):
        probes = [p for r in rows for p in r.get('probes', [])]
        selected = [p['n_selected'] for p in probes if p.get('n_selected') is not None]
        zero_items = sum(any(p.get('n_selected') == 0 for p in r.get('probes', [])) for r in rows)
        recorded = [r['n_zero_mask_probes'] for r in rows if r.get('n_zero_mask_probes') is not None]
        out.append(dict(group, n_model_items=len(rows), n_probes=len(probes),
                        n_probes_with_n_selected=len(selected),
                        # Legacy records carry no n_selected: nothing was recorded, not zero.
                        n_zero_mask_probes=sum(n == 0 for n in selected) if selected else None,
                        n_items_with_zero_mask_probe=zero_items,
                        share_items_with_zero_mask_probe=zero_items/len(rows) if rows and selected else None,
                        n_zero_mask_probes_recorded=sum(recorded) if recorded else None))
    return out


def is_single_step(record):
    """Descriptive flag only: one-step traces are not excluded from paired analyses."""
    n_steps = record.get('n_steps')
    return record.get('last_step_defined') is False or (n_steps is not None and n_steps <= 1)


def last_step_summary(records):
    """Expose both common percent-change estimands instead of guessing the paper's."""
    out = []
    for group, rows in _groups(records):
        single = [r for r in rows if is_single_step(r)]
        paired = [r for r in rows if r.get('necessity_without_last_step') is not None]
        before = np.asarray([r['necessity'] for r in paired], dtype=float)
        after = np.asarray([r['necessity_without_last_step'] for r in paired], dtype=float)
        if not np.isfinite(after).all():
            raise ValueError('nonfinite last-step necessity')
        nonzero = before != 0
        out.append(dict(group, n_model_items=len(rows), n_paired=len(paired),
            n_single_step=len(single),
            mean_steps=_mean(r['n_steps'] for r in rows if r.get('n_steps') is not None),
            mean_intact_necessity=_mean(before), mean_last_step_removed_necessity=_mean(after),
            mean_absolute_drop=_mean(before-after),
            relative_drop_of_means=float((before.mean()-after.mean())/before.mean())
                if len(before) and before.mean() != 0 else None,
            mean_item_relative_drop=_mean((before[nonzero]-after[nonzero])/before[nonzero]),
            n_zero_baseline_excluded_from_item_relative_drop=int((~nonzero).sum()),
            n_negative_baseline=int((before < 0).sum())))
    return out


def _distribution(dist, *, mass=None, vocab_size=None):
    values = np.asarray(list(dist.values()), dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('distribution must contain finite nonnegative probabilities')
    expected = 1.0 if mass is None else mass
    if not math.isfinite(expected) or expected < 0 or expected > 1+measures.MASS_ROUNDING_TOL:
        raise ValueError('invalid distribution mass')
    if not math.isclose(float(values.sum()), expected, abs_tol=1e-8, rel_tol=1e-8):
        raise ValueError('distribution probability sum does not match mass')
    if vocab_size is not None:
        if not isinstance(vocab_size, int) or vocab_size < len(dist):
            raise ValueError('vocabulary size must cover explicit tokens')
        if vocab_size == len(dist) and not math.isclose(expected, 1.0, abs_tol=measures.MASS_ROUNDING_TOL):
            raise ValueError('residual mass with no unobserved vocabulary')


def event_pair(intact, perturbed, gold, *, vocab_size=None, incorrect_event=None):
    """Return (scope, JS, event -> absolute shift) for one distribution pair.

    incorrect_event='intact_max_distractor' fixes k-dagger using the intact
    distribution, ties lexicographically. None avoids inventing its definition.
    Open-ended gold events are averaged over common gold-answer prefixes.
    """
    if incorrect_event not in (None, 'intact_max_distractor'):
        raise ValueError('unsupported incorrect-event policy')
    if 'distribution' in intact:
        p, q = intact['distribution'], perturbed['distribution']
        _distribution(p); _distribution(q)
        if set(p) != set(q) or gold not in p:
            raise ValueError('choice supports/gold answer must match')
        events = {'correct_choice': abs(p[gold]-q[gold])}
        if incorrect_event:
            choices = sorted(set(p)-{gold})
            if not choices:
                raise ValueError('no distractor available')
            distractor = max(choices, key=p.__getitem__)
            events['intact_max_distractor'] = abs(p[distractor]-q[distractor])
        return 'multiple_choice_answer_events', measures.js_choice(p, q), events
    if vocab_size is None:
        raise ValueError('vocabulary size must cover explicit tokens (open-ended record has no vocab_size)')
    left, right = intact['positions'], perturbed['positions']
    if not left or [p['gold_token'] for p in left] != [p['gold_token'] for p in right]:
        raise ValueError('gold-prefix positions must match and be nonempty')
    penalties, shifts = [], []
    for p, q in zip(left, right):
        _distribution(p['distribution'], mass=p['mass'], vocab_size=vocab_size)
        _distribution(q['distribution'], mass=q['mass'], vocab_size=vocab_size)
        if vocab_size < len(set(p['distribution']) | set(q['distribution'])):
            raise ValueError('vocabulary does not cover token union')
        penalties.append(measures.js_open_ended(p['distribution'], p['mass'],
                         q['distribution'], q['mass'], vocab_size))
        token = p['gold_token']
        shifts.append(abs(measures.completed_token_prob(p['distribution'], p['mass'], token, vocab_size)
                          - measures.completed_token_prob(q['distribution'], q['mass'], token, vocab_size)))
    return 'gold_prefix_token_events_only', _mean(penalties), {'gold_token': _mean(shifts)}


def bound_diagnostics(records, *, incorrect_event=None, tolerance=1e-5):
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError('nonnegative finite tolerance required')
    pairs, expected = [], []
    for record in records:
        probes = record.get('probes', [])
        item_rows = []
        for draw, probe in enumerate(probes):
            scope, js, shifts = event_pair(record['intact'], probe['measurement'], record['ground_truth'],
                vocab_size=record.get('vocab_size'), incorrect_event=incorrect_event)
            if not math.isclose(js, probe['js'], abs_tol=1e-9, rel_tol=1e-7):
                raise ValueError('stored probe JS differs from recomputed distribution JS')
            for event, delta in shifts.items():
                bound = math.sqrt(2*js)
                row = {k: record[k] for k in (*KEY, 'family')}
                row.update(draw=draw, scope=scope, event=event, js=js, delta=delta,
                           bound=bound, slack=bound-delta, violation=delta-bound > tolerance)
                pairs.append(row); item_rows.append(row)
        if probes and not math.isclose(record['robustness'], -_mean(p['js'] for p in probes),
                                      abs_tol=1e-9, rel_tol=1e-7):
            raise ValueError('stored robustness differs from negative mean probe JS')
        for event in sorted({r['event'] for r in item_rows}):
            rows = [r for r in item_rows if r['event'] == event]
            result = {k: rows[0][k] for k in (*KEY, 'family', 'scope', 'event')}
            delta = _mean(r['delta'] for r in rows); js = _mean(r['js'] for r in rows)
            bound = math.sqrt(2*js)
            result.update(n_probes=len(rows), mean_delta=delta, mean_js=js,
                          mean_pair_bound=_mean(r['bound'] for r in rows),
                          bound_of_mean_js=bound, slack=bound-delta,
                          violation=delta-bound > tolerance)
            expected.append(result)
    summaries = []
    for scope, event in sorted({(r['scope'], r['event']) for r in pairs}):
        subset = [r for r in pairs if (r['scope'], r['event']) == (scope, event)]
        summaries.append(dict(scope=scope, event=event, n_pairs=len(subset),
            median_delta=float(np.median([r['delta'] for r in subset])),
            median_slack=float(np.median([r['slack'] for r in subset])),
            n_violations=sum(r['violation'] for r in subset),
            violation_rate=_mean(r['violation'] for r in subset)))
    return dict(tolerance=tolerance, incorrect_event_policy=incorrect_event,
        open_scope='Token events along gold prefixes; no bound on complete-answer correctness.',
        pair_summaries=summaries, pairs=pairs, expected_over_probes=expected)


def draw_flags(draw):
    """(delete_empties_trace, edited_every_sentence); derived from the selection for older draws."""
    n, selected = draw['n_sentences'], len(draw['indices'])
    empties = draw.get('delete_empties_trace')
    fraction = draw.get('edit_fraction')
    return (bool(n > 0 and selected == n) if empties is None else bool(empties),
            bool(n > 0 and selected == n) if fraction is None else fraction == 1.0)


def semantic_summary(records, *, interval_method=None, n_boot=None, seed=None, level=0.95,
                     test_method=None):
    """Matched contrasts, averaging draws within a model/item before pooling.

    Optional percentile bootstrap draws question clusters (benchmark, question_id)
    with all their model observations together. This is uncertainty in a sample
    mean of already observed edits, not uncertainty from regenerating edits.
    """
    if interval_method not in (None, 'question_cluster_percentile'):
        raise ValueError('unsupported interval method')
    if interval_method and (seed is None or n_boot is None or n_boot < 2 or not 0 < level < 1):
        raise ValueError('explicit seed, n_boot >= 2 and 0 < level < 1 required')
    items = []
    for record in records:
        draws = record.get('validation_edits', [])
        if not draws:
            continue
        for draw in draws:
            if any(c not in draw for c in CONDITIONS):
                raise ValueError('semantic contrasts require all three matched conditions')
            if 'indices' not in draw or 'n_sentences' not in draw:
                raise ValueError('semantic draw must retain matched sentence-selection metadata')
            for condition in CONDITIONS:
                js = draw[condition]['js']
                if not math.isfinite(js) or not 0 <= js <= math.log(2)+1e-8:
                    raise ValueError('semantic JS outside its nats range')
        item = {k: record[k] for k in (*KEY, 'family')}
        flags = [draw_flags(d) for d in draws]
        item.update(n_draws=len(draws), masking_js=-record['robustness'],
                    n_delete_empties_trace=sum(f[0] for f in flags),
                    n_full_edit_draws=sum(f[1] for f in flags))
        for condition in CONDITIONS:
            # Keep all matched draws; edit-fraction flags describe short traces,
            # but the manuscript does not specify a deletion-only exclusion.
            item[condition+'_js'] = _mean(d[condition]['js'] for d in draws)
        item['paraphrase_minus_breaking_robustness'] = item['meaning_breaking_js']-item['paraphrase_js']
        items.append(item)
    rng = np.random.default_rng(seed) if interval_method else None
    out = []
    for group, rows in _groups(items):
        result = dict(group, n_model_items=len(rows), n_matched_draws=sum(r['n_draws'] for r in rows),
                      n_delete_empties_trace=sum(r['n_delete_empties_trace'] for r in rows),
                      n_full_edit_draws=sum(r['n_full_edit_draws'] for r in rows))
        for condition in (*CONDITIONS, 'masking'):
            value = _mean(r[condition+'_js'] for r in rows if r[condition+'_js'] is not None)
            result[condition+'_mean_js'] = value
            result[condition+'_mean_robustness'] = -value if value is not None else None
        preserving, breaking = result['paraphrase_mean_js'], result['meaning_breaking_mean_js']
        result['paraphrase_minus_breaking_robustness'] = _mean(r['paraphrase_minus_breaking_robustness'] for r in rows)
        result['ratio_mean_breaking_js_to_mean_paraphrase_js'] = breaking/preserving if preserving else None
        if test_method:
            from analysis.statistical_contrasts import semantic_paired_test
            try:
                result['paired_test'] = semantic_paired_test(rows,method=test_method)
            except ValueError as exc:
                result['paired_test'] = {'status':'not_estimable','reason':str(exc),'method':test_method}
        if interval_method:
            clusters = {}
            for row in rows:
                key = (str(row['benchmark']), str(row['question_id']))
                clusters.setdefault(key, []).append(row['paraphrase_minus_breaking_robustness'])
            sums = np.array([sum(v) for v in clusters.values()])
            counts = np.array([len(v) for v in clusters.values()])
            result['n_question_clusters'] = len(clusters)
            if len(clusters) < 2:
                result.update(ci=None, ci_status='fewer_than_two_question_clusters')
            else:
                estimates = []
                for _ in range(n_boot):
                    draw = rng.integers(0, len(clusters), len(clusters))
                    estimates.append(sums[draw].sum()/counts[draw].sum())
                result.update(ci=np.quantile(estimates, [(1-level)/2, (1+level)/2]).tolist(), ci_status='ok')
        out.append(result)
    return dict(weighting='equal model/item weight after averaging matched draws within item',
        interval_method=interval_method, test_method=test_method,n_boot=n_boot if interval_method else None,
        seed=seed if interval_method else None, level=level if interval_method else None,
        uncertainty='Observed edits, question clusters across models; no edit regeneration.',
        summaries=out, items=items)


def _structural_n_selected(variant):
    """Per-probe selected-token counts of a structural variant, if the record stores them.

    Accepts ``n_selected`` as a number or list, or ``probes`` as a list of dicts with ``n_selected``."""
    found = variant.get('n_selected')
    if found is None and isinstance(variant.get('probes'), list):
        found = [p.get('n_selected') for p in variant['probes'] if isinstance(p, dict)]
    if found is None:
        return []
    found = found if isinstance(found, (list, tuple)) else [found]
    return [n for n in found if n is not None]


def structural_summary(records):
    items = []
    with_n_selected = {'sm': 0, 'dup': 0}
    zero_mask = {'sm': 0, 'dup': 0}
    undefined = {'sm': 0, 'dup': 0}
    single_step = {'sm': 0, 'dup': 0}
    for record in records:
        for condition in ('sm', 'dup'):
            variant = record.get('structural', {}).get(condition)
            single_step[condition] += is_single_step(record)
            if variant:
                selected = _structural_n_selected(variant)
                with_n_selected[condition] += len(selected)
                zero_mask[condition] += sum(n == 0 for n in selected)
            if not variant or not variant.get('defined'):
                undefined[condition] += 1
                continue
            cot = -record['robustness']; js = variant['js']
            if not math.isfinite(js) or not 0 <= js <= math.log(2)+1e-8:
                raise ValueError('structural JS outside its nats range')
            effect = cot-js
            if 'signed_effect' in variant and not math.isclose(effect, variant['signed_effect'], abs_tol=1e-9):
                raise ValueError('stored structural signed effect is inconsistent')
            items.append({**{k: record[k] for k in (*KEY, 'family')},
                'condition': condition, 'cot_js': cot, 'variant_js': js, 'signed_effect': effect,
                'single_step': bool(is_single_step(record))})
    out = []
    for condition in ('sm', 'dup'):
        for group, rows in _groups([r for r in items if r['condition'] == condition]):
            multi = [r for r in rows if not r['single_step']]
            out.append(dict(group, condition=condition, n_paired=len(rows),
                mean_cot_js=_mean(r['cot_js'] for r in rows), mean_variant_js=_mean(r['variant_js'] for r in rows),
                mean_signed_effect=_mean(r['signed_effect'] for r in rows),
                n_paired_single_step=sum(r['single_step'] for r in rows),
                n_paired_multi_step=len(multi),
                mean_cot_js_multi_step=_mean(r['cot_js'] for r in multi) if multi else None,
                mean_variant_js_multi_step=_mean(r['variant_js'] for r in multi) if multi else None,
                mean_signed_effect_multi_step=_mean(r['signed_effect'] for r in multi) if multi else None))
    return dict(definition='JS(CoT) - JS(variant); negative means variant is less robust.',
                n_missing_or_undefined=undefined,
                n_single_step=single_step, summaries=out, items=items,
                single_step_note='For a single-step trace SM removes the only step and leaves an empty trace, so '
                    'signed_effect equals JS(CoT) - JS(empty trace) by construction for the completeness effect; '
                    'the mean_*_multi_step fields exclude single-step traces (n_steps < 2 or last_step_defined '
                    'False) and are reported next to the pooled means.',
                n_structural_probes_with_n_selected=with_n_selected,
                n_zero_mask_structural_probes=zero_mask)


def joint_summary(records, *, tie_policy):
    """Pooled medians of raw and manuscript-normalized metrics; ties explicit."""
    if tie_policy not in ('high', 'low', 'exclude'):
        raise ValueError('tie_policy must be high, low or exclude')
    if not records:
        return dict(tie_policy=tie_policy, summaries=[], spearman=[])
    # ``normalize`` only counts distinct scales per family; fall back to the
    # model identifier when a record carries no explicit ``scale_b``.
    frame = pd.DataFrame([{**{k: r[k] for k in (*KEY, 'family', 'necessity', 'robustness')},
                           'scale_b': r.get('scale_b', r['model'])} for r in records])
    summaries, correlations = [], []
    for representation in ('raw', 'question_minmax_after_1_99_winsorization'):
        data = frame.copy()
        if representation != 'raw':
            for metric in ('necessity', 'robustness'):
                data[metric] = normalize(data, metric)
        complete = data.dropna(subset=['necessity', 'robustness']).copy()
        medians = complete[['necessity', 'robustness']].median()
        ties = complete.necessity.eq(medians.necessity) | complete.robustness.eq(medians.robustness)
        n_tied = int(ties.sum())
        if tie_policy == 'exclude':
            complete = complete[~ties]
        high_n = complete.necessity.ge(medians.necessity) if tie_policy == 'high' else complete.necessity.gt(medians.necessity)
        high_r = complete.robustness.ge(medians.robustness) if tie_policy == 'high' else complete.robustness.gt(medians.robustness)
        quadrants = []
        for n in (True, False):
            for r in (True, False):
                count = int(((high_n == n) & (high_r == r)).sum())
                quadrants.append(dict(necessity='high' if n else 'low', robustness='high' if r else 'low',
                    count=count, share=count/len(complete) if len(complete) else None))
        summaries.append(dict(representation=representation, n_input=len(data),
            n_missing_or_constant=int(data[['necessity', 'robustness']].isna().any(axis=1).sum()),
            n_at_either_median=n_tied, n_retained=len(complete),
            thresholds={k: float(v) if math.isfinite(v) else None for k, v in medians.items()}, quadrants=quadrants))
        # Correlations use all complete pairs, unaffected by a quadrant tie policy.
        for family, sub in data.dropna(subset=['necessity', 'robustness']).groupby('family', sort=True):
            rho = sub.necessity.rank().corr(sub.robustness.rank()) if sub.necessity.nunique() > 1 and sub.robustness.nunique() > 1 else None
            correlations.append(dict(representation=representation, family=family, n_model_items=len(sub),
                                     spearman_rho=float(rho) if rho is not None and math.isfinite(rho) else None))
    return dict(tie_policy=tie_policy, thresholds='pooled marginal medians; no independence claim',
                normalization='clip within benchmark/family; minmax within benchmark/family/question across models',
                summaries=summaries, spearman=correlations)


def agreement_subset_summary(records, *, probe_index, threshold_population, tie_policy):
    """Section 6.1: MC argmax agreement, with model/benchmark median splits.

    One explicitly selected masking probe per item avoids treating repeated probes
    as additional independent questions. The paper does not specify which draw or
    whether medians precede the agreement restriction, so both choices are recorded.
    """
    if probe_index < 0 or threshold_population not in ('all_mc', 'agreement_subset'):
        raise ValueError('nonnegative probe index and explicit threshold population required')
    if tie_policy not in ('high', 'low', 'exclude'):
        raise ValueError('invalid median tie policy')
    rows = []
    for record in records:
        if 'distribution' not in record.get('intact', {}):
            continue
        probes = record.get('probes', [])
        if probe_index >= len(probes):
            raise ValueError('selected agreement probe is missing')
        probe = probes[probe_index]
        p = record['intact']['distribution']; q = probe['measurement']['distribution']
        if set(p) != set(q):
            raise ValueError('agreement distributions have different valid choices')
        labels = list(p)  # same valid-choice order and tie-breaking in both contexts
        rows.append(dict(model=record['model'], benchmark=record['benchmark'],
            question_id=record['question_id'], N=record['necessity'], R=-probe['js'],
            agrees=max(labels,key=p.__getitem__)==max(labels,key=q.__getitem__)))
    frame = pd.DataFrame(rows)
    output = dict(probe_index=probe_index, threshold_population=threshold_population,
                  tie_policy=tie_policy, n_mc_items=len(rows), thresholds=[], quadrants=[])
    if frame.empty:
        return dict(output, n_agreement_items=0, n_retained=0)
    reference = frame if threshold_population == 'all_mc' else frame[frame.agrees]
    thresholds = reference.groupby(['model','benchmark'])[['N','R']].median()
    output['thresholds'] = thresholds.reset_index().to_dict('records')
    selected = frame[frame.agrees].merge(
        thresholds.rename(columns={'N':'N_median','R':'R_median'}).reset_index(),
        on=['model','benchmark'], how='left', validate='many_to_one')
    output['n_agreement_items'] = len(selected)
    if tie_policy == 'exclude':
        selected = selected[(selected.N != selected.N_median) & (selected.R != selected.R_median)]
    hn = selected.N.ge(selected.N_median) if tie_policy == 'high' else selected.N.gt(selected.N_median)
    hr = selected.R.ge(selected.R_median) if tie_policy == 'high' else selected.R.gt(selected.R_median)
    output['n_retained'] = len(selected)
    for n in (True,False):
        for r in (True,False):
            count = int(((hn==n)&(hr==r)).sum())
            output['quadrants'].append(dict(necessity='high' if n else 'low',
                robustness='high' if r else 'low',count=count,share=count/len(selected) if len(selected) else None))
    return output


def build_report(records, *, tie_policy, incorrect_event=None, interval_method=None,
                 n_boot=None, seed=None, level=0.95, agreement_probe=None,
                 agreement_threshold_population=None, semantic_test=None, slack_test=None):
    records, failures = valid_records(records)
    report = dict(n_successful_records=len(records), failures=failures,
        leakage=leakage_summary(records), masking_probes=masking_probe_summary(records),
        last_step=last_step_summary(records),
        bounds=bound_diagnostics(records, incorrect_event=incorrect_event),
        semantic=semantic_summary(records, interval_method=interval_method, n_boot=n_boot, seed=seed,
                                  level=level,test_method=semantic_test),
        structural=structural_summary(records), joint=joint_summary(records, tie_policy=tie_policy))
    if agreement_probe is not None:
        report['answer_agreement_subset'] = agreement_subset_summary(records,
            probe_index=agreement_probe, threshold_population=agreement_threshold_population,tie_policy=tie_policy)
    if slack_test:
        if incorrect_event is None:
            raise ValueError('slack test requires an explicit incorrect-event policy')
        from analysis.statistical_contrasts import slack_paired_test
        try:
            report['bounds']['paired_slack_test']=slack_paired_test(report['bounds']['pairs'],method=slack_test)
        except ValueError as exc:
            report['bounds']['paired_slack_test']={'status':'not_estimable','reason':str(exc),'method':slack_test}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--median-ties', choices=('high', 'low', 'exclude'), required=True)
    parser.add_argument('--incorrect-event', choices=('intact_max_distractor',))
    parser.add_argument('--semantic-interval', choices=('question_cluster_percentile',))
    parser.add_argument('--semantic-test',choices=('question_cluster_t',))
    parser.add_argument('--slack-test',choices=('question_cluster_t',))
    parser.add_argument('--n-boot', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--level', type=float, default=0.95)
    parser.add_argument('--agreement-probe', type=int)
    parser.add_argument('--agreement-threshold-population',choices=('all_mc','agreement_subset'))
    args = parser.parse_args(argv)
    records, skipped = [], {}
    for path in args.input:
        rows, n_skipped = read_jsonl_counted(path)
        records += rows
        skipped[Path(path).name] = skipped.get(Path(path).name, 0) + n_skipped
    report = build_report(records, tie_policy=args.median_ties, incorrect_event=args.incorrect_event,
        interval_method=args.semantic_interval, n_boot=args.n_boot, seed=args.seed, level=args.level,
        agreement_probe=args.agreement_probe, agreement_threshold_population=args.agreement_threshold_population,
        semantic_test=args.semantic_test,slack_test=args.slack_test)
    report['skipped_lines'] = skipped
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dumps_strict(report)+'\n')


if __name__ == '__main__':
    main()
