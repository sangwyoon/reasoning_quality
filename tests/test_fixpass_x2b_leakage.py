"""Fix-pass X2b: per-quote decoding of the leakage-audit evidence (no network)."""
import json
import random

import pytest

import paper_protocol as pp
from test_paper_protocol import item

TRACE = ('...$x = \\frac{3}{4}$.\nStep 2: so \\theta = \\alpha\nhence the answer is C.\n'
         '\tThus \\beta holds.')


def _reply(evidence_raw):
    return ('{"leakage": true, "category": "explicit_choice", "evidence": ' + evidence_raw
            + ', "explanation": "says C"}')


def _audit(text, trace=TRACE):
    return pp._leakage_audit(item(reasoning=trace), lambda _: text)


@pytest.mark.parametrize('raw,expected', [
    ('["$.\\nStep 2: so \\theta"]', ['$.\nStep 2: so \\theta']),
    ('["so \\theta = \\alpha\\nhence the answer is C."]', ['so \\theta = \\alpha\nhence the answer is C.']),
    ('["$x = \\frac{3}{4}$", "C.\\n\\tThus"]', ['$x = \\frac{3}{4}$', 'C.\n\tThus']),
])
def test_mixed_json_escapes_and_latex_are_decoded_per_quote(raw, expected):
    record = _audit(_reply(raw))
    assert record['evidence'] == expected and record['evidence_verified'] is True


def test_one_unmatched_quote_makes_the_record_unverified():
    record = _audit(_reply('["so \\theta", "not in the trace"]'))
    assert record['evidence_verified'] is False and record['evidence'][0] == 'so \\theta'


def test_whitespace_only_evidence_is_rejected():
    with pytest.raises(ValueError):
        _audit(_reply('["  \\n "]'))


def test_prose_around_the_json_object_is_tolerated():
    text = 'Here is my verdict:\n' + _reply('["so \\theta"]') + '\nHope this helps.'
    assert _audit(text)['evidence_verified'] is True


def test_quote_ending_in_backslash_does_not_crash():
    trace = 'compute a \\\\ b and end \\'
    record = _audit(_reply('["end \\\\"]'), trace)
    assert record['evidence'] == ['end \\'] and record['evidence_verified'] is True
    with pytest.raises(ValueError):
        _audit(_reply('["end \\"]'), trace)  # unterminated string: ordinary parse failure


def test_fuzz_verified_implies_every_stored_quote_is_in_the_trace():
    rng = random.Random(0)
    alphabet = ['a', 'b', ' ', '\n', '\t', '\\', '"', '/', 'n', 't', 'f', 'u', '0', '$', '{', 'é']
    verified = 0
    for _ in range(6000):
        trace = ''.join(rng.choice(alphabet) for _ in range(rng.randint(5, 40)))
        quotes = []
        for _ in range(rng.randint(1, 3)):
            if rng.random() < .6:
                i = rng.randrange(len(trace)); j = rng.randrange(i, len(trace)) + 1
                quote = trace[i:j]
            else:
                quote = ''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 6)))
            # random mix of strict JSON encoding and raw single-backslash text
            quotes.append(json.dumps(quote)[1:-1] if rng.random() < .5
                          else quote.replace('"', '\\"').replace('\n', '\\n').replace('\t', '\\t'))
        text = _reply('[' + ', '.join('"' + q + '"' for q in quotes) + ']')
        try:
            record = _audit(text, trace)
        except ValueError:
            continue
        if record['evidence_verified']:
            verified += 1
            assert all(isinstance(q, str) and q.strip() and q in trace for q in record['evidence'])
    assert verified > 500


# ---- structural probes store n_selected ------------------------------------------------------

def test_structural_probes_store_n_selected_and_count_zero_mask_probes():
    from test_paper_protocol import mc_evaluator
    zero = pp.run_item(item(), mc_evaluator(), seed=3, n_probes=3, mask_ratio=0.0)
    for name in ('dup', 'sm'):
        entry = zero['structural'][name]
        if entry.get('defined'):
            assert entry['n_selected'] == [0, 0, 0] and len(entry['js_probes']) == 3
    defined = sum(bool(v.get('defined')) for v in zero['structural'].values())
    assert zero['n_zero_mask_structural_probes'] == 3 * defined > 0
    assert zero['n_zero_mask_probes'] == 3  # the intact-probe count is unchanged
    full = pp.run_item(item(), mc_evaluator(), seed=3, n_probes=3, mask_ratio=1.0)
    assert full['n_zero_mask_structural_probes'] == 0
    assert all(min(v['n_selected']) > 0 for v in full['structural'].values() if v.get('defined'))
