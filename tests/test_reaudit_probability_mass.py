"""All scores must use one normalized completion after tolerated mass rounding."""
import math

import pytest

import measures as M


def test_rounded_overshoot_is_normalized_in_nll_kl_js_and_extraction():
    p = {"a": 0.5000025, "b": 0.5000025}
    q = {"c": 0.5000025, "d": 0.5000025}
    original = dict(p)
    mass = math.fsum(p.values())
    probabilities = [M.completed_token_prob(p, mass, token, 6) for token in "abcdef"]
    assert math.fsum(probabilities) == 1.0
    assert probabilities == [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
    assert M.gold_token_nll("a", p, mass, 6) == pytest.approx(math.log(2))
    assert M.kl_open_ended(p, mass, {"a": 0.5, "b": 0.5}, 1.0, 6) == pytest.approx(0.0)
    assert M.js_open_ended(p, mass, q, mass, 6) == pytest.approx(math.log(2))
    extracted, observed_mass = M.topk_distribution([(t, math.log(v)) for t, v in p.items()], 6)
    assert extracted == {"a": 0.5, "b": 0.5} and observed_mass == 1.0
    assert p == original


def test_asymmetric_rounding_matches_independently_normalized_dense_distribution():
    p = {"a": 0.9000045, "b": 0.1000005}
    q = {"a": 0.1, "c": 0.5}
    dense_p = {"a": 0.9, "b": 0.1, "c": 0.0, "d": 0.0}
    dense_q = {"a": 0.1, "b": 0.2, "c": 0.5, "d": 0.2}
    expected_kl = sum(v * (math.log(v) - math.log(dense_q[t])) for t, v in dense_p.items() if v)
    assert M.kl_open_ended(p, sum(p.values()), q, sum(q.values()), 4) == pytest.approx(expected_kl)
    assert M.js_open_ended(p, sum(p.values()), q, sum(q.values()), 4) == pytest.approx(M.js_choice(dense_p, dense_q))
    assert M.gold_token_nll("b", p, sum(p.values()), 4) == pytest.approx(-math.log(0.1))


@pytest.mark.parametrize("mass", [1.0 - 1e-6, math.nextafter(1.0, 0.0)])
def test_legitimate_partial_support_tail_is_never_rounded_away(mass):
    p = {"a": mass}
    expected = (1.0 - mass) / 3
    assert expected > 0
    assert M.completed_token_prob(p, mass, "b", 4) == expected
    assert M.completed_token_prob(p, mass, "a", 4) == mass
    assert M.gold_token_nll("b", p, mass, 4) == -math.log(expected)
    assert M.topk_distribution([("a", math.log(mass))], 4) == (p, mass)


def test_full_vocabulary_rounding_deficit_is_normalized_without_a_fictitious_tail():
    p = {"a": 0.4999975, "b": 0.4999975}
    mass = math.fsum(p.values())
    assert M.completed_token_prob(p, mass, "a", 2) == 0.5
    assert M.gold_token_nll("a", p, mass, 2) == pytest.approx(math.log(2))
    assert M.kl_open_ended(p, mass, {"a": 0.5, "b": 0.5}, 1.0, 2) == pytest.approx(0)
    with pytest.raises(ValueError, match="outside the declared full vocabulary"):
        M.completed_token_prob(p, mass, "missing", 2)


def test_large_overshoot_still_rejected_and_zero_tail_remains_zero():
    with pytest.raises(ValueError):
        M.topk_distribution([("a", math.log(0.51)), ("b", math.log(0.51))], 5)
    p = {"a": 0.5000025, "b": 0.5000025}
    with pytest.raises(M.MeasureError) as err:
        M.gold_token_nll("c", p, sum(p.values()), 5)
    assert err.value.kind == M.KIND_ZERO_TAIL_MASS
