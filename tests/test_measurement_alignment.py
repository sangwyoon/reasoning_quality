"""Numerical and provenance regression checks against manuscript definitions."""
import json
import math
from types import SimpleNamespace

import pytest

import measures as M


def test_completed_js_and_kl_match_explicit_dense_vocabulary():
    # Different returned supports, explicit zero, and a nonempty residual region.
    p, q = {"a": 0.45, "b": 0.0}, {"b": 0.1, "c": 0.25}
    vocabulary = tuple("abcdef")
    dense_p = {t: p.get(t, 0.55 / 4) for t in vocabulary}
    dense_q = {t: q.get(t, 0.65 / 4) for t in vocabulary}
    assert M.js_open_ended(p, 0.45, q, 0.35, 6) == pytest.approx(M.js_choice(dense_p, dense_q))
    expected_kl = sum(v * math.log(v / dense_q[t]) for t, v in dense_p.items() if v)
    assert M.kl_open_ended(p, 0.45, q, 0.35, 6) == pytest.approx(expected_kl)
    for token in vocabulary:
        assert M.completed_token_prob(p, 0.45, token, 6) == pytest.approx(dense_p[token])


def test_zero_reference_probability_is_preserved_and_not_given_finite_nll():
    p = {"a": 0.7, "b": 0.0}
    assert M.completed_token_prob(p, 0.7, "b", 4) == 0
    with pytest.raises(ValueError, match="reference probability must be positive"):
        M.gold_token_nll("b", p, 0.7, 4)
    with pytest.raises(ValueError, match="reference probability must be positive"):
        M.kl_onehot_choice({"A": 1, "B": 0}, "B")
    status = M.reference_probability_status([0.4, 0, 0.8])
    assert status["zero_reference_positions"] == 1
    assert not status["gold_probability_valid"]
    assert not status["nll_floor_applied"]


def test_positive_subnormal_probability_is_not_floored():
    assert M.kl_onehot_choice({"A": 1e-310}, "A") == -math.log(1e-310)
    assert M.gold_token_nll("a", {"a": 1e-310}, 1e-310, 3) == -math.log(1e-310)


def test_kl_keeps_infinite_divergence_for_positive_mass_against_zero():
    assert math.isinf(M.kl_open_ended({"a": 1.0}, 1, {"b": 1.0}, 1, 3))


def test_kl_positive_subnormal_denominator_does_not_overflow_ratio():
    result = M.kl_open_ended({"a": 0.5, "b": 0.5}, 1,
                            {"a": 1e-310, "b": 1.0}, 1, 2)
    expected = 0.5 * (math.log(0.5) - math.log(1e-310)) + 0.5 * math.log(0.5)
    assert math.isfinite(result)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("dist,mass,size", [
    ({"a": 0.3}, 0.5, 3), ({"a": -0.1}, -0.1, 3),
    ({"a": float("nan")}, float("nan"), 3),
    ({"a": 0.3}, 0.3, 1), ({"a": 0.5, "b": 0.5}, 1, 1),
    ({"a": 0.3}, 0.3, 0), ({"a": 0.3}, 0.3, 3.2),
])
def test_invalid_completed_distribution_is_rejected(dist, mass, size):
    with pytest.raises(ValueError):
        M.js_open_ended(dist, mass, dist, mass, size)


def test_incompatible_union_is_rejected_even_if_each_support_fits():
    with pytest.raises(ValueError, match="combined returned support"):
        M.kl_open_ended({"a": 0.3, "b": 0.7}, 1,
                        {"c": 0.3, "d": 0.7}, 1, 3)


def test_choice_aliases_count_distinct_entries_and_preserve_missing_zero():
    entries = [("A", math.log(0.25)), (" A", math.log(0.25)), ("B.", math.log(0.5))]
    dist, info = M.choice_distribution(entries, ["A", "B", "C"], 6)
    assert info["topk_count"] == 3
    assert dist == {"A": 0.5, "B": 0.5, "C": 0.0}
    with pytest.raises(ValueError, match="duplicate returned token"):
        M.choice_distribution(entries + [entries[0]], ["A", "B", "C"], 6)


def test_topk_extraction_rejects_colliding_token_text():
    items = [("a", math.log(0.3)), ("a", math.log(0.2))]
    with pytest.raises(ValueError, match="duplicate returned token"):
        M.topk_distribution(items, 10)


def test_choice_js_rejects_partial_support_and_unnormalized_input():
    with pytest.raises(ValueError, match="excludes positive"):
        M.js_choice({"A": 0.5, "B": 0.5}, {"A": 1}, ["A"])
    with pytest.raises(ValueError, match="normalized"):
        M.js_choice({"A": 0.5}, {"A": 1})


def test_argmax_uses_completed_choices_with_shared_label_order_tie_breaking():
    # A returned low-mass token need not win after uniformly completing missing
    # labels. This also protects against a server returning incomplete top-k.
    first = SimpleNamespace(token="other", top_logprobs=[("C", math.log(0.001))])
    dist, predicted, _ = M.extract_choice_probs([first], ["A", "B", "C"], 10)
    assert predicted == max(dist, key=dist.get) == "A"


def test_source_digest_changes_for_live_source_edits(tmp_path, monkeypatch):
    module = tmp_path / "measures.py"
    module.write_text("first = 1\n")
    monkeypatch.setattr(M, "__file__", str(module))
    first = M.source_identity()
    module.write_text("first = 2\n")
    second = M.source_identity()
    assert first["source_sha256"] != second["source_sha256"]
    assert first["source_file_count"] == second["source_file_count"] == 1
    (tmp_path / "extra.yaml").write_text("measure: updated\n")
    assert M.source_identity()["source_sha256"] != second["source_sha256"]


def test_run_metadata_discloses_measurement_conventions(tmp_path):
    path = M.write_run_config(tmp_path, seed=19, n_probes=2)
    policy = json.loads(path.read_text())["measurement_policy"]
    assert policy["nll_log_floor"] is None
    assert policy["masking_symbol"] == "<redacted_UNK>"
    assert "non-whitespace" in policy["masking_unit"]
    assert "Bernoulli" in policy["masking_selection"]


@pytest.mark.parametrize("count", [0, -1, 0.5, True])
def test_invalid_probe_count_rejected(count):
    with pytest.raises(ValueError):
        M.probe_keys("mask10", count)
