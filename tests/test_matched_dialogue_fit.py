"""Per-family quadratic fit of the matched-dialogue contrasts (no network)."""
import json
import math

import numpy as np
import pytest

from analysis import matched_dialogue_fit as F

CONTRASTS = ("own_minus_direct", "own_minus_empty", "own_minus_neutral", "empty_minus_direct")


def records(family, scales, curvature, *, n_q=6, subtasks=("a", "b", "c"), benchmarks=("gpqa", "math_t"),
            seed=0, error_every=0):
    """Synthetic runner records: contrast = curvature * (ln s - mean)^2 + effects + noise.

    The benchmark and subtask effects keep the mixed model's variance components away from zero;
    on that boundary MixedLM convergence depends on the BLAS build.  They are additive and balanced
    over scales, so the curvature is unaffected.
    """
    rng = np.random.default_rng(seed)
    centre = np.mean(np.log(scales))
    out = []
    k = 0
    for scale in scales:
        for b, benchmark in enumerate(benchmarks):
            for j, sub in enumerate(subtasks):
                effect = .2 * b + .1 * j
                for q in range(n_q):
                    k += 1
                    base = curvature * (math.log(scale) - centre) ** 2 + effect
                    vals = {c: base + rng.normal(0, .02) for c in CONTRASTS[:3]}
                    vals["empty_minus_direct"] = effect + rng.normal(0, .02)
                    rec = {"question_id": f"{benchmark}_{sub}_{q}", "benchmark": benchmark,
                           "family": family, "scale_b": scale, "subtask": sub, "model": f"{family}-{scale}",
                           "error": None, "contrasts": vals}
                    if error_every and k % error_every == 0:
                        rec["error"] = "failed conditions: empty"
                        rec["contrasts"] = {**vals, "own_minus_empty": None, "empty_minus_direct": None}
                    out.append(rec)
    return out


def write(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def by(rows, family, contrast, benchmark="pooled"):
    return next(r for r in rows if r["family"] == family and r["contrast"] == contrast
                and r["benchmark"] == benchmark)


def test_negative_curvature_is_recovered_and_null_contrast_is_not(tmp_path):
    frame = F.load_frame([write(tmp_path / "a.jsonl", records("Q", [0.5, 1.5, 3, 7, 14], -0.1))])
    rows = F.fit_contrasts(frame)
    own = by(rows, "Q", "own_minus_direct")
    assert own["status"] == "estimated"
    assert own["beta2"] == pytest.approx(-0.1, abs=0.01)
    assert own["p_two_sided"] < 0.001
    assert own["n_scales"] == 5
    null = by(rows, "Q", "empty_minus_direct")
    assert abs(null["beta2"]) < 0.02


def test_family_with_two_scales_is_not_estimable(tmp_path):
    frame = F.load_frame([write(tmp_path / "a.jsonl", records("G", [1, 4], -0.1))])
    row = by(F.fit_contrasts(frame), "G", "own_minus_direct")
    assert row["status"] == "not_estimable"
    assert row["beta2"] is None and row["p_two_sided"] is None
    assert "scales" in row["reason"]


def test_three_scales_are_flagged_as_saturated(tmp_path):
    frame = F.load_frame([write(tmp_path / "a.jsonl", records("L", [1, 3, 8], -0.1))])
    row = by(F.fit_contrasts(frame), "L", "own_minus_direct")
    assert row["n_scales"] == 3
    assert row["scale_saturated"] is True


def test_min_scales_can_declare_three_scale_families_not_estimable(tmp_path):
    frame = F.load_frame([write(tmp_path / "a.jsonl", records("L", [1, 3, 8], -0.1))])
    row = by(F.fit_contrasts(frame, min_scales=4), "L", "own_minus_direct")
    assert row["status"] == "not_estimable"


def test_contrasts_use_records_whose_two_conditions_succeeded(tmp_path):
    frame = F.load_frame([write(tmp_path / "a.jsonl", records("Q", [1, 3, 7, 14], -0.1, error_every=5))])
    assert frame["own_minus_empty"].isna().sum() > 0
    assert frame["own_minus_direct"].isna().sum() == 0


def test_per_benchmark_rows_are_reported(tmp_path):
    frame = F.load_frame([write(tmp_path / "a.jsonl", records("Q", [0.5, 1.5, 3, 7], -0.1))])
    rows = F.fit_contrasts(frame)
    assert {r["benchmark"] for r in rows if r["family"] == "Q"} == {"pooled", "gpqa", "math_t"}


def test_two_checkpoints_at_one_family_scale_are_rejected(tmp_path):
    a = records("Q", [1, 3, 7], -0.1)
    b = [dict(r, model="other") for r in records("Q", [7], -0.1)]
    with pytest.raises(ValueError, match="checkpoint"):
        F.load_frame([write(tmp_path / "a.jsonl", a), write(tmp_path / "b.jsonl", b)])


def test_duplicate_records_keep_the_last_completed_one(tmp_path):
    recs = records("Q", [1, 3, 7], -0.1)
    stale = dict(recs[0], error="boom", contrasts={c: None for c in CONTRASTS})
    frame = F.load_frame([write(tmp_path / "a.jsonl", [stale] + recs)])
    assert len(frame) == len(recs)
    assert frame["own_minus_direct"].notna().all()


def test_main_writes_json_and_csv(tmp_path):
    path = write(tmp_path / "a.jsonl", records("Q", [0.5, 1.5, 3, 7], -0.1))
    assert F.main(["--records", str(path), "--out", str(tmp_path / "fit")]) == 0
    report = json.loads((tmp_path / "fit" / "matched_dialogue_fit.json").read_text())
    assert report["model"]["formula"] == "value ~ s + s2"
    assert (tmp_path / "fit" / "matched_dialogue_fit.csv").exists()
