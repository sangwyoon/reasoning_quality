"""Reproducibility records: fitted knots, flagging config, constant-column drops,
the dedicated headline bootstrap stream and the retained-mass count columns."""
import numpy as np
import pandas as pd
import pytest

from tests.test_regime_outputs import raw_records, FAST as REGIME_FAST

try:
    import sklearn  # noqa: F401
except ModuleNotFoundError as exc:
    pytest.skip(f"scikit-learn not installed: {exc}", allow_module_level=True)

from analysis import flagging as fl
from analysis import predictive_value as pv
from analysis import regimes
from analysis import retained_mass as rm
from tests.test_analysis_flagging import make_records as flag_records
from tests.test_analysis_predictive_value import FAST, make_records


def test_regimes_report_records_fitted_spline_knots():
    data = pv.prepare(raw_records())[0]
    report = regimes.adjusted_failure_by_regime(data, cfg=REGIME_FAST)
    knots = report["fitted_knots"]
    assert set(knots) == set(report["fitted_features"]["spline"])
    assert all(len(v) == REGIME_FAST.n_knots for v in knots.values())


def test_flagging_report_records_logistic_settings_and_train_counts():
    data, info = pv.prepare(flag_records(n_q=120))
    report = fl.build_report(data, info, n_boot=20)
    cfg = report["config"]
    assert cfg["logistic_C"] == 1.0 and cfg["logistic_max_iter"] == 5000
    train_ids, _ = pv.split_questions(data["question_id"], cfg["seed"], cfg["test_frac"])
    train = data[data["question_id"].isin(set(train_ids))]
    assert cfg["train_rows"] == len(train)
    assert cfg["train_questions"] == len(train_ids)
    assert cfg["train_failure_prevalence"] == pytest.approx(float(train["y"].mean()))


def test_report_records_constant_columns_dropped_by_varying():
    raw = make_records("r_indep", n_q=60).assign(correct_qonly=0.0)
    data, info = pv.prepare(raw)
    report, _ = pv.build_report(data, info, FAST, skip_refit=True)
    dropped = report["settings"]["dropped_constant_columns"]
    assert all("correct_qonly" in cols for cols in dropped.values())
    assert set(dropped) == set(pv.model_specs())


def test_headline_bootstrap_seed_is_recorded():
    data, info = pv.prepare(make_records("r_indep", n_q=60))
    report, _ = pv.build_report(data, info, FAST, skip_refit=True)
    assert report["settings"]["headline_bootstrap_seed"] == FAST.seed + pv.HEADLINE_SEED_OFFSET


def test_headline_stream_is_independent_of_per_subset_draws(monkeypatch):
    seen = []
    real = pv.gains_with_ci

    def spy(question_ids, losses, n_boot, rng):
        seen.append((len(set(np.asarray(question_ids).tolist())), rng.bit_generator.state["state"]["state"]))
        return real(question_ids, losses, n_boot, rng)
    monkeypatch.setattr(pv, "gains_with_ci", spy)
    data, info = pv.prepare(make_records("r_indep", n_q=60))
    pv.build_report(data, info, FAST, skip_refit=True)
    n_test_q = max(n for n, _ in seen)
    headline_states = [s for n, s in seen if n == n_test_q]
    fresh = np.random.default_rng(FAST.seed + pv.HEADLINE_SEED_OFFSET).bit_generator.state["state"]["state"]
    assert fresh in headline_states


def test_retained_mass_separates_dropped_from_unknown():
    df = pd.DataFrame({"model": ["a"] * 4, "benchmark": ["b"] * 4,
                       "condition": ["c"] * 4,
                       "topk_mass": [0.95, 0.5, np.nan, 0.99],
                       "tail_mass": [np.nan] * 4})
    row = rm.dropped_counts(df, 0.9).iloc[0]
    assert (row["n_rows"], row["n_kept"], row["n_dropped"], row["n_unknown"]) == (4, 2, 1, 1)
    assert row["n_not_kept"] == 2
    text = rm.render_markdown(rm.build_report(df, 0.9))
    assert "dropped (known, below threshold)" in text and "unknown (not kept)" in text
