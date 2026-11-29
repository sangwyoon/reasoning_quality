"""Round 4: degenerate mixed fits, unaudited leakage rows, stale assemble outputs, requirements."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from analysis import assemble, inference
from test_inference import fixture_data, multi_subtask_data

ROOT = Path(__file__).resolve().parent.parent


def _cells(scales, seed=0):
    s = np.log(scales)
    return pd.DataFrame({"benchmark": "b", "subtask_id": "b/x", "scale_b": scales, "s": s,
                         "s2": s ** 2, "value": np.random.default_rng(seed).normal(size=len(s))})


def test_single_subtask_fit_is_flagged_and_carries_a_t_p_value():
    result = inference.mixed_fit(_cells([1., 3., 9., 27., 81.]), "necessity")
    assert result["n_subtasks"] == 1 and result["residual_df"] == 2
    assert result["degenerate_random_effect"] is True
    signed = -result["beta2"] / result["se_beta2"]
    assert result["p_directional_t"] == pytest.approx(stats.t.sf(signed, 2))
    assert result["p_two_sided_t"] == pytest.approx(2 * stats.t.sf(abs(signed), 2))
    assert result["p_two_sided_t"] > result["p_two_sided_normal"]


def test_non_degenerate_fit_has_counts_but_no_t_p_value():
    cells = inference.subtask_means(multi_subtask_data(), "necessity")
    result = inference.mixed_fit(cells, "necessity")
    assert result["n_subtasks"] == 8 and result["residual_df"] == len(cells) - 3
    assert result["degenerate_random_effect"] is False and "p_two_sided_t" not in result
    signed = -result["beta2"] / result["se_beta2"]
    assert result["p_directional_normal"] == pytest.approx(stats.norm.sf(signed))


def test_failed_single_specification_is_not_reported_as_both():
    result = inference.mixed_fit(_cells([1., 3., 9.]), "necessity")
    assert "both" not in result["error"] and "subtask_only" in result["error"]
    assert result["n_subtasks"] == 1 and result["residual_df"] == 0


def test_unaudited_items_excluded_from_leakage_subset_are_counted():
    data = fixture_data().assign(robustness=0.)
    data["leakage"] = pd.Series([False] * len(data), dtype=object)
    data.loc[data.index[:8], "leakage"] = None
    data.loc[data.index[8:12], "leakage"] = True
    report = inference.build_report(data, outcomes=("necessity",), spline_df=None)
    assert report["config"]["n_unaudited_excluded"] == 8


def test_no_leakage_column_reports_no_unaudited_count():
    report = inference.build_report(fixture_data().assign(robustness=0.),
                                    outcomes=("necessity",), spline_df=None)
    assert report["config"]["n_unaudited_excluded"] is None


@pytest.mark.parametrize("stale", ["assembly.json", "table4.csv", "retained_mass.csv"])
def test_assemble_refuses_an_output_directory_holding_its_outputs(monkeypatch, tmp_path, stale):
    (tmp_path / stale).write_text("old")

    def must_not_build(*a, **k):
        raise AssertionError("tables were built before the output check")

    monkeypatch.setattr(assemble, "build_tables", must_not_build)
    with pytest.raises(SystemExit, match=re.escape(stale)):
        assemble.main(["--models", "m.json", "--benchmarks", "mmlu", "--out", str(tmp_path)])
    assert (tmp_path / stale).read_text() == "old"


def test_assemble_accepts_a_directory_with_unrelated_files(monkeypatch, tmp_path):
    (tmp_path / "notes.txt").write_text("keep")
    monkeypatch.setattr(assemble, "build_tables", lambda *a, **k: {})
    assert assemble.main(["--models", "m.json", "--benchmarks", "mmlu",
                          "--out", str(tmp_path)]) == 0


def test_analysis_requirements_include_dotenv():
    names = [re.split(r"[<>=]", line)[0].strip() for line in
             (ROOT / "requirements-analysis.txt").read_text().splitlines()
             if line and not line.startswith("#")]
    assert "python-dotenv" in names
