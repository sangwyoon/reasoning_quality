"""Strict JSON: shared helper and every analysis JSON writer."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from analysis import jsonutil


def strict(text):
    def refuse(name):
        raise AssertionError(f"non-strict JSON constant {name}")
    return json.loads(text, parse_constant=refuse)


POISON = {"nan": float("nan"), "inf": -np.inf, "np": np.float64("nan"),
          "na": pd.NA, np.int64(3): np.arange(2), "tuple": (1, np.int32(2)),
          "nested": [{np.float64(1.5): float("inf")}]}


def test_jsonable_handles_nonfinite_numpy_tuples_and_keys():
    out = jsonutil.jsonable(POISON)
    assert out == {"nan": None, "inf": None, "np": None, "na": None, "3": [0, 1],
                   "tuple": [1, 2], "nested": [{"1.5": None}]}
    assert jsonutil.jsonable(np.bool_(True)) is True
    assert jsonutil.jsonable(pd.NaT) is None


def test_dumps_strict_never_emits_nan_tokens():
    text = jsonutil.dumps_strict(POISON)
    assert "NaN" not in text and "Infinity" not in text
    assert strict(text)["nan"] is None


def test_dumps_strict_rejects_unserializable_objects():
    with pytest.raises(TypeError):
        jsonutil.dumps_strict({"x": object()})


def _read_all(folder):
    files = sorted(folder.glob("*.json"))
    assert files
    return [strict(f.read_text()) for f in files]


def test_scale_fits_and_table4_and_retained_mass_writers_are_strict(tmp_path):
    from analysis import retained_mass as rm
    from analysis import scale_fits as sf
    from analysis import table4
    from tests.test_analysis_retained_mass import make_df
    from tests.test_analysis_table4 import make_records

    report = sf.build_report(make_records(n_q=12, n_sub=4), n_boot=5)
    sf.write_outputs(dict(report, poison=POISON), tmp_path / "sf")
    table = table4.build_table(make_records(n_q=12, n_sub=4), n_boot=10, seed=0)
    table4.write_outputs(table, dict(level=99.0, decimals=2, poison=POISON), tmp_path / "t4")
    mass = rm.build_report(make_df())
    rm.write_outputs(dict(mass, poison=POISON), tmp_path / "rm")
    for name in ("sf", "t4", "rm"):
        _read_all(tmp_path / name)


def test_predictive_regime_and_flagging_writers_are_strict(tmp_path):
    try:
        import sklearn  # noqa: F401
    except ModuleNotFoundError as exc:  # only a missing package skips
        pytest.skip(f"scikit-learn not installed: {exc}")
    from analysis import flagging as fl
    from analysis import predictive_value as pv
    from analysis import regimes
    from tests.test_analysis_flagging import run
    from tests.test_analysis_predictive_value import make_records

    data, info = pv.prepare(make_records("r_indep", n_q=120))
    cfg = pv.Config(seed=1, n_knots=4, c_grid=(1.0,), inner_folds=3, n_boot=20, n_splits=0)
    report, split = pv.build_report(data, info, cfg, skip_refit=True)
    pv.write_outputs(dict(report, poison=POISON), split, tmp_path / "pv")
    regimes.write_outputs(dict(regimes.build_report(data, cfg, info), poison=POISON),
                          tmp_path / "rg")
    from tests.test_analysis_flagging import make_records as flag_records
    fl.write_outputs(dict(run(flag_records(n_q=100)), poison=POISON), tmp_path / "fl")
    for name in ("pv", "rg", "fl"):
        _read_all(tmp_path / name)


def test_inference_and_diagnostics_cli_outputs_are_strict(tmp_path):
    from analysis import inference
    from tests.test_inference import fixture_data

    data = fixture_data().assign(robustness=lambda d: -d["necessity"].abs())
    path = tmp_path / "items.csv"
    data.to_csv(path, index=False)
    assert inference.main(["--input", str(path), "--out", str(tmp_path / "inf"),
                           "--spline-df", "4"]) == 0
    _read_all(tmp_path / "inf")
