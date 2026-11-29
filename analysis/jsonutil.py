"""Strict JSON output shared by the analysis writers.

``jsonable`` maps nan/inf and pd.NA/NaT to None, numpy scalars/arrays and tuples
to Python values, and converts non-string dict keys (including numpy ones) to
str. ``dumps_strict`` serializes with ``allow_nan=False`` so a stray nan can
never reach the file as the non-standard ``NaN`` token.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd


def _key(key):
    if isinstance(key, np.generic):
        key = key.item()
    return key if isinstance(key, str) else str(key)


def jsonable(value):
    """Recursively convert ``value`` to strict-JSON-safe Python values."""
    if isinstance(value, dict):
        return {_key(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps_strict(value, indent: int = 2) -> str:
    return json.dumps(jsonable(value), indent=indent, allow_nan=False)
