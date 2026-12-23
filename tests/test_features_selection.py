import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.features_selection import apply_bin_changes, build_binning_table, build_iv_table, classify_iv, cluster_factors, fit_binners


def test_iv_class_boundaries():
    classes = [classify_iv(iv) for iv in [0.019, 0.02, 0.1, 0.3, 0.5, 0.51]]
    assert classes == ["Not useful", "Weak", "Medium", "Strong", "Strong", "Suspicious"]


def test_same_bad_rate_gives_zero_iv():
    data = pd.DataFrame({"group": ["a", "b"] * 500, "TARGET": ([0] * 2 + [1] * 2) * 250})
    table = build_iv_table(fit_binners(data, ["group"], "TARGET"))
    assert table["iv"].iloc[0] == pytest.approx(0)


def test_missing_and_special_are_separate():
    values = np.r_[np.arange(800.0), np.full(100, 365243.0), np.full(100, np.nan)]
    data = pd.DataFrame({"DAYS_EMPLOYED": values, "TARGET": np.arange(1000) % 3 == 0})
    binner = fit_binners(data, ["DAYS_EMPLOYED"], "TARGET")["DAYS_EMPLOYED"]
    counts = binner.binning_table.build().set_index("Bin")["Count"]
    assert counts["Special"] == 100 and counts["Missing"] == 100


def test_small_missing_bin_gets_zero_woe():
    values = np.r_[np.arange(995.0), np.full(5, np.nan)]
    data = pd.DataFrame({"x": values, "TARGET": np.r_[np.arange(995) % 4 == 0, [1, 1, 1, 1, 0]].astype(int)})
    table = build_binning_table(fit_binners(data, ["x"], "TARGET")["x"])
    assert table.loc[table["kind"] == "Missing", "woe"].item() == 0
    assert table["count"].sum() == 1000


def test_rare_categories_are_labelled():
    data = pd.DataFrame({"c": ["a"] * 500 + ["b"] * 495 + ["z"] * 5, "TARGET": ([0, 0, 1] * 334)[:1000]})
    data.loc[500:700, "TARGET"] = 1
    table = build_binning_table(fit_binners(data, ["c"], "TARGET")["c"])
    assert table.loc[table["kind"] == "Rare categories", "bin"].item() == "z"


def test_fixed_splits_are_kept_below_minimum_size():
    data = pd.DataFrame({"x": np.arange(1000.0), "TARGET": np.arange(1000) % 5 == 0})
    changed = apply_bin_changes(data, fit_binners(data, ["x"], "TARGET"), {"x": [20.0, 500.0]})
    assert changed["log"]["splits_match"].all()
    assert changed["log"]["bins_after"].item() == 3


def test_cluster_selection_respects_missing_limit():
    rng = np.random.default_rng(42)
    base, other = rng.normal(size = (2, 2000))
    woe = pd.DataFrame({
        "a": base, "b": base + 0.1 * rng.normal(size = 2000),
        "c": other, "d": other + 0.1 * rng.normal(size = 2000)
    })
    iv_table = pd.DataFrame({"factor": list("abcd"), "iv": [0.4, 0.2, 0.3, 0.1], "missing_%": [50, 30, 60, 31]})
    assert cluster_factors(woe, iv_table, list("abcd"))["selected"] == ["b"]
