import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.data_preparation import bin_values
from src.score_evaluation import calculate_auc, calculate_gini, calculate_iv, calculate_ks, calculate_psi, classify_metric, evaluate_factors


def test_psi_identical_is_zero():
    counts = pd.Series([10, 20, 70])
    assert calculate_psi(counts, counts * 3) == pytest.approx(0)


def test_psi_known_value():
    base, compare = pd.Series([50, 50]), pd.Series([80, 20])
    assert calculate_psi(base, compare) == pytest.approx(0.3 * np.log(1.6) - 0.3 * np.log(0.4))


def test_iv_same_bad_rate_is_zero():
    assert calculate_iv(pd.Series([90, 180, 270]), pd.Series([10, 20, 30])) == pytest.approx(0)


def test_bins_keep_missing_apart_and_zero_mass():
    base = pd.Series([0.0] * 95 + list(range(1, 16)) + [np.nan] * 5)
    bins = bin_values(base, base)
    assert (bins == "Missing").sum() == 5
    assert bins[base == 0].nunique() == 1
    assert bins.nunique() >= 3


def test_gini_perfect_separation():
    assert calculate_gini(pd.Series([0, 100]), pd.Series([10, 0])) == pytest.approx(1)


def test_gini_same_bad_rate_is_zero():
    assert calculate_gini(pd.Series([90, 180, 270]), pd.Series([10, 20, 30])) == pytest.approx(0)


def test_auc_known_value():
    assert calculate_auc(pd.Series([50, 50]), pd.Series([80, 20])) == pytest.approx(0.65)


def test_ks_known_values():
    assert calculate_ks(pd.Series([50, 50]), pd.Series([80, 20])) == pytest.approx(0.3)
    assert calculate_ks(pd.Series([90, 180]), pd.Series([10, 20])) == pytest.approx(0)


def test_traffic_light_boundaries():
    cases = [
        ("AUC", 0.701, "Pass"), ("AUC", 0.70, "Monitor"), ("AUC", 0.60, "Fail"),
        ("Gini", 0.40, "Monitor"), ("KS", 0.3376, "Fail"), ("KS", 0.3406, "Monitor"),
        ("PSI", 0.10, "Pass"), ("PSI", 0.25, "Monitor"), ("CSI", 0.251, "Fail"),
        ("IV decrease", -0.2, "Pass"), ("IV decrease", 0.25, "Pass"), ("IV decrease", 0.51, "Fail")
    ]
    assert [classify_metric(metric, value, 1000) for metric, value, _ in cases] == [result for *_, result in cases]
    assert classify_metric("PSI", 0.0, 29) == "Inconclusive"


def test_identical_samples_have_no_csi_and_no_iv_change():
    data = pd.DataFrame({"x": [0.5, -0.5] * 100, "TARGET": ([0, 1, 0, 0] * 50)})
    result = evaluate_factors({"dev": data, "validation": data, "oot": data[["x"]]}, ["x"]).set_index("sample")
    assert result["csi"].tolist() == pytest.approx([0, 0])
    assert result.loc["validation", "iv_change"] == pytest.approx(0)
    assert pd.isna(result.loc["oot", "iv"])
