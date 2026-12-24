import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.data_preparation import bin_values
from src.score_evaluation import calculate_auc, calculate_gini, calculate_iv, calculate_psi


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
