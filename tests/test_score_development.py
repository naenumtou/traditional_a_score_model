import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.features_selection import build_binning_model, build_binning_table, fit_binners, transform_woe
from src.logistic_regression import predict_pd
from src.score_development import build_band_table, build_implied_band_table, build_scorecard, calculate_scaling, fit_bands, score_applications

MODEL = {"factors": ["a", "b"], "intercept": -2.4, "coefficients": pd.Series({"a": -0.8, "b": -0.5})}


def build_sample():
    rng = np.random.default_rng(42)
    data = pd.DataFrame({"a": rng.normal(size = 4000), "b": rng.choice(["x", "y"], 4000)})
    data.loc[:200, "a"] = np.nan
    data["TARGET"] = (rng.uniform(size = 4000) < 1 / (1 + np.exp(1.5 + data["a"].fillna(0) + (data["b"] == "x")))).astype(int)
    return data


def test_scaling_constants():
    scaling = calculate_scaling()
    assert scaling["factor"] == pytest.approx(28.85, abs = 0.01)
    assert scaling["offset"] == pytest.approx(487.12, abs = 0.01)


def test_points_sum_to_scaling_formula():
    data = build_sample()
    binners = fit_binners(data, ["a", "b"], "TARGET")
    binning = build_binning_model(binners, ["a", "b"])
    tables = pd.concat([build_binning_table(binners[name]) for name in ["a", "b"]])
    scorecard = build_scorecard(tables, binning, MODEL)
    woe = transform_woe(data, binning)
    scores = score_applications(woe, scorecard, MODEL)
    pd_model, scaling = predict_pd(woe, MODEL), calculate_scaling()
    expected = scaling["offset"] + scaling["factor"] * np.log((1 - pd_model) / pd_model)
    assert scores["score_unrounded"].to_numpy() == pytest.approx(expected.to_numpy())
    assert (scores["score"] - scores["score_unrounded"]).abs().max() <= 0.5 * 2 + 1e-9
    assert (scorecard[scorecard["kind"] == "Missing"]["factor"]).tolist() == ["a", "b"]


def test_bands_merge_tails_and_reversals():
    # Bands of 20 points: 2% tail, then default rates 30%, 10%, 20%, 5%
    rows = [(505, 20, 10), (525, 245, 74), (545, 245, 25), (565, 245, 49), (585, 245, 12)]
    data = pd.concat([
        pd.DataFrame({"score": score, "TARGET": np.r_[np.ones(bads), np.zeros(n - bads)]}) for score, n, bads in rows
    ], ignore_index = True)
    bands = fit_bands(data, data)
    assert bands["start_edges"] == [520, 540, 560, 580]
    assert bands["edges"] == [540, 580]
    table = build_band_table(data, bands["edges"])
    assert table["n"].sum() == 1000
    assert table["score_range"].tolist() == ["< 540", "540 to 579", ">= 580"]
    assert table[["cum_bad_%", "cum_good_%"]].iloc[-1].tolist() == pytest.approx([100, 100])


def test_implied_table_uses_band_pd():
    table = build_implied_band_table(pd.Series([500] * 10 + [600] * 30), [550], pd.Series({1: 0.2, 2: 0.1}))
    assert table["bads"].tolist() == pytest.approx([2, 3])
    assert table["goods"].tolist() == pytest.approx([8, 27])
