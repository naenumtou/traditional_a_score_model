import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.logistic_regression import build_logistic_model, calculate_vif, eliminate_backward, find_violation, predict_pd


def build_table(rows):
    table = pd.DataFrame(rows, columns = ["factor", "coefficient", "z", "p_value", "vif"])
    const = pd.DataFrame([{"factor": "const", "coefficient": 1.0, "z": 0.1, "p_value": 0.9, "vif": np.nan}])
    return pd.concat([const, table], ignore_index = True)


def test_vif_matches_statsmodels():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.normal(size = (500, 3)) + 2, columns = list("abc"))
    data["c"] += data["a"]
    design = sm.add_constant(data)
    expected = [variance_inflation_factor(design.to_numpy(), i) for i in [1, 2, 3]]
    assert calculate_vif(data, list("abc")).tolist() == pytest.approx(expected)
    assert calculate_vif(data, ["a"]).tolist() == pytest.approx([1.0])


def test_p_value_rule_comes_first():
    table = build_table([["a", 0.1, 1.0, 0.30, 1.0], ["b", -0.1, -0.5, 0.60, 1.0], ["c", -1.0, -9.0, 0.0, 8.0]])
    assert find_violation(table) == {"factor": "b", "reason": "p-value >= 0.05"}


def test_vif_rule_drops_lowest_z_among_violators():
    table = build_table([["a", -1.0, -9.0, 0.0, 6.0], ["b", -1.0, -7.0, 0.0, 9.0], ["c", 1.0, 3.0, 0.01, 1.0]])
    assert find_violation(table) == {"factor": "b", "reason": "VIF > 5"}


def test_sign_rule_and_stop():
    good = ["a", -1.0, -3.0, 0.01, 1.0]
    assert find_violation(build_table([good, ["b", 1.0, 9.0, 0.0, 1.0]]))["reason"] == "Coefficient >= 0"
    assert find_violation(build_table([good])) is None


def test_elimination_removes_wrong_sign_and_keeps_signal():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.normal(size = (5000, 2)), columns = ["good", "wrong"])
    odds = np.exp(-1 - data["good"] + 0.5 * data["wrong"])
    data["TARGET"] = (rng.uniform(size = 5000) < odds / (1 + odds)).astype(int)
    iv_table = pd.DataFrame({"factor": ["good", "wrong"], "iv": [0.3, 0.1]})
    model = eliminate_backward(data, ["good", "wrong"], iv_table)
    assert model["factors"] == ["good"]
    assert model["log"]["dropped_factor"].tolist() == ["wrong"]
    assert model["log"]["factors_remaining"].tolist() == [1]
    predicted = predict_pd(data, build_logistic_model(model["table"]))
    assert predicted.to_numpy() == pytest.approx(np.asarray(model["result"].predict()))
