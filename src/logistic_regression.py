import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import BinaryResultsWrapper

from src.config import P_VALUE_MAX, TARGET_COL, VIF_MAX


def fit_logit(
    woe: pd.DataFrame,
    factors: list
) -> BinaryResultsWrapper:

    """
    Fit a logistic regression on WoE factors.

    Description:
        Models the probability of TARGET = 1 with an intercept, by
        maximum likelihood and without weights. Stops when the optimiser
        does not converge.

    Args:
        woe (pd.DataFrame)                  : WoE of the development sample, with TARGET.
        factors (list)                      : Factors in the model.

    Returns:
        BinaryResultsWrapper: Fitted statsmodels result.
    """

    design = sm.add_constant(woe[factors].astype(float), has_constant = "raise")
    result = sm.Logit(woe[TARGET_COL].astype(int), design).fit(disp = 0)
    if not result.mle_retvals["converged"]:
        raise RuntimeError(f"Logit did not converge with factors {factors}")

    return result


def calculate_vif(
    woe: pd.DataFrame,
    factors: list
) -> pd.Series:

    """
    Variance inflation factor of every factor.

    Description:
        The diagonal of the inverse correlation matrix, which equals
        1 / (1 - R2) of each factor regressed on the others with a
        constant. The constant itself has no VIF here.

    Args:
        woe (pd.DataFrame)                  : WoE of the development sample.
        factors (list)                      : Factors in the model.

    Returns:
        pd.Series: VIF per factor.
    """

    correlation = np.corrcoef(woe[factors].to_numpy(dtype = float), rowvar = False)

    return pd.Series(np.diag(np.linalg.inv(np.atleast_2d(correlation))), index = factors, name = "vif")


def build_model_table(
    result: BinaryResultsWrapper,
    vif: pd.Series,
    iv_table: pd.DataFrame
) -> pd.DataFrame:

    """
    Summarise a fitted model.

    Description:
        The intercept comes first, without VIF and IV. The factors follow
        by |z|, most significant first.

    Args:
        result (BinaryResultsWrapper)       : Output of fit_logit().
        vif (pd.Series)                     : Output of calculate_vif().
        iv_table (pd.DataFrame)             : IV per factor.

    Returns:
        pd.DataFrame: factor, coefficient, std_error, z, p_value, vif and iv.
    """

    table = pd.DataFrame({
        "coefficient": result.params,
        "std_error": result.bse,
        "z": result.tvalues,
        "p_value": result.pvalues,
        "vif": vif,
        "iv": iv_table.set_index("factor")["iv"].reindex(vif.index)
    }).rename_axis("factor")
    order = table.drop(index = "const")["z"].abs().sort_values(ascending = False).index

    return table.loc[["const", *order]].reset_index()


def find_violation(
    table: pd.DataFrame
) -> dict | None:

    """
    Find the next factor to drop.

    Description:
        Checks the rules in order: p-value, VIF, coefficient sign. Within
        the first broken rule, the factor with the lowest |z| goes. For
        the p-value rule this is the factor with the highest p-value.

    Args:
        table (pd.DataFrame)                : Output of build_model_table().

    Returns:
        dict | None: factor (str) and reason (str), or None when every rule holds.
    """

    factors = table[table["factor"] != "const"]
    rules = {
        f"p-value >= {P_VALUE_MAX:g}": factors["p_value"] >= P_VALUE_MAX,
        f"VIF > {VIF_MAX:g}": factors["vif"] > VIF_MAX,
        "Coefficient >= 0": factors["coefficient"] >= 0
    }
    for reason, is_broken in rules.items():
        if is_broken.any():
            weakest = factors.loc[is_broken, "z"].abs().idxmin()
            return {"factor": factors.loc[weakest, "factor"], "reason": reason}

    return None


def eliminate_backward(
    woe: pd.DataFrame,
    factors: list,
    iv_table: pd.DataFrame
) -> dict:

    """
    Remove one factor per iteration until every rule holds.

    Description:
        Refits after each removal. The log holds the values of the
        dropped factor in the model it was dropped from.

    Args:
        woe (pd.DataFrame)                  : WoE of the development sample, with TARGET.
        factors (list)                      : Starting factors.
        iv_table (pd.DataFrame)             : IV per factor.

    Returns:
        dict: {
            "result" : BinaryResultsWrapper - candidate model,
            "table" : pd.DataFrame - candidate model table,
            "start_table" : pd.DataFrame - model table with all starting factors,
            "factors" : list - factors of the candidate model,
            "log" : pd.DataFrame - one row per dropped factor
        }
    """

    remaining, log, start_table = list(factors), [], None
    while remaining:
        result = fit_logit(woe, remaining)
        table = build_model_table(result, calculate_vif(woe, remaining), iv_table)
        start_table = table if start_table is None else start_table
        violation = find_violation(table)
        if violation is None:
            break

        # Drop the factor and record why
        remaining.remove(violation["factor"])
        dropped = table.set_index("factor").loc[violation["factor"]]
        log.append({
            "iteration": len(log) + 1,
            "dropped_factor": violation["factor"],
            "reason": violation["reason"],
            "coefficient": dropped["coefficient"],
            "p_value": dropped["p_value"],
            "vif": dropped["vif"],
            "iv": dropped["iv"],
            "factors_remaining": len(remaining)
        })
    if not remaining:
        raise RuntimeError("Every factor was eliminated")

    columns = [
        "iteration", "dropped_factor", "reason", "coefficient", "p_value", "vif", "iv", "factors_remaining"
    ]

    return {
        "result": result,
        "table": table,
        "start_table": start_table,
        "factors": remaining,
        "log": pd.DataFrame(log, columns = columns)
    }


def list_available_factors(
    iv_table: pd.DataFrame,
    cluster_table: pd.DataFrame,
    factors: list
) -> pd.DataFrame:

    """
    List the factors that can still be forced into the model.

    Description:
        Every factor that passed the nb02 selection and is not in the
        model, with its cluster and the model factors of that cluster.

    Args:
        iv_table (pd.DataFrame)             : IV table of nb02, with the selection column.
        cluster_table (pd.DataFrame)        : Cluster table of nb02.
        factors (list)                      : Factors in the model.

    Returns:
        pd.DataFrame: factor, iv, missing_%, cluster and model_factor_in_cluster, highest IV first.
    """

    in_model = cluster_table[cluster_table["factor"].isin(factors)].groupby("cluster")["factor"].agg(", ".join)
    is_available = (iv_table["selection"] == "Selected") & ~iv_table["factor"].isin(factors)
    result = iv_table.loc[is_available, ["factor", "iv", "missing_%"]].merge(
        cluster_table[["factor", "cluster"]], on = "factor", validate = "one_to_one"
    )
    result["model_factor_in_cluster"] = result["cluster"].map(in_model).fillna("None")

    return result.sort_values("iv", ascending = False, ignore_index = True)


def build_logistic_model(
    table: pd.DataFrame
) -> dict:

    """
    Collect what is needed to apply the final model.

    Description:
        Keeps the estimates only. The statsmodels result is not stored,
        because it carries the development sample.

    Args:
        table (pd.DataFrame)                : Output of build_model_table().

    Returns:
        dict: {
            "factors" : list - factors of the model,
            "intercept" : float - intercept,
            "coefficients" : pd.Series - coefficient per factor
        }
    """

    coefficients = table.set_index("factor")["coefficient"]
    factors = [factor for factor in coefficients.index if factor != "const"]

    return {"factors": factors, "intercept": float(coefficients["const"]), "coefficients": coefficients[factors]}


def predict_pd(
    woe: pd.DataFrame,
    model: dict
) -> pd.Series:

    """
    Predict the probability of default.

    Description:
        PD = 1 / (1 + exp(-(intercept + sum of coefficient * WoE))).

    Args:
        woe (pd.DataFrame)                  : WoE of any sample.
        model (dict)                        : Output of build_logistic_model().

    Returns:
        pd.Series: PD per row.
    """

    log_odds = model["intercept"] + woe[model["factors"]].astype(float) @ model["coefficients"]

    return (1 / (1 + np.exp(-log_odds))).rename("pd")
