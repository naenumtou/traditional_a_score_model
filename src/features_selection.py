import pickle

import numpy as np
import pandas as pd
from optbinning import OptimalBinning
from varclushi_opt import VarClusHi_Opt

from src.config import (
    CAT_CUTOFF,
    DAYS_SPECIAL,
    ID_COL,
    IV_START,
    IV_SUSPICIOUS,
    MAX_EIGVAL2,
    MAX_N_BINS,
    MAX_SELECTED_MISSING,
    MIN_BIN_SIZE,
    MIN_SPECIAL_SHARE,
    SAMPLE_COL,
    TARGET_COL
)

# Lower bound of each IV class above "Not useful"
IV_CLASSES = {"Weak": IV_START, "Medium": 0.10, "Strong": 0.30, "Suspicious": IV_SUSPICIOUS}

# Factors with special codes
SPECIAL_CODES = {"DAYS_EMPLOYED": [DAYS_SPECIAL]}


def prepare_values(
    values: pd.Series
) -> np.ndarray:

    """
    Convert a factor to the array format of optbinning.

    Description:
        Numeric columns become floats. Text columns become objects with
        NaN for missing values.

    Args:
        values (pd.Series)                  : Factor values.

    Returns:
        np.ndarray: Values for fit() and transform().
    """

    if pd.api.types.is_numeric_dtype(values):
        return values.to_numpy(dtype = float, na_value = np.nan)

    return values.astype(object).where(values.notna(), np.nan).to_numpy()


def fit_binner(
    values: pd.Series,
    target: pd.Series,
    user_splits: list | None = None
) -> OptimalBinning:

    """
    Fit the optimal binning of one factor.

    Description:
        Numeric factors get an ascending or descending event rate trend.
        Categories below CAT_CUTOFF are grouped by optbinning into one
        extra bin, which may be smaller than MIN_BIN_SIZE. With
        user_splits, the bins are fixed to the given split points or
        category groups, without size or trend constraints.

    Args:
        values (pd.Series)                  : Factor values of the dev sample.
        target (pd.Series)                  : TARGET of the dev sample.
        user_splits (list | None)           : Split points, or one list of categories per bin (Default: None).

    Returns:
        OptimalBinning: Fitted binner.
    """

    settings = {"name": values.name, "min_bin_size": MIN_BIN_SIZE, "max_n_bins": MAX_N_BINS}
    if pd.api.types.is_numeric_dtype(values):
        settings.update({
            "dtype": "numerical",
            "monotonic_trend": "auto_asc_desc",
            "special_codes": SPECIAL_CODES.get(values.name)
        })
    else:
        settings.update({"dtype": "categorical", "cat_cutoff": None if user_splits else CAT_CUTOFF})
    if user_splits:
        # The given bins are final, so the automatic constraints must not reject them
        settings.update({
            "user_splits": user_splits,
            "user_splits_fixed": [True] * len(user_splits),
            "min_bin_size": None,
            "max_n_bins": None
        })
        if settings["dtype"] == "numerical":
            settings["monotonic_trend"] = None

    return OptimalBinning(**settings).fit(prepare_values(values), target.to_numpy(dtype = int))


def fit_binners(
    dev: pd.DataFrame,
    factors: list,
    target_col: str
) -> dict:

    """
    Fit the optimal binning of every candidate factor.

    Description:
        Uses the dev sample only.

    Args:
        dev (pd.DataFrame)                  : Development sample.
        factors (list)                      : Factors to bin.
        target_col (str)                    : Target column.

    Returns:
        dict: Fitted binners, keyed by factor.
    """

    return {factor: fit_binner(dev[factor], dev[target_col]) for factor in factors}


def classify_iv(
    iv: float
) -> str:

    """
    Give the IV class.

    Description:
        A value on a boundary belongs to the higher class, except that
        only values above IV_SUSPICIOUS are suspicious.

    Args:
        iv (float)                          : Information value.

    Returns:
        str: Not useful, Weak, Medium, Strong or Suspicious.
    """

    if iv > IV_CLASSES["Suspicious"]:
        return "Suspicious"
    for name in ["Strong", "Medium", "Weak"]:
        if iv >= IV_CLASSES[name]:
            return name

    return "Not useful"


def build_iv_table(
    binners: dict
) -> pd.DataFrame:

    """
    Summarise the binning of every factor.

    Description:
        The IV is the total of the optbinning table, including the
        missing and special bins. Bins counts the regular bins only.

    Args:
        binners (dict)                      : Output of fit_binners().

    Returns:
        pd.DataFrame: One row per factor, highest IV first.
    """

    rows = []
    for factor, binner in binners.items():
        table = binner.binning_table.build()
        missing = table.loc[table["Bin"].astype(str) == "Missing", "Count (%)"]
        iv = float(table.loc["Totals", "IV"])
        rows.append({
            "factor": factor,
            "dtype": binner.dtype,
            "bins": len(table) - 3, #Without special, missing and total rows
            "missing_%": float(missing.iloc[0] * 100),
            "iv": iv,
            "iv_class": classify_iv(iv),
            "status": binner.status
        })

    return pd.DataFrame(rows).sort_values("iv", ascending = False, ignore_index = True)


def summarise_iv_classes(
    iv_table: pd.DataFrame
) -> pd.DataFrame:

    """
    Count factors per IV class.

    Description:
        Shows every class, also when it holds no factor.

    Args:
        iv_table (pd.DataFrame)             : Output of build_iv_table().

    Returns:
        pd.DataFrame: One row per IV class.
    """

    names = ["Not useful", *IV_CLASSES]
    ranges = ["< 0.02", "0.02 to 0.1", "0.1 to 0.3", "0.3 to 0.5", "> 0.5"]
    counts = iv_table["iv_class"].value_counts().reindex(names, fill_value = 0)

    return pd.DataFrame({"iv_class": names, "iv_range": ranges, "factors": counts.to_numpy()})


def count_passing_factors(
    iv_table: pd.DataFrame,
    cutoffs: list
) -> pd.DataFrame:

    """
    Count the factors that pass each IV cutoff.

    Description:
        Supports the choice of the cutoff by the project owner.

    Args:
        iv_table (pd.DataFrame)             : Output of build_iv_table().
        cutoffs (list)                      : Cutoffs to compare.

    Returns:
        pd.DataFrame: One row per cutoff.
    """

    return pd.DataFrame([
        {"cutoff": cutoff, "factors_passing": int((iv_table["iv"] >= cutoff).sum())} for cutoff in cutoffs
    ])


def select_factors(
    iv_table: pd.DataFrame,
    cutoff: float
) -> pd.DataFrame:

    """
    Mark the factors that go on to the bin review.

    Description:
        A factor is selected when its IV reaches the cutoff and it has at
        least two regular bins. A factor with a single regular bin only
        separates missing from non-missing values.

    Args:
        iv_table (pd.DataFrame)             : Output of build_iv_table().
        cutoff (float)                      : IV cutoff confirmed by the project owner.

    Returns:
        pd.DataFrame: The IV table with a selection column.
    """

    result = iv_table.copy()
    result["selection"] = np.select(
        [result["iv"] < cutoff, result["bins"] < 2],
        ["Below cutoff", "Single bin"],
        default = "Selected"
    )

    return result


def build_binning_table(
    binner: OptimalBinning
) -> pd.DataFrame:

    """
    Give the readable binning table of one factor.

    Description:
        Missing and special bins use their empirical WoE, or 0 when they
        hold less than MIN_SPECIAL_SHARE of the sample, no goods or no
        bads. Empty missing and special bins are left out.

    Args:
        binner (OptimalBinning)             : Fitted binner.

    Returns:
        pd.DataFrame: One row per bin.
    """

    # Four decimals for factors with small values, so that bin edges stay distinct
    is_small_scale = binner.dtype == "numerical" and len(binner.splits) > 0 and np.abs(binner.splits).max() < 10
    table = binner.binning_table.build(show_digits = 4 if is_small_scale else 2).iloc[:-1].reset_index(drop = True)
    n_regular = len(table) - 2
    kinds = ["Regular"] * n_regular + ["Special", "Missing"]

    # The extra bin of rare categories comes after the optimised bins
    if binner.dtype == "categorical" and binner._cat_others is not None and len(binner._cat_others):
        kinds[n_regular - 1] = "Rare categories"

    result = pd.DataFrame({
        "factor": binner.name,
        "bin": [value if isinstance(value, str) else ", ".join(map(str, value)) for value in table["Bin"]],
        "kind": kinds,
        "count": table["Count"].astype(int),
        "count_%": table["Count (%)"].astype(float) * 100,
        "bads": table["Event"].astype(int),
        "default_rate_%": table["Event rate"].astype(float) * 100,
        "woe": table["WoE"].astype(float),
        "iv": table["IV"].astype(float)
    })

    # WoE 0 for missing and special bins that are too small to estimate
    is_extra = result["kind"].isin(["Special", "Missing"])
    is_small = result["count_%"] < MIN_SPECIAL_SHARE * 100
    is_pure = (result["bads"] == 0) | (result["bads"] == result["count"])
    result.loc[is_extra & (is_small | is_pure), "woe"] = 0.0

    return result[~is_extra | (result["count"] > 0)].reset_index(drop = True)


def flag_bins(
    tables: pd.DataFrame,
    min_woe_gap: float = 0.05
) -> pd.DataFrame:

    """
    List the bins that deserve attention in the bin review.

    Description:
        Flags bins below MIN_BIN_SIZE, bins without goods or bads, small
        missing bins with WoE set to 0, and neighbouring numeric bins with
        almost the same WoE. The flags only guide the review.

    Args:
        tables (pd.DataFrame)               : Binning tables of all factors, stacked.
        min_woe_gap (float)                 : Smallest WoE gap between neighbours without a flag (Default: 0.05).

    Returns:
        pd.DataFrame: Factor, bin, count_%, bads, woe and flag.
    """

    is_extra = tables["kind"].isin(["Special", "Missing"])
    is_numeric = tables["bin"].str.match(r"^[\[(].*\)$") & (tables["kind"] == "Regular")
    gap = tables["woe"].diff().abs().where(is_numeric & is_numeric.shift(fill_value = False))
    gap = gap.where(tables["factor"] == tables["factor"].shift())

    conditions = {
        "No bads": tables["bads"] == 0,
        "Bin below 5%": ~is_extra & (tables["count_%"] < MIN_BIN_SIZE * 100),
        "Small missing or special bin, WoE set to 0": is_extra & (tables["count_%"] < MIN_SPECIAL_SHARE * 100),
        f"WoE gap to the previous bin below {min_woe_gap:g}": gap < min_woe_gap
    }
    flagged = pd.concat([tables[mask].assign(flag = name) for name, mask in conditions.items()])

    return flagged[["factor", "bin", "count_%", "bads", "woe", "flag"]].reset_index(drop = True)


def apply_bin_changes(
    dev: pd.DataFrame,
    binners: dict,
    changes: dict
) -> dict:

    """
    Refit the factors whose bins the project owner changed.

    Description:
        Fits each factor with fixed user splits on dev and checks that
        the fitted splits are the requested ones.

    Args:
        dev (pd.DataFrame)                  : Development sample.
        binners (dict)                      : Output of fit_binners().
        changes (dict)                      : User splits, keyed by factor.

    Returns:
        dict: binners (dict, with the refitted factors) and log (pd.DataFrame).
    """

    result, log = dict(binners), []
    for factor, splits in changes.items():
        binner = fit_binner(dev[factor], dev[TARGET_COL], user_splits = splits)

        # The fitted splits must match the request
        if binner.dtype == "numerical":
            matches = len(binner.splits) == len(splits) and bool(np.allclose(binner.splits, splits))
        else:
            matches = {frozenset(map(str, group)) for group in binner.splits} == {frozenset(group) for group in splits}

        before, after = [build_iv_table({factor: item}).iloc[0] for item in [binners[factor], binner]]
        result[factor] = binner
        log.append({
            "factor": factor,
            "requested_splits": str(splits),
            "bins_before": before["bins"],
            "bins_after": after["bins"],
            "iv_before": before["iv"],
            "iv_after": after["iv"],
            "status": binner.status,
            "splits_match": matches
        })

    return {"binners": result, "log": pd.DataFrame(log)}


def build_binning_model(
    binners: dict,
    factors: list
) -> dict:

    """
    Collect everything needed to transform any sample to WoE.

    Description:
        The WoE of missing and special values is empirical, or 0 when the
        binning table sets it to 0. The choice is made on dev and reused
        for every sample.

    Args:
        binners (dict)                      : Fitted binners.
        factors (list)                      : Factors to keep.

    Returns:
        dict: factors (list), binners (dict) and settings (dict of transform arguments).
    """

    settings = {}
    for factor in factors:
        table = build_binning_table(binners[factor]).set_index("kind")
        settings[factor] = {
            f"metric_{kind.lower()}": 0 if kind in table.index and table.loc[kind, "woe"] == 0 else "empirical"
            for kind in ["Missing", "Special"]
        }

    return {"factors": factors, "binners": {factor: binners[factor] for factor in factors}, "settings": settings}


def save_pickle(
    item: object,
    path: str
) -> None:

    """
    Save an object to a pickle file.

    Description:
        Overwrites an existing file.

    Args:
        item (object)                       : Object to save.
        path (str)                          : File path.

    Returns:
        None: The file is written.
    """

    with open(path, "wb") as file:
        pickle.dump(item, file)


def load_pickle(
    path: str
) -> object:

    """
    Load an object from a pickle file of this project.

    Description:
        Only for files written by save_pickle().

    Args:
        path (str)                          : File path.

    Returns:
        object: The saved object.
    """

    with open(path, "rb") as file:
        return pickle.load(file)


def transform_woe(
    data: pd.DataFrame,
    model: dict
) -> pd.DataFrame:

    """
    Transform factors to WoE with the fitted binners.

    Description:
        Calls transform only, never fit. Categories that dev did not
        contain get WoE 0.

    Args:
        data (pd.DataFrame)                 : Sample with the raw factors.
        model (dict)                        : Output of build_binning_model().

    Returns:
        pd.DataFrame: Key, target and sample columns when present, and one WoE column per factor.
    """

    keys = [column for column in [ID_COL, TARGET_COL, SAMPLE_COL] if column in data.columns]
    woe = {
        factor: model["binners"][factor].transform(
            prepare_values(data[factor]), metric = "woe", **model["settings"][factor]
        )
        for factor in model["factors"]
    }

    return pd.concat([data[keys], pd.DataFrame(woe, index = data.index).astype(float)], axis = 1)


def check_woe(
    dev_woe: pd.DataFrame,
    other_woe: pd.DataFrame,
    binning_tables: pd.DataFrame,
    factors: list
) -> pd.DataFrame:

    """
    Check the WoE values of two samples against the binning tables.

    Description:
        In dev, the number of rows per WoE value must equal the counts of
        the binning table. The other sample must not hold a WoE value
        that dev does not have.

    Args:
        dev_woe (pd.DataFrame)              : WoE of the development sample.
        other_woe (pd.DataFrame)            : WoE of the validation or OOT sample.
        binning_tables (pd.DataFrame)       : Binning tables of all factors, stacked.
        factors (list)                      : Factors to check.

    Returns:
        pd.DataFrame: factor, dev_matches_table, new_values and invalid_values.
    """

    rows = []
    for factor in factors:
        table = binning_tables[binning_tables["factor"] == factor]
        expected = table["count"].groupby(table["woe"].round(8) + 0.0).sum()
        actual = (dev_woe[factor].round(8) + 0.0).value_counts().sort_index()
        both = pd.concat([dev_woe[factor], other_woe[factor]])
        rows.append({
            "factor": factor,
            "dev_matches_table": expected.to_dict() == actual.to_dict(),
            "new_values": len(set(other_woe[factor]) - set(dev_woe[factor])),
            "invalid_values": int((~np.isfinite(both)).sum())
        })

    return pd.DataFrame(rows)


def cluster_factors(
    dev_woe: pd.DataFrame,
    iv_table: pd.DataFrame,
    factors: list
) -> dict:

    """
    Cluster the WoE factors and select at most one per cluster.

    Description:
        Variable clustering with VarClusHi_Opt; a cluster is split while
        its second eigenvalue is above MAX_EIGVAL2. Only factors with a
        dev missing share up to MAX_SELECTED_MISSING can represent a
        cluster. The highest IV wins, ties go to the lowest RS_Ratio. A
        cluster without such a factor gets no representative.

    Args:
        dev_woe (pd.DataFrame)              : WoE of the development sample.
        iv_table (pd.DataFrame)             : IV per factor.
        factors (list)                      : Factors to cluster.

    Returns:
        dict: info (pd.DataFrame), table (pd.DataFrame) and selected (list, highest IV first).
    """

    clustering = VarClusHi_Opt(dev_woe[factors], maxeigval2 = MAX_EIGVAL2)
    clustering.varclus()

    # Best factor first within each cluster
    table = clustering.rsquare.rename(columns = {"Variable": "factor", "Cluster": "cluster"})
    table = table.merge(iv_table[["factor", "iv", "missing_%"]], on = "factor", validate = "one_to_one")
    table = table.sort_values(["cluster", "iv", "RS_Ratio"], ascending = [True, False, True], ignore_index = True)
    is_eligible = table["missing_%"] <= MAX_SELECTED_MISSING * 100
    table["selected"] = False
    table.loc[table[is_eligible].drop_duplicates("cluster").index, "selected"] = True
    selected = table[table["selected"]].sort_values("iv", ascending = False)["factor"].tolist()

    return {"info": clustering.info, "table": table, "selected": selected}
