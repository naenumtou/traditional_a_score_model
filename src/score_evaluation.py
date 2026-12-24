import numpy as np
import pandas as pd

from src.config import MIN_N_STABILITY, TARGET_COL

# Pass and Fail limits of each metric as fractions, Monitor lies in between
HIGHER_IS_BETTER = {"AUC": (0.70, 0.60), "Gini": (0.40, 0.20), "KS": (0.43, 0.34)}
LOWER_IS_BETTER = {"PSI": (0.10, 0.25), "CSI": (0.10, 0.25), "IV decrease": (0.25, 0.50)}


def calculate_psi(
    base: pd.Series,
    compare: pd.Series,
    min_share: float = 0.0001
) -> float:

    """
    Population stability index between two sets of bin counts.

    Description:
        PSI = sum of (compare share - base share) * ln(compare share / base share).
        Shares below min_share are raised to min_share, so empty bins do
        not give infinite values.

    Args:
        base (pd.Series)                    : Counts per bin of the base sample.
        compare (pd.Series)                 : Counts per bin of the compared sample.
        min_share (float)                   : Lowest share used in the formula (Default: 0.0001).

    Returns:
        float: PSI as a fraction (0.10 = 10%).
    """

    counts = pd.concat([base, compare], axis = 1).fillna(0).astype(float)
    shares = (counts / counts.sum()).clip(lower = min_share)

    return float(((shares.iloc[:, 1] - shares.iloc[:, 0]) * np.log(shares.iloc[:, 1] / shares.iloc[:, 0])).sum())


def calculate_iv(
    goods: pd.Series,
    bads: pd.Series,
    min_share: float = 0.0001
) -> float:

    """
    Information value from goods and bads per bin.

    Description:
        IV = sum of (% good - % bad) * ln(% good / % bad), the same form
        as the PSI with goods and bads as the two samples.

    Args:
        goods (pd.Series)                   : Goods per bin.
        bads (pd.Series)                    : Bads per bin.
        min_share (float)                   : Lowest share used in the formula (Default: 0.0001).

    Returns:
        float: Information value.
    """

    return calculate_psi(bads, goods, min_share = min_share)


def calculate_auc(
    goods: pd.Series,
    bads: pd.Series
) -> float:

    """
    AUC at score band level.

    Description:
        AUC = sum over bands of 0.5 * (step in cumulative good share) *
        (cumulative bad share of this and the previous band). Bands must
        be ordered from the riskiest upward.

    Args:
        goods (pd.Series)                   : Goods per band, riskiest band first.
        bads (pd.Series)                    : Bads per band, riskiest band first.

    Returns:
        float: AUC as a fraction.
    """

    cum_good = np.r_[0, np.cumsum(goods) / np.sum(goods)]
    cum_bad = np.r_[0, np.cumsum(bads) / np.sum(bads)]

    return float((0.5 * np.diff(cum_good) * (cum_bad[1:] + cum_bad[:-1])).sum())


def calculate_gini(
    goods: pd.Series,
    bads: pd.Series
) -> float:

    """
    Gini at score band level.

    Description:
        Gini = 2 * AUC - 1.

    Args:
        goods (pd.Series)                   : Goods per band, riskiest band first.
        bads (pd.Series)                    : Bads per band, riskiest band first.

    Returns:
        float: Gini as a fraction.
    """

    return 2 * calculate_auc(goods, bads) - 1


def calculate_ks(
    goods: pd.Series,
    bads: pd.Series
) -> float:

    """
    KS at score band level.

    Description:
        KS = largest absolute gap between the cumulative good and bad
        shares over the bands.

    Args:
        goods (pd.Series)                   : Goods per band, riskiest band first.
        bads (pd.Series)                    : Bads per band, riskiest band first.

    Returns:
        float: KS as a fraction.
    """

    gap = np.cumsum(goods) / np.sum(goods) - np.cumsum(bads) / np.sum(bads)

    return float(np.abs(gap).max())


def classify_metric(
    metric: str,
    value: float,
    n: int
) -> str:

    """
    Give the traffic light of a metric.

    Description:
        AUC, Gini and KS pass above the first limit and fail at or below
        the second. PSI, CSI and IV decrease pass up to the first limit
        and fail above the second. PSI and CSI of a sample below
        MIN_N_STABILITY are inconclusive.

    Args:
        metric (str)                        : AUC, Gini, KS, PSI, CSI or IV decrease.
        value (float)                       : Metric as a fraction.
        n (int)                             : Applications in the sample.

    Returns:
        str: Pass, Monitor, Fail or Inconclusive.
    """

    if metric in ["PSI", "CSI"] and n < MIN_N_STABILITY:
        return "Inconclusive"
    if metric in HIGHER_IS_BETTER:
        pass_limit, fail_limit = HIGHER_IS_BETTER[metric]
        return "Pass" if value > pass_limit else "Fail" if value <= fail_limit else "Monitor"
    pass_limit, fail_limit = LOWER_IS_BETTER[metric]

    return "Pass" if value <= pass_limit else "Fail" if value > fail_limit else "Monitor"


def evaluate_bands(
    band_tables: dict
) -> pd.DataFrame:

    """
    Compute AUC, Gini, KS and PSI from the band tables.

    Description:
        The PSI compares every other sample with dev. Metrics of the OOT
        sample are implied, because it has no TARGET.

    Args:
        band_tables (dict)                  : Band tables, keyed by sample, with "dev" as the base.

    Returns:
        pd.DataFrame: metric, factor, sample, basis, value and result.
    """

    rows = []
    for sample, table in band_tables.items():
        values = {
            "AUC": calculate_auc(table["goods"], table["bads"]),
            "Gini": calculate_gini(table["goods"], table["bads"]),
            "KS": calculate_ks(table["goods"], table["bads"])
        }
        if sample != "dev":
            values["PSI"] = calculate_psi(band_tables["dev"]["n"], table["n"])
        for metric, value in values.items():
            rows.append({
                "metric": metric, "factor": "", "sample": sample,
                "basis": "Implied" if sample == "oot" and metric != "PSI" else "Actual",
                "value": value, "result": classify_metric(metric, value, int(table["n"].sum()))
            })

    return pd.DataFrame(rows)


def evaluate_factors(
    woe_samples: dict,
    factors: list
) -> pd.DataFrame:

    """
    Compute the CSI and the IV change of every final factor.

    Description:
        The bins are the distinct dev WoE values, so nothing is refitted.
        The IV uses the goods and bads of each sample and is left out for
        samples without TARGET. An IV increase has a negative decrease.

    Args:
        woe_samples (dict)                  : WoE samples, keyed by sample, with "dev" as the base.
        factors (list)                      : Factors of the final model.

    Returns:
        pd.DataFrame: factor, sample, csi, csi_result, iv_dev, iv, iv_change and iv_result.
    """

    rows = []
    for factor in factors:
        bins = {name: data[factor].round(8) + 0.0 for name, data in woe_samples.items()}
        counts = {name: values.value_counts() for name, values in bins.items()}
        iv = {}
        for name, data in woe_samples.items():
            if TARGET_COL in data.columns:
                bads = data[TARGET_COL].astype(int).groupby(bins[name]).sum()
                iv[name] = calculate_iv(counts[name].sort_index() - bads, bads)
        for name in [name for name in woe_samples if name != "dev"]:
            csi = calculate_psi(counts["dev"], counts[name])
            row = {
                "factor": factor, "sample": name, "csi": csi,
                "csi_result": classify_metric("CSI", csi, len(woe_samples[name])), "iv_dev": iv["dev"]
            }
            if name in iv:
                change = iv[name] / iv["dev"] - 1
                row.update({
                    "iv": iv[name], "iv_change": change,
                    "iv_result": classify_metric("IV decrease", -change, len(woe_samples[name]))
                })
            rows.append(row)

    return pd.DataFrame(rows)


def build_summary(
    band_metrics: pd.DataFrame,
    factor_metrics: pd.DataFrame
) -> pd.DataFrame:

    """
    Stack every metric into one traffic light table.

    Description:
        The value of the IV rows is the IV change against dev.

    Args:
        band_metrics (pd.DataFrame)         : Output of evaluate_bands().
        factor_metrics (pd.DataFrame)       : Output of evaluate_factors().

    Returns:
        pd.DataFrame: metric, factor, sample, basis, value and result.
    """

    csi = factor_metrics.rename(columns = {"csi": "value", "csi_result": "result"}).assign(metric = "CSI", basis = "Actual")
    has_iv = factor_metrics["iv"].notna()
    iv = factor_metrics[has_iv].rename(columns = {"iv_change": "value", "iv_result": "result"})
    iv = iv.assign(metric = "IV change", basis = "Actual")
    columns = ["metric", "factor", "sample", "basis", "value", "result"]

    return pd.concat([band_metrics[columns], csi[columns], iv[columns]], ignore_index = True)
