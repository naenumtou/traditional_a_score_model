import numpy as np
import pandas as pd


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
