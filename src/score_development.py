import numpy as np
import pandas as pd

from src.config import BAND_WIDTH, BASE_ODDS, BASE_SCORE, MIN_BAND_SHARE, PDO, TARGET_COL


def calculate_scaling() -> dict:

    """
    Scaling constants of the scorecard.

    Description:
        factor = PDO / ln(2) and offset = BASE_SCORE - factor * ln(BASE_ODDS),
        so BASE_SCORE means good:bad odds of BASE_ODDS, and every PDO
        points double the odds.

    Args:
        None.

    Returns:
        dict: factor (float) and offset (float).
    """

    factor = PDO / np.log(2)

    return {"factor": float(factor), "offset": float(BASE_SCORE - factor * np.log(BASE_ODDS))}


def calculate_points(
    woe: pd.DataFrame,
    model: dict
) -> pd.DataFrame:

    """
    Unrounded scorecard points of every factor.

    Description:
        points = offset / n - factor * (intercept / n + coefficient * WoE),
        with n factors in the model. The row total is the score.

    Args:
        woe (pd.DataFrame)                  : WoE with one column per model factor.
        model (dict)                        : Output of build_logistic_model().

    Returns:
        pd.DataFrame: Unrounded points, one column per factor.
    """

    scaling, n = calculate_scaling(), len(model["factors"])
    base = (scaling["offset"] - scaling["factor"] * model["intercept"]) / n

    return base - scaling["factor"] * woe[model["factors"]].astype(float) * model["coefficients"]


def build_scorecard(
    binning_tables: pd.DataFrame,
    binning_model: dict,
    model: dict
) -> pd.DataFrame:

    """
    Build the scorecard table.

    Description:
        One row per bin. A factor without missing values on dev still
        gets a missing row, with the WoE that the transform would give.

    Args:
        binning_tables (pd.DataFrame)       : Binning tables of nb02, stacked.
        binning_model (dict)                : Content of model/binning.pkl.
        model (dict)                        : Output of build_logistic_model().

    Returns:
        pd.DataFrame: factor, bin, kind, count_%, default_rate_%, woe, points_unrounded and points.
    """

    columns = ["factor", "bin", "kind", "count_%", "default_rate_%", "woe"]
    tables = []
    for name in model["factors"]:
        table = binning_tables.loc[binning_tables["factor"] == name, columns]
        if not (table["kind"] == "Missing").any():
            binner = binning_model["binners"][name]
            empty = np.array([np.nan], dtype = float if binner.dtype == "numerical" else object)
            woe = binner.transform(empty, metric = "woe", **binning_model["settings"][name])
            missing = {"factor": name, "bin": "Missing", "kind": "Missing", "count_%": 0.0, "woe": float(woe[0])}
            table = pd.concat([table, pd.DataFrame([missing])])

        # Points of this factor for every bin
        woe = pd.DataFrame({factor: table["woe"] for factor in model["factors"]})
        table["points_unrounded"] = calculate_points(woe, model)[name]
        tables.append(table)
    scorecard = pd.concat(tables, ignore_index = True)
    scorecard["points"] = scorecard["points_unrounded"].round().astype(int)

    return scorecard


def score_applications(
    woe: pd.DataFrame,
    scorecard: pd.DataFrame,
    model: dict
) -> pd.DataFrame:

    """
    Score applications with the scorecard.

    Description:
        The score is the sum of the integer points looked up in the
        scorecard by WoE. The unrounded score follows the scaling formula
        and only serves to check the scorecard.

    Args:
        woe (pd.DataFrame)                  : WoE with one column per model factor.
        scorecard (pd.DataFrame)            : Output of build_scorecard().
        model (dict)                        : Output of build_logistic_model().

    Returns:
        pd.DataFrame: score (int) and score_unrounded (float), with the index of woe.
    """

    points = {}
    for name in model["factors"]:
        rows = scorecard[scorecard["factor"] == name]
        lookup = rows.assign(woe = rows["woe"].round(8) + 0.0).drop_duplicates("woe").set_index("woe")["points"]
        points[name] = (woe[name].round(8) + 0.0).map(lookup)
    points = pd.DataFrame(points)
    if points.isna().any().any():
        raise ValueError("Some WoE values are not in the scorecard")

    return pd.DataFrame({
        "score": points.sum(axis = 1).astype(int),
        "score_unrounded": calculate_points(woe, model).sum(axis = 1)
    })


def assign_bands(
    score: pd.Series,
    edges: list
) -> pd.Series:

    """
    Assign the score band.

    Description:
        Band 1 holds the lowest scores, so the highest risk. An edge
        belongs to the band above it. The outer bands are open.

    Args:
        score (pd.Series)                   : Scores.
        edges (list)                        : Inner band edges, ascending.

    Returns:
        pd.Series: Band number, starting at 1.
    """

    return pd.Series(np.digitize(score, edges) + 1, index = score.index, name = "score_band")


def summarise_bands(
    count: pd.Series,
    bads: pd.Series,
    edges: list
) -> pd.DataFrame:

    """
    Build the band table from counts per band.

    Description:
        Cumulative shares run from the riskiest band upward.

    Args:
        count (pd.Series)                   : Applications per band, band 1 first.
        bads (pd.Series)                    : Bads per band, band 1 first.
        edges (list)                        : Inner band edges, ascending.

    Returns:
        pd.DataFrame: One row per band.
    """

    goods = count - bads
    inner = [f"{low} to {high - 1}" for low, high in zip(edges[:-1], edges[1:])]

    return pd.DataFrame({
        "band": list(range(1, len(edges) + 2)),
        "score_range": [f"< {edges[0]}", *inner, f">= {edges[-1]}"] if edges else ["All"],
        "n": count.to_numpy(),
        "population_%": (count / count.sum() * 100).to_numpy(),
        "goods": goods.to_numpy(),
        "bads": bads.to_numpy(),
        "default_rate_%": (bads / count * 100).to_numpy(),
        "odds": (goods / bads.where(bads > 0)).to_numpy(),
        "cum_bad_%": (bads.cumsum() / bads.sum() * 100).to_numpy(),
        "cum_good_%": (goods.cumsum() / goods.sum() * 100).to_numpy()
    })


def build_band_table(
    data: pd.DataFrame,
    edges: list
) -> pd.DataFrame:

    """
    Summarise one sample per score band.

    Description:
        Uses the actual goods and bads of the sample.

    Args:
        data (pd.DataFrame)                 : Sample with score and TARGET.
        edges (list)                        : Inner band edges, ascending.

    Returns:
        pd.DataFrame: One row per band.
    """

    bands = range(1, len(edges) + 2)
    target = data[TARGET_COL].astype(int).groupby(assign_bands(data["score"], edges))

    return summarise_bands(
        target.size().reindex(bands, fill_value = 0), target.sum().reindex(bands, fill_value = 0), edges
    )


def build_implied_band_table(
    score: pd.Series,
    edges: list,
    band_pd: pd.Series
) -> pd.DataFrame:

    """
    Summarise a sample without TARGET per score band.

    Description:
        Implied bads = applications * dev band PD. The figures only
        reflect the mix of the population over the bands, not its actual
        performance.

    Args:
        score (pd.Series)                   : Scores of the sample.
        edges (list)                        : Inner band edges, ascending.
        band_pd (pd.Series)                 : Dev default rate per band, as a fraction.

    Returns:
        pd.DataFrame: One row per band.
    """

    bands = range(1, len(edges) + 2)
    count = assign_bands(score, edges).value_counts().reindex(bands, fill_value = 0)

    return summarise_bands(count, count * band_pd.reindex(bands), edges)


def fit_bands(
    dev: pd.DataFrame,
    validation: pd.DataFrame
) -> dict:

    """
    Set the score bands.

    Description:
        Starts with an edge every BAND_WIDTH points over the dev scores.
        Tail bands below MIN_BAND_SHARE of dev are merged inward. Then
        any two neighbours whose default rate does not fall with the
        score, in dev or validation, are merged.

    Args:
        dev (pd.DataFrame)                  : Development sample with score and TARGET.
        validation (pd.DataFrame)           : Validation sample with score and TARGET.

    Returns:
        dict: edges (list), start_edges (list) and log (pd.DataFrame, one row per removed edge).
    """

    first = int(dev["score"].min() // BAND_WIDTH + 1) * BAND_WIDTH
    start_edges = list(range(first, int(dev["score"].max()) + 1, BAND_WIDTH))
    edges, log = list(start_edges), []

    # Merge small tails, lowest band first
    for position, reason in [(0, "Lowest band below minimum share"), (-1, "Highest band below minimum share")]:
        while edges:
            share = build_band_table(dev, edges)["population_%"].iloc[position]
            if share >= MIN_BAND_SHARE * 100:
                break
            log.append({"removed_edge": edges.pop(position), "reason": reason, "band_share_%": share})

    # Merge neighbours that reverse
    while edges:
        reversals = {
            name: np.flatnonzero(~(build_band_table(sample, edges)["default_rate_%"].diff().iloc[1:] < 0))
            for name, sample in {"dev": dev, "validation": validation}.items()
        }
        name = next((name for name, found in reversals.items() if len(found)), None)
        if name is None:
            break
        log.append({"removed_edge": edges.pop(int(reversals[name][0])), "reason": f"Default rate reverses in {name}"})

    return {
        "edges": edges,
        "start_edges": start_edges,
        "log": pd.DataFrame(log, columns = ["removed_edge", "reason", "band_share_%"])
    }
