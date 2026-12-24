import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import EngFormatter, LogLocator, NullLocator

from src.config import DAYS_SPECIAL, SAMPLE_COL, TARGET_COL

PRIMARY, SECONDARY, MUTED, NEUTRAL = "#7f56d9", "#2e90fa", "#8a94a6", "#d0d5dd"


def set_theme() -> None:

    """
    Apply the Credit Risk Diary theme.

    Description:
        Stops when the Inter font is missing instead of falling back to
        another font.

    Args:
        None.

    Returns:
        None: Matplotlib settings are updated.
    """

    if "Inter" not in {font.name for font in font_manager.fontManager.ttflist}:
        raise RuntimeError("Inter font not found; run: sudo apt-get install fonts-inter, then clear the matplotlib cache")

    plt.rcParams.update({
        "font.family": "Inter", "font.size": 11,
        "text.color": MUTED, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED
    })


def create_figure(
    title: str,
    rows: int = 1,
    columns: int = 1,
    figsize: tuple = (7, 4),
    **kwargs
) -> dict:

    """
    Create a transparent figure in the theme.

    Description:
        A single chart gets a left-aligned axes title; small multiples
        get a left-aligned figure title.

    Args:
        title (str)                         : Chart title.
        rows (int)                          : Panel rows (Default: 1).
        columns (int)                       : Panel columns (Default: 1).
        figsize (tuple)                     : Figure size in inches (Default: (7, 4)).
        **kwargs                            : Passed to plt.subplots().

    Returns:
        dict: fig (Figure) and axes (flat array of Axes).
    """

    set_theme()
    fig, axes = plt.subplots(rows, columns, figsize = figsize, layout = "constrained", squeeze = False, **kwargs)
    fig.patch.set_alpha(0)
    axes = axes.ravel()
    for ax in axes:
        ax.set_facecolor("none")
        ax.spines[["top", "right"]].set_visible(False)

    if len(axes) == 1:
        axes[0].set_title(title, loc = "left", fontsize = 15, color = MUTED, pad = 10)
    else:
        fig.suptitle(title, x = 0.01, ha = "left", fontsize = 15, color = MUTED)

    return {"fig": fig, "axes": axes}


def plot_target(
    data: pd.DataFrame
) -> plt.Figure:

    """
    Plot the target distribution.

    Description:
        Labelled applications by outcome, with count and share.

    Args:
        data (pd.DataFrame)                 : Data with TARGET and sample.

    Returns:
        plt.Figure: Bar chart.
    """

    counts = data[TARGET_COL].dropna().astype(int).value_counts().loc[[0, 1]]
    chart = create_figure("Target distribution")
    ax = chart["axes"][0]
    bars = ax.bar(["No difficulties (0)", "Payment difficulties (1)"], counts, width = 0.5, color = [NEUTRAL, PRIMARY])
    ax.bar_label(bars, [f"{count:,}\n{count / counts.sum():.2%}" for count in counts], padding = 4)
    ax.set_ylabel("Applications")
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.margins(y = 0.18)

    return chart["fig"]


def plot_missing(
    missing: pd.DataFrame,
    top: int = 30
) -> plt.Figure:

    """
    Plot the factors with the highest missing share.

    Description:
        Building duplicates are left out, as they repeat the _AVG version.

    Args:
        missing (pd.DataFrame)              : Output of analyse_missing().
        top (int)                           : Number of factors (Default: 30).

    Returns:
        plt.Figure: Horizontal bar chart.
    """

    shown = missing[missing["drop_reason"] != "Building duplicate"].head(top).iloc[::-1]
    chart = create_figure(f"Missing share of the top {top} factors (dev)", figsize = (8, 8.5))
    ax = chart["axes"][0]
    bars = ax.barh(shown["factor"], shown["missing_dev_%"], height = 0.7, color = PRIMARY)
    ax.bar_label(bars, fmt = "{:.1f}%", padding = 4, fontsize = 9)
    ax.tick_params(axis = "y", labelsize = 9)
    ax.set_xlabel("Missing (%)")
    ax.margins(x = 0.1, y = 0.01)

    return chart["fig"]


def plot_days_employed(
    data: pd.DataFrame
) -> plt.Figure:

    """
    Plot DAYS_EMPLOYED with and without the special code.

    Description:
        Labelled applications only, in two panels.

    Args:
        data (pd.DataFrame)                 : Data with DAYS_EMPLOYED and sample.

    Returns:
        plt.Figure: Two histograms.
    """

    values = data.loc[data[SAMPLE_COL] != "oot", "DAYS_EMPLOYED"]
    is_special = values == DAYS_SPECIAL
    chart = create_figure("DAYS_EMPLOYED with and without the special code", columns = 2, figsize = (10, 4))
    left, right = chart["axes"]
    left.hist(values, bins = 50, color = NEUTRAL)
    left.annotate(
        f"{DAYS_SPECIAL}: {is_special.sum():,}\n({is_special.mean():.1%})",
        (DAYS_SPECIAL, is_special.sum()), xytext = (0, 6), textcoords = "offset points", ha = "right"
    )
    left.set_xlabel("Days, special code included")
    left.set_ylabel("Applications")
    left.xaxis.set_major_locator(plt.MaxNLocator(4))
    right.hist(values[~is_special] / -365.25, bins = 50, color = PRIMARY)
    right.set_xlabel("Years employed, special code excluded")
    for ax in chart["axes"]:
        ax.yaxis.set_major_formatter("{x:,.0f}")
    left.xaxis.set_major_formatter("{x:,.0f}")

    return chart["fig"]


def plot_distributions(
    data: pd.DataFrame,
    factors: dict,
    title: str,
    log_factors: list | None = None,
    columns: int = 3
) -> plt.Figure:

    """
    Compare factor distributions of goods and bads.

    Description:
        Labelled applications only. Each group sums to 100%. Values are
        cut at the 1st and 99th percentile for display. Factors with at
        most 30 whole-number values in that range get one bin per value.

    Args:
        data (pd.DataFrame)                 : Data with TARGET and sample.
        factors (dict)                      : Series to plot, keyed by axis label.
        title (str)                         : Figure title.
        log_factors (list | None)           : Labels shown on a log scale (Default: None).
        columns (int)                       : Panels per row (Default: 3).

    Returns:
        plt.Figure: Small multiples.
    """

    rows = int(np.ceil(len(factors) / columns))
    chart = create_figure(title, rows = rows, columns = columns, figsize = (4 * columns, 2.9 * rows + 0.5))
    is_train = data[SAMPLE_COL] != "oot"

    for ax, (label, values) in zip(chart["axes"], factors.items()):
        shown = values[is_train].dropna().astype(float)
        low, high = shown.quantile([0.01, 0.99])
        shown = shown[shown.between(low, high)]
        is_whole = bool((shown % 1 == 0).all()) and high - low <= 30
        if log_factors and label in log_factors:
            edges = np.geomspace(low, high, 31)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs = [1, 2, 5]))
            ax.xaxis.set_minor_locator(NullLocator())
        elif is_whole:
            edges = np.arange(low - 0.5, high + 1.5)
        else:
            edges = np.linspace(low, high, 31)

        # Goods as background, bads as emphasised line
        target = data.loc[shown.index, TARGET_COL].astype(int)
        for group, style in [
            (0, {"color": NEUTRAL, "label": "Good (0)"}),
            (1, {"color": PRIMARY, "label": "Bad (1)", "histtype": "step", "linewidth": 2})
        ]:
            group_values = shown[target == group]
            ax.hist(group_values, bins = edges, weights = np.full(len(group_values), 100 / len(group_values)), **style)
        ax.set_xlabel(label)
        ax.set_ylabel("% of group")
        if high >= 10000:
            ax.xaxis.set_major_formatter(EngFormatter(sep = ""))

    # Hide unused panels, one legend for the figure
    for ax in chart["axes"][len(factors):]:
        ax.set_visible(False)
    handles, labels = chart["axes"][0].get_legend_handles_labels()
    chart["fig"].legend(handles, labels, loc = "outside upper right", ncols = 2, frameon = False)

    return chart["fig"]


def plot_default_rate(
    summary: pd.DataFrame,
    average: float,
    min_applications: int = 100
) -> plt.Figure:

    """
    Plot volume and default rate per bin of one factor.

    Description:
        Two panels that share the bins. Bins below min_applications are
        labelled as too small instead of showing an unreliable rate.

    Args:
        summary (pd.DataFrame)              : Output of summarise_default_rate().
        average (float)                     : Portfolio default rate in %.
        min_applications (int)              : Fewest applications to show a rate (Default: 100).

    Returns:
        plt.Figure: Volume bars and default rate dots.
    """

    shown = summary.sort_values("default_rate_%")
    labels = shown["bin"].astype(str)
    chart = create_figure(
        f"Default rate by {summary['factor'].iloc[0]}", columns = 2,
        figsize = (9.5, 0.32 * len(shown) + 1.7), sharey = True
    )
    volume, rate = chart["axes"]
    bars = volume.barh(labels, shown["applications"], height = 0.65, color = NEUTRAL)
    volume.bar_label(bars, fmt = "{:,.0f}", padding = 4, fontsize = 9)
    volume.set_xlabel("Applications")
    volume.xaxis.set_major_formatter("{x:,.0f}")
    volume.xaxis.set_major_locator(plt.MaxNLocator(4))
    volume.margins(x = 0.22)

    # Default rate with the portfolio average
    rate.axvline(average, color = MUTED, linestyle = "--", linewidth = 1.2, label = f"Portfolio average {average:.2f}%")
    is_large = shown["applications"] >= min_applications
    rate.plot(shown.loc[is_large, "default_rate_%"], labels[is_large], "o", color = PRIMARY, markersize = 8)
    for label, value, large in zip(labels, shown["default_rate_%"], is_large):
        text, position = (f"{value:.1f}%", value) if large else (f"n < {min_applications}", 0)
        is_left = large and value < average #Keeps the text off the average line
        rate.annotate(
            text, (position, label), xytext = (-8 if is_left else 8, 0), textcoords = "offset points",
            ha = "right" if is_left else "left", va = "center", fontsize = 9
        )
    rate.set_xlim(0, shown.loc[is_large, "default_rate_%"].max() * 1.25)
    rate.set_xlabel("Default rate (%)")
    chart["fig"].legend(loc = "outside upper right", frameon = False)

    return chart["fig"]


def plot_missing_default_rate(
    missing: pd.DataFrame,
    min_missing: float = 1.0,
    top: int = 25
) -> plt.Figure:

    """
    Compare default rates of missing and non-missing rows.

    Description:
        Kept factors with a missing share of at least min_missing, the
        largest differences first.

    Args:
        missing (pd.DataFrame)              : Output of analyse_missing().
        min_missing (float)                 : Lowest missing share in % (Default: 1.0).
        top (int)                           : Number of factors (Default: 25).

    Returns:
        plt.Figure: Dumbbell chart.
    """

    shown = missing[(missing["drop_reason"] == "") & (missing["missing_dev_%"] >= min_missing)].copy()
    shown["gap"] = (shown["default_rate_missing_%"] - shown["default_rate_non_missing_%"]).abs()
    shown = shown.sort_values("gap", ascending = False).head(top).iloc[::-1]
    labels = [f"{factor} ({share:.0f}%)" for factor, share in zip(shown["factor"], shown["missing_dev_%"])]

    chart = create_figure("Default rate of missing vs non-missing rows (dev)", figsize = (8.5, 0.29 * len(shown) + 1.5))
    ax = chart["axes"][0]
    ax.hlines(labels, shown["default_rate_missing_%"], shown["default_rate_non_missing_%"], color = NEUTRAL, linewidth = 2)
    ax.plot(shown["default_rate_non_missing_%"], labels, "o", color = SECONDARY, markersize = 7, label = "Non-missing")
    ax.plot(shown["default_rate_missing_%"], labels, "D", color = PRIMARY, markersize = 7, label = "Missing")
    ax.set_xlabel("Default rate (%); missing share in brackets")
    ax.tick_params(axis = "y", labelsize = 9)
    ax.margins(y = 0.03)
    ax.legend(frameon = False, loc = "lower right")

    return chart["fig"]


def plot_correlation(
    values: pd.DataFrame,
    title: str,
    method: str = "spearman",
    show_values: bool = True
) -> plt.Figure:

    """
    Plot a correlation heatmap.

    Description:
        Only the lower triangle is shown. Spearman does not depend on
        outliers; Pearson suits WoE values.

    Args:
        values (pd.DataFrame)               : Numeric factors.
        title (str)                         : Chart title.
        method (str)                        : "spearman" or "pearson" (Default: "spearman").
        show_values (bool)                  : Print the values in the cells (Default: True).

    Returns:
        plt.Figure: Heatmap.
    """

    matrix = values.astype(float).corr(method = method).to_numpy()
    size = len(matrix)
    shown = np.ma.masked_where(np.triu(np.ones((size, size), dtype = bool)), matrix)
    colours = LinearSegmentedColormap.from_list("theme", [SECONDARY, "#f2f4f7", PRIMARY])

    scale = 0.55 if show_values else 0.24
    chart = create_figure(title, figsize = (scale * size + 3, 0.9 * scale * size + 1.8))
    ax = chart["axes"][0]
    image = ax.imshow(shown, cmap = colours, vmin = -1, vmax = 1, aspect = "auto")
    for row in range(size):
        for column in range(row if show_values else 0):
            value = matrix[row, column]
            ax.text(
                column, row, f"{value:.2f}", ha = "center", va = "center", fontsize = 8,
                color = "white" if abs(value) > 0.6 else "#475467"
            )
    ax.set_xticks(range(size - 1), values.columns[:-1], rotation = 45, ha = "right", fontsize = 9)
    ax.set_yticks(range(1, size), values.columns[1:], fontsize = 9)
    ax.set_ylim(size - 0.5, 0.5)
    ax.set_xlim(-0.5, size - 1.5)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length = 0)
    bar = chart["fig"].colorbar(image, ax = ax, shrink = 0.6)
    bar.outline.set_visible(False)

    return chart["fig"]


def plot_sample_default_rate(
    summary: pd.DataFrame,
    average: float
) -> plt.Figure:

    """
    Compare the default rate of dev and validation.

    Description:
        The dashed line is the default rate of all labelled applications.

    Args:
        summary (pd.DataFrame)              : Output of summarise_samples().
        average (float)                     : Portfolio default rate in %.

    Returns:
        plt.Figure: Bar chart.
    """

    shown = summary.loc[["dev", "validation"]]
    chart = create_figure("Default rate of dev and validation")
    ax = chart["axes"][0]
    names = [f"{name}\n{count:,} applications" for name, count in shown["applications"].items()]
    bars = ax.bar(names, shown["default_rate_%"].astype(float), width = 0.45, color = [PRIMARY, SECONDARY])
    ax.bar_label(bars, fmt = "{:.3f}%", padding = 6)
    ax.axhline(average, color = MUTED, linestyle = "--", linewidth = 1.2, label = f"Portfolio average {average:.3f}%")
    ax.set_ylabel("Default rate (%)")
    ax.margins(y = 0.3)
    ax.legend(frameon = False, loc = "upper right")

    return chart["fig"]


def plot_iv_ranking(
    iv_table: pd.DataFrame,
    cutoff: float,
    extra: int = 5
) -> plt.Figure:

    """
    Plot the IV ranking coloured by IV class.

    Description:
        Shows every factor that passes the cutoff and the next few below
        it. The dashed line is the cutoff.

    Args:
        iv_table (pd.DataFrame)             : Output of build_iv_table().
        cutoff (float)                      : IV cutoff.
        extra (int)                         : Factors shown below the cutoff (Default: 5).

    Returns:
        plt.Figure: Horizontal bar chart.
    """

    colours = {
        "Suspicious": "#475467", "Strong": PRIMARY, "Medium": SECONDARY, "Weak": MUTED, "Not useful": NEUTRAL
    }
    shown = iv_table.head(int((iv_table["iv"] >= cutoff).sum()) + extra).iloc[::-1]
    chart = create_figure("IV ranking (dev)", figsize = (8.5, 0.25 * len(shown) + 1.5))
    ax = chart["axes"][0]

    # One bar group per class for the legend
    positions = np.arange(len(shown))
    for name, colour in colours.items():
        in_class = (shown["iv_class"] == name).to_numpy()
        if in_class.any():
            bars = ax.barh(positions[in_class], shown.loc[in_class, "iv"], height = 0.7, color = colour, label = name)
            ax.bar_label(bars, fmt = "{:.3f}", padding = 4, fontsize = 9)
    ax.axvline(cutoff, color = MUTED, linestyle = "--", linewidth = 1.2, label = f"Cutoff {cutoff:g}")
    ax.set_yticks(positions, shown["factor"], fontsize = 9)
    ax.set_xlabel("Information value")
    ax.margins(x = 0.1, y = 0.01)
    ax.legend(frameon = False, loc = "lower right")

    return chart["fig"]


def plot_binning(
    table: pd.DataFrame,
    average: float
) -> plt.Figure:

    """
    Plot volume, default rate and WoE per bin of one factor.

    Description:
        Three panels that share the bins, in binning order from top to
        bottom. A higher WoE means lower risk.

    Args:
        table (pd.DataFrame)                : Output of build_binning_table().
        average (float)                     : Default rate of the sample in %.

    Returns:
        plt.Figure: Three horizontal panels.
    """

    labels = [textwrap.shorten(label, 90, placeholder = " ...") for label in table["bin"]]
    labels = ["\n".join(textwrap.wrap(label, 34)) for label in labels]
    lines = sum(max(label.count("\n") + 1, 1.6) for label in labels)
    positions = np.arange(len(table))

    chart = create_figure(table["factor"].iloc[0], columns = 3, figsize = (11, 0.21 * lines + 1.5), sharey = True)
    volume, rate, woe = chart["axes"]
    bars = volume.barh(positions, table["count_%"], height = 0.6, color = NEUTRAL)
    volume.bar_label(bars, fmt = "{:.1f}%", padding = 4, fontsize = 9)
    volume.set_xlabel("% of applications")
    volume.margins(x = 0.2)

    # Default rate with the sample average
    rate.plot(table["default_rate_%"], positions, "o", color = PRIMARY, markersize = 8)
    rate.axvline(average, color = MUTED, linestyle = "--", linewidth = 1.2, label = f"Average {average:.2f}%")
    for position, value in zip(positions, table["default_rate_%"]):
        is_left = average / 4 < value < average #No room on the left of values near 0
        rate.annotate(
            f"{value:.1f}%", (value, position), xytext = (-8 if is_left else 8, 0), textcoords = "offset points",
            ha = "right" if is_left else "left", va = "center", fontsize = 9
        )
    rate.set_xlabel("Default rate (%)")
    rate.margins(x = 0.3)
    rate.set_xlim(left = max(rate.get_xlim()[0], 0))

    # WoE around zero
    bars = woe.barh(positions, table["woe"], height = 0.6, color = SECONDARY)
    woe.bar_label(bars, fmt = "{:.2f}", padding = 4, fontsize = 9)
    woe.axvline(0, color = MUTED, linewidth = 1)
    woe.set_xlabel("WoE")
    woe.margins(x = 0.25)

    volume.set_yticks(positions, labels, fontsize = 9)
    volume.set_ylim(len(table) - 0.5, -0.5)
    chart["fig"].legend(loc = "outside upper right", frameon = False)

    return chart["fig"]


def plot_coefficients(
    table: pd.DataFrame,
    title: str
) -> plt.Figure:

    """
    Plot the coefficients with 95% confidence intervals.

    Description:
        Leaves out the intercept. Every WoE coefficient should lie left of
        zero, because a higher WoE means lower risk.

    Args:
        table (pd.DataFrame)                : Output of build_model_table().
        title (str)                         : Chart title.

    Returns:
        plt.Figure: Point and interval chart.
    """

    shown = table[table["factor"] != "const"].iloc[::-1]
    positions = np.arange(len(shown))
    chart = create_figure(title, figsize = (8.5, 0.4 * len(shown) + 1.5))
    ax = chart["axes"][0]
    ax.errorbar(
        shown["coefficient"], positions, xerr = 1.96 * shown["std_error"], fmt = "o", color = PRIMARY,
        markersize = 7, linewidth = 2, capsize = 4, label = "Coefficient, 95% interval"
    )
    for position, value in zip(positions, shown["coefficient"]):
        ax.annotate(
            f"{value:.3f}", (value, position), xytext = (0, 8), textcoords = "offset points", ha = "center", fontsize = 9
        )
    ax.axvline(0, color = MUTED, linestyle = "--", linewidth = 1.2)
    ax.set_yticks(positions, shown["factor"], fontsize = 9)
    ax.set_ylim(-0.6, len(shown) - 0.2)
    ax.set_xlabel("Coefficient")
    chart["fig"].legend(loc = "outside lower right", frameon = False)

    return chart["fig"]


def plot_vif(
    table: pd.DataFrame,
    limit: float,
    title: str
) -> plt.Figure:

    """
    Plot the VIF of every factor.

    Description:
        Leaves out the intercept. The dashed line is the highest allowed
        VIF.

    Args:
        table (pd.DataFrame)                : Output of build_model_table().
        limit (float)                       : Highest allowed VIF.
        title (str)                         : Chart title.

    Returns:
        plt.Figure: Horizontal bar chart.
    """

    shown = table[table["factor"] != "const"].sort_values("vif")
    chart = create_figure(title, figsize = (8.5, 0.35 * len(shown) + 1.5))
    ax = chart["axes"][0]
    bars = ax.barh(shown["factor"], shown["vif"], height = 0.6, color = PRIMARY)
    ax.bar_label(bars, fmt = "{:.2f}", padding = 4, fontsize = 9)
    ax.axvline(limit, color = MUTED, linestyle = "--", linewidth = 1.2, label = f"Limit {limit:g}")
    ax.tick_params(axis = "y", labelsize = 9)
    ax.set_xlim(0, max(limit, shown["vif"].max()) * 1.12)
    ax.set_xlabel("VIF")
    chart["fig"].legend(loc = "outside lower right", frameon = False)

    return chart["fig"]


def plot_score_distribution(
    data: pd.DataFrame,
    title: str,
    bin_width: int = 5
) -> plt.Figure:

    """
    Plot the score distribution of goods and bads.

    Description:
        Each group sums to 100%, so the shapes can be compared although
        bads are rare. Dashed lines mark the mean scores.

    Args:
        data (pd.DataFrame)                 : Sample with score and TARGET.
        title (str)                         : Chart title.
        bin_width (int)                     : Histogram bin width in points (Default: 5).

    Returns:
        plt.Figure: Two overlaid histograms.
    """

    low, high = data["score"].min() // bin_width * bin_width, data["score"].max() + 2 * bin_width
    edges = np.arange(low, high, bin_width)
    chart = create_figure(title, figsize = (8.5, 4.5))
    ax = chart["axes"][0]
    for value, name, colour in [(0, "Goods", SECONDARY), (1, "Bads", PRIMARY)]:
        scores = data.loc[data[TARGET_COL] == value, "score"]
        share = np.histogram(scores, edges)[0] / len(scores) * 100
        ax.stairs(share, edges, fill = True, color = colour, alpha = 0.3)
        ax.stairs(share, edges, color = colour, linewidth = 2, label = f"{name}, mean {scores.mean():.0f}")
        ax.axvline(scores.mean(), color = colour, linestyle = "--", linewidth = 1.2)
    ax.set_xlabel("Score")
    ax.set_ylabel("% of group")
    ax.set_ylim(bottom = 0)
    ax.legend(frameon = False, loc = "upper left")

    return chart["fig"]


def plot_band_default_rate(
    band_table: pd.DataFrame,
    title: str
) -> plt.Figure:

    """
    Compare the default rate per score band of dev and validation.

    Description:
        Bands run from the riskiest to the safest. Labels give the dev
        and validation values above and below the points.

    Args:
        band_table (pd.DataFrame)           : Band tables of both samples, stacked, with a sample column.
        title (str)                         : Chart title.

    Returns:
        plt.Figure: Line chart with two series.
    """

    chart = create_figure(title, figsize = (8.5, 4.5))
    ax = chart["axes"][0]
    for name, colour, shift in [("dev", PRIMARY, 12), ("validation", SECONDARY, -18)]:
        shown = band_table[band_table[SAMPLE_COL] == name]
        ax.plot(shown["score_range"], shown["default_rate_%"], "o-", color = colour, linewidth = 2, markersize = 6, label = name.capitalize())
        for position, value in enumerate(shown["default_rate_%"]):
            ax.annotate(
                f"{value:.1f}%", (position, value), xytext = (0, shift), textcoords = "offset points",
                ha = "center", fontsize = 9, color = colour
            )
    ax.set_xlabel("Score band")
    ax.set_ylabel("Default rate (%)")
    ax.margins(y = 0.15)
    ax.legend(frameon = False)

    return chart["fig"]

SAMPLE_LABELS = {"dev": "Dev", "validation": "Validation", "oot": "OOT (implied)"}


def plot_band_distribution(
    band_tables: dict
) -> plt.Figure:

    """
    Plot applications and bad rate per band of every sample.

    Description:
        Volume on top, bad rate below, one column per sample. The bad
        rate of OOT is the dev band PD.

    Args:
        band_tables (dict)                  : Band tables, keyed by sample.

    Returns:
        plt.Figure: Two rows of panels.
    """

    chart = create_figure(
        "Applications and bad rate per score band", rows = 2, columns = len(band_tables), figsize = (12, 5.5),
        sharey = "row", sharex = True
    )
    axes = chart["axes"].reshape(2, -1)
    for (name, table), (volume, rate) in zip(band_tables.items(), axes.T):
        bars = volume.bar(table["score_range"], table["population_%"], width = 0.65, color = NEUTRAL)
        volume.bar_label(bars, fmt = "{:.1f}%", padding = 3, fontsize = 9)
        volume.set_title(f"{SAMPLE_LABELS[name]}, n = {table['n'].sum():,}", fontsize = 11, color = MUTED)
        volume.margins(y = 0.15)
        rate.plot(table["score_range"], table["default_rate_%"], "o-", color = PRIMARY, linewidth = 2, markersize = 6)
        for position, value in enumerate(table["default_rate_%"]):
            rate.annotate(
                f"{value:.1f}%", (position, value), xytext = (4, 6), textcoords = "offset points", ha = "left", fontsize = 9
            )
        rate.margins(x = 0.15, y = 0.2)
        rate.set_ylim(bottom = 0)
        rate.tick_params(axis = "x", labelsize = 8)
        rate.set_xlabel("Score band")
    axes[0, 0].set_ylabel("% of applications")
    axes[1, 0].set_ylabel("Bad rate (%)")

    return chart["fig"]


def plot_cumulative_odds(
    band_tables: dict
) -> plt.Figure:

    """
    Plot the cumulative odds per band of every sample.

    Description:
        Goods and bads are cumulated from the riskiest band upward.
        Good:bad odds on top, bad:good odds below.

    Args:
        band_tables (dict)                  : Band tables, keyed by sample.

    Returns:
        plt.Figure: Two rows of panels.
    """

    chart = create_figure(
        "Cumulative odds from the riskiest band", rows = 2, columns = len(band_tables), figsize = (12, 5.5),
        sharey = "row", sharex = True
    )
    axes = chart["axes"].reshape(2, -1)
    for (name, table), column in zip(band_tables.items(), axes.T):
        good_bad = table["goods"].cumsum() / table["bads"].cumsum()
        column[0].set_title(SAMPLE_LABELS[name], fontsize = 11, color = MUTED)
        for ax, odds, colour, style in [(column[0], good_bad, SECONDARY, "{:.1f}"), (column[1], 1 / good_bad, PRIMARY, "{:.3f}")]:
            ax.fill_between(table["score_range"], odds, color = colour, alpha = 0.3, linewidth = 0)
            ax.plot(table["score_range"], odds, "o-", color = colour, linewidth = 2, markersize = 6)
            for position, value in enumerate(odds):
                ax.annotate(
                    style.format(value), (position, value), xytext = (0, 8) if ax is column[0] else (4, 6),
                    textcoords = "offset points", ha = "center" if ax is column[0] else "left", fontsize = 9
                )
            ax.margins(x = 0.15, y = 0.2)
            ax.set_ylim(bottom = 0)
        column[1].tick_params(axis = "x", labelsize = 8)
        column[1].set_xlabel("Score band")
    axes[0, 0].set_ylabel("Good:bad odds")
    axes[1, 0].set_ylabel("Bad:good odds")

    return chart["fig"]


def plot_band_rates(
    band_tables: dict
) -> plt.Figure:

    """
    Plot the bad rate and good rate per band of every sample.

    Description:
        Stacked to 100%. The bad rate must fall with each higher band.

    Args:
        band_tables (dict)                  : Band tables, keyed by sample.

    Returns:
        plt.Figure: One panel per sample.
    """

    chart = create_figure(
        "Bad rate and good rate per score band", columns = len(band_tables), figsize = (12, 3.8), sharey = True
    )
    for (name, table), ax in zip(band_tables.items(), chart["axes"]):
        good_rate = 100 - table["default_rate_%"]
        bads = ax.bar(table["score_range"], table["default_rate_%"], width = 0.65, color = PRIMARY, label = "Bad rate")
        ax.bar(table["score_range"], good_rate, bottom = table["default_rate_%"], width = 0.65, color = NEUTRAL, label = "Good rate")
        for bar, value in zip(bads, table["default_rate_%"]):
            ax.annotate(
                f"{value:.1f}%", (bar.get_x() + bar.get_width() / 2, value), xytext = (0, 4), textcoords = "offset points",
                ha = "center", fontsize = 9, color = "#475467"
            )
        ax.set_title(SAMPLE_LABELS[name], fontsize = 11, color = MUTED)
        ax.tick_params(axis = "x", labelsize = 8)
        ax.set_xlabel("Score band")
    chart["axes"][0].set_ylabel("% of band")
    handles, labels = chart["axes"][0].get_legend_handles_labels()
    chart["fig"].legend(handles, labels, loc = "outside upper right", ncols = 2, frameon = False)

    return chart["fig"]


def plot_roc_ks(
    band_tables: dict,
    metrics: pd.DataFrame
) -> plt.Figure:

    """
    Plot the ROC and KS curves at score band level.

    Description:
        One row per sample: ROC on the left, cumulative shares with the
        largest gap on the right.

    Args:
        band_tables (dict)                  : Band tables, keyed by sample.
        metrics (pd.DataFrame)              : Output of evaluate_bands().

    Returns:
        plt.Figure: Two panels per sample.
    """

    values = metrics.set_index(["sample", "metric"])["value"]
    chart = create_figure(
        "ROC and KS curves at score band level", rows = len(band_tables), columns = 2, figsize = (10, 4 * len(band_tables))
    )
    for (name, table), (roc, ks) in zip(band_tables.items(), chart["axes"].reshape(-1, 2)):
        roc.plot([0, *table["cum_good_%"]], [0, *table["cum_bad_%"]], "o-", color = PRIMARY, linewidth = 2, markersize = 5, label = "Model")
        roc.plot([0, 100], [0, 100], color = MUTED, linestyle = "--", linewidth = 1.2, label = "Random model")
        roc.set_title(
            f"{SAMPLE_LABELS[name]}: AUC {values[name, 'AUC']:.2%}, Gini {values[name, 'Gini']:.2%}", fontsize = 11, color = MUTED
        )
        roc.set_xlabel("Cumulative goods (%)")
        roc.set_ylabel("Cumulative bads (%)")
        roc.legend(frameon = False, loc = "lower right")

        # Cumulative shares with the KS gap
        for column, label, colour in [("cum_bad_%", "Bads", PRIMARY), ("cum_good_%", "Goods", SECONDARY)]:
            ks.plot(table["score_range"], table[column], "o-", color = colour, linewidth = 2, markersize = 5, label = label)
        widest = int((table["cum_bad_%"] - table["cum_good_%"]).abs().to_numpy().argmax())
        ks.vlines(widest, table["cum_good_%"].iloc[widest], table["cum_bad_%"].iloc[widest], color = MUTED, linestyle = "--", linewidth = 1.2)
        ks.set_title(f"{SAMPLE_LABELS[name]}: KS {values[name, 'KS']:.2%}", fontsize = 11, color = MUTED)
        ks.set_xlabel("Score band")
        ks.set_ylabel("Cumulative share (%)")
        ks.set_ylim(bottom = 0)
        ks.tick_params(axis = "x", labelsize = 9)
        ks.legend(frameon = False, loc = "lower right")

    return chart["fig"]


def plot_score_samples(
    scores: dict,
    bin_width: int = 5
) -> plt.Figure:

    """
    Compare the score distribution of the samples.

    Description:
        Each sample sums to 100%. Dev is the filled background.

    Args:
        scores (dict)                       : Scores (pd.Series), keyed by sample.
        bin_width (int)                     : Histogram bin width in points (Default: 5).

    Returns:
        plt.Figure: Overlaid histograms.
    """

    low = min(score.min() for score in scores.values()) // bin_width * bin_width
    edges = np.arange(low, max(score.max() for score in scores.values()) + 2 * bin_width, bin_width)
    colours = {"dev": NEUTRAL, "validation": SECONDARY, "oot": PRIMARY}
    chart = create_figure("Score distribution of dev, validation and OOT", figsize = (8.5, 4.5))
    ax = chart["axes"][0]
    for name, score in scores.items():
        share = np.histogram(score, edges)[0] / len(score) * 100
        label = f"{SAMPLE_LABELS[name].split(' ')[0]}, mean {score.mean():.0f}"
        ax.stairs(share, edges, fill = name == "dev", color = colours[name], linewidth = 2, label = label)
    ax.set_xlabel("Score")
    ax.set_ylabel("% of sample")
    ax.set_ylim(bottom = 0)
    ax.legend(frameon = False, loc = "upper left")

    return chart["fig"]
