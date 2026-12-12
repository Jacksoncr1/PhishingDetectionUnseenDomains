"""Figures that distinguish measured model time from hypothetical acquisition work."""

import numpy as np

from .inspection_diagnostics import save_figure
from .inspection_costs import DIRECT, LEARNED, UNCERTAINTY

from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter


STYLES = {
    DIRECT: ("Direct full-feature", "#505869", "o", "-"),
    UNCERTAINTY: ("Uncertainty", "#12627f", "s", "--"),
    LEARNED: ("Learned benefit", "#68379b", "D", "-"),
}


def primary_rows(frame, primary_budget):
    return frame.loc[frame["system"].eq(DIRECT) | frame["budget_pct"].eq(primary_budget)]


def plot_measured(path, summary, primary_budget):
    rows = primary_rows(summary.loc[summary["mode"].eq("batch") & summary["component"].eq("total")], primary_budget)
    rows = rows.set_index("system").loc[list(STYLES)]
    fig, ax = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    median = rows["median_seconds"].to_numpy()
    errors = np.vstack([median - rows["p5_seconds"], rows["p95_seconds"] - median])
    labels = [STYLES[system][0] if system == DIRECT else f"{STYLES[system][0]}\n{primary_budget}% inspection"
              for system in rows.index]
    ax.barh(labels, median, color=[STYLES[system][1] for system in rows.index], xerr=errors,
            error_kw={"capsize": 4, "elinewidth": 1.4}, height=0.52)
    for i, (seconds, upper) in enumerate(zip(median, rows["p95_seconds"])):
        ax.annotate(f"{seconds:.3f} s", (upper, i), xytext=(7, 0), textcoords="offset points", va="center")
    ax.set(xlabel="Seconds per batch", title="Median and 5th–95th percentile per system")
    fig.suptitle("Measured ML processing time on preloaded features")
    ax.margins(x=0.22)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.23)
    ax.set_axisbelow(True)
    save_figure(fig, path)


def plot_acquisition(path, costs, primary_budget):
    fig, ax = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    primary = primary_rows(costs, primary_budget)
    for system, (label, color, marker, linestyle) in STYLES.items():
        points = primary.loc[primary["system"].eq(system)].sort_values("assumed_acquisition_ms_per_page")
        ax.plot(points["assumed_acquisition_ms_per_page"], points["estimated_total_serial_work_seconds"],
                color=color, marker=marker, linestyle=linestyle, markersize=5,
                label=label if system == DIRECT else f"{label} ({primary_budget}%)")
    ax.set(xlabel="Assumed webpage acquisition cost (ms per inspected URL)", ylabel="Estimated serial work (seconds)",
           title="Hypothetical acquisition work plus measured ML processing", xscale="log", yscale="log",
           xticks=sorted(primary["assumed_acquisition_ms_per_page"].unique()))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    save_figure(fig, path)


def plot_savings(path, costs):
    fig, ax = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    for system, alpha in ((UNCERTAINTY, 0.75), (LEARNED, 1.0)):
        label, color, marker, linestyle = STYLES[system]
        for assumption, shade in ((10, color), (1000, "#677487" if system == UNCERTAINTY else "#aa77cf")):
            points = costs.loc[costs["system"].eq(system) & costs["assumed_acquisition_ms_per_page"].eq(assumption)]
            ax.plot(points["budget_pct"], points["estimated_work_reduction_pct"], label=f"{label} · {assumption:,} ms",
                    marker=marker, color=shade, linestyle=linestyle, alpha=alpha, markersize=5)
    ax.axhline(0, color="#9096a0", linewidth=1)
    ax.set(xlabel="Inspection budget (%)", ylabel="Reduction in estimated serial work (%)",
           title="Estimated work saved relative to direct full inspection", xticks=sorted(costs["budget_pct"].unique()))
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    save_figure(fig, path)


def plot_tradeoff(path, costs):
    fig, ax = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    scenario = costs.loc[costs["assumed_acquisition_ms_per_page"].eq(100)]
    for system, (label, color, marker, linestyle) in STYLES.items():
        points = scenario.loc[scenario["system"].eq(system)]
        ax.plot(points["estimated_total_serial_work_seconds"], points["classification_errors"], label=label,
                color=color, marker=marker, linestyle=linestyle, markersize=5)
        if system == LEARNED:
            for row in points.itertuples(index=False):
                offset = (-8, 10) if row.budget_pct == 100 else (6, -12 if row.budget_pct == 0 else 9)
                ax.annotate(f"{row.budget_pct}%", (row.estimated_total_serial_work_seconds, row.classification_errors),
                            xytext=offset, textcoords="offset points", ha="right" if row.budget_pct == 100 else "left",
                            color=color, fontsize=9)
    ax.set(xlabel="Estimated serial work (seconds)", ylabel="Frozen Phase 5 classification errors",
           title="Error–work trade-off at 100 ms assumed acquisition per page")
    ax.margins(x=0.08, y=0.14)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    save_figure(fig, path)


def write_figures(out, summary, costs, primary_budget):
    plot_measured(out / "measured_ml_time.png", summary, primary_budget)
    plot_acquisition(out / "hypothetical_acquisition_work.png", costs, primary_budget)
    plot_savings(out / "estimated_savings_vs_budget.png", costs)
    plot_tradeoff(out / "errors_vs_estimated_work.png", costs)
