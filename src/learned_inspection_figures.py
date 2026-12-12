"""Publication figures for the validation-only Phase 4 comparisons."""

from .inspection_diagnostics import save_figure

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


SPLIT_LABELS = {"random": "Random split", "domain": "Domain-disjoint split"}
POLICY_STYLES = {
    "random": ("#616776", "o", "Random (20 seeds)"),
    "uncertainty": ("#12627f", "s", "Uncertainty"),
    "novelty": ("#a94b0c", "^", "Novelty"),
    "learned_benefit": ("#68379b", "D", "Learned benefit"),
}


def plot_policy_metric(path, data, metric, label):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, (split, title) in zip(axes, SPLIT_LABELS.items()):
        rows = data.loc[data["split"].eq(split)]
        for policy, (color, marker, legend) in POLICY_STYLES.items():
            points = rows.loc[rows["policy"].eq(policy)].sort_values("budget_pct")
            x = points["budget_pct"].to_numpy()
            y = points[f"{metric}_mean"].to_numpy()
            ax.plot(x, y, color=color, marker=marker, label=legend, linewidth=1.8, markersize=5)
            if policy == "random":
                spread = points[f"{metric}_std"].to_numpy()
                ax.fill_between(x, y - spread, y + spread, color=color, alpha=0.2)
        ax.set(title=title, xlabel="Inspection budget (%)", xticks=sorted(rows["budget_pct"].unique()))
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel(label)
    if metric == "recall":
        axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation with original features")
    save_figure(fig, path)


def plot_robustness(path, robustness):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    condition_labels = {"original": "Original", "no_https": "No HTTPS"}
    for ax, (split, title) in zip(axes, SPLIT_LABELS.items()):
        rows = robustness[robustness["split"].eq(split)]
        for (condition, policy), points in rows.groupby(["condition", "policy"], sort=False):
            color, marker, _ = POLICY_STYLES[policy]
            points = points.sort_values("budget_pct")
            ax.plot(points["budget_pct"], points["errors_mean"], color=color, marker=marker,
                    linestyle="-" if condition == "original" else "--", linewidth=1.8, markersize=5,
                    label=f"{condition_labels[condition]} · {policy.replace('_', ' ').capitalize()}")
        ax.set(title=title, xlabel="Inspection budget (%)", xticks=sorted(rows["budget_pct"].unique()))
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Classification errors")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Sensitivity to removing IsHTTPS")
    save_figure(fig, path)


def plot_baselines(path, baselines):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), layout="constrained", sharey=True)
    for ax, (split, title) in zip(axes, SPLIT_LABELS.items()):
        rows = baselines[baselines["split"].eq(split)].set_index(["features", "condition"])
        for condition, label, offset, color in (("original", "Original", -0.18, "#12627f"),
                                                 ("no_https", "No HTTPS", 0.18, "#a94b0c")):
            heights = [rows.loc[(group, condition), "errors"] for group in ("url", "full")]
            bars = ax.bar([offset, 1 + offset], heights, width=0.32, label=label, color=color)
            ax.bar_label(bars, padding=3, fontsize=9)
        ax.set(title=title, xticks=[0, 1], xticklabels=["URL only", "Full features"])
        ax.margins(y=0.16)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Classification errors")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Baseline validation errors by feature condition")
    save_figure(fig, path)


def write_figures(out, original, robustness, baselines):
    for metric, label in (("errors", "Classification errors"), ("recall", "Phishing recall"),
                          ("corrected", "Correctable Stage 1 errors selected")):
        plot_policy_metric(out / f"original_{metric}_vs_budget.png", original, metric, label)
    plot_robustness(out / "robustness_errors_vs_budget.png", robustness)
    plot_baselines(out / "feature_ablation_baselines.png", baselines)
