"""Research figures for the frozen held-out evaluation."""

from .inspection_diagnostics import save_figure
from .learned_inspection_figures import POLICY_STYLES, SPLIT_LABELS, plot_robustness

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def test_curve(path, data, metric, label):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, (split, title) in zip(axes, SPLIT_LABELS.items()):
        rows = data.loc[data["split"].eq(split) & data["condition"].eq("original")]
        for policy, (color, marker, name) in POLICY_STYLES.items():
            points = rows.loc[rows["policy"].eq(policy)].sort_values("budget_pct")
            x = points["budget_pct"].to_numpy()
            y = points[f"{metric}_mean"].to_numpy()
            ax.plot(x, y, label=name, color=color, marker=marker, linewidth=1.8, markersize=5)
            if policy == "random":
                sd = points[f"{metric}_std"].to_numpy()
                ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.20)
        ax.set(title=title, xlabel="Inspection budget (%)", xticks=sorted(rows["budget_pct"].unique()))
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel(label)
    if metric == "recall":
        axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Held-out test | Original features")
    save_figure(fig, path)


def validation_test_curve(path, data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, (split, title) in zip(axes, SPLIT_LABELS.items()):
        rows = data.loc[data["split"].eq(split) & data["condition"].eq("original")]
        for policy in ("uncertainty", "learned_benefit"):
            color, marker, name = POLICY_STYLES[policy]
            subset = rows.loc[rows["policy"].eq(policy)].sort_values("budget_pct")
            for evaluation, style in (("validation", "--"), ("test", "-")):
                ax.plot(subset["budget_pct"], subset[f"errors_per_10000_{evaluation}"], color=color, marker=marker,
                        linestyle=style, label=f"{name} · {evaluation}", linewidth=1.8, markersize=5)
        ax.set(title=title, xlabel="Inspection budget (%)", xticks=sorted(rows["budget_pct"].unique()))
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Errors per 10,000 URLs")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation versus held-out test | Original features")
    save_figure(fig, path)


def primary_plot(path, comparison, bootstrap):
    result, interval = comparison.iloc[0], bootstrap.iloc[0]
    fig, (counts, effect) = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained")
    policies = ("uncertainty", "learned_benefit")
    bars = counts.bar([POLICY_STYLES[policy][2] for policy in policies],
                      [result["uncertainty_errors"], result["learned_errors"]],
                      color=[POLICY_STYLES[policy][0] for policy in policies], width=0.57)
    counts.bar_label(bars, padding=4)
    counts.set_ylabel("Classification errors")
    counts.margins(y=0.15)
    counts.grid(axis="y", alpha=0.22)
    counts.set_axisbelow(True)

    estimate = 10000 * interval["error_rate_difference"]
    lower, upper = 10000 * interval["ci_lower"], 10000 * interval["ci_upper"]
    effect.axvline(0, color="#616776", linestyle="--", linewidth=1)
    effect.plot([lower, upper], [0, 0], color="#68379b", linewidth=2, marker="|")
    effect.scatter([estimate], [0], color="#68379b", marker="D", zorder=3)
    span = max(upper, estimate, 0) - min(lower, estimate, 0)
    margin = max(span * 0.15, 0.5)
    effect.set(xlim=(min(lower, estimate, 0) - margin, max(upper, estimate, 0) + margin), ylim=(-1, 1), yticks=[],
               xlabel="Fewer errors per 10,000 URLs with learned benefit",
               title=f"Paired domain-bootstrap {interval['confidence_level']:.0%} interval")
    fig.suptitle(f"Domain-disjoint test | Original features | {int(result['budget_pct'])}% inspection")
    save_figure(fig, path)


def write_figures(out, summary, validation_test, primary, bootstrap):
    test_curve(out / "test_errors_vs_budget.png", summary, "errors", "Classification errors")
    test_curve(out / "test_recall_vs_budget.png", summary, "recall", "Phishing recall")
    plot_robustness(out / "test_original_vs_no_https.png", summary.loc[summary["policy"].ne("novelty")])
    validation_test_curve(out / "validation_vs_test.png", validation_test)
    primary_plot(out / "primary_25_pct.png", primary, bootstrap)
