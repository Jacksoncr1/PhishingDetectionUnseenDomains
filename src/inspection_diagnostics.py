"""Validation-only disagreement, URL feature, and figure diagnostics for Phase 3."""

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from .train_baselines import SEED, TARGET, THRESHOLD


CONFIDENCE_THRESHOLDS = (90, 95, 99)
PERMUTATION_REPEATS = 3
CORRECTED = "stage1_wrong_stage2_correct"
HARMED = "stage1_correct_stage2_wrong"
DISAGREEMENT_GROUPS = ("both_correct", CORRECTED, HARMED, "both_wrong")


def disagreement_analysis(pair, uncertainty):
    diagnostics = pair.copy()
    wrong1 = diagnostics["stage1_wrong"] = pair["stage1_pred"] != pair[TARGET]
    wrong2 = diagnostics["stage2_wrong"] = pair["stage2_pred"] != pair[TARGET]
    diagnostics["disagreement_group"] = np.select(
        [~wrong1 & ~wrong2, wrong1 & ~wrong2, ~wrong1 & wrong2],
        DISAGREEMENT_GROUPS[:3], default="both_wrong",
    )
    probability = pair["stage1_prob"]
    confidence = diagnostics["stage1_confidence"] = np.maximum(probability, 1 - probability)
    diagnostics["stage1_uncertainty"] = uncertainty

    counts = diagnostics["disagreement_group"].value_counts()
    summary = pd.DataFrame([{
        "n_validation": len(pair), "both_correct": counts.get("both_correct", 0),
        "stage1_errors_corrected": counts.get(CORRECTED, 0),
        "stage1_correct_harmed": counts.get(HARMED, 0), "both_wrong": counts.get("both_wrong", 0),
        "stage1_errors": wrong1.sum(), "stage2_errors": wrong2.sum(),
        "net_error_reduction": wrong1.sum() - wrong2.sum(),
        **{f"stage1_errors_conf_ge_{pct}": (wrong1 & (confidence >= pct / 100)).sum()
           for pct in CONFIDENCE_THRESHOLDS},
    }])

    distribution = []
    for group in DISAGREEMENT_GROUPS:
        values = confidence.loc[diagnostics["disagreement_group"].eq(group)]
        distribution.append({
            "disagreement_group": group, "count": len(values),
            "confidence_mean": values.mean(), "confidence_std": values.std(),
            "confidence_min": values.min(), "confidence_max": values.max(),
            **{f"confidence_p{pct}": values.quantile(pct / 100) for pct in (10, 25, 50, 75, 90)},
            **{f"confidence_ge_{pct}": (values >= pct / 100).sum() for pct in CONFIDENCE_THRESHOLDS},
        })
    return diagnostics, summary, pd.DataFrame(distribution)


def negative_error_count(model, features, labels):
    with joblib.parallel_config(backend="sequential"):
        probabilities = model.predict_proba(features)[:, 1]
    return -np.count_nonzero((probabilities >= THRESHOLD) != labels)


def feature_importance(model, x_val, y_val, saved_probs):
    with joblib.parallel_config(backend="sequential"):
        probabilities = model.predict_proba(x_val)[:, 1]
    if not np.allclose(probabilities, saved_probs, rtol=0, atol=1e-12):
        raise ValueError("Saved Stage 1 pipeline does not reproduce its validation probabilities.")
    if not np.array_equal(probabilities >= THRESHOLD, saved_probs >= THRESHOLD):
        raise ValueError("Saved Stage 1 pipeline does not reproduce its validation classes.")

    # A decrease in negative error count is an increase in validation errors.
    permuted = permutation_importance(
        model, x_val, y_val.to_numpy(), scoring=negative_error_count,
        n_repeats=PERMUTATION_REPEATS, random_state=SEED, n_jobs=1,
    )
    return pd.DataFrame({
        "feature": x_val.columns,
        "impurity_importance": model["classifier"].feature_importances_,
        "permutation_extra_errors_mean": permuted.importances_mean,
        "permutation_extra_errors_std": permuted.importances.std(axis=1, ddof=1),
    }).sort_values("permutation_extra_errors_mean", ascending=False, kind="stable")


def url_feature_summaries(x_val, diagnostics):
    data = x_val.join(diagnostics[[TARGET, "stage1_wrong"]], validate="one_to_one")
    https = []
    profiles = []
    for label, subset in data.groupby(TARGET):
        for cohort, selection in (
            ("all", subset),
            ("stage1_correct", subset.loc[~subset["stage1_wrong"]]),
            ("stage1_wrong", subset.loc[subset["stage1_wrong"]]),
        ):
            values = selection[x_val.columns]
            https_values = values["IsHTTPS"]
            https.append({
                TARGET: label, "cohort": cohort, "n_rows": len(values),
                "n_https": https_values.eq(1).sum(), "n_http": https_values.eq(0).sum(),
                "n_missing": https_values.isna().sum(), "https_fraction": https_values.mean(),
            })
            stats = values.describe(percentiles=[0.05, 0.5, 0.95]).T.rename(columns={
                "count": "n_nonmissing", "5%": "p05", "50%": "median", "95%": "p95",
            })
            stats["n_nonmissing"] = stats["n_nonmissing"].astype(int)
            stats["fraction_zero"] = values.eq(0).sum() / values.count()
            stats["fraction_one"] = values.eq(1).sum() / values.count()
            profiles.append(stats.rename_axis("feature").reset_index().assign(
                is_phishing=label, cohort=cohort, n_rows=len(values),
            ))
    return pd.DataFrame(https), pd.concat(profiles, ignore_index=True)


def save_figure(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_diagnostics(out, split, summary, diagnostics, importance):
    title = {"random": "Random validation", "domain": "Domain-disjoint validation"}[split]
    style = {
        "random": ("#585d6d", "o", "Random (mean ± 1 SD)"),
        "uncertainty": ("#12627f", "s", "Uncertainty"),
        "novelty": ("#a94b0c", "^", "Novelty"),
    }
    for metric, label in (("recall", "Phishing recall"), ("errors", "Classification errors"), ("f1", "F1-score")):
        fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
        for policy, (color, marker, legend) in style.items():
            points = summary.loc[summary["policy"].eq(policy)]
            x, y = points["budget_pct"].to_numpy(), points[f"{metric}_mean"].to_numpy()
            ax.plot(x, y, marker=marker, label=legend, color=color, linewidth=1.8, markersize=5)
            if policy == "random":
                spread = points[f"{metric}_std"].to_numpy()
                ax.fill_between(x, y - spread, y + spread, color=color, alpha=0.18)
        ax.set(title=title, xlabel="Inspection budget (%)", ylabel=label,
               xticks=sorted(summary["budget_pct"].unique()))
        if metric != "errors":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False, loc="best")
        save_figure(fig, out / f"{split}_{metric}_vs_budget.png")

    corrected = diagnostics["disagreement_group"].eq(CORRECTED)
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    for mask, label, color in ((corrected, "Stage 1 errors corrected by Stage 2", "#12627f"),
                               (~corrected, "All other examples", "#585d6d")):
        values = diagnostics.loc[mask, "stage1_uncertainty"]
        if len(values):
            levels, counts = np.unique(values, return_counts=True)
            ax.step(np.r_[0, levels, 0.5], np.r_[0, counts.cumsum() / len(values), 1],
                    where="post", color=color, linewidth=1.8, label=f"{label} (n={len(values):,})")
    ax.axvline(0.1, color="#a94b0c", linestyle="--", linewidth=1, label="90% confidence cutoff")
    ax.set(title=title, xlabel="Stage 1 uncertainty (larger means less confident)",
           ylabel="Cumulative share of group", xlim=(0, 0.5), ylim=(0, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, out / f"{split}_stage1_uncertainty.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6.4), sharey=True, layout="constrained")
    features = importance["feature"]
    axes[0].barh(features, importance["permutation_extra_errors_mean"], color="#12627f",
                 xerr=importance["permutation_extra_errors_std"], error_kw={"elinewidth": 1, "capsize": 2})
    axes[0].set(xlabel="Additional classification errors", title="Validation permutation (mean ± 1 SD)")
    axes[1].barh(features, importance["impurity_importance"], color="#a94b0c")
    axes[1].set(xlabel="Share of total impurity reduction", title="Random forest impurity importance")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.axvline(0, color="#585d6d", linewidth=0.7)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
    fig.suptitle(f"{title} | URL-only feature importance")
    save_figure(fig, out / f"{split}_url_feature_importance.png")
