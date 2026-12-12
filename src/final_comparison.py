"""Paired inference and separately labeled post hoc diagnostics for Phase 5."""

import numpy as np
import pandas as pd

from .evaluate_inspection import budget_mask, combine_predictions
from .evaluate_learned_inspection import selection_diagnostics
from .inspection_diagnostics import disagreement_analysis
from .learned_benefit import benefit_targets, uncertainty
from .train_baselines import TARGET, evaluate_model


def cluster_bootstrap(domains, paired_difference, resamples, seed, confidence_level):
    """Resample whole domains and recompute the paired URL-weighted error-rate difference."""
    table = pd.DataFrame({"domain": np.asarray(domains), "difference": np.asarray(paired_difference)})
    if table["domain"].isna().any() or table.empty:
        raise ValueError("Cluster bootstrap requires a registered domain for every paired prediction.")
    clusters = table.groupby("domain")["difference"].agg(["size", "sum"])
    # Identical (URL count, error difference) clusters are exchangeable in the bootstrap.
    # Sampling their multiplicities via a multinomial gives the same bootstrap distribution.
    patterns = clusters.value_counts(sort=False)
    n_domains = len(clusters)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n_domains, patterns.to_numpy() / n_domains, size=resamples)
    sizes = patterns.index.get_level_values("size").to_numpy()
    differences = patterns.index.get_level_values("sum").to_numpy()
    bootstrap = (draws @ differences) / (draws @ sizes)
    alpha = 1 - confidence_level
    lower, upper = np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2])
    return {
        "error_rate_difference": table["difference"].mean(),
        "ci_lower": float(lower), "ci_upper": float(upper),
        "n_domains": n_domains, "n_domains_with_discordant_urls": table.loc[
            table["difference"].ne(0), "domain"
        ].nunique(),
        "n_domains_with_nonzero_net_difference": int(clusters["sum"].ne(0).sum()),
        "n_test_urls": len(table),
    }


def primary_comparison(pair, orders, domains, primary, bootstrap):
    selected = {}
    metrics = {}
    predictions = pair[[TARGET]].copy()
    keys = {"uncertainty": primary["comparator"], "learned": primary["candidate"]}
    for label, policy in keys.items():
        selected[label] = budget_mask(orders[policy, None], primary["budget_pct"])
        proba, pred = combine_predictions(pair, selected[label])
        metrics[label], _ = evaluate_model(pair[TARGET], proba)
        predictions[f"{label}_inspected"] = selected[label]
        predictions[f"{label}_prob"] = proba
        predictions[f"{label}_pred"] = pred
        predictions[f"{label}_correct"] = pred == pair[TARGET].to_numpy()

    unc = predictions["uncertainty_correct"]
    learned = predictions["learned_correct"]
    matrix = {
        "both_correct": int((unc & learned).sum()), "both_incorrect": int((~unc & ~learned).sum()),
        "only_uncertainty_correct": int((unc & ~learned).sum()), "only_learned_correct": int((~unc & learned).sum()),
    }
    pairs = pd.DataFrame({"outcome": list(matrix), "count": list(matrix.values())})
    u_errors, l_errors = int((~unc).sum()), int((~learned).sum())
    stage1_errors = int(pair["stage1_pred"].ne(pair[TARGET]).sum())
    results = {
        "split": primary["split"], "condition": primary["condition"], "budget_pct": primary["budget_pct"],
        "n_test_urls": len(pair), "n_inspected_each": int(selected["learned"].sum()),
        "uncertainty_errors": u_errors, "learned_errors": l_errors, "fewer_errors_with_learned": u_errors - l_errors,
        "absolute_error_count_difference": abs(u_errors - l_errors),
        "relative_error_reduction": (u_errors - l_errors) / u_errors if u_errors else np.nan,
        "uncertainty_net_errors_prevented": stage1_errors - u_errors,
        "learned_net_errors_prevented": stage1_errors - l_errors,
    }
    for key in ("recall", "f1", "fpr"):
        results[f"uncertainty_{key}"] = metrics["uncertainty"][key]
        results[f"learned_{key}"] = metrics["learned"][key]
        results[f"learned_minus_uncertainty_{key}"] = metrics["learned"][key] - metrics["uncertainty"][key]

    difference = learned.astype(int) - unc.astype(int)
    if not domains.index.equals(pair.index):
        raise ValueError("Primary registered domains and paired predictions differ by row_id.")
    interval = cluster_bootstrap(domains, difference, bootstrap["resamples"], bootstrap["seed"],
                                 bootstrap["confidence_level"])
    interval.update(bootstrap)
    return pd.DataFrame([results]), pairs, pd.DataFrame([interval]), predictions


def post_hoc_analysis(split, condition, pair, ranks, primary_budget):
    _, disagreement, confidence = disagreement_analysis(pair, uncertainty(pair["stage1_prob"]))
    ordered = {policy: np.argsort(ranks[f"{policy}_rank"].to_numpy())
               for policy in ("learned_benefit", "uncertainty")}
    selection = selection_diagnostics(pair, ordered["learned_benefit"], ordered["uncertainty"])
    benefit = benefit_targets(pair)
    cutoff = len(pair) * primary_budget // 100
    missed = benefit.eq(1) & ranks["learned_benefit_rank"].gt(cutoff)
    details = pair.loc[missed].join(ranks.loc[missed, [
        "learned_benefit_rank", "uncertainty_rank", "learned_expected_benefit",
    ]], validate="one_to_one")
    details["stage1_confidence"] = np.maximum(details["stage1_prob"], 1 - details["stage1_prob"])
    details["uncertainty_inspected"] = details["uncertainty_rank"].le(cutoff)
    details["budget_pct"] = primary_budget
    details = details.sort_values("learned_benefit_rank", ascending=False).reset_index()
    return {name: frame.assign(split=split, condition=condition) for name, frame in {
        "stage_disagreement": disagreement, "confidence_by_disagreement": confidence,
        "learned_selection_diagnostics": selection, "missed_correctable_examples": details,
    }.items()}
