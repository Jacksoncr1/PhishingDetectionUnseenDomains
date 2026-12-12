"""Evaluate learned-benefit inspection and the IsHTTPS ablation on validation sets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from pandas.api.types import is_numeric_dtype

from .evaluate_inspection import (
    BUDGETS, RANDOM_SEEDS, budget_mask, combine_predictions, evaluate_order,
    indexed_rows, load_baselines, load_inputs, score_order, summarize_runs, validate_endpoints,
)
from .inspection_diagnostics import CONFIDENCE_THRESHOLDS, disagreement_analysis
from .learned_benefit import (
    DEFAULT_FOLDS, SELECTOR_VARIANTS, benefit_targets, fit_selector, fit_stage, generate_oof,
    load_cached_oof, oof_fingerprint, phishing_probabilities, predict_benefit, save_oof, selector_inputs,
    selector_weights, training_support, uncertainty,
)
from .learned_inspection_figures import write_figures
from .train_baselines import (
    DOMAIN, PROCESSED_DIR, RESULTS_DIR, ROW_ID, SEED, SPLIT_NAMES, TARGET, THRESHOLD, evaluate_model,
)


REMOVED_FEATURE = "IsHTTPS"
ABLATION = "no_https"
ORIGINAL = "original"
LEARNED = "learned_benefit"
HIGH_CONFIDENCE = CONFIDENCE_THRESHOLDS[0] / 100


def read_csv(path, **options):
    return pd.read_csv(path, float_precision="round_trip", **options)


def load_phase4_inputs(processed_dir):
    urls, features, partitions = load_inputs(processed_dir)
    webpage = [column for column in features["full"] if column not in features["url"]]
    data = indexed_rows(pd.read_csv(processed_dir / "cleaned.csv", usecols=[ROW_ID, DOMAIN, TARGET, *webpage],
                                    dtype={DOMAIN: "string", TARGET: "string"}, low_memory=False), "cleaned.csv")
    if not data.index.equals(urls.index):
        raise ValueError("cleaned.csv: URL and webpage records differ by row_id.")
    nonnumeric = [column for column in webpage if not is_numeric_dtype(data[column])]
    if nonnumeric:
        raise ValueError(f"cleaned.csv: webpage model features must be numeric: {nonnumeric}.")
    return urls.join(data, validate="one_to_one"), features, partitions


def remove_https(features):
    """Preserve the Phase 2 feature order and exclude exactly IsHTTPS from both stages."""
    if any(REMOVED_FEATURE not in columns for columns in features.values()):
        raise ValueError(f"Both original feature lists must include {REMOVED_FEATURE} for the ablation.")
    return {group: [column for column in columns if column != REMOVED_FEATURE]
            for group, columns in features.items()}


def load_phase3(results_dir):
    phase3 = results_dir / "phase3"
    baseline = read_csv(results_dir / "baseline_results.csv").set_index(
        ["split", "features", "model"], verify_integrity=True,
    )
    runs = read_csv(phase3 / "inspection_policy_runs.csv", dtype={"seed": "Int64"})
    examples = read_csv(phase3 / "example_diagnostics.csv", usecols=[
        "split", ROW_ID, TARGET, "stage1_prob", "stage1_pred", "stage2_prob", "stage2_pred", "uncertainty_rank",
    ])
    oracle = read_csv(phase3 / "oracle_upper_bound.csv")
    return baseline, runs, examples, oracle


def validate_phase3(split, pair, runs, examples, oracle, baseline):
    comparison = indexed_rows(examples.loc[examples["split"].eq(split)], "Phase 3 example diagnostics")
    if not comparison.index.equals(pair.index) or not np.array_equal(comparison[pair.columns], pair):
        raise ValueError(f"{split}: Phase 3 and Phase 2 validation outcomes differ by row_id.")
    expected = {(policy, seed, budget) for policy, seeds in (
        ("random", RANDOM_SEEDS), ("uncertainty", (None,)), ("novelty", (None,)),
    ) for seed in seeds for budget in BUDGETS}
    actual = {(row.policy, None if pd.isna(row.seed) else row.seed, row.budget_pct)
              for row in runs.itertuples(index=False)}
    if len(runs) != len(expected) or actual != expected:
        raise ValueError(f"{split}: Phase 3 policy runs do not have the expected budgets and seeds.")
    if set(oracle["policy"]) != {"oracle_analysis_only"} or tuple(oracle["budget_pct"]) != BUDGETS:
        raise ValueError(f"{split}: invalid Phase 3 oracle results.")
    for table in (runs, oracle):
        counts = len(pair) * table["budget_pct"] // 100
        if not table["n_inspected"].eq(counts).all():
            raise ValueError(f"{split}: saved Phase 3 inspection counts differ from the requested budgets.")
    for _, run in runs.groupby(["policy", "seed"], dropna=False):
        validate_endpoints(run.to_dict("records"), baseline, split)
    validate_endpoints(oracle.to_dict("records"), baseline, split)

    order = score_order(pair.index, uncertainty(pair["stage1_prob"]))
    if not np.array_equal(comparison["uncertainty_rank"].to_numpy()[order], np.arange(1, len(pair) + 1)):
        raise ValueError(f"{split}: uncertainty ranking differs from Phase 3.")
    return order


def record_policy(split, name, seed, pair, order, baseline):
    metrics = evaluate_order(pair, order)
    validate_endpoints(metrics, baseline, split)
    return pd.DataFrame(metrics).assign(split=split, policy=name, seed=seed).astype({"seed": "Int64"})


def selection_diagnostics(pair, order, uncertainty_order):
    correctable = benefit_targets(pair).eq(1).to_numpy()
    high_confidence = np.maximum(pair["stage1_prob"], 1 - pair["stage1_prob"]).ge(HIGH_CONFIDENCE).to_numpy()
    rows = []
    for budget in BUDGETS:
        selected = budget_mask(order, budget)
        uncertainty_selected = budget_mask(uncertainty_order, budget)
        found = selected & correctable
        only_learned = found & ~uncertainty_selected
        only_uncertainty = correctable & uncertainty_selected & ~selected
        n_inspected = selected.sum()
        rows.append({
            "budget_pct": budget,
            "correctable_available": correctable.sum(),
            "missed_correctable": (correctable & ~selected).sum(),
            "fraction_inspected_corrected": found.sum() / n_inspected if n_inspected else 0.0,
            "high_confidence_threshold": HIGH_CONFIDENCE,
            "high_confidence_corrected": (found & high_confidence).sum(),
            "high_confidence_correctable_found_only_by_learned": (only_learned & high_confidence).sum(),
            "correctable_found_only_by_learned": only_learned.sum(),
            "correctable_found_only_by_uncertainty": only_uncertainty.sum(),
        })
    return pd.DataFrame(rows)


def learned_predictions(split, condition, pair, order):
    for budget in BUDGETS:
        inspected = budget_mask(order, budget)
        probabilities, predictions = combine_predictions(pair, inspected)
        yield pd.DataFrame({
            "split": split, "condition": condition, "budget_pct": budget, ROW_ID: pair.index,
            TARGET: pair[TARGET].to_numpy(),
            "inspected": inspected, "prob_phishing": probabilities, "prediction": predictions,
        })


def evaluate_selectors(split, training, val_features, feature_groups, pair, baseline, uncertainty_order,
                       n_folds, staging, condition, cache_dir):
    stem = split if condition == ORIGINAL else f"{split}_{condition}"
    oof_path = Path("oof") / f"{stem}_training_oof.csv"
    key = oof_fingerprint(training, feature_groups, split, n_folds)
    oof = load_cached_oof(cache_dir / oof_path, key, training, split, n_folds) if cache_dir else None
    if oof is None:
        print(f"{split}: building {condition} selector training targets", flush=True)
        oof = generate_oof(training, feature_groups, split, n_folds)
    else:
        print(f"{split}: reusing verified {condition} out-of-fold predictions", flush=True)
    save_oof(oof, staging / oof_path, key)
    x_train = selector_inputs(training, oof["stage1_prob"], feature_groups["url"])
    x_val = selector_inputs(val_features, pair["stage1_prob"], feature_groups["url"])
    targets = oof["benefit"].astype(np.int8)
    weights = selector_weights(targets)
    support = training_support(oof, weights).assign(split=split, condition=condition)
    print(f"{split}/{condition}: OOF benefit support {oof['benefit'].value_counts().sort_index().to_dict()}", flush=True)

    comparisons = []
    scores = []
    comparisons_diagnostics = []
    variants = SELECTOR_VARIANTS if condition == ORIGINAL else ("weighted",)
    for variant in variants:
        estimator = fit_selector(x_train, targets, weights if variant == "weighted" else None)
        joblib.dump(estimator, staging / "learned_models" / f"{stem}_{variant}_selector.joblib", compress=3)
        estimates = predict_benefit(estimator, x_val)
        order = score_order(estimates.index, estimates["expected_benefit"])
        run = record_policy(split, LEARNED, None, pair, order, baseline)
        diagnostic = selection_diagnostics(pair, order, uncertainty_order)
        comparisons.append(run.assign(condition=condition, selector_variant=variant))
        comparisons_diagnostics.append(diagnostic.assign(split=split, condition=condition, selector_variant=variant))
        ranks = np.empty(len(order), dtype=int)
        ranks[order] = np.arange(1, len(order) + 1)
        scores.append(estimates.assign(split=split, condition=condition, selector_variant=variant, rank=ranks)
                      .reset_index())
        if variant == "weighted":
            predictions = pd.concat(learned_predictions(split, condition, pair, order), ignore_index=True)
            primary_run = run
    return {
        "weighted_run": primary_run,
        "training_benefit_support": support,
        "selector_weighting_metrics": pd.concat(comparisons, ignore_index=True),
        "learned_selection_diagnostics": pd.concat(comparisons_diagnostics, ignore_index=True),
        "learned_validation_scores": pd.concat(scores, ignore_index=True),
        "learned_validation_predictions": predictions,
    }


def run_ablation(split, training, val_features, y_val, features, staging):
    pair = y_val.to_frame()
    baselines = []
    for stage, group in (("stage1", "url"), ("stage2", "full")):
        columns = features[group]
        print(f"{split}: fitting {group} random forest without {REMOVED_FEATURE}", flush=True)
        model = fit_stage(training[columns], training[TARGET])
        probabilities = phishing_probabilities(model, val_features[columns])
        metrics, predictions = evaluate_model(y_val, probabilities)
        pair[f"{stage}_prob"], pair[f"{stage}_pred"] = probabilities, predictions
        joblib.dump(model, staging / "no_https_models" / f"{split}_{group}_random_forest.joblib", compress=3)
        baselines.append({"split": split, "features": group, "model": "random_forest",
                          "n_features": len(columns), **metrics})
    ablated_baseline = pd.DataFrame(baselines).set_index(["split", "features", "model"])
    certainty_order = score_order(pair.index, uncertainty(pair["stage1_prob"]))
    orders = [("random", seed, np.random.default_rng(seed).permutation(len(pair))) for seed in RANDOM_SEEDS]
    orders.append(("uncertainty", None, certainty_order))
    runs = pd.concat([record_policy(split, name, seed, pair, order, ablated_baseline)
                      for name, seed, order in orders], ignore_index=True)
    return pair, ablated_baseline, runs, certainty_order


def with_missed_correctable(runs, pair):
    return runs.assign(missed_correctable=benefit_targets(pair).eq(1).sum() - runs["corrected"])


def add_condition(frame, condition):
    return frame.assign(condition=condition)


def evaluate_split(split, data, partitions, features, baseline, phase3, results_dir, n_folds, staging, cache_dir):
    training = data.loc[partitions["train"]].copy()
    training[TARGET] = training[TARGET].map({"0": 0, "1": 1})
    if not training[TARGET].isin([0, 1]).all():
        raise ValueError(f"{split}: invalid labels in the training partition.")
    validation = data.loc[partitions["val"], features["full"]]
    pair, _ = load_baselines(results_dir, split, features, partitions["val"])
    phase3_runs, phase3_examples, oracle = phase3
    phase3_runs = phase3_runs[phase3_runs["split"].eq(split)]
    oracle = oracle[oracle["split"].eq(split)]
    uncertainty_order = validate_phase3(split, pair, phase3_runs, phase3_examples, oracle, baseline)
    selectors = evaluate_selectors(split, training, validation, features, pair, baseline, uncertainty_order,
                                   n_folds, staging, ORIGINAL, cache_dir)
    weighted_run = selectors.pop("weighted_run")
    original_runs = with_missed_correctable(pd.concat([phase3_runs, weighted_run], ignore_index=True), pair)
    ablated_features = remove_https(features)
    ablated_pair, ablated_baselines, ablated_runs, ablated_order = run_ablation(
        split, training, validation, pair[TARGET], ablated_features, staging,
    )
    ablated_selectors = evaluate_selectors(
        split, training, validation, ablated_features, ablated_pair, ablated_baselines, ablated_order,
        n_folds, staging, ABLATION, cache_dir,
    )
    ablated_runs = pd.concat([ablated_runs, ablated_selectors.pop("weighted_run")], ignore_index=True)
    ablated_runs = with_missed_correctable(ablated_runs, ablated_pair)
    original_baselines = baseline.reset_index()
    original_baselines = original_baselines[original_baselines["split"].eq(split)
                                            & original_baselines["model"].eq("random_forest")]
    original_baselines = original_baselines.drop(columns="train_seconds")
    baselines = pd.concat([add_condition(original_baselines, ORIGINAL),
                           add_condition(ablated_baselines.reset_index(), ABLATION)])
    disagreements = []
    for condition, predictions in ((ORIGINAL, pair), (ABLATION, ablated_pair)):
        _, summary, _ = disagreement_analysis(predictions, uncertainty(predictions["stage1_prob"]))
        disagreements.append(summary.assign(split=split, condition=condition))

    return {
        **{name: pd.concat([frame, ablated_selectors[name]], ignore_index=True) for name, frame in selectors.items()},
        "inspection_policy_runs": add_condition(original_runs, ORIGINAL),
        "ablation_policy_runs": add_condition(ablated_runs, ABLATION),
        "feature_ablation_baselines": baselines.assign(errors=lambda frame: frame["fp"] + frame["fn"]),
        "condition_disagreement": pd.concat(disagreements, ignore_index=True),
        "no_https_validation_predictions": ablated_pair.assign(split=split, condition=ABLATION).reset_index(),
        "oracle_upper_bound": add_condition(oracle, ORIGINAL),
    }


def write_results(staging, tables, n_folds, features):
    outputs = {name: pd.concat([table[name] for table in tables], ignore_index=True) for name in tables[0]}
    summaries = {}
    for name, condition in (("inspection_policy_runs", ORIGINAL), ("ablation_policy_runs", ABLATION)):
        data = outputs[name].drop(columns="condition")
        summaries[condition] = add_condition(summarize_runs(data), condition)
    outputs["inspection_policy_metrics"] = summaries[ORIGINAL]
    outputs["robustness_policy_metrics"] = pd.concat([
        summaries[ORIGINAL].loc[summaries[ORIGINAL]["policy"].isin(["random", "uncertainty", LEARNED])],
        summaries[ABLATION],
    ], ignore_index=True)
    predictions = outputs["learned_validation_predictions"]
    outputs["learned_selected_rows"] = predictions.loc[
        predictions["inspected"], ["split", "condition", "budget_pct", ROW_ID],
    ]
    for name, frame in outputs.items():
        frame.to_csv(staging / f"{name}.csv", index=False)

    features_by_condition = {ORIGINAL: features, ABLATION: remove_https(features)}
    config = {
        "oof_folds": n_folds, "oof_seed": SEED, "threshold": THRESHOLD, "random_inspection_seeds": RANDOM_SEEDS,
        "inspection_budgets_pct": BUDGETS, "rounding": "floor(n_validation * budget_pct / 100)",
        "features": features_by_condition,
        "selector_design": {condition: [*groups["url"], "stage1_prob_phishing", "stage1_uncertainty"]
                            for condition, groups in features_by_condition.items()},
        "selector_primary_weights": "inverse square root of OOF target frequency, normalized by sample mean",
        "selector_sensitivity": "original-feature unweighted fit with otherwise identical features and regularization",
        "scoring": "divide class probabilities by loss weights and renormalize, then P(correctable) - P(harm)",
        "high_confidence_threshold": HIGH_CONFIDENCE, "sklearn_version": sklearn.__version__,
    }
    (staging / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    write_figures(staging / "figures", summaries[ORIGINAL], outputs["robustness_policy_metrics"],
                  outputs["feature_ablation_baselines"])
    return summaries, outputs["feature_ablation_baselines"]


def evaluate(n_folds=DEFAULT_FOLDS, processed_dir=PROCESSED_DIR, results_dir=RESULTS_DIR, output_dir=None,
             reuse_oof=False):
    if n_folds < 2:
        raise ValueError("OOF evaluation requires at least two folds.")
    output_dir = output_dir if output_dir is not None else results_dir / "phase4"
    data, features, assignments = load_phase4_inputs(processed_dir)
    remove_https(features)
    baseline, *phase3 = load_phase3(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir if reuse_oof else None
    with TemporaryDirectory(dir=output_dir, prefix=".run-") as temporary:
        staging = Path(temporary)
        for folder in ("oof", "learned_models", "no_https_models", "figures"):
            (staging / folder).mkdir()
        tables = [evaluate_split(split, data, assignments[split], features, baseline, phase3, results_dir,
                                 n_folds, staging, cache_dir) for split in SPLIT_NAMES]
        summaries, baselines = write_results(staging, tables, n_folds, features)
        for file in sorted(staging.rglob("*")):
            if file.is_file():
                destination = output_dir / file.relative_to(staging)
                destination.parent.mkdir(exist_ok=True)
                file.replace(destination)

    columns = ["split", "policy", "budget_pct", "recall_mean", "f1_mean", "errors_mean", "errors_std",
               "corrected_mean", "harmed_mean", "missed_correctable_mean"]
    for condition, summary in summaries.items():
        print(f"\n{condition} validation policy comparison")
        print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nValidation baseline ablation")
    print(baselines[["split", "features", "condition", "n_features", "accuracy", "recall", "f1", "errors"]]
          .to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved Phase 4 outputs to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS, help="OOF fold count (default: %(default)s)")
    parser.add_argument("--reuse-oof", action="store_true", help="Reuse verified Phase 4 OOF predictions if available")
    args = parser.parse_args()
    try:
        evaluate(args.folds, reuse_oof=args.reuse_oof)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Phase 4 evaluation failed: {error}") from error
