"""Run the immutable Phase 5 held-out evaluation from saved pipelines."""

import argparse
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .evaluate_inspection import (
    BUDGETS, budget_mask, combine_predictions, evaluate_order, indexed_rows,
    policy_orders, score_order, summarize_runs, validate_endpoints,
)
from .evaluate_learned_inspection import ABLATION, LEARNED, ORIGINAL
from .final_comparison import post_hoc_analysis, primary_comparison
from .final_experiment import (
    CONDITIONS, PHASE_DIR, VALIDATION_DISAGREEMENT, VALIDATION_METRICS, VALIDATION_ROBUSTNESS,
    VALIDATION_SELECTION, freeze, json_write, load_assignments, load_frozen, sha256, verify_inputs,
)
from .final_figures import write_figures
from .learned_benefit import benefit_targets, phishing_probabilities, predict_benefit, selector_inputs, uncertainty
from .train_baselines import DOMAIN, PARTITIONS, ROOT, ROW_ID, SPLIT_NAMES, TARGET, THRESHOLD, evaluate_model


def verify_test_ids(data_index, assignments, frozen_ids):
    if not assignments.index.equals(data_index):
        raise ValueError("The split assignment row IDs differ from cleaned.csv.")
    expected = assignments.index[assignments.eq("test")]
    if not expected.equals(frozen_ids):
        raise ValueError("The frozen test IDs differ from the split assignment.")


def verify_domain_partitions(domains, assignments):
    if not domains.index.equals(assignments.index) or domains.isna().any() or domains.eq("").any():
        raise ValueError("Registered domains are missing or misaligned.")
    groups = {part: set(domains.loc[assignments.eq(part)]) for part in PARTITIONS}
    if any(not groups[a].isdisjoint(groups[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("A registered domain crosses domain-disjoint partitions.")


def read_test_features(root, phase_dir, manifest):
    columns = manifest["features"][ORIGINAL]["full"]
    dataset_path = root / manifest["data"]["path"]
    data = indexed_rows(pd.read_csv(dataset_path, usecols=[ROW_ID, DOMAIN, *columns],
                                    dtype={DOMAIN: "string"}, low_memory=False), str(dataset_path))
    if any(not is_numeric_dtype(data[column]) for column in columns):
        raise ValueError("Frozen model features must be numeric.")
    domains = data[DOMAIN].str.strip().str.lower()
    rows = pd.read_csv(phase_dir / manifest["frozen_test_rows"]["path"], usecols=["split", ROW_ID])
    test_ids = {}
    for split in SPLIT_NAMES:
        record = manifest["data"]["splits"][split]
        assignments = load_assignments(root / record["path"])
        relevant = indexed_rows(rows.loc[rows["split"].eq(split), [ROW_ID]], f"{split} frozen rows").index
        if len(relevant) != record["n_test"]:
            raise ValueError(f"{split}: frozen test row count differs from the manifest.")
        verify_test_ids(data.index, assignments, relevant)
        if split == "domain":
            verify_domain_partitions(domains, assignments)
        test_ids[split] = relevant
    return data[columns], domains, test_ids


def fitted_pipeline(root, record):
    model = joblib.load(root / record["path"])
    if list(model.feature_names_in_) != record["feature_names"]:
        raise ValueError(f"Saved model inputs differ from the frozen order: {record['path']}.")
    return model


def score_case(root, features, groups, models, seeds):
    """Generate stage probabilities and inspection orders before presenting any labels."""
    if TARGET in features:
        raise ValueError("Test labels must be absent during inference and ranking.")
    stage = pd.DataFrame(index=features.index)
    for name, group in (("stage1", "url"), ("stage2", "full")):
        model = fitted_pipeline(root, models[name])
        probabilities = phishing_probabilities(model, features[groups[group]])
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError(f"{name}: invalid frozen model probabilities.")
        stage[f"{name}_prob"] = probabilities
        stage[f"{name}_pred"] = (probabilities >= THRESHOLD).astype(np.int8)

    inputs = selector_inputs(features, stage["stage1_prob"], groups["url"])
    selector = fitted_pipeline(root, models[LEARNED])
    benefit = predict_benefit(selector, inputs)
    ranks = benefit.add_prefix("learned_")
    ranks["stage1_uncertainty"] = uncertainty(stage["stage1_prob"])
    novelty = None
    if "novelty" in models:
        model = fitted_pipeline(root, models["novelty"])
        with joblib.parallel_config(backend="sequential"):
            novelty = -model.score_samples(features[groups["url"]])
        ranks["novelty_score"] = novelty
    if not np.isfinite(ranks).all().all():
        raise ValueError("Non-finite inspection score.")

    # The shared iterator yields seeded random orders, then uncertainty, then novelty.
    n_shared = len(seeds) + (2 if novelty is not None else 1)
    shared = islice(policy_orders(stage.index, ranks["stage1_uncertainty"], novelty, seeds), n_shared)
    orders = {(policy, seed): order for policy, seed, order in shared}
    orders[LEARNED, None] = score_order(stage.index, ranks["learned_expected_benefit"])
    for (policy, seed), order in orders.items():
        positions = np.empty(len(order), dtype=int)
        positions[order] = np.arange(1, len(order) + 1)
        column = f"{policy}_rank" if seed is None else f"{policy}_{seed}_rank"
        ranks[column] = positions
    return stage, ranks, orders


def attach_labels(stage, labels):
    if not stage.index.equals(labels.index) or not labels.isin([0, 1]).all() or labels.nunique() != 2:
        raise ValueError("Test labels must align by row_id and contain both binary classes.")
    return stage.assign(**{TARGET: labels})


def verify_prediction_endpoints(pair, order):
    for pct, name in ((0, "stage1"), (100, "stage2")):
        probability, prediction = combine_predictions(pair, budget_mask(order, pct))
        if (not np.array_equal(probability, pair[f"{name}_prob"])
                or not np.array_equal(prediction, pair[f"{name}_pred"])):
            raise ValueError(f"The {pct}% endpoint differs from the saved {name} model output.")


def case_metrics(split, condition, pair, orders):
    baselines = []
    for group, name in (("url", "stage1"), ("full", "stage2")):
        metrics, _ = evaluate_model(pair[TARGET], pair[f"{name}_prob"])
        baselines.append({"split": split, "condition": condition, "features": group, "model": "random_forest",
                          "n_test": len(pair), **metrics, "errors": metrics["fp"] + metrics["fn"]})
    baselines = pd.DataFrame(baselines)
    endpoint = baselines.set_index(["split", "features", "model"])
    runs = []
    correctable = int(benefit_targets(pair).eq(1).sum())
    for (policy, seed), order in orders.items():
        verify_prediction_endpoints(pair, order)
        metrics = evaluate_order(pair, order)
        validate_endpoints(metrics, endpoint, split)
        runs.extend({"split": split, "policy": policy, "seed": seed, "condition": condition,
                     "missed_correctable": correctable - row["corrected"], **row} for row in metrics)
    return pd.DataFrame(runs).astype({"seed": "Int64"}), baselines


def deterministic_predictions(split, condition, pair, orders):
    for (policy, seed), order in orders.items():
        if seed is None:
            for budget in BUDGETS:
                inspected = budget_mask(order, budget)
                prob, pred = combine_predictions(pair, inspected)
                yield pd.DataFrame({"split": split, "condition": condition, "policy": policy, "budget_pct": budget,
                                    ROW_ID: pair.index, "inspected": inspected, "prob_phishing": prob,
                                    "prediction": pred})


def save_predictions(out, split, condition, pair, ranks, orders):
    prefix = f"{split}_{condition}"
    csv_options = {"index": False, "compression": {"method": "gzip", "compresslevel": 1, "mtime": 0}}
    pair.assign(split=split, condition=condition).reset_index().to_csv(out / f"{prefix}_stages.csv.gz", **csv_options)
    ranks.assign(split=split, condition=condition).reset_index().to_csv(out / f"{prefix}_ranks.csv.gz", **csv_options)
    combined = pd.concat(deterministic_predictions(split, condition, pair, orders), ignore_index=True)
    combined.to_csv(out / f"{prefix}_mixed.csv.gz", **csv_options)


def phase_comparison(root, summary):
    fields = ["split", "condition", "policy", "budget_pct", "n_inspected_mean", "errors_mean", "errors_std",
              "recall_mean", "f1_mean", "fpr_mean", "corrected_mean", "harmed_mean", "net_reduction_mean"]
    key = fields[:4]
    original = pd.read_csv(root / VALIDATION_METRICS, usecols=fields)
    ablation = pd.read_csv(root / VALIDATION_ROBUSTNESS, usecols=fields).query("condition == @ABLATION")
    data = []
    for label, frame in (("validation", pd.concat([original, ablation], ignore_index=True)), ("test", summary)):
        n = frame.loc[frame["budget_pct"].eq(100)].groupby(["split", "condition"])["n_inspected_mean"].first()
        subset = frame[fields].join(n.rename("n_examples"), on=["split", "condition"], validate="many_to_one")
        subset["errors_per_10000"] = 10000 * subset["errors_mean"] / subset["n_examples"]
        data.append(subset.rename(columns={name: f"{name}_{label}" for name in subset.columns if name not in key}))
    return data[0].merge(data[1], on=key, validate="one_to_one", how="inner")


def robustness_comparison(summary):
    keys = ["split", "policy", "budget_pct"]
    fields = [*keys, "errors_mean", "recall_mean", "f1_mean", "fpr_mean", "corrected_mean", "harmed_mean",
              "net_reduction_mean", "missed_correctable_mean"]
    original, ablated = [summary.loc[summary["condition"].eq(condition), fields] for condition in CONDITIONS]
    merged = original.merge(ablated, on=keys, how="inner", validate="one_to_one", suffixes=("_original", "_no_https"))
    merged["additional_errors_no_https"] = merged["errors_mean_no_https"] - merged["errors_mean_original"]
    return merged


def artifact_hashes(directory):
    return {path.relative_to(directory).as_posix(): sha256(path) for path in sorted(directory.rglob("*")) if path.is_file()}


def evaluate_frozen(root, phase_dir, manifest, seal, out):
    for folder in ("predictions", "diagnostics", "figures"):
        (out / folder).mkdir()
    features, domains, ids = read_test_features(root, phase_dir, manifest)
    cases = {}
    seeds = manifest["inspection"]["random_seeds"]
    for split in SPLIT_NAMES:
        for condition in CONDITIONS:
            print(f"Scoring {split}, {condition}: {len(ids[split]):,} frozen test rows", flush=True)
            stage, rank, orders = score_case(root, features.loc[ids[split]], manifest["features"][condition],
                                             manifest["models"][split][condition], seeds)
            expected = set(manifest["inspection"]["policies"][condition])
            if {policy for policy, _ in orders} != expected:
                raise ValueError(f"{condition}: scored policies differ from the manifest.")
            cases[split, condition] = (stage, rank, orders)

    # Read held-out labels only after all inference and policy rankings are fixed.
    labels = indexed_rows(pd.read_csv(root / manifest["data"]["path"], usecols=[ROW_ID, TARGET]), "cleaned labels")[TARGET]
    if not labels.index.equals(features.index):
        raise ValueError("Cleaned test features and labels differ by row_id.")
    primary = manifest["primary"]
    stage, _, orders = cases[primary["split"], primary["condition"]]
    pair = attach_labels(stage, labels.loc[stage.index])
    primary_results, paired, interval, primary_predictions = primary_comparison(
        pair, orders, domains.loc[pair.index], primary, manifest["primary_bootstrap"],
    )
    primary_results.to_csv(out / "primary_comparison.csv", index=False)
    paired.to_csv(out / "paired_correctness.csv", index=False)
    interval.to_csv(out / "bootstrap_confidence_interval.csv", index=False)
    primary_predictions.to_csv(out / "predictions" / "primary_25_pct_paired.csv")

    all_runs, all_baselines, diagnostic_tables = [], [], []
    for (split, condition), (stage, ranks, orders) in cases.items():
        pair = attach_labels(stage, labels.loc[stage.index])
        runs, baselines = case_metrics(split, condition, pair, orders)
        all_runs.append(runs)
        all_baselines.append(baselines)
        save_predictions(out / "predictions", split, condition, pair, ranks, orders)
        diagnostic_tables.append(post_hoc_analysis(split, condition, pair, ranks, primary["budget_pct"]))

    runs = pd.concat(all_runs, ignore_index=True)
    runs.to_csv(out / "test_policy_runs.csv", index=False)
    summary = pd.concat([summarize_runs(runs.loc[runs["condition"].eq(condition)].drop(columns="condition"))
                        .assign(condition=condition) for condition in CONDITIONS], ignore_index=True)
    summary.to_csv(out / "test_metrics.csv", index=False)
    baselines = pd.concat(all_baselines, ignore_index=True)
    baselines.to_csv(out / "test_baseline_metrics.csv", index=False)
    robustness_comparison(summary).to_csv(out / "robustness_comparison.csv", index=False)
    validation_test = phase_comparison(root, summary)
    validation_test.to_csv(out / "validation_vs_test.csv", index=False)

    diagnostics = {name: pd.concat([table[name] for table in diagnostic_tables], ignore_index=True)
                   for name in diagnostic_tables[0]}
    keys = ["split", "condition"]
    diagnostics["validation_vs_test_stage_disagreement"] = pd.read_csv(root / VALIDATION_DISAGREEMENT).merge(
        diagnostics["stage_disagreement"], on=keys, validate="one_to_one", suffixes=("_validation", "_test"),
    )
    diagnostics["validation_vs_test_learned_selection"] = pd.read_csv(root / VALIDATION_SELECTION).query(
        "selector_variant == 'weighted'",
    ).drop(columns="selector_variant").merge(diagnostics["learned_selection_diagnostics"],
        on=[*keys, "budget_pct"], validate="one_to_one", suffixes=("_validation", "_test"),
    )
    for name, table in diagnostics.items():
        table.to_csv(out / "diagnostics" / f"{name}.csv", index=False)

    write_figures(out / "figures", summary, validation_test, primary_results, interval)
    verify_inputs(root, phase_dir, manifest)
    json_write(out / "reproducibility_report.json", {
        "manifest_sha256": seal, "frozen_repository_files_verified": len(manifest["artifact_checksums"]),
        "test_rows_by_split": {name: len(rows) for name, rows in ids.items()},
        "inference_only": True, "rankings_constructed_before_test_labels": True,
        "policies_checked": len(runs), "summary_rows": len(summary),
        "registered_domain_disjointness_verified": True, "exact_endpoint_predictions_verified": True,
        "test_budget_counts_verified": True, "output_sha256": artifact_hashes(out),
    })
    return primary_results, interval


def run(root=ROOT, phase_dir=PHASE_DIR):
    final = phase_dir / "final"
    if final.exists():
        raise FileExistsError(f"{final} already exists. Use reproduce to check the first completed evaluation.")
    manifest, seal = load_frozen(root, phase_dir)
    with TemporaryDirectory(dir=phase_dir, prefix=".evaluation-") as temporary:
        staging = Path(temporary) / "final"
        staging.mkdir()
        primary, interval = evaluate_frozen(root, phase_dir, manifest, seal, staging)
        staging.rename(final)
    print("\nFrozen primary held-out comparison")
    print(primary.to_string(index=False))
    print(interval[["error_rate_difference", "ci_lower", "ci_upper", "n_domains"]].to_string(index=False))
    print(f"Saved first completed evaluation to {final}")


def reproduce(root=ROOT, phase_dir=PHASE_DIR):
    final = phase_dir / "final"
    report = phase_dir / "reproducibility_check.json"
    if not final.is_dir() or report.exists():
        raise ValueError("Reproduction requires the completed final evaluation and an unused report path.")
    manifest, seal = load_frozen(root, phase_dir)
    original = artifact_hashes(final)
    with TemporaryDirectory(dir=phase_dir, prefix=".reproduction-") as temporary:
        staging = Path(temporary)
        evaluate_frozen(root, phase_dir, manifest, seal, staging)
        repeated = artifact_hashes(staging)
    if original != repeated:
        changed = sorted(name for name in original.keys() | repeated.keys() if original.get(name) != repeated.get(name))
        raise ValueError(f"Reproduction differed for {changed}.")
    with report.open("x", encoding="utf-8") as file:
        json.dump({"frozen_manifest_sha256": seal, "byte_identical_files": len(original),
                   "first_evaluation_preserved": True}, file, indent=2)
        file.write("\n")
    print(f"Reproduced {len(original)} final artifacts byte for byte. Report saved to {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "reproduce"])
    action = parser.parse_args().action
    try:
        {"freeze": freeze, "run": run, "reproduce": reproduce}[action]()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Phase 5 {action} failed: {error}") from error
