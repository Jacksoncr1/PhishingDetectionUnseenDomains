"""Train and validate the Phase 2 baselines using the existing Phase 1 splits."""

import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
SPLIT_NAMES = ("random", "domain")
PARTITIONS = ("train", "val", "test")
MODEL_NAMES = ("logistic", "random_forest")
ROW_ID = "row_id"
TARGET = "is_phishing"
DOMAIN = "registered_domain"
SEED = 42
THRESHOLD = 0.5
FORBIDDEN_FEATURES = {
    TARGET, ROW_ID, "URL", "Domain", DOMAIN,
    "URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb", "CharContinuationRate",
}


def create_model(model_name):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_name == "logistic":
        steps.append(("scaler", StandardScaler()))
        classifier = LogisticRegression(max_iter=1500, random_state=SEED)
    elif model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=100, max_depth=18, min_samples_leaf=5,
            random_state=SEED, n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([*steps, ("classifier", classifier)])


def validate_features(manifest):
    if not isinstance(manifest, dict):
        raise ValueError("features.json must contain a JSON object of feature lists.")

    for group in ("url_only", "webpage", "full", "excluded"):
        columns = manifest.get(group)
        if not isinstance(columns, list) or not all(
            isinstance(column, str) and column.strip() for column in columns
        ):
            raise ValueError(f"features.json: {group} must be a list of column names.")
        if group != "excluded" and not columns:
            raise ValueError(f"features.json: {group} must contain at least one column.")
        if len(columns) != len(set(columns)):
            raise ValueError(f"features.json: {group} contains duplicate column names.")

    forbidden = FORBIDDEN_FEATURES.union(manifest["excluded"])
    for group in ("url_only", "webpage", "full"):
        prohibited = forbidden.intersection(manifest[group])
        if prohibited:
            raise ValueError(f"features.json: {group} contains prohibited features {sorted(prohibited)}.")

    url_only = set(manifest["url_only"])
    webpage = set(manifest["webpage"])
    if url_only.intersection(webpage) or set(manifest["full"]) != url_only.union(webpage):
        raise ValueError("features.json: full must combine the disjoint url_only and webpage lists.")
    return {"url": manifest["url_only"], "full": manifest["full"]}


def validate_row_ids(ids, source):
    if not is_integer_dtype(ids.dtype) or ids.isna().any():
        raise ValueError(f"{source}: row_id must contain nonmissing integers.")


def load_dataset_and_splits(processed_dir=PROCESSED_DIR):
    with (processed_dir / "features.json").open(encoding="utf-8") as file:
        feature_groups = validate_features(json.load(file))

    cleaned_path = processed_dir / "cleaned.csv"
    dataset = pd.read_csv(
        cleaned_path, usecols=[ROW_ID, TARGET, DOMAIN, *feature_groups["full"]],
        dtype={DOMAIN: "string"}, low_memory=False,
    )
    validate_row_ids(dataset[ROW_ID], cleaned_path.name)
    dataset = dataset.set_index(ROW_ID, verify_integrity=True)

    nonnumeric = [column for column in feature_groups["full"] if not is_numeric_dtype(dataset[column])]
    if nonnumeric:
        raise ValueError(f"{cleaned_path.name}: model features must be numeric: {nonnumeric}.")

    splits = {}
    for split_name in SPLIT_NAMES:
        assignments = pd.read_csv(processed_dir / f"split_{split_name}.csv", usecols=[ROW_ID, "split"])
        splits[split_name] = validate_split_integrity(dataset, assignments, split_name)
    return dataset, feature_groups, splits


def validate_split_integrity(dataset, assignments, split_name):
    """Return a sorted index of row IDs for each partition after checking its assignment."""
    source = f"split_{split_name}.csv"
    validate_row_ids(assignments[ROW_ID], source)
    if not assignments["split"].isin(PARTITIONS).all():
        raise ValueError(f"{source}: split values must be train, val, or test.")

    row_ids = {
        part: pd.Index(assignments.loc[assignments["split"] == part, ROW_ID]).sort_values()
        for part in PARTITIONS
    }
    for left, right in combinations(PARTITIONS, 2):
        overlap = row_ids[left].intersection(row_ids[right])
        if not overlap.empty:
            raise ValueError(f"{source}: {left} and {right} overlap by {len(overlap)} row IDs.")
    if not assignments[ROW_ID].is_unique:
        raise ValueError(f"{source}: row IDs repeat within a partition.")

    assigned_ids = pd.Index(assignments[ROW_ID])
    missing = dataset.index.difference(assigned_ids)
    unknown = assigned_ids.difference(dataset.index)
    if not missing.empty or not unknown.empty:
        raise ValueError(
            f"{source}: row_id mismatch with cleaned.csv "
            f"({len(missing)} missing, {len(unknown)} unknown)."
        )

    for part, ids in row_ids.items():
        labels = dataset.loc[ids, TARGET]
        if not labels.isin([0, 1]).all() or labels.nunique() != 2:
            raise ValueError(f"{source}: {part} must contain both classes and only labels 0 and 1.")

    if split_name == "domain":
        domains = dataset[DOMAIN].str.strip().str.lower()
        if domains.isna().any() or domains.eq("").any():
            raise ValueError(f"{source}: cleaned.csv has missing registered domains.")
        for left, right in combinations(PARTITIONS, 2):
            overlap = pd.Index(domains.loc[row_ids[left]]).intersection(domains.loc[row_ids[right]])
            if not overlap.empty:
                raise ValueError(f"{source}: {left} and {right} overlap by {len(overlap)} registered domains.")

    return row_ids


def evaluate_model(y_true, probabilities):
    predictions = (np.asarray(probabilities) >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "roc_auc": roc_auc_score(y_true, probabilities),
        "brier": brier_score_loss(y_true, probabilities, pos_label=1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    return metrics, predictions


def train_and_evaluate(dataset, feature_groups, splits, staging_dir):
    results = []
    for split_name, row_ids in splits.items():
        counts = ", ".join(f"{part}={len(ids):,}" for part, ids in row_ids.items())
        print(f"\n{split_name} split ({counts})", flush=True)
        train = dataset.loc[row_ids["train"]]
        validation = dataset.loc[row_ids["val"]]
        y_train, y_val = train[TARGET], validation[TARGET]

        for group, columns in feature_groups.items():
            x_train, x_val = train[columns], validation[columns]
            empty_columns = x_train.columns[x_train.isna().all()].tolist()
            if empty_columns:
                raise ValueError(f"{split_name}/{group}: all training values are missing for {empty_columns}.")

            for model_name in MODEL_NAMES:
                stem = f"{split_name}_{group}_{model_name}"
                print(f"  Training {group} ({len(columns)} features), {model_name}", flush=True)
                pipeline = create_model(model_name)
                start = perf_counter()
                pipeline.fit(x_train, y_train)
                train_seconds = perf_counter() - start
                print(f"    Fit completed in {train_seconds:.2f} s", flush=True)

                positive_class = pipeline.classes_.tolist().index(1)
                # Sum forest probabilities in a fixed tree order so reruns agree at ties and near 0.5.
                with joblib.parallel_config(backend="sequential"):
                    probabilities = pipeline.predict_proba(x_val)[:, positive_class]
                metrics, predictions = evaluate_model(y_val, probabilities)
                results.append({
                    "split": split_name, "features": group, "model": model_name,
                    "n_features": len(columns), "train_seconds": train_seconds, **metrics,
                })

                joblib.dump(pipeline, staging_dir / "models" / f"{stem}.joblib", compress=3)
                pd.DataFrame({
                    ROW_ID: x_val.index,
                    TARGET: y_val.to_numpy(),
                    "prob_phishing": probabilities,
                    "prediction": predictions,
                }).to_csv(staging_dir / "predictions" / f"{stem}_val.csv", index=False)
                print(
                    f"    Validation F1={metrics['f1']:.6f}, AUC={metrics['roc_auc']:.8f}, "
                    f"FPR={metrics['fpr']:.6f}", flush=True,
                )
    return pd.DataFrame(results)


def save_results(summary, staging_dir, results_dir):
    summary_file = staging_dir / "baseline_results.csv"
    summary.to_csv(summary_file, index=False)
    for folder in ("models", "predictions"):
        destination = results_dir / folder
        destination.mkdir(exist_ok=True)
        for artifact in sorted((staging_dir / folder).iterdir()):
            artifact.replace(destination / artifact.name)
        print(f"Saved {folder} to {destination}")
    summary_file.replace(results_dir / summary_file.name)
    print(f"Saved validation summary to {results_dir / summary_file.name}")


def main(processed_dir=PROCESSED_DIR, results_dir=RESULTS_DIR):
    print(f"Checking features and splits in {processed_dir}", flush=True)
    dataset, feature_groups, splits = load_dataset_and_splits(processed_dir)
    print("Feature and split integrity checks passed.", flush=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    # Publish artifacts only after every baseline has finished training and validation.
    with TemporaryDirectory(prefix=".baselines-", dir=results_dir) as temporary_dir:
        staging_dir = Path(temporary_dir)
        for folder in ("models", "predictions"):
            (staging_dir / folder).mkdir()
        summary = train_and_evaluate(dataset, feature_groups, splits, staging_dir)
        save_results(summary, staging_dir, results_dir)

    print("\nValidation comparison (threshold 0.5)")
    print(summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
        formatters={"train_seconds": "{:.2f}".format, "roc_auc": "{:.8f}".format},
    ))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Baseline run failed: {error}") from error
