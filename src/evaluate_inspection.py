"""Evaluate fixed-budget inspection on the Phase 2 validation predictions."""

import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .inspection_diagnostics import (
    disagreement_analysis,
    feature_importance,
    plot_diagnostics,
    url_feature_summaries,
)
from .train_baselines import (
    DOMAIN, PARTITIONS, PROCESSED_DIR, RESULTS_DIR, ROW_ID, SEED, SPLIT_NAMES,
    TARGET, THRESHOLD, evaluate_model, validate_features, validate_row_ids,
)


BUDGETS = (0, 10, 25, 50, 100)
RANDOM_SEEDS = tuple(range(42, 62))
PREDICTION_COLUMNS = [ROW_ID, TARGET, "prob_phishing", "prediction"]
BASELINE_METRICS = (
    "accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "brier", "tp", "fp", "tn", "fn",
)


def indexed_rows(frame, source):
    validate_row_ids(frame[ROW_ID], source)
    if not frame[ROW_ID].is_unique:
        raise ValueError(f"{source}: duplicate row_id values.")
    return frame.set_index(ROW_ID).sort_index()


def load_inputs(processed_dir):
    with (processed_dir / "features.json").open(encoding="utf-8") as file:
        features = validate_features(json.load(file))
    cleaned = pd.read_csv(
        processed_dir / "cleaned.csv", usecols=[ROW_ID, DOMAIN, *features["url"]],
        dtype={DOMAIN: "string"}, low_memory=False,
    )
    cleaned = indexed_rows(cleaned, "cleaned.csv")
    nonnumeric = [column for column in features["url"] if not is_numeric_dtype(cleaned[column])]
    if nonnumeric:
        raise ValueError(f"cleaned.csv: URL features must be numeric: {nonnumeric}.")

    assignments_by_split = {}
    for name in SPLIT_NAMES:
        source = f"split_{name}.csv"
        assignments = indexed_rows(pd.read_csv(processed_dir / source, usecols=[ROW_ID, "split"]), source)
        if not assignments.index.equals(cleaned.index):
            raise ValueError(f"{source}: row_id coverage differs from cleaned.csv.")
        if set(assignments["split"].unique()) != set(PARTITIONS):
            raise ValueError(f"{source}: expected train, val and test assignments.")
        partitions = {part: assignments.index[assignments["split"].eq(part)] for part in PARTITIONS}
        if name == "domain":
            domains = cleaned[DOMAIN].str.strip().str.lower()
            if domains.isna().any() or domains.eq("").any():
                raise ValueError("cleaned.csv: missing registered domains.")
            groups = {part: set(domains.loc[ids]) for part, ids in partitions.items()}
            for left, right in combinations(PARTITIONS, 2):
                if not groups[left].isdisjoint(groups[right]):
                    raise ValueError(f"{source}: registered domains overlap between {left} and {right}.")
        assignments_by_split[name] = partitions
    return cleaned[features["url"]], features, assignments_by_split


def align_predictions(stage1, stage2, validation_ids):
    """Require exact validation row coverage and matching labels before pairing models."""
    expected = pd.Index(validation_ids, name=ROW_ID).sort_values()
    aligned = []
    for name, frame in (("stage1", stage1), ("stage2", stage2)):
        frame = indexed_rows(frame[PREDICTION_COLUMNS], name)
        if not frame.index.equals(expected):
            raise ValueError(f"{name}: prediction row IDs differ from the validation assignment.")
        y = frame[TARGET]
        if not y.isin([0, 1]).all() or y.nunique() != 2:
            raise ValueError(f"{name}: validation labels must contain both classes 0 and 1.")
        probabilities = frame["prob_phishing"].to_numpy(dtype=float)
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError(f"{name}: invalid phishing probabilities.")
        if not np.array_equal(frame["prediction"], probabilities >= THRESHOLD):
            raise ValueError(f"{name}: predictions disagree with the Phase 2 threshold.")
        aligned.append(frame.rename(columns={
            "prob_phishing": f"{name}_prob", "prediction": f"{name}_pred",
        }))

    url, full = aligned
    if not np.array_equal(url[TARGET], full[TARGET]):
        raise ValueError("Stage 1 and Stage 2 validation labels disagree by row_id.")
    return url.join(full.drop(columns=TARGET), validate="one_to_one")


def load_baselines(results_dir, split, features, validation_ids):
    predictions = []
    models = []
    for group, columns in features.items():
        stem = f"{split}_{group}_random_forest"
        saved = results_dir / "predictions" / f"{stem}_val.csv"
        predictions.append(pd.read_csv(saved, usecols=PREDICTION_COLUMNS, float_precision="round_trip"))
        model = joblib.load(results_dir / "models" / f"{stem}.joblib")
        if (not isinstance(model.named_steps["classifier"], RandomForestClassifier)
                or list(model.feature_names_in_) != columns or model.classes_.tolist() != [0, 1]):
            raise ValueError(f"{stem}: model does not match the Phase 2 feature or class definitions.")
        models.append(model)
    return align_predictions(*predictions, validation_ids), models[0]


def fit_novelty(x_train):
    empty = x_train.columns[x_train.isna().all()].tolist()
    if empty:
        raise ValueError(f"Novelty training features have no usable values: {empty}.")
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("isolation_forest", IsolationForest(n_estimators=100, max_samples=256, random_state=SEED, n_jobs=-1)),
    ])
    return model.fit(x_train)


def score_order(row_ids, scores):
    """Rank scores descending, breaking ties by ascending row_id."""
    return np.lexsort((np.asarray(row_ids), -np.asarray(scores)))


def policy_orders(row_ids, uncertainty, novelty, seeds=RANDOM_SEEDS):
    """Yield inspection orders from scores or seeded permutations, without labels."""
    canonical = np.argsort(row_ids)
    for seed in seeds:
        # Generate one order per seed in row_id order, even if input records are shuffled.
        yield "random", seed, np.random.default_rng(seed).permutation(canonical)
    yield "uncertainty", None, score_order(row_ids, uncertainty)
    yield "novelty", None, score_order(row_ids, novelty)


def oracle_order(row_ids, stage1_wrong, stage2_wrong):
    """Oracle ranks beneficial switches first and harmful switches last, using true labels."""
    benefit = np.asarray(stage1_wrong, dtype=int) - np.asarray(stage2_wrong, dtype=int)
    return score_order(row_ids, benefit)


def budget_mask(order, budget_pct):
    """Inspect floor(n * budget_pct / 100) rows at an integer percentage budget."""
    selected = np.zeros(len(order), dtype=bool)
    selected[order[:len(order) * budget_pct // 100]] = True
    return selected


def combine_predictions(pair, selected):
    probability = np.where(selected, pair["stage2_prob"], pair["stage1_prob"])
    prediction = np.where(selected, pair["stage2_pred"], pair["stage1_pred"])
    return probability, prediction


def evaluate_order(pair, order):
    y = pair[TARGET].to_numpy()
    stage1_wrong = pair["stage1_pred"].to_numpy() != y
    results = []
    for budget_pct in BUDGETS:
        selected = budget_mask(order, budget_pct)
        n_inspected = int(selected.sum())
        if n_inspected != len(pair) * budget_pct // 100:
            raise ValueError("Invalid inspection order: selection did not meet the budget.")
        probabilities, predictions = combine_predictions(pair, selected)
        metrics, thresholded = evaluate_model(y, probabilities)
        if not np.array_equal(predictions, thresholded):
            raise ValueError("Combined probabilities and predictions disagree at threshold 0.5.")
        incorrect = predictions != y
        corrected = int(np.count_nonzero(stage1_wrong & ~incorrect))
        harmed = int(np.count_nonzero(~stage1_wrong & incorrect))
        results.append({
            "budget_pct": budget_pct, "n_inspected": n_inspected,
            "pct_inspected": 100 * n_inspected / len(pair), **metrics,
            "errors": int(incorrect.sum()), "corrected": corrected,
            "harmed": harmed, "net_reduction": corrected - harmed,
        })
    return results


def validate_endpoints(run, baseline, split):
    for budget, group in ((0, "url"), (100, "full")):
        endpoint = next(row for row in run if row["budget_pct"] == budget)
        expected = baseline.loc[(split, group, "random_forest"), list(BASELINE_METRICS)]
        if not np.allclose([endpoint[key] for key in BASELINE_METRICS], expected.to_numpy(dtype=float),
                           rtol=0, atol=1e-14):
            raise ValueError(f"{split}: {budget}% inspection does not reproduce the {group} baseline.")


def summarize_runs(runs):
    keys = ["split", "policy", "budget_pct"]
    metrics = [column for column in runs if column not in {*keys, "seed"}]
    grouped = runs.groupby(keys, sort=False)
    means = grouped[metrics].mean().add_suffix("_mean")
    deviations = grouped[metrics].std(ddof=1).fillna(0).add_suffix("_std")
    return pd.concat([grouped.size().rename("n_runs"), means, deviations], axis=1).reset_index()


def evaluate_split(split, x_train, x_val, pair, url_model, baseline, output):
    print(f"{split}: fitting novelty on {len(x_train):,} training rows and scoring {len(x_val):,} validation rows",
          flush=True)
    novelty_model = fit_novelty(x_train)
    with joblib.parallel_config(backend="sequential"):
        novelty_scores = -novelty_model.score_samples(x_val)
    joblib.dump(novelty_model, output / "novelty_models" / f"{split}_url_isolation_forest.joblib", compress=3)

    uncertainty = 0.5 - np.abs(pair["stage1_prob"].to_numpy() - 0.5)
    diagnostics, disagreement, confidence = disagreement_analysis(pair, uncertainty)
    diagnostics["novelty_score"] = novelty_scores
    diagnostics["IsHTTPS"] = x_val["IsHTTPS"]
    diagnostics.insert(0, "split", split)
    runs = []
    for policy, seed, order in policy_orders(pair.index, uncertainty, novelty_scores):
        if policy != "random":
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(1, len(order) + 1)
            diagnostics[f"{policy}_rank"] = ranks
        run = evaluate_order(pair, order)
        validate_endpoints(run, baseline, split)
        runs.extend({"split": split, "policy": policy, "seed": seed, **row} for row in run)

    # Validation labels enter policy selection only in this explicitly labeled oracle.
    order = oracle_order(pair.index, diagnostics["stage1_wrong"], diagnostics["stage2_wrong"])
    oracle = evaluate_order(pair, order)
    validate_endpoints(oracle, baseline, split)
    oracle = pd.DataFrame(oracle).assign(
        policy="oracle_analysis_only", split=split,
        max_correctable_errors=disagreement.loc[0, "stage1_errors_corrected"],
        min_errors_up_to_budget=lambda frame: (
            disagreement.loc[0, "stage1_errors"] - frame["corrected"]
        ),
    )

    print(f"{split}: policies and endpoints verified; measuring validation permutation importance", flush=True)
    importance = feature_importance(url_model, x_val, pair[TARGET], pair["stage1_prob"])
    https, profiles = url_feature_summaries(x_val, diagnostics)
    runs = pd.DataFrame(runs).astype({"seed": "Int64"})
    plot_diagnostics(output / "figures", split, summarize_runs(runs), diagnostics, importance)

    return {
        "inspection_policy_runs": runs,
        "disagreement_summary": disagreement.assign(split=split),
        "confidence_by_disagreement": confidence.assign(split=split),
        "example_diagnostics": diagnostics.reset_index(),
        "novelty_scores": diagnostics[["split", "novelty_score", "novelty_rank"]].reset_index(),
        "oracle_upper_bound": oracle,
        "url_feature_importance": importance.assign(split=split),
        "https_by_class": https.assign(split=split),
        "url_feature_profiles": profiles.assign(split=split),
    }


def evaluate(processed_dir=PROCESSED_DIR, results_dir=RESULTS_DIR, output_dir=None):
    output_dir = output_dir if output_dir is not None else results_dir / "phase3"
    url_data, features, assignments = load_inputs(processed_dir)
    baseline = pd.read_csv(results_dir / "baseline_results.csv", float_precision="round_trip").set_index(
        ["split", "features", "model"], verify_integrity=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".run-") as temporary:
        staging = Path(temporary)
        for folder in ("novelty_models", "figures"):
            (staging / folder).mkdir()
        tables = []
        for split in SPLIT_NAMES:
            partition = assignments[split]
            pair, url_model = load_baselines(results_dir, split, features, partition["val"])
            tables.append(evaluate_split(
                split, url_data.loc[partition["train"]], url_data.loc[partition["val"]],
                pair, url_model, baseline, staging,
            ))
        outputs = {key: pd.concat([table[key] for table in tables], ignore_index=True) for key in tables[0]}
        summary = summarize_runs(outputs["inspection_policy_runs"])
        for key, frame in {**outputs, "inspection_policy_metrics": summary}.items():
            frame.to_csv(staging / f"{key}.csv", index=False)
        for file in sorted(staging.rglob("*")):
            if file.is_file():
                destination = output_dir / file.relative_to(staging)
                destination.parent.mkdir(exist_ok=True)
                file.replace(destination)

    print("\nValidation comparison (random is mean ± one sample standard deviation)")
    columns = [
        "split", "policy", "budget_pct", "n_inspected_mean", "recall_mean", "recall_std", "f1_mean",
        "f1_std", "errors_mean", "errors_std", "corrected_mean", "harmed_mean", "net_reduction_mean",
    ]
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved policy, diagnostic and analysis-only oracle results to {output_dir}")


if __name__ == "__main__":
    try:
        evaluate()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Phase 3 evaluation failed: {error}") from error
