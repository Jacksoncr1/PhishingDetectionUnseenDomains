"""Freeze and authenticate the inputs and protocol for the held-out experiment."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

from .evaluate_inspection import BUDGETS, RANDOM_SEEDS, indexed_rows
from .evaluate_learned_inspection import ABLATION, HIGH_CONFIDENCE, LEARNED, ORIGINAL, remove_https
from .train_baselines import PARTITIONS, ROOT, ROW_ID, SPLIT_NAMES, THRESHOLD, validate_features


PHASE_DIR = ROOT / "results" / "phase5"
MANIFEST = "frozen_manifest.json"
MANIFEST_HASH = "frozen_manifest.sha256"
FROZEN_IDS = "frozen_test_row_ids.csv"
CLEANED = "data/processed/cleaned.csv"
FEATURE_MANIFEST = "data/processed/features.json"
PHASE4_CONFIG = "results/phase4/run_config.json"
VALIDATION_METRICS = "results/phase4/inspection_policy_metrics.csv"
VALIDATION_ROBUSTNESS = "results/phase4/robustness_policy_metrics.csv"
VALIDATION_DISAGREEMENT = "results/phase4/condition_disagreement.csv"
VALIDATION_SELECTION = "results/phase4/learned_selection_diagnostics.csv"
CONDITIONS = (ORIGINAL, ABLATION)
PRIMARY = {
    "hypothesis": "At 25% inspection, weighted learned benefit produces fewer classification errors "
                  "than uncertainty on the original-feature domain-disjoint test partition.",
    "split": "domain", "partition": "test", "condition": ORIGINAL, "budget_pct": 25,
    "candidate": LEARNED, "comparator": "uncertainty",
    "primary_metric": "errors", "secondary_metrics": ["recall", "f1", "fpr", "net_reduction"],
}
BOOTSTRAP = {
    "method": "paired registered-domain cluster percentile bootstrap",
    "seed": 2026, "resamples": 10000, "confidence_level": 0.95,
    "estimand": "URL-weighted error rate for uncertainty minus error rate for learned benefit",
}


def json_write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_files(root):
    files = [root / name for name in ("README.md", "InspectData.py", "preprocess.py")]
    for folder in ("data", "results", "src", "tests", "docs"):
        files.extend(path for path in (root / folder).rglob("*") if path.is_file()
                     and "__pycache__" not in path.parts
                     and path.relative_to(root).parts[:2] != ("results", "phase5"))
    return {path.relative_to(root).as_posix(): sha256(path) for path in sorted(files)}


def version_record():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "joblib": joblib.__version__, "matplotlib": matplotlib.__version__}


def parameter_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def model_record(root, relative, expected_features, step, classes=None):
    model = joblib.load(root / relative)
    if list(model.feature_names_in_) != expected_features:
        raise ValueError(f"{relative}: trained feature order does not match the frozen feature list.")
    if classes is not None and model.classes_.tolist() != classes:
        raise ValueError(f"{relative}: trained classes do not match the expected classes.")
    if step not in model.named_steps:
        raise ValueError(f"{relative}: missing expected fitted step {step}.")
    if step == "selector" and not model[step].class_weight:
        raise ValueError(f"{relative}: the frozen learned policy requires a weighted selector.")
    return {
        "path": relative,
        "sha256": sha256(root / relative),
        "feature_names": expected_features,
        "steps": {name: {"type": type(estimator).__name__, "parameters": {
            param: parameter_value(value) for param, value in estimator.get_params(deep=False).items()
        }} for name, estimator in model.steps},
    }


def freeze_models(root, split, condition, features):
    stages = "results/models" if condition == ORIGINAL else "results/phase4/no_https_models"
    stem = split if condition == ORIGINAL else f"{split}_no_https"
    models = {
        "stage1": model_record(root, f"{stages}/{split}_url_random_forest.joblib", features["url"], "classifier", [0, 1]),
        "stage2": model_record(root, f"{stages}/{split}_full_random_forest.joblib", features["full"], "classifier", [0, 1]),
        "learned_benefit": model_record(
            root, f"results/phase4/learned_models/{stem}_weighted_selector.joblib",
            [*features["url"], "stage1_prob_phishing", "stage1_uncertainty"], "selector", [-1, 0, 1],
        ),
    }
    if condition == ORIGINAL:
        models["novelty"] = model_record(root, f"results/phase3/novelty_models/{split}_url_isolation_forest.joblib",
                                         features["url"], "isolation_forest")
    return models


def load_assignments(path):
    assignments = indexed_rows(pd.read_csv(path, usecols=[ROW_ID, "split"]), str(path))["split"]
    if set(assignments.unique()) != set(PARTITIONS):
        raise ValueError(f"{path}: expected train, val and test partitions.")
    return assignments


def prepare_manifest(root):
    phase4 = json_read(root / PHASE4_CONFIG)
    original = validate_features(json_read(root / FEATURE_MANIFEST))
    feature_lists = {ORIGINAL: original, ABLATION: remove_https(original)}
    for condition, groups in feature_lists.items():
        if phase4["selector_design"][condition] != [*groups["url"], "stage1_prob_phishing", "stage1_uncertainty"]:
            raise ValueError(f"{condition}: the Phase 4 selector design differs from the frozen URL inputs.")
    if (phase4["features"] != feature_lists or phase4["inspection_budgets_pct"] != list(BUDGETS)
            or phase4["random_inspection_seeds"] != list(RANDOM_SEEDS) or phase4["threshold"] != THRESHOLD):
        raise ValueError("The Phase 4 configuration differs from the intended frozen configuration.")

    # Read only split assignments, model metadata and validation reports at freeze time.
    validation = pd.read_csv(root / VALIDATION_METRICS)
    comparison = validation.loc[validation["split"].eq(PRIMARY["split"])
                                & validation["budget_pct"].eq(PRIMARY["budget_pct"])]
    reference = comparison.set_index("policy")["errors_mean"]
    prior_files = repository_files(root)
    frozen_rows = []
    split_records = {}
    models = {}
    for split in SPLIT_NAMES:
        path = f"data/processed/split_{split}.csv"
        assignments = load_assignments(root / path)
        rows = assignments.index[assignments.eq("test")]
        frozen_rows.append(pd.DataFrame({"split": split, ROW_ID: rows}))
        split_records[split] = {"path": path, "sha256": prior_files[path], "n_test": len(rows)}
        models[split] = {condition: freeze_models(root, split, condition, feature_lists[condition])
                         for condition in CONDITIONS}
    manifest = {
        "phase": 5, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary": PRIMARY, "primary_bootstrap": BOOTSTRAP,
        "reported_metrics": ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "brier", "fp", "fn",
                             "errors", "corrected", "harmed", "net_reduction", "n_inspected", "pct_inspected"],
        "validation_reference_25_pct_errors": {policy: int(reference.loc[policy])
                                              for policy in (PRIMARY["comparator"], PRIMARY["candidate"])},
        "data": {"name": "PhiUSIIL cleaned and deduplicated", "path": CLEANED, "sha256": prior_files[CLEANED],
                 "features_path": FEATURE_MANIFEST, "splits": split_records},
        "inspection": {
            "threshold_inclusive": THRESHOLD, "budgets_pct": list(BUDGETS),
            "budget_rounding": "floor(n_test * budget_pct / 100)", "random_seeds": list(RANDOM_SEEDS),
            "random": "One NumPy PCG64 permutation of ascending row IDs per seed, shared across budgets.",
            "uncertainty": "Descending 0.5 - abs(Stage 1 phishing probability - 0.5).",
            "novelty": "Descending negative score_samples from the saved URL-only Isolation Forest pipeline.",
            "learned_benefit": "Descending expected benefit from the saved weighted selector. Divide probabilities "
                               "by training loss weights and renormalize before taking P(correction) - P(harm).",
            "ties": "Ascending row_id for score-based policies.",
            "policies": {ORIGINAL: ["random", "uncertainty", "novelty", LEARNED],
                         ABLATION: ["random", "uncertainty", LEARNED]},
            "novelty_scope": "Original features only. No no-HTTPS novelty pipeline was fitted during validation.",
            "high_confidence_diagnostics_cutoff": HIGH_CONFIDENCE,
        },
        "features": feature_lists, "models": models, "versions": version_record(),
        "artifact_checksums": prior_files,
    }
    return manifest, pd.concat(frozen_rows, ignore_index=True)


def freeze(root=ROOT, phase_dir=PHASE_DIR):
    if phase_dir.exists():
        raise FileExistsError(f"{phase_dir} already exists. The frozen experiment is preserved.")
    manifest, rows = prepare_manifest(root)
    phase_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=phase_dir.parent, prefix=".phase5-freeze-") as temporary:
        frozen = Path(temporary) / "frozen"
        frozen.mkdir()
        rows.to_csv(frozen / FROZEN_IDS, index=False)
        manifest["frozen_test_rows"] = {"path": FROZEN_IDS, "sha256": sha256(frozen / FROZEN_IDS)}
        json_write(frozen / MANIFEST, manifest)
        (frozen / MANIFEST_HASH).write_text(sha256(frozen / MANIFEST) + "\n", encoding="ascii")
        frozen.rename(phase_dir)
    print(f"Frozen manifest recorded before test scoring at {phase_dir / MANIFEST}", flush=True)


def verify_inputs(root, phase_dir, manifest):
    for relative, expected in manifest["artifact_checksums"].items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Frozen checksum mismatch: {relative}.")
    record = manifest["frozen_test_rows"]
    if sha256(phase_dir / record["path"]) != record["sha256"]:
        raise ValueError("Frozen test row ID checksum mismatch.")


def load_frozen(root, phase_dir):
    manifest_path = phase_dir / MANIFEST
    if not manifest_path.is_file():
        raise ValueError("Freeze the experiment before running test inference.")
    seal = (phase_dir / MANIFEST_HASH).read_text(encoding="ascii").strip()
    if seal != sha256(manifest_path):
        raise ValueError("Frozen manifest checksum mismatch.")
    manifest = json_read(manifest_path)
    if manifest["primary"] != PRIMARY or manifest["primary_bootstrap"] != BOOTSTRAP:
        raise ValueError("The frozen primary comparison or bootstrap procedure differs from Phase 5.")
    protocol = manifest["inspection"]
    if (protocol["budgets_pct"] != list(BUDGETS) or protocol["random_seeds"] != list(RANDOM_SEEDS)
            or protocol["threshold_inclusive"] != THRESHOLD):
        raise ValueError("The frozen budgets, seeds or threshold differ from the shared policy implementation.")
    if manifest["versions"] != version_record():
        raise ValueError("The runtime library versions differ from those recorded at freeze time.")
    verify_inputs(root, phase_dir, manifest)
    return manifest, seal
