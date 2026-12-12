"""Cross-fit the two inspection stages and learn expected error reduction."""

import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .train_baselines import DOMAIN, ROW_ID, SEED, TARGET, THRESHOLD, create_model


BENEFIT_CLASSES = {-1: "harm", 0: "neutral", 1: "correctable"}
SELECTOR_VARIANTS = ("weighted", "unweighted")
DEFAULT_FOLDS = 5


def benefit_targets(pair):
    wrong1 = pair["stage1_pred"].ne(pair[TARGET]).astype(np.int8)
    wrong2 = pair["stage2_pred"].ne(pair[TARGET]).astype(np.int8)
    return (wrong1 - wrong2).rename("benefit")


def training_folds(labels, groups, n_splits):
    """Return train/holdout positions covering each original training row once."""
    grouped = groups is not None
    splitter = StratifiedGroupKFold if grouped else StratifiedKFold
    cv = splitter(n_splits=n_splits, shuffle=True, random_state=SEED)
    labels = np.asarray(labels)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("The original training partition must contain both binary classes.")
    groups = np.asarray(groups) if grouped else None
    rows = np.arange(len(labels))
    folds = list(cv.split(rows, labels, groups))
    held_out = np.concatenate([holdout for _, holdout in folds])
    if not np.array_equal(np.sort(held_out), rows):
        raise ValueError("OOF holdouts must cover each training row exactly once.")
    for train, holdout in folds:
        if not np.array_equal(train, np.setdiff1d(rows, holdout)):
            raise ValueError("OOF fit rows must be exactly the complement of their holdout.")
        if np.unique(labels[train]).size != 2 or np.unique(labels[holdout]).size != 2:
            raise ValueError("Each OOF fold needs both classes in its fit and holdout partitions.")
        if grouped and np.intersect1d(groups[train], groups[holdout]).size:
            raise ValueError("A registered domain crosses an OOF fit/holdout boundary.")
    return folds


def fit_stage(features, labels):
    empty = features.columns[features.isna().all()].tolist()
    if empty:
        raise ValueError(f"Training features have no usable values: {empty}.")
    return create_model("random_forest").fit(features, labels)


def phishing_probabilities(model, features):
    positive_class = model.classes_.tolist().index(1)
    with joblib.parallel_config(backend="sequential"):
        return model.predict_proba(features)[:, positive_class]


def split_training_folds(training, split, n_splits):
    groups = training[DOMAIN].str.strip().str.lower() if split == "domain" else None
    return training_folds(training[TARGET], groups, n_splits)


def generate_oof(training, feature_groups, split, n_splits):
    """Fit fresh Stage 1 and Stage 2 pipelines for every shared training fold."""
    labels = training[TARGET]
    folds = split_training_folds(training, split, n_splits)
    out = pd.DataFrame({TARGET: labels, "fold": np.zeros(len(training), dtype=int)})
    for stage in ("stage1", "stage2"):
        out[f"{stage}_prob"] = np.nan
    for fold_id, (fit_ids, holdout_ids) in enumerate(folds, start=1):
        fit, holdout = training.iloc[fit_ids], training.iloc[holdout_ids]
        print(f"{split}: OOF fold {fold_id}/{n_splits} | fit={len(fit):,}, held out={len(holdout):,}", flush=True)
        out.loc[holdout.index, "fold"] = fold_id
        for stage, group in (("stage1", "url"), ("stage2", "full")):
            columns = feature_groups[group]
            model = fit_stage(fit[columns], fit[TARGET])
            out.loc[holdout.index, f"{stage}_prob"] = phishing_probabilities(model, holdout[columns])
    for stage in ("stage1", "stage2"):
        out[f"{stage}_pred"] = (out[f"{stage}_prob"] >= THRESHOLD).astype(np.int8)
    if (out["fold"] == 0).any() or not np.isfinite(out[["stage1_prob", "stage2_prob"]]).all().all():
        raise ValueError(f"{split}: at least one training row has no finite OOF probability.")
    out["benefit"] = benefit_targets(out)
    return out


def oof_fingerprint(training, feature_groups, split, n_splits):
    """Key a cache to the ordered training partition and exact fold/model configuration."""
    inputs = training[[TARGET, DOMAIN, *feature_groups["full"]]]
    details = {
        "split": split, "n_splits": n_splits, "seed": SEED, "threshold": THRESHOLD,
        "features": feature_groups, "dtypes": inputs.dtypes.astype(str).to_dict(),
        "versions": [sklearn.__version__, pd.__version__, np.__version__, joblib.__version__],
        "implementation": [hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), Path(__file__).with_name("train_baselines.py"),
        )],
    }
    digest = hashlib.sha256(json.dumps(details, sort_keys=True).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(inputs, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def load_cached_oof(path, fingerprint, training, split, n_splits):
    """Accept an OOF CSV only when provenance, IDs, fold assignments and targets agree."""
    try:
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata.get("fingerprint") != fingerprint:
            return None
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != metadata.get("csv_sha256"):
            return None
        oof = pd.read_csv(io.BytesIO(payload), index_col=ROW_ID, float_precision="round_trip")
        if not oof.index.equals(training.index) or not np.array_equal(oof[TARGET], training[TARGET]):
            return None
        fold_ids = np.zeros(len(training), dtype=int)
        for fold_i, (_, validation) in enumerate(split_training_folds(training, split, n_splits), start=1):
            fold_ids[validation] = fold_i
        if not np.array_equal(oof["fold"], fold_ids):
            return None
        for stage in ("stage1", "stage2"):
            probabilities = oof[f"{stage}_prob"]
            if not probabilities.between(0, 1).all():
                return None
            if not np.array_equal(oof[f"{stage}_pred"], probabilities >= THRESHOLD):
                return None
        if not np.array_equal(oof["benefit"], benefit_targets(oof)):
            return None
        return oof
    except (OSError, ValueError, KeyError, AttributeError):
        return None


def save_oof(oof, path, fingerprint):
    oof.to_csv(path)
    metadata = {"fingerprint": fingerprint, "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def uncertainty(probabilities):
    return 0.5 - np.abs(probabilities - 0.5)


def selector_inputs(data, probabilities, url_columns):
    """Build the selector design matrix from manifest-approved URLs and Stage 1 only."""
    if not data.index.is_unique or not data.index.equals(probabilities.index):
        raise ValueError("Selector URL rows and Stage 1 probabilities disagree by row_id.")
    if not np.isfinite(probabilities).all() or not probabilities.between(0, 1).all():
        raise ValueError("Selector inputs must have valid Stage 1 probabilities.")
    return data.loc[:, url_columns].assign(
        stage1_prob_phishing=probabilities, stage1_uncertainty=uncertainty(probabilities),
    )


def selector_weights(targets):
    """Use inverse-square-root frequency weights, normalized to mean sample weight one."""
    counts = targets.value_counts().sort_index()
    if 1 not in counts or len(counts) < 2 or not counts.index.isin(BENEFIT_CLASSES).all():
        raise ValueError("Selector training needs correctable examples and at least one other benefit class.")
    weights = np.sqrt(len(targets) / counts)
    weights /= np.average(weights, weights=counts)
    return weights.to_dict()


def fit_selector(features, targets, class_weights):
    if not features.index.equals(targets.index):
        raise ValueError("Selector features and OOF targets disagree by row_id.")
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", LogisticRegression(C=1.0, max_iter=1500, random_state=SEED, class_weight=class_weights)),
    ])
    return model.fit(features, targets)


def predict_benefit(model, features):
    """Undo loss weights before estimating P(correction) minus P(harm)."""
    classifier = model["selector"]
    weights = classifier.class_weight or {}
    losses = np.array([weights.get(label, 1) for label in model.classes_])
    probabilities = model.predict_proba(features) / losses
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    scores = pd.DataFrame({
        f"prob_{name}": 0.0 for name in BENEFIT_CLASSES.values()
    }, index=features.index)
    for i, label in enumerate(model.classes_):
        scores[f"prob_{BENEFIT_CLASSES[label]}"] = probabilities[:, i]
    scores["expected_benefit"] = scores["prob_correctable"] - scores["prob_harm"]
    return scores


def training_support(oof, weights):
    rows = []
    cohorts = [("all", oof), *oof.groupby("fold")]
    for fold, data in cohorts:
        counts = data["benefit"].value_counts()
        for label, name in BENEFIT_CLASSES.items():
            count = int(counts.get(label, 0))
            rows.append({
                "fold": fold, "benefit": label, "outcome": name, "count": count,
                "fraction": count / len(data), "training_class_weight": weights.get(label),
            })
    return pd.DataFrame(rows)
