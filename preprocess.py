
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tldextract

from sklearn.model_selection import (
    train_test_split,
    StratifiedGroupKFold,
)

INPUT = Path("data/raw/phiusiil.csv")
OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

# Stage 1: features obtainable from URL structure.
URL_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

# Stage 2: extra webpage-derived features.
WEBPAGE_FEATURES = [
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
]

# Excluded pending feature-provenance verification.
EXCLUDED_FEATURES = [
    "URLSimilarityIndex",
    "TLDLegitimateProb",
    "URLCharProb",
    "CharContinuationRate",
]

# Use a bundled suffix list rather than making network requests.
extractor = tldextract.TLDExtract(suffix_list_urls=())


@lru_cache(maxsize=None)
def get_registered_domain(domain):
    value = str(domain).strip().lower()
    parsed = extractor(value)

    if parsed.domain and parsed.suffix:
        return f"{parsed.domain}.{parsed.suffix}"

    return value


def report_split(df, name, assignments):
    print(f"\n{name}")

    for part in ["train", "val", "test"]:
        subset = df.loc[assignments == part]

        print(
            f"{part:5s}: "
            f"{len(subset):7d} rows | "
            f"phishing={subset['is_phishing'].mean():.3f} | "
            f"domains={subset['registered_domain'].nunique()}"
        )


def main():
    df = pd.read_csv(INPUT, low_memory=False)

    print("Original rows:", len(df))
    print("Total missing values:", df.isna().sum().sum())

    conflicts = (
        df.groupby("URL")["is_phishing"].nunique() > 1
    ).sum()

    if conflicts:
        raise ValueError("Conflicting labels found!")

    df = (
        df.drop_duplicates(subset="URL")
        .reset_index(drop=True)
    )

    df["row_id"] = np.arange(len(df))

    print("Rows after deduplication:", len(df))

    all_features = URL_FEATURES + WEBPAGE_FEATURES

    missing_features = [
        col for col in all_features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    df["registered_domain"] = (
        df["Domain"]
        .map(get_registered_domain)
    )

    print(
        "Unique registered domains:",
        df["registered_domain"].nunique()
    )

    # Save the cleaned dataset.
    df.to_csv(OUTPUT / "cleaned.csv", index=False)

    # Save feature definitions for later experiments.
    with open(OUTPUT / "features.json", "w") as f:
        json.dump(
            {
                "url_only": URL_FEATURES,
                "webpage": WEBPAGE_FEATURES,
                "full": all_features,
                "excluded": EXCLUDED_FEATURES,
            },
            f,
            indent=2,
        )

    idx = np.arange(len(df))
    y = df["is_phishing"].to_numpy()

    # =========================================
    # 1. Random split: 60% / 20% / 20%
    # =========================================
    trainval, test = train_test_split(
        idx,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    train, val = train_test_split(
        trainval,
        test_size=0.25,
        random_state=SEED,
        stratify=y[trainval],
    )

    random_assignments = np.empty(
        len(df), dtype=object
    )

    random_assignments[train] = "train"
    random_assignments[val] = "val"
    random_assignments[test] = "test"

    report_split(
        df, "Random split", random_assignments
    )

    # =========================================
    # 2. Domain-disjoint split
    # =========================================
    groups = df["registered_domain"].to_numpy()

    outer = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    trainval, test = next(
        outer.split(df, y, groups)
    )

    inner = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED + 1,
    )

    trainval_df = df.iloc[trainval]

    inner_train, inner_val = next(
        inner.split(
            trainval_df,
            trainval_df["is_phishing"],
            trainval_df["registered_domain"],
        )
    )

    train = trainval[inner_train]
    val = trainval[inner_val]

    domain_assignments = np.empty(
        len(df), dtype=object
    )

    domain_assignments[train] = "train"
    domain_assignments[val] = "val"
    domain_assignments[test] = "test"

    # Verify no registered domain crosses partitions.
    group_sets = {
        part: set(
            df.loc[
                domain_assignments == part,
                "registered_domain",
            ]
        )
        for part in ["train", "val", "test"]
    }

    assert group_sets["train"].isdisjoint(
        group_sets["val"]
    )
    assert group_sets["train"].isdisjoint(
        group_sets["test"]
    )
    assert group_sets["val"].isdisjoint(
        group_sets["test"]
    )

    report_split(
        df, "Domain-disjoint split", domain_assignments
    )

    # Save row-level split assignments.
    for name, assignments in [
        ("random", random_assignments),
        ("domain", domain_assignments),
    ]:
        pd.DataFrame(
            {
                "row_id": df["row_id"],
                "split": assignments,
            }
        ).to_csv(
            OUTPUT / f"split_{name}.csv",
            index=False,
        )

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()
