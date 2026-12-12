
from ucimlrepo import fetch_ucirepo
from pathlib import Path
import pandas as pd

Path("data/raw").mkdir(parents=True, exist_ok=True)

print("Downloading PhiUSIIL dataset...")

dataset = fetch_ucirepo(id=967)

X = dataset.data.features.copy()
y = dataset.data.targets.iloc[:, 0]

# Original dataset: 0 = phishing, 1 = legitimate
# Our convention: 1 = phishing, 0 = legitimate
df = X.copy()
df["is_phishing"] = (y.astype(int) == 0).astype(int)

print("\nDataset shape:")
print(df.shape)

print("\nClass distribution:")
print(df["is_phishing"].value_counts())

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False).head(15))

print("\nDuplicate URLs:")
print(df["URL"].duplicated().sum())

print("\nURLs with conflicting labels:")
print(
    (df.groupby("URL")["is_phishing"].nunique() > 1).sum()
)

if "URLSimilarityIndex" in df.columns:
    print("\nURLSimilarityIndex statistics:")
    print(
        df.groupby("is_phishing")["URLSimilarityIndex"]
        .agg(["mean", "median", "min", "max"])
    )

df.to_csv("data/raw/phiusiil.csv", index=False)

print("\nDataset saved successfully.")
