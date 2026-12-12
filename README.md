# Budgeted Phishing Detection on Unseen Domains

A CSC 580 machine learning project on whether selective webpage inspection can improve phishing detection under a fixed inspection budget. A URL-only random forest scores every example. A full-feature random forest scores the subset chosen by an inspection policy. The primary comparison uses a weighted learned-benefit selector and uncertainty sampling at a 25% budget on registered domains held out from training and validation.

## Results

The domain-disjoint test split contains 47,043 URLs. At the same 25% budget, learned benefit reduced errors from 58 to 42, a 27.6% relative reduction. The paired domain-cluster bootstrap estimated 3.40 fewer errors per 10,000 URLs, with a 95% interval of 0.39 to 7.03.

| System | Webpage inspections | Held-out errors |
|---|---:|---:|
| URL-only random forest | 0 | 191 |
| Uncertainty at 25% | 11,760 | 58 |
| Learned benefit at 25% | 11,760 | 42 |
| Direct full-feature random forest | 47,043 | 16 |

Removing `IsHTTPS` preserved the learned policy’s advantage at 25% on the domain-disjoint test set (54 versus 114 errors). Both 25% cascades took longer than direct full-feature inference on preloaded features. Across the assumed acquisition costs of 10–1,000 ms per page, avoiding 35,283 inspections saved about 75% of **modeled serial work**. These experiments use pre-extracted features and an offline batch budget. Live webpage acquisition and deployment latency were unmeasured.

## Set up Python

The reported runs used Python 3.10 and the package versions pinned in `requirements.txt`. Run all commands from the repository root. Create a virtual environment with `python -m venv .venv`, then activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
```

## Get the dataset locally

The project uses **PhiUSIIL Phishing URL (Website)**, dataset 967, by Arvind Prasad and Shalini Chandra (2024), available under CC BY 4.0. The repository workflow downloads the original CSV locally. [UCI dataset and citation](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)

```sh
python -m src.download_data
python preprocess.py
```

The downloader verifies the official CSV’s SHA-256 and writes `data/raw/phiusiil.csv`, converting the source labels to the project convention where `is_phishing=1` means phishing. Preprocessing removes duplicate URLs and creates 235,370 cleaned rows, feature lists, and random and domain-disjoint split assignments under `data/processed/`.

For offline setup, download the ZIP through the UCI page on a connected machine, then pass the ZIP or its unmodified CSV to the same downloader.

```sh
python -m src.download_data --source "/path/to/PhiUSIIL_Phishing_URL_Dataset.csv"
python preprocess.py
```

`data/` and `results/` are Git-ignored. They contain the local datasets, trained models, and generated outputs, including row-level labels, predictions, and split assignments. Keep those files local and use the UCI link to share the dataset source.

## Reproduce the experiments

Starting with fresh local outputs, run these commands in order. The holdout configuration is recorded before the first test run.

```sh
python -m unittest discover -s tests -v
python -m src.train_baselines
python -m src.evaluate_inspection
python -m src.evaluate_learned_inspection --folds 5
python -m src.evaluate_final freeze
python -m src.evaluate_final run
python -m src.benchmark_inspection
```

Validation results are under `results/phase3/` and `results/phase4/`, held-out results are under `results/phase5/final/`, and timing results are under `results/phase5/time_analysis/`. The optional commands `python -m src.evaluate_final reproduce` and `python -m src.benchmark_inspection --repeat` write separate verification outputs.

- [Phase 3 inspection policies](docs/phase3.md)
- [Phase 4 learned selector and HTTPS ablation](docs/phase4.md)
- [Phase 5 frozen evaluation and output guide](docs/phase5.md)

If you already have the original sealed run and want to verify it, make a separate copy of the original experiment files, including the local data and results. In that copy, use `docs/phase3.md` as `README.md` to restore the original README checksum. A fresh run freezes the current README automatically.
