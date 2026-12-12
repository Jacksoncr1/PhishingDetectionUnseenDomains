# Phase 5 · Frozen held-out experiment

Run from the repository root with the Phase 4 Python environment.

```powershell
python -m unittest discover -s tests -v
python -m src.evaluate_final freeze
python -m src.evaluate_final run
python -m src.evaluate_final reproduce
```

`freeze` writes the manifest, its SHA-256 seal, and the exact test row IDs. This step reads model metadata, split assignments, and validation results. It hashes the input files without parsing their test labels. `run` verifies the seal and all repository input checksums before inference and again verifies the inputs before publishing. It reads test labels after generating every inspection ranking. The first completed run is published under `results/phase5/final/`. `reproduce` evaluates the sealed experiment in a separate temporary directory, compares every output byte for byte, and writes its report outside `final/`.

## Primary comparison

Compare weighted learned-benefit selection against uncertainty at **25%** inspection on the **original-feature domain-disjoint test partition**, with total classification errors as the primary metric. Secondary outcomes are phishing recall, F1, false-positive rate, and net errors prevented relative to Stage 1. Recall, F1, and false-positive-rate differences are learned minus uncertainty. The signed error-rate difference is uncertainty minus learned, so a positive value favors learned benefit.

Use a paired registered-domain cluster percentile bootstrap of the URL-weighted error-rate difference. Sample the observed number of domains with replacement, keeping all URLs and both policies' results together for each sampled domain. Divide the sum of paired error differences by the total number of sampled URLs. Use 10,000 resamples, seed 2026, and the 2.5th and 97.5th percentiles for a 95% interval. The interval treats domains as exchangeable clusters in this test population. It describes uncertainty from resampling held-out domains with the fitted models fixed. A small number of discordant domains can limit precision, and shared campaigns across domains can weaken the independence assumption. The interval does not incorporate training variability or generalization across datasets.

## Secondary comparisons and output layout

The random test split, other budgets, and the no-HTTPS experiment are secondary. The five budgets use `floor(n_test * budget_pct / 100)`. Inference preserves the inclusive 0.5 phishing threshold, the Phase 3 and 4 rankings, ascending `row_id` for score ties, and seeds 42–61 for random selection. Random summaries use sample standard deviation across the seeds. Novelty uses the saved URL-only Isolation Forest and is available for the original feature condition. The no-HTTPS condition uses the saved ablated stages and weights, with random, uncertainty, and learned selection. Both feature conditions are evaluated on the same test rows in each split.

- `final/test_metrics.csv` and `final/test_policy_runs.csv` hold the aggregated results and individual runs. The standalone 0% and 100% endpoints are in `final/test_baseline_metrics.csv`.
- `final/primary_comparison.csv`, `final/paired_correctness.csv`, and `final/bootstrap_confidence_interval.csv` hold the frozen primary comparison. `final/robustness_comparison.csv` and `final/validation_vs_test.csv` record secondary comparisons.
- `final/predictions/` contains one set of stage predictions, inspection ranks, and explicit deterministic-policy mixed predictions per split and feature condition. The `*_ranks.csv.gz` columns named `random_<seed>_rank` retain each random run losslessly. For a budget of `b`, use Stage 2 probabilities and predictions where that rank is at most `floor(n_test * b / 100)` and Stage 1 elsewhere. Within each split and condition, `row_id` joins the stage and rank files. Explicit mixed predictions also carry `policy` and `budget_pct` keys.
- `final/diagnostics/` contains the post hoc disagreement and confidence distributions, high-confidence errors harvested by learned selection, and correctable examples missed at 25% inspection. These outputs are diagnostic and were computed after the primary comparison.
- `final/figures/` contains five research figures. `final/reproducibility_report.json` records pre/post input verification, output checksums, row counts, and endpoint checks.

Inspection is an offline top-percentage batch simulation with pre-extracted webpage features. It does not measure field latency, fetch failures, or what an online threshold would inspect. The domain holdout and HTTPS ablation test generalization and feature sensitivity within PhiUSIIL, which may preserve collection artifacts across partitions.
