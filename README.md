# PhishingDetectionUnseenDomains

## Phase 3 · Selective inspection on validation data

From the repository root, run with the Phase 2 Python environment and Matplotlib installed.

```powershell
python -m unittest discover -s tests -v
python -m src.evaluate_inspection
```

The evaluation reuses the Phase 2 URL-only and full-feature random forests and their saved validation predictions. It verifies the row IDs, labels, and 0% and 100% endpoints against Phase 2. The validation prediction files supply the labels used to score the experiment. Phase 3 reads split and registered-domain metadata for integrity checks and reserves the test sets for final evaluation.

### Budgets and ranking

- Each budget inspects exactly `floor(n_validation * budget_pct / 100)` examples. Inspected examples receive both the Stage 2 probability and classification. The other examples retain both Stage 1 outputs. The classification threshold is 0.5, inclusive.
- **Random** uses one permutation per seed, with seeds 42 through 61 inclusive. Each budget uses a prefix of that seed's permutation. The summary reports means and sample standard deviations across 20 seeds. The deterministic policies have one run each and show zero spread by convention.
- **Uncertainty** ranks by `0.5 - abs(p_phishing - 0.5)`, largest first. **Novelty** ranks by the negative Isolation Forest `score_samples` value, largest first. Ties in either score use ascending `row_id`.
- Each novelty pipeline fits a median imputer and a 100-tree Isolation Forest on all URL-only rows from that split's training partition, with 256 samples per tree and seed 42. The pipeline fits without labels, then scores validation rows.
- The **analysis-only oracle** uses validation labels to inspect correctable errors first, unchanged classifications next, and harmful switches last. `errors` uses the exact budget, including forced harmful switches at 100%. `min_errors_up_to_budget` allows spending less than the budget, so it can leave harmful switches uninspected. The oracle minimizes the total number of errors and appears in its own CSV.

The top-percentage rankings assume scores for the whole batch are available. They simulate an offline inspection budget. An operational per-URL threshold would need separate evaluation on future traffic, including how its realized inspection rate changes over time.

### Diagnostics and outputs

- `inspection_policy_metrics.csv` contains one row per policy, split, and budget. `inspection_policy_runs.csv` preserves individual seeds and deterministic runs. The policy plots show random variation as one sample standard deviation around the mean.
- `disagreement_summary.csv` counts the four correctness groups, and `confidence_by_disagreement.csv` gives their confidence distributions. Confidence is `max(p_phishing, 1 - p_phishing)`. The high-confidence cutoffs are inclusive at 90%, 95%, and 99%. These scores measure model confidence and have not been recalibrated.
- `example_diagnostics.csv` and `novelty_scores.csv` use `(split, row_id)` as the key. Score ranks are one-based. Fitted novelty pipelines are in `novelty_models/`.
- `oracle_upper_bound.csv` contains the label-informed analysis. Its endpoint at 100% exact inspection equals Stage 2.
- `https_by_class.csv` and `url_feature_profiles.csv` describe the validation feature distributions overall and by true class and Stage 1 correctness. `url_feature_importance.csv` reports the saved forest's mean decrease in impurity and the increase in validation errors after permuting each feature three times with seed 42. The forest stays fixed, and shuffled features can break correlations or create unlikely combinations, so these values measure model sensitivity rather than causal contributions.
- `figures/` contains separate random and domain-disjoint figures for recall, total errors, F1, uncertainty distributions, and feature importance.

All Phase 3 outputs are written under `results/phase3/`.
