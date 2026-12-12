# Phase 4 · Learned-benefit inspection and feature ablation

Run from the repository root with the Phase 3 Python environment. The five-fold run is the default. Phase 4 outputs are replaced on rerun. `--reuse-oof` skips fold refits only when the training data, feature lists, libraries, code, fold configuration, IDs, and saved predictions pass cache verification.

```powershell
python -m unittest discover -s tests -v
python -m src.evaluate_learned_inspection --folds 5
```

## Learned selector

- The random split uses shuffled stratified folds. The domain-disjoint split uses shuffled stratified group folds keyed by registered domain. Both use seed 42 and the original training partition. Each fold fits fresh Phase 2 random forest pipelines and uses the same holdout rows for both stages. The archived fold number identifies which fit excluded each training row.
- A training target of +1 means the full-feature model corrected a URL-only error, −1 means it introduced an error, and 0 means correctness stayed the same. The selector receives the original 18 URL features, the Stage 1 phishing probability, and `0.5 - abs(p_phishing - 0.5)`. During fitting, both the Stage 1 probability and the target come from out-of-fold results. Stage 2 outputs enter only the target calculation.
- The primary selector is multinomial logistic regression with L2 regularization (`C=1`), median imputation, and standard scaling. Its class weights are proportional to inverse square-root training frequency and normalized to mean sample weight one. This gives rare corrections and harms more influence without equalizing their total weights. At inference, class probabilities are divided by the corresponding loss weights and renormalized before ranking by estimated `P(correction) - P(harm)`. This adjustment does not establish calibration. The unweighted fit is a fixed sensitivity check, with the same inputs and regularization.
- The learned policy uses the original Phase 2 validation predictions. The original-feature random, uncertainty, and novelty runs and the separate analysis-only oracle come from Phase 3. Validation labels score the policies, and test partitions are reserved for final evaluation.
- The budget is `floor(n_validation * budget_pct / 100)` for each of 0%, 10%, 25%, 50%, and 100%. Scores are sorted descending with ties broken by ascending `row_id`. These rankings simulate an offline batch budget.

## No-HTTPS robustness condition

The URL and full random forests are refitted on the original training partitions with exactly `IsHTTPS` removed. The other columns, pipeline settings, and validation examples are the same. Random selection uses the same 20 seeds and row order. Uncertainty is recalculated from the ablated Stage 1 probabilities. The weighted selector is also refitted with the ablated URL features and fresh ablated out-of-fold predictions, using the same fold assignments and weighting rule. All endpoint metrics are checked against their corresponding feature condition.

## Outputs

All generated artifacts are under `results/phase4/`. `run_config.json` records the fold count, feature lists, weighting, budgets, and seeds. `oof/` and `training_benefit_support.csv` give training predictions, targets, class weights, and fold-level support. `learned_models/` and `no_https_models/` contain the fitted pipelines. `learned_validation_scores.csv` contains the weighted selector for both feature conditions and the original-feature unweighted sensitivity check. `learned_validation_predictions.csv` and `learned_selected_rows.csv` describe the weighted policy by split, feature condition, budget, and `row_id`.

`inspection_policy_metrics.csv` compares the original-feature policies. `robustness_policy_metrics.csv` compares the two feature conditions for random, uncertainty, and learned selection. For random selection, the spread is one sample standard deviation over the 20 seeds. The analysis-only oracle is in `oracle_upper_bound.csv` and uses true validation labels for ranking.

`learned_selection_diagnostics.csv` counts missed correctable errors, correction yield per inspection, and the overlap with uncertainty-based selection. High confidence means `max(p_phishing, 1 - p_phishing) >= 0.90`. Correction yield is shown as zero at 0% inspection. `selector_weighting_metrics.csv` reports the fixed weight sensitivity, and `condition_disagreement.csv` records the corrections and harms available under each feature condition. Five figures cover policy and feature-condition comparisons.
