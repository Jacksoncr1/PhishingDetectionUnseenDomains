# Phase 5B · Model processing time and hypothetical webpage acquisition

The benchmark uses the original-feature domain-disjoint test partition and the frozen Phase 5 pipelines. It compares direct full-feature inference with the uncertainty and weighted learned-benefit cascades. Classifier outputs and inspection rankings were verified against the frozen predictions on each timed batch. Error counts and accuracies come from Phase 5.

## Measured model processing

- Model loading, CSV reads, integrity checks, correctness comparisons, and file writes occur outside the timer. All feature vectors are already in memory. The batch contains 47,043 URLs.
- Measure elapsed wall time with `time.perf_counter()`. Warm up each configuration for 2 rounds, then run 20 rounds in a reproducible, interleaved order. Inference uses one joblib worker with BLAS and OpenMP thread limits of one. `timing_environment.json` records the CPU and library versions. Batch throughput is URLs processed divided by median elapsed time.
- The direct path runs only the full-feature random forest. Selective timing includes Stage 1 for all rows, scoring, ranking and preparing the selected inputs, Stage 2 inference for those selected rows, and combining predictions. At 0%, the cascade times Stage 1 only. At 100%, it still incurs the Stage 1, scoring, ranking and combination work.
- The single-row benchmark samples 32 fixed test URLs. It reports Stage 1, Stage 2, and selector calls separately over 20 passes. The selector is given the frozen Stage 1 probability for the same row. This measures individual calls; the frozen percentile ranking needs a whole batch. Single-row input slices are prepared outside the timer.
- Sample standard deviations and empirical percentiles describe observed timing variation. `inference_measurements.csv` holds the individual observations. A repeat uses the same sample and settings. The 25% median-change review band flags timing drift and is descriptive.

## Hypothetical acquisition work

Estimated cumulative serial work equals the measured median of the complete ML batch path plus the number of inspected URLs times one assumed cost per page. Costs are 10, 50, 100, 250, 500, 1000 milliseconds. The measured path already includes all Stage 2 inference it performs. Work saved and equivalent sequential throughput use the same acquisition assumption for the direct and selective paths. Live latency also depends on concurrency, pipelining, page size, cache behavior, and retrieval failures.

For a cascade that avoids inspections, the signed crossover is its extra ML seconds relative to direct full inference divided by the number of avoided pages. The nonnegative break-even is zero when the cascade already uses less ML time. At 100%, acquisition work is equal and a slower cascade has no break-even. Median timing is hardware- and workload-dependent, so these are modeled estimates of the crossover.

## Optional HTML timing

The repository has no suitable local HTML corpus or compatible webpage extraction implementation. This analysis uses no network retrieval and makes no measurement of acquisition or parsing latency.
