"""Measure frozen ML processing and model hypothetical webpage acquisition work."""

import argparse
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import get_clock_info, perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from .evaluate_final import artifact_hashes, fitted_pipeline, read_test_features
from .evaluate_inspection import BUDGETS, budget_mask, indexed_rows, score_order
from .final_experiment import PHASE_DIR, ROOT, json_read, json_write, load_frozen, sha256, verify_inputs
from .inspection_cost_figures import write_figures
from .inspection_costs import ACQUISITION_MS, DIRECT, LEARNED, UNCERTAINTY, cost_tables
from .learned_benefit import phishing_probabilities, predict_benefit, selector_inputs, uncertainty
from .train_baselines import ROW_ID, THRESHOLD


REPETITIONS = 20
WARMUP_ROUNDS = 2
SINGLE_ROWS = 32
BENCHMARK_SEED = 2026
REPEAT_REVIEW_PCT = 25
SYSTEM_CASES = [(DIRECT, 100), *((system, budget) for system in (UNCERTAINTY, LEARNED) for budget in BUDGETS)]


@dataclass(frozen=True)
class InferenceInputs:
    url: pd.DataFrame
    full: pd.DataFrame
    stage1: object
    stage2: object
    selector: object


@dataclass(frozen=True)
class BatchResult:
    probabilities: np.ndarray
    predictions: np.ndarray
    inspected: np.ndarray
    seconds: dict[str, float]
    stage1_probabilities: np.ndarray | None = None
    order: np.ndarray | None = None


def infer_stage(model, features):
    probabilities = phishing_probabilities(model, features)
    return probabilities, (probabilities >= THRESHOLD).astype(np.int8)


def inspection_scores(system, features, probabilities, selector):
    stage1 = pd.Series(probabilities, index=features.index)
    if system == UNCERTAINTY:
        return uncertainty(stage1).to_numpy()
    if system == LEARNED:
        inputs = selector_inputs(features, stage1, list(features.columns))
        return predict_benefit(selector, inputs)["expected_benefit"].to_numpy()
    raise ValueError(f"Unknown selective system: {system}.")


def measure_batch(inputs, system, budget):
    n = len(inputs.full)
    if system == DIRECT:
        start = perf_counter()
        probability, prediction = infer_stage(inputs.stage2, inputs.full)
        elapsed = perf_counter() - start
        return BatchResult(probability, prediction, np.ones(n, dtype=bool), {"total": elapsed, "stage2": elapsed})

    start = perf_counter()
    p1, labels1 = infer_stage(inputs.stage1, inputs.url)
    stage1_end = perf_counter()
    if budget == 0:
        elapsed = stage1_end - start
        return BatchResult(p1, labels1, np.zeros(n, dtype=bool), {"total": elapsed, "stage1": elapsed}, p1)

    scores = inspection_scores(system, inputs.url, p1, inputs.selector)
    score_end = perf_counter()
    order = score_order(inputs.url.index, scores)
    inspected = budget_mask(order, budget)
    subset = inputs.full.iloc[np.flatnonzero(inspected)]
    selection_end = perf_counter()
    if subset.empty:
        timings = {"total": selection_end - start, "stage1": stage1_end - start,
                   "score": score_end - stage1_end, "rank_and_select": selection_end - score_end}
        return BatchResult(p1, labels1, inspected, timings, p1, order)
    p2, labels2 = infer_stage(inputs.stage2, subset)
    stage2_end = perf_counter()
    probability, prediction = p1.copy(), labels1.copy()
    probability[inspected], prediction[inspected] = p2, labels2
    done = perf_counter()
    timings = {
        "total": done - start, "stage1": stage1_end - start, "score": score_end - stage1_end,
        "rank_and_select": selection_end - score_end, "stage2": stage2_end - selection_end,
        "combine": done - stage2_end,
    }
    return BatchResult(probability, prediction, inspected, timings, p1, order)


def read_frozen_reference(phase_dir, split, condition, ids):
    final = phase_dir / "final"
    prediction_dir = final / "predictions"
    prefix = f"{split}_{condition}"
    stages = indexed_rows(pd.read_csv(prediction_dir / f"{prefix}_stages.csv.gz", float_precision="round_trip",
                                     usecols=[ROW_ID, "stage1_prob", "stage1_pred", "stage2_prob", "stage2_pred"]),
                          "frozen stage predictions")
    ranks = indexed_rows(pd.read_csv(prediction_dir / f"{prefix}_ranks.csv.gz", usecols=[
        ROW_ID, "uncertainty_rank", "learned_benefit_rank", "learned_expected_benefit", "stage1_uncertainty",
    ], float_precision="round_trip"), "frozen ranks")
    if not stages.index.equals(ids) or not ranks.index.equals(ids):
        raise ValueError("Phase 5 Stage 1, Stage 2 or rankings differ from the frozen test IDs.")
    mixed = pd.read_csv(prediction_dir / f"{prefix}_mixed.csv.gz", float_precision="round_trip")
    mixed = mixed.loc[mixed["policy"].isin([UNCERTAINTY, LEARNED])]
    runs = pd.read_csv(final / "test_policy_runs.csv", float_precision="round_trip")
    runs = runs.loc[(runs["split"] == split) & (runs["condition"] == condition) & runs["seed"].isna()]
    runs = runs.set_index(["policy", "budget_pct"], verify_integrity=True)
    baselines = pd.read_csv(final / "test_baseline_metrics.csv", float_precision="round_trip")
    direct = baselines.loc[(baselines["split"] == split) & (baselines["condition"] == condition)
                           & (baselines["features"] == "full")].iloc[0]
    if direct["n_test"] != len(ids):
        raise ValueError("Phase 5 direct baseline differs from the frozen test row count.")
    outputs = {}
    metrics = []
    for system, budget in SYSTEM_CASES:
        if system == DIRECT:
            n_inspected, metric = len(ids), direct
            outputs[system, budget] = BatchResult(
                stages["stage2_prob"].to_numpy(), stages["stage2_pred"].to_numpy(), np.ones(len(ids), dtype=bool), {},
            )
        else:
            order = np.argsort(ranks[f"{system}_rank"].to_numpy())
            if not np.array_equal(ranks[f"{system}_rank"].to_numpy()[order], np.arange(1, len(ids) + 1)):
                raise ValueError(f"Invalid frozen ranks for {system}.")
            metric = runs.loc[system, budget]
            n_inspected = len(ids) * budget // 100
            saved = indexed_rows(mixed[(mixed["policy"] == system) & (mixed["budget_pct"] == budget)],
                                 f"Phase 5 {system} {budget}%")
            mask = budget_mask(order, budget)
            if (not saved.index.equals(ids) or metric["n_inspected"] != n_inspected
                    or not np.array_equal(mask, saved["inspected"])):
                raise ValueError(f"{system} {budget}% differs from the frozen budget or selected rows.")
            outputs[system, budget] = BatchResult(
                saved["prob_phishing"].to_numpy(), saved["prediction"].to_numpy(), mask, {},
                stages["stage1_prob"].to_numpy(), order if budget else None,
            )
        metrics.append({"system": system, "budget_pct": budget, "n_urls": len(ids), "n_inspected": n_inspected,
                        "classification_errors": int(metric["errors"]), "accuracy": float(metric["accuracy"])})
    return outputs, pd.DataFrame(metrics), stages, ranks


def verify_batch(actual, expected, system, budget):
    for field in ("probabilities", "predictions", "inspected", "stage1_probabilities", "order"):
        first, second = getattr(actual, field), getattr(expected, field)
        if not np.array_equal(first, second):
            raise ValueError(f"{system} {budget}%: {field} differs from frozen Phase 5.")


def batch_measurements(inputs, outputs, repetitions):
    rng = np.random.default_rng(BENCHMARK_SEED)
    rows = []
    for round_idx in range(WARMUP_ROUNDS + repetitions):
        for idx in rng.permutation(len(SYSTEM_CASES)):
            system, budget = SYSTEM_CASES[idx]
            measured = measure_batch(inputs, system, budget)
            expected = outputs[system, budget]
            verify_batch(measured, expected, system, budget)
            if round_idx >= WARMUP_ROUNDS:
                rows.extend({
                    "mode": "batch", "system": system, "budget_pct": budget, "component": component,
                    "repetition": round_idx - WARMUP_ROUNDS + 1, ROW_ID: None, "seconds": elapsed,
                    "urls_per_measurement": int(expected.inspected.sum()) if component == "stage2" else len(inputs.url),
                } for component, elapsed in measured.seconds.items())
    return rows


def single_measurements(inputs, stages, ranks, repetitions, sample_rows):
    rng = np.random.default_rng(BENCHMARK_SEED)
    positions = np.sort(rng.choice(len(inputs.url), size=sample_rows, replace=False))
    records = []
    tasks = []
    for pos in positions:
        url = inputs.url.iloc[[pos]]
        full = inputs.full.iloc[[pos]]
        row = stages.iloc[pos]
        rank = ranks.iloc[pos]
        prior_p = np.array([row["stage1_prob"]])
        tasks.append((url.index[0], [
            ("stage1", "stage1", (inputs.stage1, url), (row["stage1_prob"], row["stage1_pred"])),
            ("stage2", "stage2", (inputs.stage2, full), (row["stage2_prob"], row["stage2_pred"])),
            (UNCERTAINTY, "score", (UNCERTAINTY, url, prior_p, inputs.selector), rank["stage1_uncertainty"]),
            (LEARNED, "score", (LEARNED, url, prior_p, inputs.selector), rank["learned_expected_benefit"]),
        ]))
    for repeat in range(WARMUP_ROUNDS + repetitions):
        for row_id, actions in tasks:
            for idx in rng.permutation(len(actions)):
                system, component, args, expected = actions[idx]
                operation = inspection_scores if component == "score" else infer_stage
                start = perf_counter()
                observed = operation(*args)
                elapsed = perf_counter() - start
                if component == "score":
                    matches = np.isclose(observed[0], expected, rtol=0, atol=1e-14)
                else:
                    matches = (observed[0][0], observed[1][0]) == expected
                if not matches:
                    raise ValueError(f"Single-row {system} output differs from Phase 5 at row_id {row_id}.")
                if repeat >= WARMUP_ROUNDS:
                    records.append({"mode": "single_row", "system": system, "budget_pct": None,
                                    "component": component, "repetition": repeat - WARMUP_ROUNDS + 1,
                                    ROW_ID: row_id, "seconds": elapsed, "urls_per_measurement": 1})
    return records, inputs.url.index[positions].tolist()


def summarize_measurements(measurements):
    keys = ["mode", "system", "budget_pct", "component", "urls_per_measurement"]
    seconds = measurements.groupby(keys, dropna=False, sort=False)["seconds"]
    stats = seconds.agg(n_measurements="size", mean_seconds="mean", median_seconds="median", std_seconds="std")
    for pct in (5, 95, 99):
        stats[f"p{pct}_seconds"] = seconds.quantile(pct / 100)
    stats = stats.reset_index()
    stats["urls_per_second_at_median"] = stats["urls_per_measurement"] / stats["median_seconds"]
    return stats


def cpu_name():
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def publish_directory(phase_dir, output, writer):
    if output.exists():
        raise FileExistsError(f"Benchmark results already exist at {output}.")
    with TemporaryDirectory(dir=phase_dir, prefix=".timing-") as temporary:
        staging = Path(temporary) / "benchmark"
        staging.mkdir()
        writer(staging)
        staging.rename(output)


def protected_phase5(phase_dir):
    final = phase_dir / "final"
    return {
        **{f"final/{name}": digest for name, digest in artifact_hashes(final).items()},
        **{file.name: sha256(file) for file in phase_dir.iterdir() if file.is_file()},
    }


def repeatability(initial, repeated):
    keys = ["mode", "system", "budget_pct", "component", "urls_per_measurement"]
    columns = [*keys, "median_seconds"]
    compare = initial[columns].merge(repeated[columns], on=keys, validate="one_to_one", suffixes=("_first", "_repeat"))
    if len(compare) != len(initial) or len(compare) != len(repeated):
        raise ValueError("Benchmark results contain different measurements.")
    compare["median_change_pct"] = 100 * (compare["median_seconds_repeat"] / compare["median_seconds_first"] - 1)
    compare["within_25_pct_review_band"] = compare["median_change_pct"].abs().le(REPEAT_REVIEW_PCT)
    return compare


def write_methodology(path, env):
    path.write_text(f"""# Phase 5B · Model processing time and hypothetical webpage acquisition

The benchmark uses the original-feature domain-disjoint test partition and the frozen Phase 5 pipelines. It compares direct full-feature inference with the uncertainty and weighted learned-benefit cascades. Classifier outputs and inspection rankings were verified against the frozen predictions on each timed batch. Error counts and accuracies come from Phase 5.

## Measured model processing

- Model loading, CSV reads, integrity checks, correctness comparisons, and file writes occur outside the timer. All feature vectors are already in memory. The batch contains {env['batch_size']:,} URLs.
- Measure elapsed wall time with `time.perf_counter()`. Warm up each configuration for {env['warmup_rounds']} rounds, then run {env['repetitions']} rounds in a reproducible, interleaved order. Inference uses one joblib worker with BLAS and OpenMP thread limits of one. `timing_environment.json` records the CPU and library versions. Batch throughput is URLs processed divided by median elapsed time.
- The direct path runs only the full-feature random forest. Selective timing includes Stage 1 for all rows, scoring, ranking and preparing the selected inputs, Stage 2 inference for those selected rows, and combining predictions. At 0%, the cascade times Stage 1 only. At 100%, it still incurs the Stage 1, scoring, ranking and combination work.
- The single-row benchmark samples {len(env['single_row_ids'])} fixed test URLs. It reports Stage 1, Stage 2, and selector calls separately over {env['repetitions']} passes. The selector is given the frozen Stage 1 probability for the same row. This measures individual calls; the frozen percentile ranking needs a whole batch. Single-row input slices are prepared outside the timer.
- Sample standard deviations and empirical percentiles describe observed timing variation. `inference_measurements.csv` holds the individual observations. A repeat uses the same sample and settings. The 25% median-change review band flags timing drift and is descriptive.

## Hypothetical acquisition work

Estimated cumulative serial work equals the measured median of the complete ML batch path plus the number of inspected URLs times one assumed cost per page. Costs are {', '.join(map(str, ACQUISITION_MS))} milliseconds. The measured path already includes all Stage 2 inference it performs. Work saved and equivalent sequential throughput use the same acquisition assumption for the direct and selective paths. Live latency also depends on concurrency, pipelining, page size, cache behavior, and retrieval failures.

For a cascade that avoids inspections, the signed crossover is its extra ML seconds relative to direct full inference divided by the number of avoided pages. The nonnegative break-even is zero when the cascade already uses less ML time. At 100%, acquisition work is equal and a slower cascade has no break-even. Median timing is hardware- and workload-dependent, so these are modeled estimates of the crossover.

## Optional HTML timing

The repository has no suitable local HTML corpus or compatible webpage extraction implementation. This analysis uses no network retrieval and makes no measurement of acquisition or parsing latency.
""", encoding="utf-8")


def benchmark(root=ROOT, phase_dir=PHASE_DIR, repetitions=REPETITIONS, sample_rows=SINGLE_ROWS, repeat=False):
    parent = phase_dir / "time_analysis"
    prior = json_read(parent / "timing_environment.json") if repeat else None
    output = parent / "reproduction" if repeat else parent
    if output.exists():
        raise FileExistsError(f"Benchmark results already exist at {output}.")
    if repetitions < REPETITIONS or sample_rows < 1:
        raise ValueError(f"Use at least {REPETITIONS} repetitions and a nonempty single-row sample.")
    if prior and (repetitions != prior["repetitions"] or sample_rows != len(prior["single_row_ids"])):
        raise ValueError("The independent repeat must use the original repetitions and single-row sample size.")

    print("Verifying Phase 5 artifacts and preloading the frozen test inputs", flush=True)
    manifest, seal = load_frozen(root, phase_dir)
    before = protected_phase5(phase_dir)
    report = json_read(phase_dir / "final" / "reproducibility_report.json")
    if report["manifest_sha256"] != seal or any(before.get(f"final/{name}") != digest
                                                for name, digest in report["output_sha256"].items()):
        raise ValueError("A frozen Phase 5 output differs from its recorded checksum.")
    split, condition = manifest["primary"]["split"], manifest["primary"]["condition"]
    data, _, frozen_ids = read_test_features(root, phase_dir, manifest)
    ids = frozen_ids[split]
    features, models = manifest["features"][condition], manifest["models"][split][condition]
    inputs = InferenceInputs(data.loc[ids, features["url"]], data.loc[ids, features["full"]],
                             *(fitted_pipeline(root, models[name]) for name in ("stage1", "stage2", LEARNED)))
    expected, systems, stages, ranks = read_frozen_reference(phase_dir, split, condition, ids)
    print(f"Timing {len(SYSTEM_CASES)} batch configurations for {repetitions} rounds on {len(ids):,} URLs", flush=True)
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        batch = batch_measurements(inputs, expected, repetitions)
        print(f"Timing single-row components on a fixed sample of {sample_rows} URLs", flush=True)
        singles, sample_ids = single_measurements(inputs, stages, ranks, repetitions, sample_rows)

    measurements = pd.DataFrame([*batch, *singles]).astype({"budget_pct": "Int64", ROW_ID: "Int64"})
    summary = summarize_measurements(measurements)
    totals = summary.loc[(summary["mode"] == "batch") & (summary["component"] == "total"),
                         ["system", "budget_pct", "median_seconds"]]
    systems = systems.merge(totals.rename(columns={"median_seconds": "measured_ml_seconds_median"}),
                            on=["system", "budget_pct"], validate="one_to_one")
    costs, crossover = cost_tables(systems)
    clock = get_clock_info("perf_counter")
    env = {"phase5_manifest_sha256": seal, "frozen_split": split, "feature_condition": condition,
           "primary_budget_pct": manifest["primary"]["budget_pct"], "batch_size": len(ids),
           "cpu": cpu_name(), "logical_cpu_count": os.cpu_count(), "platform": platform.platform(),
           "hardware_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "python_version": sys.version, "library_versions": manifest["versions"],
           "scikit_learn_version": manifest["versions"]["scikit-learn"],
           "joblib_backend": "sequential", "joblib_inference_workers": 1, "native_thread_limit": 1,
           "thread_pools_during_timing": pools, "clock": clock.implementation, "clock_resolution_seconds": clock.resolution,
           "warmup_rounds": WARMUP_ROUNDS, "repetitions": repetitions, "timing_order_seed": BENCHMARK_SEED,
           "single_row_ids": sample_ids, "prior_phase5_and_frozen_inputs_verified": True}
    if prior and any(env[field] != prior[field] for field in (
        "phase5_manifest_sha256", "cpu", "logical_cpu_count", "platform", "single_row_ids", "batch_size",
        "native_thread_limit", "joblib_backend", "library_versions",
    )):
        raise ValueError("Repeat settings differ from those recorded for the first benchmark.")
    verify_inputs(root, phase_dir, manifest)
    if protected_phase5(phase_dir) != before:
        raise ValueError("A prior Phase 5 artifact changed during benchmarking.")

    def write(staging):
        summary.to_csv(staging / "inference_benchmark.csv", index=False)
        measurements.to_csv(staging / "inference_measurements.csv", index=False)
        costs.to_csv(staging / "cost_sensitivity.csv", index=False)
        crossover.to_csv(staging / "break_even_analysis.csv", index=False)
        json_write(staging / "timing_environment.json", env)
        write_methodology(staging / "timing_methodology.md", env)
        if prior:
            original = pd.read_csv(parent / "inference_benchmark.csv")
            repeatability(original, summary).to_csv(staging / "timing_repeatability.csv", index=False)
        figures = staging / "figures"
        figures.mkdir()
        write_figures(figures, summary, costs, env["primary_budget_pct"])

    publish_directory(phase_dir, output, write)
    primary = summary.loc[(summary["mode"] == "batch") & (summary["component"] == "total")
                          & ((summary["system"] == DIRECT) | (summary["budget_pct"] == env["primary_budget_pct"]))]
    print(primary[["system", "budget_pct", "median_seconds", "urls_per_second_at_median"]].to_string(index=False))
    print(f"Saved benchmark and hypothetical cost analysis to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Measure again in a separate reproduction directory.")
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--sample-rows", type=int, default=SINGLE_ROWS)
    args = parser.parse_args()
    try:
        benchmark(repetitions=args.repetitions, sample_rows=args.sample_rows, repeat=args.repeat)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Phase 5B benchmark failed: {error}") from error
