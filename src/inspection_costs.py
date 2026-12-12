"""Compute hypothetical acquisition work from measured, complete ML paths."""

import numpy as np
import pandas as pd


DIRECT = "direct_full"
UNCERTAINTY = "uncertainty"
LEARNED = "learned_benefit"
ACQUISITION_MS = (10, 50, 100, 250, 500, 1000)


def cost_tables(systems, acquisition_ms=ACQUISITION_MS):
    """Compare each cascade to direct Stage 2 at a shared per-page acquisition cost."""
    direct = systems.loc[systems["system"].eq(DIRECT)]
    if len(direct) != 1:
        raise ValueError("Exactly one direct full-feature baseline is required.")
    direct = direct.iloc[0]
    n_urls = direct["n_urls"]
    if (n_urls <= 0 or direct["n_inspected"] != n_urls or not systems["n_urls"].eq(n_urls).all()
            or not systems["n_inspected"].between(0, n_urls).all()
            or not np.isfinite(systems["measured_ml_seconds_median"]).all()
            or not systems["measured_ml_seconds_median"].gt(0).all()):
        raise ValueError("Systems must process the same URLs using valid inspection counts and ML times.")
    costs = pd.DataFrame({"assumed_acquisition_ms_per_page": acquisition_ms})
    if costs.empty or not np.isfinite(costs).all().all() or (costs.iloc[:, 0] < 0).any():
        raise ValueError("Acquisition costs must be finite and nonnegative.")

    table = systems.merge(costs, how="cross")
    table["cost_type"] = "hypothetical"
    table["inspections_avoided"] = n_urls - table["n_inspected"]
    acquisition_seconds = table["assumed_acquisition_ms_per_page"] / 1000
    table["hypothetical_acquisition_work_seconds"] = table["n_inspected"] * acquisition_seconds
    table["estimated_total_serial_work_seconds"] = (
        table["measured_ml_seconds_median"] + table["hypothetical_acquisition_work_seconds"]
    )
    table["direct_full_estimated_work_seconds"] = direct["measured_ml_seconds_median"] + n_urls * acquisition_seconds
    table["estimated_work_saved_seconds"] = (
        table["direct_full_estimated_work_seconds"] - table["estimated_total_serial_work_seconds"]
    )
    table["estimated_work_reduction_pct"] = (
        100 * table["estimated_work_saved_seconds"] / table["direct_full_estimated_work_seconds"]
    )
    table["equivalent_sequential_urls_per_second"] = n_urls / table["estimated_total_serial_work_seconds"]

    break_even = systems.loc[systems["system"].ne(DIRECT)].copy()
    break_even["inspections_avoided"] = n_urls - break_even["n_inspected"]
    break_even["ml_overhead_vs_direct_seconds"] = (
        break_even["measured_ml_seconds_median"] - direct["measured_ml_seconds_median"]
    )
    available = break_even["inspections_avoided"].gt(0)
    overhead = break_even["ml_overhead_vs_direct_seconds"]
    crossover = 1000 * overhead / break_even["inspections_avoided"].where(available)
    break_even["signed_crossover_ms_per_page"] = crossover
    break_even["break_even_ms_per_page"] = crossover.clip(lower=0).where(available, np.where(overhead <= 0, 0, np.nan))
    break_even["status"] = np.select(
        [available & overhead.gt(0), available, overhead.gt(0), overhead.lt(0)],
        ["positive_crossover", "already_at_or_below_direct_at_zero_cost", "no_break_even_same_inspection_count",
         "lower_ml_work_at_all_costs_same_inspection_count"],
        default="equal_at_all_costs_same_inspection_count",
    )
    return table, break_even
