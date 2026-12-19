"""Target generation with explicit right-censoring handling.

Primary EOL definition (NASA PCoE README.txt): capacity <= 1.40 Ah
(30% fade from 2.0 Ah rated capacity). Alternative sensitivity definition:
capacity <= 0.70 * C_initial (first measured discharge capacity).

If a cell never crosses the EOL threshold within the recorded test, its
failure cycle is marked None, is_censored is True, exact RUL is NaN, and
rul_valid is False. Post-crossing cycles (cycle >= failure_cycle) are
flagged with is_post_eol = True and rul_cycles = 0.0.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def compute_threshold(
    initial_capacity: float,
    eol_mode: str = "rated_1p4ah",
    eol_rated_ah: float = 1.40,
    failure_threshold_ratio: float = 0.70,
) -> float:
    if eol_mode == "rated_1p4ah":
        return float(eol_rated_ah)
    if eol_mode == "relative_70pct":
        return float(failure_threshold_ratio * initial_capacity)
    raise ValueError(f"Unsupported eol_mode: {eol_mode}")


def add_targets(
    df: pd.DataFrame,
    eol_mode: str = "rated_1p4ah",
    eol_rated_ah: float = 1.40,
    failure_threshold_ratio: float = 0.70,
) -> tuple[pd.DataFrame, Optional[int], float, bool]:
    """Attach capacity-retention and censoring-aware RUL targets.

    Returns
    -------
    df : DataFrame with columns capacity_retention_ratio, capacity_retention_pct,
         rul_cycles (NaN if censored), rul_valid (bool), is_censored (bool),
         is_post_eol (bool), health_state (0/1 if observed crossing, else 0).
    failure_cycle : int or None (None when right-censored).
    failure_threshold : float (Ah).
    is_censored : bool (True when cell never reached failure_threshold).
    """
    df = df.copy().reset_index(drop=True)
    capacities = df["capacity_ah"].values.astype(float)
    cycles = df["cycle"].values.astype(int)

    initial_capacity = float(capacities[0])
    failure_threshold = compute_threshold(
        initial_capacity,
        eol_mode=eol_mode,
        eol_rated_ah=eol_rated_ah,
        failure_threshold_ratio=failure_threshold_ratio,
    )

    failed_indices = np.where(capacities <= failure_threshold)[0]
    if len(failed_indices) > 0:
        failure_cycle: Optional[int] = int(cycles[failed_indices[0]])
        is_censored = False
        rul_cycles = np.maximum(failure_cycle - cycles, 0).astype(float)
        rul_valid = np.ones(len(df), dtype=bool)
        is_post_eol = cycles >= failure_cycle
    else:
        failure_cycle = None
        is_censored = True
        rul_cycles = np.full(len(df), np.nan, dtype=float)
        rul_valid = np.zeros(len(df), dtype=bool)
        is_post_eol = np.zeros(len(df), dtype=bool)

    df["initial_capacity"] = initial_capacity
    df["failure_threshold"] = failure_threshold
    df["failure_cycle"] = failure_cycle if failure_cycle is not None else np.nan
    df["is_censored"] = is_censored
    df["censoring_cycle"] = int(cycles[-1])

    # Capacity retention relative to the cell's own initial discharge capacity
    df["capacity_retention_ratio"] = capacities / initial_capacity
    df["capacity_retention_pct"] = df["capacity_retention_ratio"] * 100.0

    # Censoring-aware RUL targets
    df["rul_cycles"] = rul_cycles
    df["rul_valid"] = rul_valid
    df["is_post_eol"] = is_post_eol

    # Health-state label: 1 = at or below EOL threshold, 0 = above threshold
    df["health_state"] = (capacities <= failure_threshold).astype(int)

    return df, failure_cycle, failure_threshold, is_censored
