"""NASA battery `.mat` loading utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .signal_processing import (
    equal_voltage_drop_time,
    resample_by_time,
    to_1d_float,
    to_string,
)


def get_field(obj, field_name: str, default=None):
    """Access MATLAB struct fields loaded by scipy."""

    if hasattr(obj, field_name):
        return getattr(obj, field_name)
    if isinstance(obj, dict) and field_name in obj:
        return obj[field_name]
    return default


def load_nasa_mat_file(mat_path) -> pd.DataFrame:
    """Load one NASA battery `.mat` file and keep only discharge cycles."""

    mat_path = Path(mat_path)
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)

    if mat_path.stem in mat:
        battery = mat[mat_path.stem]
    else:
        possible_keys = [key for key in mat.keys() if not key.startswith("__")]
        battery = mat[possible_keys[0]]

    cycles = get_field(battery, "cycle")
    if not isinstance(cycles, np.ndarray):
        cycles = np.array([cycles])

    rows = []
    discharge_cycle_no = 0

    for cyc in cycles:
        cycle_type = to_string(get_field(cyc, "type", "")).lower()
        if cycle_type != "discharge":
            continue

        data = get_field(cyc, "data")
        voltage = get_field(data, "Voltage_measured")
        current = get_field(data, "Current_measured")
        temperature = get_field(data, "Temperature_measured")
        time = get_field(data, "Time")
        capacity = get_field(data, "Capacity")

        if any(v is None for v in [voltage, current, temperature, time, capacity]):
            continue

        voltage = to_1d_float(voltage)
        current = to_1d_float(current)
        temperature = to_1d_float(temperature)
        time = to_1d_float(time)

        if len(voltage) < 10:
            continue

        capacity = float(np.asarray(capacity).ravel()[0])
        voltage_resampled = resample_by_time(voltage, time)
        current_resampled = resample_by_time(current, time)
        temp_resampled = resample_by_time(temperature, time)

        duration = float(time[-1] - time[0])
        health_factor = equal_voltage_drop_time(time, voltage)
        if np.isnan(health_factor):
            health_factor = duration

        discharge_cycle_no += 1
        rows.append(
            {
                "battery": mat_path.stem,
                "cycle": discharge_cycle_no,
                "capacity_ah": capacity,
                "voltage": voltage_resampled,
                "current": current_resampled,
                "temperature": temp_resampled,
                "duration": duration,
                "health_factor": health_factor,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No discharge cycles found in {mat_path}")

    return df
