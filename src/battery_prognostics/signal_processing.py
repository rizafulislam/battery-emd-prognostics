"""Signal processing helpers for battery voltage/current/temperature curves."""

from __future__ import annotations

import numpy as np

from .config import CFG


def to_string(x) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.ndarray):
        if x.size == 1:
            return str(x.item())
        return "".join(x.astype(str).ravel())
    return str(x)


def to_1d_float(x) -> np.ndarray:
    """Convert MATLAB/scipy values into a flat float array."""

    return np.asarray(x, dtype=float).ravel()


def resample_by_time(values, time, n_points: int = CFG.n_points) -> np.ndarray:
    """Interpolate a measured signal onto a fixed 0-1 normalized time grid."""

    values = to_1d_float(values)
    time = to_1d_float(time)

    order = np.argsort(time)
    time = time[order]
    values = values[order]

    time = time - time[0]

    if len(time) < 2 or time[-1] <= 0:
        old_x = np.linspace(0, 1, len(values))
    else:
        old_x = time / time[-1]

    unique_x, unique_idx = np.unique(old_x, return_index=True)
    unique_values = values[unique_idx]

    if len(unique_x) < 2:
        return np.full(n_points, unique_values[0], dtype=float)

    new_x = np.linspace(0, 1, n_points)
    return np.interp(new_x, unique_x, unique_values)


def first_downward_crossing_time(time, voltage, level: float) -> float:
    """Find the first time voltage crosses downward through a voltage level."""

    time = to_1d_float(time)
    voltage = to_1d_float(voltage)

    order = np.argsort(time)
    time = time[order]
    voltage = voltage[order]

    indices = np.where(voltage <= level)[0]
    if len(indices) == 0:
        return np.nan

    i = indices[0]
    if i == 0:
        return float(time[0])

    v1, v2 = voltage[i - 1], voltage[i]
    t1, t2 = time[i - 1], time[i]

    if abs(v2 - v1) < 1e-12:
        return float(t2)

    crossing_time = t1 + (level - v1) * (t2 - t1) / (v2 - v1)
    return float(crossing_time)


def equal_voltage_drop_time(
    time,
    voltage,
    v_high: float = CFG.v_high,
    v_low: float = CFG.v_low,
) -> float:
    """Health factor: time spent between two voltage levels during discharge."""

    t_high = first_downward_crossing_time(time, voltage, v_high)
    t_low = first_downward_crossing_time(time, voltage, v_low)

    if np.isnan(t_high) or np.isnan(t_low):
        return np.nan

    value = t_low - t_high
    return float(value) if value > 0 else np.nan
