"""Feature tensor and tabular summary-feature construction (no cycle_norm leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG


def build_summary_features(df: pd.DataFrame) -> np.ndarray:
    """Observable end-of-discharge summary features for the simple Ridge baseline.

    No EMD, no deep learning, no total-lifetime normalization.
    """
    rows = []
    for _, row in df.iterrows():
        v = np.asarray(row["voltage"], dtype=float)
        c = np.asarray(row["current"], dtype=float)
        t = np.asarray(row["temperature"], dtype=float)
        rows.append([
            float(row["duration"]),
            float(row["health_factor"]),
            float(v.mean()), float(v.std()), float(v.min()),
            float(c.mean()), float(c.std()),
            float(t.mean()), float(t.std()), float(t.max()),
        ])
    return np.asarray(rows, dtype=np.float32)


def build_feature_tensor(df: pd.DataFrame, decomposition: str = "NONE") -> np.ndarray:
    """Build sequence tensor (samples x time_points x channels).

    Base channels (observable at end of each discharge cycle; no end-of-life
    cycle_norm leakage):
        voltage, current, temperature, duration, health_factor

    If decomposition != "NONE", appends IMF_1..IMF_N + residual computed from
    that cycle's discharge voltage waveform only.
    """
    decomp_upper = decomposition.upper()
    decomp_fn = None
    if decomp_upper != "NONE":
        from .decomposition import decomposition_channels
        decomp_fn = decomposition_channels

    X = []
    for _, row in df.iterrows():
        voltage = np.asarray(row["voltage"], dtype=float)
        current = np.asarray(row["current"], dtype=float)
        temperature = np.asarray(row["temperature"], dtype=float)
        duration_ch = np.full_like(voltage, row["duration"], dtype=float)
        hf_ch = np.full_like(voltage, row["health_factor"], dtype=float)

        channels = [voltage, current, temperature, duration_ch, hf_ch]
        if decomp_fn is not None:
            channels.extend(decomp_fn(voltage, method=decomp_upper, n_imfs=CFG.n_imfs_for_model))
        X.append(np.stack(channels, axis=-1))

    return np.asarray(X, dtype=np.float32)


def standardize_splits(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean/std strictly on training batteries and apply to val and test."""
    axes = (0, 1) if X_train.ndim == 3 else (0,)
    mean = X_train.mean(axis=axes, keepdims=True)
    std = X_train.std(axis=axes, keepdims=True) + 1e-8
    return (
        (X_train - mean) / std,
        (X_val - mean) / std,
        (X_test - mean) / std,
        mean,
        std,
    )
