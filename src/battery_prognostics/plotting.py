"""Plotting utilities. These functions return figures but do not save them."""

from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .decomposition import decompose_signal
from .utils import sanitize_filename


def plot_full_decomposition(
    signal,
    method: str = "EMD",
    title: str = "Full Signal Decomposition",
) -> plt.Figure:
    """Create Original Signal + all IMFs + final residual figure."""

    signal = np.asarray(signal, dtype=float).ravel()
    imfs, residual = decompose_signal(signal, method=method)
    x_axis = np.arange(len(signal))

    n_imfs = imfs.shape[0]
    n_rows = n_imfs + 2
    fig_height = max(6.0, 1.55 * n_rows)

    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(12, fig_height),
        sharex=True,
        constrained_layout=True,
    )

    if n_rows == 1:
        axes = [axes]

    axes[0].plot(x_axis, signal)
    axes[0].set_title(f"{title} - Original Signal")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)

    for i in range(n_imfs):
        axes[i + 1].plot(x_axis, imfs[i])
        axes[i + 1].set_title(f"IMF {i + 1}")
        axes[i + 1].set_ylabel("Amplitude")
        axes[i + 1].grid(True, alpha=0.3)

    axes[-1].plot(x_axis, residual)
    axes[-1].set_title("Final Residual")
    axes[-1].set_xlabel("Resampled time index")
    axes[-1].set_ylabel("Amplitude")
    axes[-1].grid(True, alpha=0.3)

    fig.suptitle(f"{method.upper()} decomposition", fontsize=14)
    return fig


def make_prediction_figures(
    method_name: str,
    prediction_df: pd.DataFrame,
    failure_threshold: float,
) -> Dict[str, plt.Figure]:
    """Create capacity and RUL prediction figures for one experiment."""

    figures: Dict[str, plt.Figure] = {}
    safe_name = sanitize_filename(method_name)

    fig_capacity, ax_capacity = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax_capacity.plot(prediction_df["cycle"], prediction_df["true_capacity_ah"], label="True capacity")
    ax_capacity.plot(prediction_df["cycle"], prediction_df["pred_capacity_ah"], label="Predicted capacity")
    ax_capacity.axhline(y=failure_threshold, linestyle="--", label="Failure threshold")
    ax_capacity.set_xlabel("Cycle")
    ax_capacity.set_ylabel("Capacity / Ah")
    ax_capacity.set_title(f"{method_name}: Capacity Prediction")
    ax_capacity.grid(True, alpha=0.3)
    ax_capacity.legend()
    figures[f"{safe_name}_capacity_prediction"] = fig_capacity

    fig_rul, ax_rul = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax_rul.plot(prediction_df["cycle"], prediction_df["true_rul_cycles"], label="True RUL")
    ax_rul.plot(prediction_df["cycle"], prediction_df["pred_rul_cycles"], label="Predicted RUL")
    ax_rul.set_xlabel("Cycle")
    ax_rul.set_ylabel("RUL / cycles")
    ax_rul.set_title(f"{method_name}: RUL Prediction")
    ax_rul.grid(True, alpha=0.3)
    ax_rul.legend()
    figures[f"{safe_name}_rul_prediction"] = fig_rul

    return figures


def make_training_curve(method_name: str, history: Dict[str, List[float]]) -> plt.Figure:
    """Create a training/validation loss curve."""

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.plot(history["train_loss"], label="Train loss")
    ax.plot(history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{method_name}: Training Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig
