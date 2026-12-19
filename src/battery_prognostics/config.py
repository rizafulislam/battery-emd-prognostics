"""Central configuration for the battery-wise holdout prognostics benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")

    # Strict battery-wise holdout split (no cycle shuffling across cells)
    train_files: Tuple[str, ...] = ("B0005.mat", "B0006.mat")
    val_file: str = "B0007.mat"
    test_file: str = "B0018.mat"

    n_points: int = 256
    n_imfs_for_model: int = 3

    v_high: float = 4.0
    v_low: float = 3.5

    # Primary EOL threshold documented in NASA PCoE README.txt:
    # 30% fade from 2.0 Ah rated capacity -> 1.40 Ah.
    # Alternative sensitivity mode: "relative_70pct" (0.70 * C_initial).
    eol_mode: str = "rated_1p4ah"
    eol_rated_ah: float = 1.40
    failure_threshold_ratio: float = 0.70

    epochs: int = 80
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 20
    grad_clip_norm: float = 1.0

    # Multi-seed protocol
    seeds: Tuple[int, ...] = (42, 100, 2026)

    noise_decomp_trials: int = 25
    random_state: int = 42
    show_figures_at_end: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    decomposition: str  # "NONE", "EMD", "EEMD", "CEEMDAN", or "SUMMARY_RIDGE"
    architecture: str   # "ridge", "cnn", "cnn_lstm"


CFG = Config()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
