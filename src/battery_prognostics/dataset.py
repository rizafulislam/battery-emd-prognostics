"""PyTorch Dataset and DataLoader helpers with explicit RUL validity masks."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import CFG


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    rul_mask: np.ndarray,
    batch_size: int | None = None,
    shuffle: bool = False,
) -> DataLoader:
    bs = CFG.batch_size if batch_size is None else batch_size
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        torch.tensor(rul_mask.astype(np.float32), dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=bs, shuffle=shuffle)
