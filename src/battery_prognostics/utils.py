"""Small shared utilities."""

from __future__ import annotations

import random
import re

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # benchmark=True improves CUDA speed for fixed input sizes.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def sanitize_filename(text: str) -> str:
    """Convert model names such as 'EMD + CNN + LSTM' into safe file names."""

    text = text.replace("+", "plus")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_")
