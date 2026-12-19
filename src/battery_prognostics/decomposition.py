"""EMD/EEMD/CEEMDAN signal decomposition utilities."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

import numpy as np

from .config import CFG

try:
    from PyEMD import CEEMDAN, EEMD, EMD
except ImportError as exc:  # pragma: no cover - dependency error path
    raise ImportError("PyEMD is required. Install it with: pip install EMD-signal") from exc


_DECOMP_CACHE: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}


def _signal_hash(signal: np.ndarray) -> str:
    signal = np.asarray(signal, dtype=np.float64).ravel()
    return hashlib.sha1(signal.tobytes()).hexdigest()


def make_decomposer(method: str):
    """Create the selected decomposition object."""

    method = method.upper()

    if method == "EMD":
        return EMD()

    if method == "EEMD":
        decomposer = EEMD(trials=CFG.noise_decomp_trials, noise_width=0.05)
        if hasattr(decomposer, "noise_seed"):
            decomposer.noise_seed(CFG.random_state)
        return decomposer

    if method == "CEEMDAN":
        decomposer = CEEMDAN(trials=CFG.noise_decomp_trials, epsilon=0.005)
        if hasattr(decomposer, "noise_seed"):
            decomposer.noise_seed(CFG.random_state)
        return decomposer

    raise ValueError(f"Unsupported decomposition method: {method}")


def decompose_signal(signal, method: str = "EMD") -> Tuple[np.ndarray, np.ndarray]:
    """Return all IMFs and final residual for a 1-D signal.

    The residual is calculated as:
        residual = original_signal - sum(all_IMFs)
    """

    method = method.upper()
    signal = np.asarray(signal, dtype=float).ravel()
    cache_key = (method, _signal_hash(signal))

    if cache_key in _DECOMP_CACHE:
        imfs, residual = _DECOMP_CACHE[cache_key]
        return imfs.copy(), residual.copy()

    decomposer = make_decomposer(method)

    if method == "EMD":
        imfs = decomposer.emd(signal)
    elif method == "EEMD":
        imfs = decomposer.eemd(signal)
    elif method == "CEEMDAN":
        imfs = decomposer.ceemdan(signal)
    else:
        raise ValueError(f"Unsupported decomposition method: {method}")

    if imfs is None or len(imfs) == 0:
        imfs = np.zeros((0, len(signal)), dtype=float)
    elif imfs.ndim == 1:
        imfs = imfs.reshape(1, -1)
    else:
        imfs = np.asarray(imfs, dtype=float)

    residual = signal - np.sum(imfs, axis=0) if imfs.shape[0] else signal.copy()
    _DECOMP_CACHE[cache_key] = (imfs.copy(), residual.copy())
    return imfs, residual


def decomposition_channels(
    signal,
    method: str = "EMD",
    n_imfs: int = CFG.n_imfs_for_model,
) -> List[np.ndarray]:
    """Create fixed-size model channels: IMF_1 ... IMF_n + selected residual.

    If fewer than n IMFs are produced, the missing IMF channels are zero-padded.
    The selected residual preserves the part of the signal not explained by only
    the selected model IMFs.
    """

    signal = np.asarray(signal, dtype=float).ravel()
    imfs, _ = decompose_signal(signal, method=method)

    channels: List[np.ndarray] = []
    selected_imfs: List[np.ndarray] = []

    for i in range(n_imfs):
        if i < imfs.shape[0]:
            imf = imfs[i]
        else:
            imf = np.zeros_like(signal)
        selected_imfs.append(imf)
        channels.append(imf)

    selected_sum = np.sum(selected_imfs, axis=0)
    selected_residual = signal - selected_sum
    channels.append(selected_residual)
    return channels


def choose_noise_decomposition_method() -> str:
    """Prefer CEEMDAN. Fall back to EEMD if CEEMDAN is unavailable."""

    try:
        _ = make_decomposer("CEEMDAN")
        return "CEEMDAN"
    except Exception:
        _ = make_decomposer("EEMD")
        return "EEMD"
