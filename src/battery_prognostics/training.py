"""Mask-aware training and prediction loops.

When a split contains right-censored cells (rul_mask == 0), those samples
contribute ONLY to the capacity-retention loss and never to the RUL loss.
If the entire validation split has zero observed EOL crossings (e.g., B0007
under the 1.40 Ah threshold), validation early stopping uses capacity-retention
MSE only.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import CFG, DEVICE


def masked_multitask_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    rul_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute capacity-retention MSE, masked RUL MSE, and combined loss."""
    loss_cap = torch.mean((output[:, 0] - target[:, 0]) ** 2)
    valid = rul_mask > 0.5
    if torch.any(valid):
        # Replace NaN targets in invalid rows before subtraction
        safe_rul = torch.where(valid, target[:, 1], torch.zeros_like(target[:, 1]))
        loss_rul = torch.mean((output[valid, 1] - safe_rul[valid]) ** 2)
        total = 0.5 * loss_cap + 0.5 * loss_rul
    else:
        loss_rul = torch.tensor(float("nan"), device=output.device)
        total = loss_cap
    return total, loss_cap, loss_rul


def train_one_model(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int | None = None,
    patience: int | None = None,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    n_epochs = CFG.epochs if epochs is None else epochs
    n_patience = CFG.patience if patience is None else patience

    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.learning_rate, weight_decay=CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=max(5, n_patience // 2))

    best_val_loss = np.inf
    best_state = None
    patience_counter = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    for _ in range(1, n_epochs + 1):
        model.train()
        tr_losses = []
        for X_b, y_b, m_b in train_loader:
            X_b, y_b, m_b = X_b.to(DEVICE), y_b.to(DEVICE), m_b.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            out = model(X_b)
            loss, _, _ = masked_multitask_loss(out, y_b, m_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip_norm)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        va_losses = []
        with torch.no_grad():
            for X_b, y_b, m_b in val_loader:
                X_b, y_b, m_b = X_b.to(DEVICE), y_b.to(DEVICE), m_b.to(DEVICE)
                out = model(X_b)
                loss, _, _ = masked_multitask_loss(out, y_b, m_b)
                va_losses.append(float(loss.item()))

        tr_loss = float(np.mean(tr_losses))
        va_loss = float(np.mean(va_losses))
        scheduler.step(va_loss)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= n_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def predict_model(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        return model(Xt).detach().cpu().numpy()
