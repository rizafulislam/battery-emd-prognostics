"""Mask-aware regression and single-class-safe classification metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def regression_metric_row(
    method: str,
    target: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    note: str = "",
) -> Dict[str, float | int | str]:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(valid.sum())
    if n == 0:
        return {
            "Method": method, "Target": target, "n_valid": 0,
            "MAE": np.nan, "MSE": np.nan, "RMSE": np.nan, "R2": np.nan,
            "Note": note or "No valid uncensored targets",
        }
    yt, yp = y_true[valid], y_pred[valid]
    mse = mean_squared_error(yt, yp)
    return {
        "Method": method,
        "Target": target,
        "n_valid": n,
        "MAE": float(mean_absolute_error(yt, yp)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(yt, yp)) if n >= 2 and np.std(yt) > 0 else np.nan,
        "Note": note,
    }


def classification_metric_row(
    method: str,
    y_true: np.ndarray,
    y_pred_label: np.ndarray,
    y_score: np.ndarray,
) -> Dict[str, float | int | str]:
    unique_cls = np.unique(y_true)
    if len(unique_cls) < 2:
        return {
            "Method": method,
            "n_classes_present": int(len(unique_cls)),
            "Accuracy": float(accuracy_score(y_true, y_pred_label)),
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": np.nan,
            "AUC_ROC": np.nan,
            "Note": "Single class present in test cell; precision/recall/F1/AUC undefined",
        }
    return {
        "Method": method,
        "n_classes_present": int(len(unique_cls)),
        "Accuracy": float(accuracy_score(y_true, y_pred_label)),
        "Precision": float(precision_score(y_true, y_pred_label, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred_label, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred_label, zero_division=0)),
        "AUC_ROC": float(roc_auc_score(y_true, y_score)),
        "Note": "Current threshold status (cap <= thr), distinct from irreversible first-crossing event",
    }


def evaluate_predictions(
    method_name: str,
    test_df: pd.DataFrame,
    pred_cap_ratio: np.ndarray,
    pred_rul_norm: np.ndarray | None,
    rul_scale: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred_cap_ratio = np.clip(np.asarray(pred_cap_ratio, dtype=float), 0.0, 1.2)
    true_cap_ratio = test_df["capacity_retention_ratio"].values.astype(float)
    true_cap_ah = test_df["capacity_ah"].values.astype(float)
    init_cap_ah = test_df["initial_capacity"].values.astype(float)
    pred_cap_ah = pred_cap_ratio * init_cap_ah
    thr_ah = float(test_df["failure_threshold"].iloc[0])

    true_rul = test_df["rul_cycles"].values.astype(float)
    rul_valid = test_df["rul_valid"].values.astype(bool)
    is_post_eol = test_df["is_post_eol"].values.astype(bool)
    pre_crossing = rul_valid & (~is_post_eol)

    if pred_rul_norm is not None:
        pred_rul_cycles = np.clip(np.asarray(pred_rul_norm, dtype=float), 0.0, 1.5) * rul_scale
    else:
        pred_rul_cycles = np.full(len(test_df), np.nan, dtype=float)

    pred_df = pd.DataFrame({
        "battery": test_df["battery"].values,
        "cycle": test_df["cycle"].values,
        "true_capacity_ah": true_cap_ah,
        "pred_capacity_ah": pred_cap_ah,
        "true_capacity_retention_pct": true_cap_ratio * 100.0,
        "pred_capacity_retention_pct": pred_cap_ratio * 100.0,
        "true_rul_cycles": true_rul,
        "pred_rul_cycles": pred_rul_cycles,
        "rul_valid": rul_valid,
        "is_post_eol": is_post_eol,
        "pre_crossing": pre_crossing,
    })

    reg_rows = [
        regression_metric_row(method_name, "Capacity_Retention_pct", true_cap_ratio * 100.0, pred_cap_ratio * 100.0),
        regression_metric_row(method_name, "Capacity_Ah", true_cap_ah, pred_cap_ah),
    ]
    if pred_rul_norm is not None and pre_crossing.any():
        reg_rows.append(
            regression_metric_row(
                method_name,
                "RUL_cycles_pre_crossing",
                true_rul[pre_crossing],
                pred_rul_cycles[pre_crossing],
                note="Primary RUL metric: cycles strictly before first crossing (excludes zero-target post-EOL cycles)",
            )
        )
    else:
        reg_rows.append(
            regression_metric_row(method_name, "RUL_cycles_pre_crossing", np.array([]), np.array([]))
        )

    if pred_rul_norm is not None and rul_valid.any():
        n_post = int((rul_valid & is_post_eol).sum())
        reg_rows.append(
            regression_metric_row(
                method_name,
                "RUL_cycles_all_uncensored_secondary",
                true_rul[rul_valid],
                pred_rul_cycles[rul_valid],
                note=f"Secondary metric: includes {n_post} zero-target cycles at or after first crossing",
            )
        )
    else:
        reg_rows.append(
            regression_metric_row(method_name, "RUL_cycles_all_uncensored_secondary", np.array([]), np.array([]))
        )

    true_state = test_df["health_state"].values.astype(int)
    pred_state = (pred_cap_ah <= thr_ah).astype(int)
    score = 1.0 - pred_cap_ratio
    cls_df = pd.DataFrame([classification_metric_row(method_name, true_state, pred_state, score)])
    return pred_df, pd.DataFrame(reg_rows), cls_df
