"""Regression tests for imports, censoring, threshold equality, masks, and train-only scaling."""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from battery_prognostics.evaluation import classification_metric_row, regression_metric_row
from battery_prognostics.features import standardize_splits
from battery_prognostics.targets import add_targets
from battery_prognostics.training import masked_multitask_loss

REQUIRED_NASA_FILES = ("B0005.mat", "B0006.mat", "B0007.mat", "B0018.mat")
NASA_URL = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"


def test_all_src_modules_importable():
    pkg_dir = ROOT / "src" / "battery_prognostics"
    py_files = sorted(p for p in pkg_dir.glob("*.py") if p.name != "__init__.py")
    assert py_files, "Expected package modules under src/battery_prognostics/"
    for path in py_files:
        mod = importlib.import_module(f"battery_prognostics.{path.stem}")
        assert mod is not None


def _make_df(caps):
    return pd.DataFrame({
        "battery": ["TEST"] * len(caps),
        "cycle": list(range(1, len(caps) + 1)),
        "capacity_ah": caps,
    })


def test_threshold_equality_and_first_crossing():
    df, fc, thr, cen = add_targets(_make_df([2.0, 1.5, 1.4, 1.35]), eol_mode="rated_1p4ah")
    assert thr == 1.4
    assert fc == 3
    assert cen is False
    assert df["rul_cycles"].tolist() == [2.0, 1.0, 0.0, 0.0]
    assert df["is_post_eol"].tolist() == [False, False, True, True]
    assert df["rul_valid"].all()


def test_right_censored_cell_has_no_fabricated_failure():
    df, fc, thr, cen = add_targets(_make_df([1.89, 1.65, 1.4005]), eol_mode="rated_1p4ah")
    assert fc is None
    assert cen is True
    assert df["rul_cycles"].isna().all()
    assert (~df["rul_valid"]).all()
    assert df["is_censored"].all()
    assert (~df["is_post_eol"]).all()


def test_empty_rul_mask_loss_and_metrics():
    out = torch.tensor([[0.9, 0.5], [0.8, 0.4]], dtype=torch.float32)
    tgt = torch.tensor([[1.0, float("nan")], [0.8, float("nan")]], dtype=torch.float32)
    mask = torch.tensor([0.0, 0.0], dtype=torch.float32)
    total, loss_cap, loss_rul = masked_multitask_loss(out, tgt, mask)
    assert torch.isfinite(total) and torch.isfinite(loss_cap)
    assert torch.isnan(loss_rul)
    assert torch.isclose(total, loss_cap)

    row = regression_metric_row("m", "RUL", np.array([]), np.array([]))
    assert row["n_valid"] == 0 and np.isnan(row["MAE"])

    cls = classification_metric_row("m", np.zeros(5, dtype=int), np.zeros(5, dtype=int), np.zeros(5))
    assert cls["n_classes_present"] == 1 and np.isnan(cls["F1"]) and np.isnan(cls["AUC_ROC"])


def test_standardize_splits_fits_training_only():
    X_tr = np.zeros((10, 4, 2), dtype=np.float32)
    X_tr[:, :, 0] = np.arange(10, dtype=np.float32)[:, None]
    X_va = np.full((5, 4, 2), 999.0, dtype=np.float32)
    X_te = np.full((5, 4, 2), -999.0, dtype=np.float32)
    tr_s, _, _, mean, _ = standardize_splits(X_tr, X_va, X_te)
    assert np.isclose(mean[0, 0, 0], 4.5, atol=1e-5)
    assert np.isclose(tr_s[:, :, 0].mean(), 0.0, atol=1e-5)


def test_end_to_end_smoke_both_eol_modes(tmp_path: Path):
    data_dir = Path(os.environ.get("BATTERY_DATA_DIR", str(ROOT / "data")))
    missing = [fn for fn in REQUIRED_NASA_FILES if not (data_dir / fn).exists()]
    if missing:
        pytest.skip(
            f"NASA PCoE raw .mat file(s) missing in {data_dir}: {', '.join(missing)}. "
            f"Download from {NASA_URL}, place {', '.join(REQUIRED_NASA_FILES)} into {ROOT / 'data'}, "
            "or set BATTERY_DATA_DIR to run the integration smoke test."
        )

    sys.path.insert(0, str(ROOT / "scripts"))
    from run_experiments import run_benchmark

    # Primary 1.40 Ah mode: 96 pre-crossing RUL cycles, 131 persistence-aligned cycles
    r1 = run_benchmark(smoke=True, eol_mode="rated_1p4ah", output_root=tmp_path, data_dir=data_dir)
    out1 = r1["out_dir"]
    assert (out1 / "regression_summary.csv").exists()
    assert (out1 / "persistence_aligned_summary.csv").exists()
    assert (out1 / "scalers.json").exists()
    reg1 = pd.read_csv(out1 / "regression_summary.csv")
    pre = reg1[reg1["Target"] == "RUL_cycles_pre_crossing"]["n_valid"].unique().tolist()
    all_u = reg1[reg1["Target"] == "RUL_cycles_all_uncensored_secondary"]["n_valid"].unique().tolist()
    assert pre == [96], f"Expected 96 pre-crossing RUL cycles, got {pre}"
    assert all_u == [132], f"Expected 132 total uncensored cycles, got {all_u}"
    pers = pd.read_csv(out1 / "persistence_aligned_summary.csv")
    assert (pers["n_valid"] == 131).all()

    # Alternative 0.70*C0 mode: isolated folder (does not overwrite rated_1p4ah), 0 valid test RUL
    r2 = run_benchmark(smoke=True, eol_mode="relative_70pct", output_root=tmp_path, data_dir=data_dir)
    out2 = r2["out_dir"]
    assert out1 != out2
    reg2 = pd.read_csv(out2 / "regression_summary.csv")
    assert (reg2[reg2["Target"] == "RUL_cycles_pre_crossing"]["n_valid"] == 0).all()
    assert (out1 / "regression_summary.csv").exists()
