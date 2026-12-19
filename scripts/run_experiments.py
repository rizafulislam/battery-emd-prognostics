"""Run battery-wise holdout baseline, ablation, persistence reference, and EMD prognostics experiments.

Usage:
    python scripts/run_experiments.py --smoke --eol-mode rated_1p4ah
    python scripts/run_experiments.py --smoke --eol-mode relative_70pct
    python scripts/run_experiments.py --eol-mode rated_1p4ah
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import Ridge

from battery_prognostics.config import CFG, DEVICE
from battery_prognostics.data_loading import load_nasa_mat_file
from battery_prognostics.dataset import make_loader
from battery_prognostics.evaluation import evaluate_predictions, regression_metric_row
from battery_prognostics.features import (
    build_feature_tensor,
    build_summary_features,
    standardize_splits,
)
from battery_prognostics.models import MultiTaskBatteryModel
from battery_prognostics.targets import add_targets
from battery_prognostics.training import predict_model, train_one_model
from battery_prognostics.utils import set_seed


def _pkg_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "not-installed"


NASA_URL = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"


def load_splits(eol_mode: str = "rated_1p4ah", data_dir: Path | None = None):
    data_dir = Path(data_dir) if data_dir is not None else (ROOT / CFG.data_dir)
    required = list(CFG.train_files) + [CFG.val_file, CFG.test_file]
    missing = [fn for fn in required if not (data_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing NASA PCoE .mat file(s) in {data_dir}: {', '.join(missing)}. "
            f"Download from {NASA_URL} and extract {', '.join(required)} into {ROOT / CFG.data_dir} "
            "(or pass --data-dir)."
        )
    train_parts = []
    for fn in CFG.train_files:
        df = load_nasa_mat_file(data_dir / fn)
        df, fc, thr, cen = add_targets(df, eol_mode=eol_mode)
        print(f"TRAIN {Path(fn).stem}: N={len(df)}, thr={thr:.4f} Ah, fc={fc}, censored={cen}")
        train_parts.append(df)
    train_df = pd.concat(train_parts, ignore_index=True)

    val_df = load_nasa_mat_file(data_dir / CFG.val_file)
    val_df, vfc, vthr, vcen = add_targets(val_df, eol_mode=eol_mode)
    print(f"VAL   {Path(CFG.val_file).stem}: N={len(val_df)}, thr={vthr:.4f} Ah, fc={vfc}, censored={vcen}")

    test_df = load_nasa_mat_file(data_dir / CFG.test_file)
    test_df, tfc, tthr, tcen = add_targets(test_df, eol_mode=eol_mode)
    print(f"TEST  {Path(CFG.test_file).stem}: N={len(test_df)}, thr={tthr:.4f} Ah, fc={tfc}, censored={tcen}")
    return train_df, val_df, test_df


def run_benchmark(
    smoke: bool = False,
    eol_mode: str = "rated_1p4ah",
    output_root: Path | None = None,
    data_dir: Path | None = None,
) -> dict[str, Path]:
    print(f"Device: {DEVICE} | Mode: {'SMOKE' if smoke else 'FULL'} | EOL: {eol_mode}")
    train_df, val_df, test_df = load_splits(eol_mode=eol_mode, data_dir=data_dir)
    thr_ah = float(test_df["failure_threshold"].iloc[0])

    train_rul_valid = train_df["rul_valid"].values.astype(bool)
    rul_scale = float(train_df.loc[train_rul_valid, "rul_cycles"].max()) if train_rul_valid.any() else 1.0

    # --- Output folder isolation: never overwrite primary rated_1p4ah results ---
    base_out = output_root if output_root is not None else (ROOT / "outputs")
    run_tag = f"{eol_mode}_smoke" if smoke else eol_mode
    out_dir = base_out / run_tag
    pred_dir = out_dir / "predictions"
    ckpt_dir = out_dir / "checkpoints"
    if not smoke:
        pred_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    elif output_root is not None:
        pred_dir.mkdir(parents=True, exist_ok=True)

    # --- Persistence reference baseline (separate input regime: uses prior measured capacity) ---
    true_pct = test_df["capacity_retention_pct"].values.astype(float)
    persist_rows = [
        regression_metric_row(
            "Persistence (prev measured capacity)",
            "Capacity_Retention_pct_cycles_2_to_end",
            true_pct[1:],
            true_pct[:-1],
            note="Separate reference scenario: uses previous measured discharge capacity (unavailable in waveform-only inference)",
        )
    ]

    # --- Baseline: Ridge regression on observable end-of-discharge summary features ---
    Xs_tr = build_summary_features(train_df)
    Xs_va = build_summary_features(val_df)
    Xs_te = build_summary_features(test_df)
    Xs_tr, Xs_va, Xs_te, rs_mean, rs_std = standardize_splits(Xs_tr, Xs_va, Xs_te)

    ridge_cap = Ridge(alpha=1.0).fit(Xs_tr, train_df["capacity_retention_ratio"].values)
    pred_cap_ridge = ridge_cap.predict(Xs_te)
    if train_rul_valid.any():
        ridge_rul = Ridge(alpha=1.0).fit(
            Xs_tr[train_rul_valid],
            train_df.loc[train_rul_valid, "rul_cycles"].values / rul_scale,
        )
        pred_rul_ridge = ridge_rul.predict(Xs_te)
    else:
        pred_rul_ridge = None

    r_pred_df, r_reg, r_cls = evaluate_predictions("Ridge (summary features)", test_df, pred_cap_ridge, pred_rul_ridge, rul_scale)
    all_reg = [r_reg.assign(seed=0)]
    all_cls = [r_cls.assign(seed=0)]
    persist_rows.append(
        dict(
            regression_metric_row(
                "Ridge (summary features)",
                "Capacity_Retention_pct_cycles_2_to_end",
                true_pct[1:],
                r_pred_df["pred_capacity_retention_pct"].values[1:],
            ),
            seed=0,
        )
    )
    if pred_dir.exists():
        r_pred_df.to_csv(pred_dir / "ridge_summary_seed0.csv", index=False)

    # --- Deep models: Raw (no EMD) ablation vs. EMD ---
    configs = [
        ("Raw (No EMD) + CNN", "NONE", "cnn"),
        ("EMD + CNN", "EMD", "cnn"),
        ("Raw (No EMD) + CNN + LSTM", "NONE", "cnn_lstm"),
        ("EMD + CNN + LSTM", "EMD", "cnn_lstm"),
    ]
    if smoke:
        configs = [("Raw (No EMD) + CNN", "NONE", "cnn"), ("EMD + CNN", "EMD", "cnn")]
        seeds = (42,)
        epochs, patience = 1, 1
    else:
        seeds = CFG.seeds
        epochs, patience = CFG.epochs, CFG.patience

    tensors = {}
    scaler_stats = {
        "ridge_summary_mean": rs_mean.tolist(),
        "ridge_summary_std": rs_std.tolist(),
    }
    for _, decomp, _ in configs:
        if decomp not in tensors:
            X_tr = build_feature_tensor(train_df, decomp)
            X_va = build_feature_tensor(val_df, decomp)
            X_te = build_feature_tensor(test_df, decomp)
            s_tr, s_va, s_te, mean, std = standardize_splits(X_tr, X_va, X_te)
            tensors[decomp] = (s_tr, s_va, s_te, mean, std)
            scaler_stats[f"tensor_{decomp}_mean"] = mean.tolist()
            scaler_stats[f"tensor_{decomp}_std"] = std.tolist()

    y_tr = np.stack([
        train_df["capacity_retention_ratio"].values.astype(np.float32),
        np.where(train_rul_valid, train_df["rul_cycles"].values / rul_scale, 0.0).astype(np.float32),
    ], axis=1)
    y_va = np.stack([
        val_df["capacity_retention_ratio"].values.astype(np.float32),
        np.where(val_df["rul_valid"].values, val_df["rul_cycles"].values / rul_scale, 0.0).astype(np.float32),
    ], axis=1)
    m_tr = train_rul_valid.astype(np.float32)
    m_va = val_df["rul_valid"].values.astype(np.float32)

    best_preds_for_plot = {"Ridge (summary features)": pred_cap_ridge * test_df["initial_capacity"].values}
    for name, decomp, arch in configs:
        X_tr, X_va, X_te, _, _ = tensors[decomp]
        slug = name.lower().replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "")
        for seed in seeds:
            set_seed(seed)
            tr_loader = make_loader(X_tr, y_tr, m_tr, shuffle=True)
            va_loader = make_loader(X_va, y_va, m_va, shuffle=False)
            model = MultiTaskBatteryModel(input_channels=X_tr.shape[-1], architecture=arch)
            model, _ = train_one_model(model, tr_loader, va_loader, epochs=epochs, patience=patience)
            preds = predict_model(model, X_te)
            pred_df, reg_m, cls_m = evaluate_predictions(name, test_df, preds[:, 0], preds[:, 1], rul_scale)
            all_reg.append(reg_m.assign(seed=seed))
            all_cls.append(cls_m.assign(seed=seed))
            persist_rows.append(
                dict(
                    regression_metric_row(
                        name,
                        "Capacity_Retention_pct_cycles_2_to_end",
                        true_pct[1:],
                        pred_df["pred_capacity_retention_pct"].values[1:],
                    ),
                    seed=seed,
                )
            )
            if pred_dir.exists():
                pred_df.to_csv(pred_dir / f"{slug}_seed{seed}.csv", index=False)
            if ckpt_dir.exists():
                torch.save(model.state_dict(), ckpt_dir / f"{slug}_seed{seed}.pt")
            if seed == seeds[0]:
                best_preds_for_plot[name] = pred_df["pred_capacity_ah"].values

    reg_df = pd.concat(all_reg, ignore_index=True)
    cls_df = pd.concat(all_cls, ignore_index=True)
    persist_df = pd.DataFrame(persist_rows)
    if "seed" not in persist_df.columns:
        persist_df["seed"] = 0
    persist_df["seed"] = persist_df["seed"].fillna(0).astype(int)

    summary = (
        reg_df.groupby(["Method", "Target"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_valid=("n_valid", "first"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
        )
    )
    persist_summary = (
        persist_df.groupby(["Method", "Target"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_valid=("n_valid", "first"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
        )
    )

    print(f"\n=== BATTERY-WISE HOLDOUT SUMMARY (TEST: B0018, EOL={eol_mode}, thr={thr_ah:.4f} Ah) ===")
    print(summary.round(4).to_string(index=False))
    print("\n=== PERSISTENCE-ALIGNED CAPACITY RETENTION (CYCLES 2..132, n=131) ===")
    print(persist_summary.round(4).to_string(index=False))

    if smoke and output_root is None:
        print("\nSMOKE_TEST_OK")
        return {"out_dir": out_dir}

    out_dir.mkdir(parents=True, exist_ok=True)
    reg_df.to_csv(out_dir / "regression_by_seed.csv", index=False)
    summary.to_csv(out_dir / "regression_summary.csv", index=False)
    persist_df.to_csv(out_dir / "persistence_aligned_by_seed.csv", index=False)
    persist_summary.to_csv(out_dir / "persistence_aligned_summary.csv", index=False)
    cls_df.to_csv(out_dir / "classification_by_seed.csv", index=False)
    (out_dir / "scalers.json").write_text(json.dumps(scaler_stats, indent=2), encoding="utf-8")

    meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": _pkg_version("scipy"),
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "emd_signal": _pkg_version("EMD-signal"),
        "eol_mode": eol_mode,
        "failure_threshold_ah_test": thr_ah,
        "train_files": list(CFG.train_files),
        "val_file": CFG.val_file,
        "test_file": CFG.test_file,
        "val_rul_censored": bool(val_df["is_censored"].iloc[0]),
        "test_rul_censored": bool(test_df["is_censored"].iloc[0]),
        "test_pre_crossing_cycles": int((test_df["rul_valid"] & ~test_df["is_post_eol"]).sum()),
        "test_post_eol_cycles": int((test_df["rul_valid"] & test_df["is_post_eol"]).sum()),
        "rul_scale_train_only": rul_scale,
        "seeds": list(seeds),
        "epochs": epochs,
        "patience": patience,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if smoke:
        print("\nSMOKE_TEST_OK")
        return {"out_dir": out_dir}

    # Save mode-specific figure with dynamic threshold label
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    cycles = test_df["cycle"].values
    axes[0].plot(cycles, test_df["capacity_ah"].values, "k-", lw=2.0, label="Actual B0018")
    axes[0].axhline(thr_ah, color="crimson", ls=":", lw=1.3, label=f"EOL threshold ({thr_ah:.2f} Ah)")
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626"]
    for (mname, yhat), col in zip(best_preds_for_plot.items(), palette):
        axes[0].plot(cycles, yhat, color=col, lw=1.2, alpha=0.88, label=mname)
    axes[0].set_title(f"Unseen Test Cell B0018 Capacity (Seed {seeds[0]}, {eol_mode})")
    axes[0].set_xlabel("Discharge cycle index")
    axes[0].set_ylabel("Capacity (Ah)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8)

    cap_sum = summary[summary["Target"] == "Capacity_Retention_pct"].copy()
    x = np.arange(len(cap_sum))
    axes[1].bar(x, cap_sum["RMSE_mean"].values, yerr=cap_sum["RMSE_std"].fillna(0).values, capsize=4, color="#3b82f6", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cap_sum["Method"].values, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Capacity retention RMSE (% points)")
    axes[1].set_title(f"B0018 Holdout RMSE (mean ± std, {len(seeds)} seeds)")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    mode_fig = fig_dir / f"battery_holdout_comparison_{eol_mode}.png"
    fig.savefig(mode_fig, dpi=180)
    if eol_mode == "rated_1p4ah":
        fig.savefig(fig_dir / "battery_holdout_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved results to {out_dir} and figure to {mode_fig}")
    return {"out_dir": out_dir, "figure": mode_fig}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run a 1-epoch smoke check without overwriting outputs/<eol_mode>/")
    parser.add_argument("--eol-mode", choices=["rated_1p4ah", "relative_70pct"], default="rated_1p4ah")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing B0005.mat, B0006.mat, B0007.mat, B0018.mat")
    args = parser.parse_args()
    run_benchmark(smoke=args.smoke, eol_mode=args.eol_mode, output_root=args.output_root, data_dir=args.data_dir)
