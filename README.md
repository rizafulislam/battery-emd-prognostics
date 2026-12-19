# Li-ion Battery Capacity Estimation and RUL Prediction with EMD

*Md. Rizaful Islam · Independent project*

I compared two ways of estimating battery capacity from a discharge cycle. One 1-D CNN used the raw waveforms. The other also used empirical mode decomposition (EMD).

I used four room-temperature cells from the NASA PCoE Li-ion Battery Aging Dataset. I trained the models on `B0005` and `B0006`, used `B0007` for validation and held out `B0018` to see how well the models worked on an unseen cell.

Across three seeds in the Windows reference run, EMD reduced the mean absolute error (MAE) in capacity retention from 3.917 to 2.611 percentage points. The EMD model also varied less across seeds than the raw CNN. Ridge regression on summary features had a higher MAE, but its single run gives no estimate of variation across seeds.

In the independent Linux rerun, the errors were much closer at 3.400 percentage points for the raw CNN and 3.374 for EMD + CNN. The size of the improvement remains uncertain. The results below distinguish current capacity estimation from remaining useful life (RUL) prediction.

![Capacity retention comparison on unseen test cell B0018](figures/battery_holdout_comparison_rated_1p4ah.png)
*Figure 1. Held-out cell `B0018` capacity predictions (left, seed 42, `rated_1p4ah`) and 3-seed capacity-retention RMSE (right, mean ± std).*

## Main Comparison on Held-Out Cell `B0018` (`rated_1p4ah`, 1.40 Ah)

Windows reference environment (`requirements-reference.txt`): Python 3.13.7, NumPy 2.5.1, pandas 3.0.0, SciPy 1.16.2, scikit-learn 1.7.2, PyTorch 2.12.1+cpu, EMD-signal 1.9.0, seeds 42, 100, and 2026, up to 80 epochs with early-stopping patience 20.

### Model comparison across three seeds (mean ± standard deviation for neural networks, one run for Ridge)

| Model | Cap. Retention MAE (% pts) | Cap. Retention RMSE (% pts) | Capacity MAE (Ah) | Capacity RMSE (Ah) | Pre-Crossing RUL MAE (`n=96`) | All-Cycle RUL MAE (`n=132`, secondary) |
|---|---:|---:|---:|---:|---:|---:|
| EMD + CNN | 2.61 ± 0.22 | 2.97 ± 0.15 | 0.0484 ± 0.0040 | 0.0551 ± 0.0027 | 10.24 ± 3.47 | 10.04 ± 4.50 |
| Raw (No EMD) + CNN | 3.92 ± 2.28 | 4.33 ± 2.09 | 0.0727 ± 0.0422 | 0.0804 ± 0.0388 | 12.13 ± 5.81 | 11.32 ± 4.52 |
| Ridge (summary features) | 4.30 | 4.44 | 0.0798 | 0.0823 | 12.49 | 11.73 |
| EMD + CNN + LSTM | 4.83 ± 1.14 | 5.36 ± 1.25 | 0.0895 ± 0.0211 | 0.0995 ± 0.0232 | 12.30 ± 2.09 | 15.53 ± 4.35 |
| Raw (No EMD) + CNN + LSTM | 5.29 ± 0.20 | 5.92 ± 0.63 | 0.0981 ± 0.0038 | 0.1098 ± 0.0117 | 12.05 ± 3.99 | 15.63 ± 6.91 |

Both CNN + LSTM models had higher capacity-retention MAE than Ridge on this split. For pre-crossing RUL, both had slightly lower MAE than Ridge. The choice of prediction target matters when comparing these models.

### Paired Per-Seed Capacity Retention MAE (% pts, `n=132`)

| Seed | Raw (No EMD) + CNN | EMD + CNN | Raw (No EMD) + CNN + LSTM | EMD + CNN + LSTM |
|---:|---:|---:|---:|---:|
| 42 | 1.942 | 2.720 | 5.479 | 5.164 |
| 100 | 3.399 | 2.362 | 5.073 | 3.560 |
| 2026 | 6.408 | 2.750 | 5.306 | 5.754 |
| Mean | 3.917 | 2.611 | 5.286 | 4.826 |

### Persistence Reference (Cycles 2..132, `n=131`)

A persistence baseline uses the previous cycle's measured capacity as the prediction for the current cycle (`ŷ[t] = y[t−1]`). Because cycle 1 has no prior measurement, `outputs/rated_1p4ah/persistence_aligned_summary.csv` compares all methods on the exact same 131 cycles:

| Model | Cap. Retention MAE (% pts, `n=131`) | Cap. Retention RMSE (% pts, `n=131`) |
|---|---:|---:|
| Persistence (prev measured capacity) | 0.763 | 1.219 |
| EMD + CNN | 2.558 ± 0.224 | 2.864 ± 0.177 |
| Raw (No EMD) + CNN | 3.871 ± 2.310 | 4.237 ± 2.174 |
| Ridge (summary features) | 4.272 | 4.398 |
| EMD + CNN + LSTM | 4.780 ± 1.139 | 5.299 ± 1.267 |
| Raw (No EMD) + CNN + LSTM | 5.242 ± 0.193 | 5.865 ± 0.613 |

Persistence uses the previous measured capacity `y[t−1]`. The waveform models estimate `y[t]` from the current discharge cycle without previous capacity labels.

### Windows Reference vs. Independent Linux Rerun

An independent Linux CPU rerun (Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, torch 2.16.0+cpu, EMD-signal 1.10.16, single-threaded OpenBLAS/MKL/OpenMP) produced different seed-level results in capacity retention MAE (% pts):

| Seed | Raw CNN (Windows) | EMD + CNN (Windows) | Raw CNN (Linux rerun) | EMD + CNN (Linux rerun) |
|---:|---:|---:|---:|---:|
| 42 | 1.942 | 2.720 | 2.480 | 3.936 |
| 100 | 3.399 | 2.362 | 1.313 | 2.217 |
| 2026 | 6.408 | 2.750 | 6.406 | 3.969 |
| Mean | 3.917 | 2.611 | 3.400 | 3.374 |

The observed performance gap differed across environments; the cause was not isolated with a controlled comparison.

## Cells, Thresholds, and Right-Censoring

Per NASA's bundled `data/README.txt`, the documented end-of-life (EOL) criterion is a 30% fade in 2.0 Ah rated capacity (1.40 Ah). I used that as the primary threshold (`--eol-mode rated_1p4ah`) and also supported a sensitivity threshold at 70% of each cell's initial measured capacity (`--eol-mode relative_70pct`). Generated by `python scripts/inspect_nasa_data.py`:

| Cell | Split | Discharge Cycles | `C_initial` (Ah) | `C_min` (Ah) | Primary 1.40 Ah Crossing | Sensitivity `0.70 × C_0` (Ah) | Sensitivity Crossing |
|---|---|---:|---:|---:|---|---:|---|
| `B0005` | Train | 168 | 1.8565 | 1.2875 | Cycle 125 (observed) | 1.2995 | Cycle 162 (observed) |
| `B0006` | Train | 168 | 2.0353 | 1.1538 | Cycle 109 (observed) | 1.4247 | Cycle 102 (observed) |
| `B0007` | Val | 168 | 1.8911 | 1.4005 | Right-censored @ 168 | 1.3237 | Right-censored @ 168 |
| `B0018` | Test | 132 | 1.8550 | 1.3411 | Cycle 97 (observed) | 1.2985 | Right-censored @ 132 |

Cells that do not cross the threshold during testing are never assigned their final cycle as a synthetic failure time. Right-censored rows carry `failure_cycle = None`, `rul_cycles = NaN`, and `rul_valid = False`.

## Evaluation Design

- Cell-wise split: `B0005` and `B0006` for training (336 cycles), `B0007` for validation (168 cycles), and `B0018` for testing (132 cycles).
- Inputs without end-of-life leakage: per-battery `cycle_norm` (`cycle / total_cycles`) is excluded. Each cycle uses `voltage`, `current`, `temperature`, `duration`, and `health_factor` (plus `IMF_1..IMF_3` and the residual when EMD is enabled).
- Train-only preprocessing: channel standardization (`mean`/`std`) and `rul_scale` (124.0) are fit strictly on `B0005` and `B0006` and saved to `outputs/<eol_mode>/scalers.json`.
- Censoring-aware validation: because `B0007` never reaches 1.40 Ah, early stopping selects checkpoints solely by capacity-retention MSE on `B0007`. Training RUL loss is masked strictly to `rul_valid == True` rows.
- Separate RUL subsets: `RUL_cycles_pre_crossing` scores only the 96 cycles on `B0018` before the first crossing (cycles `< 97`). The secondary metric `RUL_cycles_all_uncensored_secondary` includes all 132 cycles, 36 of which have zero-valued post-EOL targets.
- Classification label definition: `classification_by_seed.csv` reports current threshold status (`capacity <= threshold`), which is distinct from predicting an irreversible first-crossing event in advance.

## Limitations

- Single held-out cell (`B0018`): these results do not establish generalization beyond four room-temperature NASA cells; larger multi-cell, multi-temperature datasets are needed.
- Sensitivity across environments: the Windows reference run and independent Linux rerun gave different gaps between raw CNN and EMD + CNN.
- End-of-cycle inputs: resampled discharge waveforms, `duration`, and `health_factor` are only available after a discharge cycle completes.
- Small training set: two batteries supplied all 336 training cycles. The higher capacity errors of the recurrent models alone do not establish that they overfit.
- Censored validation cell: because `B0007` never crosses 1.40 Ah, validation early stopping cannot optimize RUL directly.

## Reproducing the Runs

```bash
pip install -r requirements.txt
# Exact Windows reference pins: pip install -r requirements-reference.txt

# Inspect NASA cell capacity and censoring table
python scripts/inspect_nasa_data.py

# Unit & end-to-end smoke tests (both EOL modes)
python -m pytest -q

# Fast 1-epoch smoke checks (isolated under outputs/<eol_mode>/)
python scripts/run_experiments.py --eol-mode rated_1p4ah --smoke
python scripts/run_experiments.py --eol-mode relative_70pct --smoke

# Full 3-seed benchmark (writes outputs/rated_1p4ah/ and figures/battery_holdout_comparison_rated_1p4ah.png)
python scripts/run_experiments.py --eol-mode rated_1p4ah
```

Model checkpoints (`*.pt`) are excluded via `.gitignore`; run metadata, scalers, and per-seed prediction CSVs are saved under `outputs/<eol_mode>/`.

## Data Source, Acquisition & Checksums

Raw `.mat` files and model checkpoints (`*.pt`) are excluded from this repository (`.gitignore` ignores `data/*.mat`).

Dataset: NASA Ames Prognostics Center of Excellence (PCoE) Li-ion Battery Aging Dataset (B. Saha and K. Goebel, 2007). See `data/README.txt` for experimental conditions.

The original dataset is available through the
[NASA Prognostics Data Repository](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/)
under Section 5, Batteries.
If the official download is unavailable, the four required
MATLAB files can also be obtained from this
[third-party dataset mirror](https://github.com/changyeon99/Battery-Data-Set).
The mirrored files have been verified against the SHA-256
checksums listed below.

Download and extract these four files into `data/` (or pass `--data-dir <path>` to scripts, or set `BATTERY_DATA_DIR=<path>` when running `pytest`):

| Filename | Destination | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `B0005.mat` | `data/B0005.mat` | 15,956,874 | `0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0` |
| `B0006.mat` | `data/B0006.mat` | 16,028,159 | `fa818ab4db5db8ab21e910b6dd6c3e20d3761bb9672089e1a4de8f96074616c5` |
| `B0007.mat` | `data/B0007.mat` | 16,049,460 | `d022afa086efaf54ab5b63f05220f5be178c8027e2fa8d68589db0e85a441a3b` |
| `B0018.mat` | `data/B0018.mat` | 8,502,218 | `d1e6c923a43ea1c9666b3a90bbb521757a067fd60b4d17dbfaa49c50b179da69` |

Without the `.mat` files, clean installations still run all data-independent unit and import tests; the integration test skips with an explicit missing-data message until the files are supplied locally.
