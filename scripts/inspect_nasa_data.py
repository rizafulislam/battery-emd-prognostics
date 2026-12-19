"""Summarize NASA PCoE discharge capacities and EOL threshold crossings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from battery_prognostics.data_loading import load_nasa_mat_file
from battery_prognostics.targets import add_targets

NASA_URL = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
REQUIRED_FILES = ("B0005.mat", "B0006.mat", "B0007.mat", "B0018.mat")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    data_dir = args.data_dir
    missing = [fn for fn in REQUIRED_FILES if not (data_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing NASA PCoE .mat file(s) in {data_dir}: {', '.join(missing)}. "
            f"Download from {NASA_URL} and place {', '.join(REQUIRED_FILES)} into {ROOT / 'data'} "
            "(or pass --data-dir)."
        )
    rows = []
    for cell in ["B0005", "B0006", "B0007", "B0018"]:
        df_raw = load_nasa_mat_file(data_dir / f"{cell}.mat")
        _, fc_14, thr_14, cen_14 = add_targets(df_raw, eol_mode="rated_1p4ah")
        _, fc_70, thr_70, cen_70 = add_targets(df_raw, eol_mode="relative_70pct")
        rows.append({
            "cell": cell,
            "discharge_cycles": len(df_raw),
            "C_initial_Ah": round(float(df_raw["capacity_ah"].iloc[0]), 4),
            "C_min_Ah": round(float(df_raw["capacity_ah"].min()), 4),
            "thr_1.4Ah_crossing": f"Cycle {fc_14}" if not cen_14 else f"Censored @ {len(df_raw)}",
            "thr_70pct_C0_Ah": round(thr_70, 4),
            "thr_70pct_C0_crossing": f"Cycle {fc_70}" if not cen_70 else f"Censored @ {len(df_raw)}",
        })
    out_df = pd.DataFrame(rows)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
