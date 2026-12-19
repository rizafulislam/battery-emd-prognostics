"""Single supported entry point delegating to scripts/run_experiments.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_experiments import run_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run battery-wise holdout prognostics benchmark.")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-epoch sanity check (writes under outputs/<eol_mode>_smoke/ or temp).")
    parser.add_argument("--eol-mode", choices=["rated_1p4ah", "relative_70pct"], default="rated_1p4ah")
    parser.add_argument("--output-root", type=Path, default=None, help="Optional base directory for outputs.")
    args = parser.parse_args()
    run_benchmark(smoke=args.smoke, eol_mode=args.eol_mode, output_root=args.output_root)


if __name__ == "__main__":
    main()
