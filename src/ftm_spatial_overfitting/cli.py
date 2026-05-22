from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run leakage-safe spatial overfitting evaluation for FTM vs RSSI."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/configs/default.yaml"),
        help="Path to pipeline YAML config.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    outputs = run_pipeline(args.config)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
