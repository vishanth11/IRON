"""Command-line dataset inspection entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.acquisition.file_loader import load_dataset
from src.acquisition.data_validator import inspect_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a recorded IRON dataset.")
    parser.add_argument("file", type=Path, help="CSV or Parquet dataset path")
    parser.add_argument("--timestamp", default="timestamp", help="Timestamp column name")
    args = parser.parse_args()
    frame = load_dataset(args.file)
    report = inspect_dataset(frame, timestamp_column=args.timestamp, source_name=args.file.name)
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["status"] == "valid" else 2


if __name__ == "__main__":
    raise SystemExit(main())
