"""Dataset-specific adapter, kept configurable until source schema is verified."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml
import pandas as pd

from src.acquisition.file_loader import load_dataset


EXPECTED_FILES = ("CurrentVoltage.csv", "Overview.csv", "Power.csv", "PowerFactor.csv", "TotalPower.csv")


def load_mapping(path: str | Path = "configs/dataset_mapping.yaml") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        result = yaml.safe_load(stream) or {}
    if not isinstance(result, dict):
        raise ValueError("Dataset mapping must be a YAML mapping.")
    return result


def load_dataset_bundle(directory: str | Path, mapping: dict[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    """Load expected files independently; missing files are reported, never substituted."""
    root = Path(directory)
    present = {name: root / name for name in EXPECTED_FILES if (root / name).is_file()}
    if not present:
        raise FileNotFoundError(f"No primary dataset files found in {root}")
    mapping = mapping or {}
    file_maps = mapping.get("files", {})
    loaded: dict[str, pd.DataFrame] = {}
    for name, path in present.items():
        frame = load_dataset(path)
        rename_map = file_maps.get(name, {})
        if rename_map:
            frame = frame.rename(columns=rename_map)
        loaded[name] = frame
    return loaded


def expected_file_status(directory: str | Path) -> dict[str, str]:
    root = Path(directory)
    return {name: "available" if (root / name).is_file() else "missing" for name in EXPECTED_FILES}
