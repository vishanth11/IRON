"""Central YAML configuration loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load a YAML mapping and fail clearly for malformed configuration."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    return value
