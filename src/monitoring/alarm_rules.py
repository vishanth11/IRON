"""YAML-backed alarm and threshold configuration loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


VALID_PROVENANCE = {
    "source_documented",
    "user_configured",
    "experimentally_calibrated",
    "demonstration_only",
}


def load_alarm_rules(path: str | Path = "configs/alarm_rules.yaml") -> dict[str, Any]:
    """Load and validate alarm configuration without hardcoding thresholds."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Alarm rules config missing: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or "rules" not in data:
        raise ValueError("Alarm rules YAML must contain a 'rules' mapping")
    for rule_name, rule in data["rules"].items():
        prov = rule.get("provenance")
        if prov not in VALID_PROVENANCE:
            raise ValueError(f"Rule '{rule_name}' has invalid provenance '{prov}'")
    return data
