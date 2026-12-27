"""Local edge service health and artifact-integrity checker."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.request


def check_local_service(url: str = "http://127.0.0.1:8085/health") -> dict:
    with urllib.request.urlopen(url, timeout=3) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_bundle_integrity(root: str | Path = ".") -> dict:
    r = Path(root)
    meta = r / "models" / "exported" / "thermal_only__logistic_regression__seed42" / "export_metadata.json"
    cfg = r / "deployment" / "raspberry_pi" / "runtime_config.yaml"
    rules = r / "configs" / "alarm_rules.yaml"
    return {
        "export_metadata_present": meta.is_file(),
        "runtime_config_present": cfg.is_file(),
        "alarm_rules_present": rules.is_file(),
    }


if __name__ == "__main__":
    integrity = check_bundle_integrity(".")
    print("Bundle integrity:", json.dumps(integrity, indent=2))
    try:
        health = check_local_service()
        print("Service health:", json.dumps(health, indent=2))
    except Exception as exc:
        print(f"Service unreachable (start run.sh first): {exc}")
        sys.exit(1)
