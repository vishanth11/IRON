"""Edge model loader with hash verification, schema checks, and rollback lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.deployment.model_metadata_export import sha256_file, validate_model_compatibility


def load_exported_metadata(
    model_id: str,
    *,
    exported_dir: str | Path = "models/exported",
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Load export_metadata.json, verify schema versions and artifact SHA-256 hashes."""
    meta_path = Path(exported_dir) / model_id / "export_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Export metadata missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    validate_model_compatibility(meta, expected_features=meta["feature_names"])

    if verify_hashes:
        for variant, info in meta.get("exports", {}).items():
            p = info.get("path")
            expected_hash = info.get("hash_sha256")
            if p and expected_hash:
                art_path = Path(p)
                if not art_path.is_file():
                    raise FileNotFoundError(f"Exported artifact missing for {variant}: {art_path}")
                actual = sha256_file(art_path)
                if actual != expected_hash:
                    raise ValueError(f"Hash mismatch for {variant}: expected {expected_hash}, got {actual}")
    return meta


def resolve_rollback_model(registry_path: str | Path = "models/exported/deployment_manifest.json") -> str | None:
    """Return the last known working model version for rollback."""
    p = Path(registry_path)
    if not p.is_file():
        return None
    reg = json.loads(p.read_text(encoding="utf-8"))
    return reg.get("previous_working_version") or reg.get("active_model_version")
