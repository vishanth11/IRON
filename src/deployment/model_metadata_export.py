"""Export metadata, SHA-256 hashing, compatibility enforcement, and rollback manifest."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


PREPROCESSING_SCHEMA_VERSION = "1.0.0"
FEATURE_SCHEMA_VERSION = "1.0.0"


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of an artifact file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_export_metadata(
    *,
    model_name: str,
    model_version: str,
    architecture: str,
    source_checkpoint: Path,
    metadata: dict[str, Any],
    exports: dict[str, dict[str, Any]],
    quantization_method: str,
    onnx_opset: int | None = None,
) -> dict[str, Any]:
    """Assemble standardized deployment metadata with hashes and schema versions."""
    features = list(metadata.get("feature_list", []))
    return {
        "original_model_name": model_name,
        "model_version": model_version,
        "architecture": architecture,
        "training_dataset_version": metadata.get("dataset_version", "unknown"),
        "target": metadata.get("target", "recorded_oti_alarm_or_trip"),
        "target_mapping": metadata.get("target_mapping", {"0": "no recorded OTI alarm or trip", "1": "recorded OTI alarm or trip"}),
        "target_mapping_version": "1.0.0",
        "input_modality": metadata.get("input_modality", "unknown"),
        "feature_names": features,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_SCHEMA_VERSION,
        "preprocessing_config": {
            "scaler_policy": metadata.get("scaler_policy", "StandardScaler fit on training rows"),
            "missing_data_policy": "reject_nan_with_INCOMPLETE_INPUT",
        },
        "input_dimensions": [1, len(features)],
        "output_dimensions": [1, 2],
        "expected_tensor_format": "float32[batch, n_features]",
        "onnx_opset": onnx_opset,
        "quantization_method": quantization_method,
        "original_checkpoint_path": str(source_checkpoint),
        "original_checkpoint_hash_sha256": sha256_file(source_checkpoint),
        "exports": exports,
        "export_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def validate_model_compatibility(
    export_meta: dict[str, Any],
    *,
    expected_features: list[str],
    expected_preprocessing_version: str = PREPROCESSING_SCHEMA_VERSION,
) -> None:
    """Reject loading if exported model preprocessing or feature contract mismatches."""
    if export_meta.get("preprocessing_version") != expected_preprocessing_version:
        raise ValueError(
            f"Incompatible preprocessing version: {export_meta.get('preprocessing_version')} != {expected_preprocessing_version}"
        )
    if list(export_meta.get("feature_names", [])) != list(expected_features):
        raise ValueError("Exported feature schema does not match runtime expected features")


def update_deployment_registry(
    registry_path: str | Path,
    export_meta: dict[str, Any],
) -> dict[str, Any]:
    """Maintain version history and rollback pointer without overwriting prior versions."""
    reg_file = Path(registry_path)
    reg_file.parent.mkdir(parents=True, exist_ok=True)
    if reg_file.is_file():
        reg = json.loads(reg_file.read_text(encoding="utf-8"))
    else:
        reg = {"active_model_version": None, "previous_working_version": None, "versions": {}}

    ver = export_meta["model_version"]
    prev = reg.get("active_model_version")
    if prev and prev != ver:
        reg["previous_working_version"] = prev
    reg["active_model_version"] = ver
    reg["versions"][ver] = {
        "export_timestamp_utc": export_meta["export_timestamp_utc"],
        "original_checkpoint_hash_sha256": export_meta["original_checkpoint_hash_sha256"],
        "feature_schema_version": export_meta["feature_schema_version"],
        "preprocessing_version": export_meta["preprocessing_version"],
        "exports": export_meta["exports"],
    }
    reg_file.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return reg
