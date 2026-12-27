"""JSON data-manifest writer for traceable dataset imports."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


def write_manifest(path: str | Path, *, original_filename: str, data_source: str,
                   validation: dict[str, Any], column_mapping: dict[str, str] | None = None,
                   processing_configuration: dict[str, Any] | None = None) -> Path:
    """Write an import manifest without copying or changing the original data."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "original_filename": original_filename,
        "data_source": data_source,
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_status": validation.get("status", "unknown"),
        "sampling_characteristics": validation.get("timestamp", {}),
        "column_mapping": column_mapping or {},
        "processing_configuration": processing_configuration or {},
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def create_source_manifest(directory: str | Path, *, dataset_name: str, creator: str,
                           source_url: str, source_version: str | None,
                           license_terms: str | None,
                           download_date_utc: str | None = None) -> dict[str, Any]:
    """Inventory actual source files and calculate SHA-256 without modifying them."""
    root = Path(directory)
    files = []
    for path in sorted(root.glob("*.csv")) if root.exists() else []:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        files.append({"filename": path.name, "size_bytes": path.stat().st_size,
                      "sha256": digest.hexdigest()})
    return {
        "dataset_name": dataset_name,
        "creator": creator,
        "source_url": source_url,
        "source_version": source_version,
        "download_date_utc": download_date_utc,
        "imported_at_utc": datetime.now(timezone.utc).isoformat() if files else None,
        "license_or_terms": license_terms,
        "files": files,
        "status": "files_present" if files else "not_downloaded",
    }
