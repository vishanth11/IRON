"""Feature/target dependency audit helpers."""
from __future__ import annotations

import pandas as pd


def audit_feature_label_dependencies(frame: pd.DataFrame, target_column: str,
                                     feature_columns: list[str],
                                     declared_target_sources: list[str] | None = None) -> dict:
    declared_target_sources = declared_target_sources or []
    missing = [c for c in [target_column, *feature_columns, *declared_target_sources] if c not in frame]
    if missing:
        raise ValueError(f"Leakage audit columns missing: {sorted(set(missing))}")
    excluded = sorted(set(feature_columns) & ({target_column} | set(declared_target_sources)))
    exact_proxies = []
    for feature in feature_columns:
        if feature == target_column:
            continue
        if frame[feature].reset_index(drop=True).equals(frame[target_column].reset_index(drop=True)):
            exact_proxies.append(feature)
    return {
        "target": target_column,
        "declared_target_sources": declared_target_sources,
        "feature_columns": feature_columns,
        "excluded_direct_dependencies": excluded,
        "exact_target_proxies": exact_proxies,
        "status": "risk_found" if excluded or exact_proxies else "no_direct_dependency_found",
        "scope_note": "This audit detects declared dependencies and exact-value proxies; it cannot prove absence of semantic leakage.",
    }


def validate_no_target_features(frame: pd.DataFrame, target_column: str,
                                feature_columns: list[str], declared_target_sources=None) -> None:
    report = audit_feature_label_dependencies(frame, target_column, feature_columns, declared_target_sources)
    if report["status"] == "risk_found":
        raise ValueError(f"Target leakage risk: {report['excluded_direct_dependencies'] + report['exact_target_proxies']}")
