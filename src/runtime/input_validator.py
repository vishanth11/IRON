"""Runtime input data-quality validator preventing invalid tensor inference."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ValidationOutcome:
    """Result of validating an aligned feature vector before inference."""

    is_valid: bool
    data_quality_status: str  # "complete", "incomplete", "conflicting_duplicate", "invalid_numeric"
    missing_channels: list[str] = field(default_factory=list)
    nonfinite_channels: list[str] = field(default_factory=list)
    conflicting_duplicate: bool = False
    reason: str = "ok"


class RuntimeInputValidator:
    """Validates channel completeness, numeric finiteness, and recording quality flags."""

    def __init__(self, *, reject_conflicting_duplicates: bool = True) -> None:
        self.reject_conflicting_duplicates = reject_conflicting_duplicates

    def validate_features(
        self,
        feature_values: dict[str, float],
        required_features: list[str],
        *,
        quality_flags: dict[str, Any] | None = None,
    ) -> ValidationOutcome:
        flags = quality_flags or {}
        conflicting = bool(flags.get("conflicting_duplicate_timestamp_flag", False)) or (
            flags.get("quality_eligible") is False
        )
        missing = [f for f in required_features if f not in feature_values or pd.isna(feature_values[f])]
        if missing:
            return ValidationOutcome(
                is_valid=False,
                data_quality_status="incomplete",
                missing_channels=missing,
                conflicting_duplicate=conflicting,
                reason=f"Missing or NaN channels: {len(missing)}",
            )

        nonfinite: list[str] = []
        for f in required_features:
            try:
                val = float(feature_values[f])
                if not np.isfinite(val):
                    nonfinite.append(f)
            except (TypeError, ValueError):
                nonfinite.append(f)
        if nonfinite:
            return ValidationOutcome(
                is_valid=False,
                data_quality_status="invalid_numeric",
                nonfinite_channels=nonfinite,
                conflicting_duplicate=conflicting,
                reason=f"Non-finite or non-numeric channels: {nonfinite[:5]}",
            )

        if conflicting and self.reject_conflicting_duplicates:
            return ValidationOutcome(
                is_valid=False,
                data_quality_status="conflicting_duplicate",
                conflicting_duplicate=True,
                reason="Conflicting duplicate-minute source records flagged in Phase 2 quality control",
            )

        return ValidationOutcome(
            is_valid=True,
            data_quality_status="complete",
            conflicting_duplicate=conflicting,
            reason="ok",
        )
