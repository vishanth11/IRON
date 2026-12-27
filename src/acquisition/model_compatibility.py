"""Model-to-hardware compatibility guard preventing invalid domain inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompatibilityAssessment:
    compatible: bool
    status: str  # "COMPATIBLE" or "INCOMPATIBLE_INPUT_DOMAIN"
    model_version: str
    required_features: list[str]
    available_channels: list[str]
    missing_features: list[str]
    reason: str


def check_model_input_compatibility(
    *,
    model_version: str,
    required_features: list[str],
    available_channels: list[str],
    data_source: str,
) -> CompatibilityAssessment:
    """Reject feeding unmapped physical bench sensors into public-dataset indicator models."""
    avail_set = set(available_channels)
    missing = [f for f in required_features if f not in avail_set]
    if missing:
        return CompatibilityAssessment(
            compatible=False,
            status="INCOMPATIBLE_INPUT_DOMAIN",
            model_version=model_version,
            required_features=list(required_features),
            available_channels=list(available_channels),
            missing_features=missing,
            reason=(
                f"Source ({data_source}) lacks required model features {missing}; "
                "operating in acquisition, calibration, threshold-alert, and visualization mode."
            ),
        )
    return CompatibilityAssessment(
        compatible=True,
        status="COMPATIBLE",
        model_version=model_version,
        required_features=list(required_features),
        available_channels=list(available_channels),
        missing_features=[],
        reason="All required model features verified.",
    )
