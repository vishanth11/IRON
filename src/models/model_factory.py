"""Public model factory facade."""
from src.models.baseline_models import build_estimator, MODEL_CONFIGS

__all__ = ["build_estimator", "MODEL_CONFIGS"]
