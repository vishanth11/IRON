"""Histogram gradient-boosting builder; used as an XGBoost-free alternative."""
from src.models.baseline_models import build_estimator


def create_gradient_boosting(random_seed: int = 42):
    return build_estimator("hist_gradient_boosting", random_seed=random_seed)
