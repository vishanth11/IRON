"""Random Forest builder."""
from src.models.baseline_models import build_estimator


def create_random_forest(random_seed: int = 42):
    return build_estimator("random_forest", random_seed=random_seed)
