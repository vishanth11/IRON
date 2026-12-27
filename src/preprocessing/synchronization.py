"""Public synchronization interface backed by conservative integration."""
from src.acquisition.data_integrator import integrate_asof, integrate_exact

__all__ = ["integrate_asof", "integrate_exact"]
