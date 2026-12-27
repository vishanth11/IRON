"""Past-only temporal prediction smoothing preserving raw and smoothed decisions."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SmoothedOutcome:
    """Both raw and temporally smoothed prediction states without replacing raw outputs."""

    raw_prediction: int | None
    smoothed_prediction: int | None
    smoothed_probability_positive: float | None
    consecutive_abnormal_windows: int
    last_state_transition: str | None
    monitoring_status: str
    method: str


class TemporalPredictionSmoother:
    """Suppresses single-step isolated spikes using strictly historical predictions."""

    def __init__(
        self,
        *,
        method: str = "consecutive_abnormal",
        window_size: int = 3,
        persistence_count: int = 2,
        ema_alpha: float = 0.5,
        ema_threshold: float = 0.5,
    ) -> None:
        if method not in {"consecutive_abnormal", "rolling_majority", "ema_probability"}:
            raise ValueError(f"Unsupported smoothing method: {method}")
        if window_size < 1 or persistence_count < 1 or not 0.0 < ema_alpha <= 1.0:
            raise ValueError("Invalid smoother parameters")
        self.method = method
        self.window_size = window_size
        self.persistence_count = persistence_count
        self.ema_alpha = ema_alpha
        self.ema_threshold = ema_threshold
        self._history: deque[int] = deque(maxlen=window_size)
        self._ema_prob: float | None = None
        self.consecutive_abnormal: int = 0
        self.current_smoothed: int | None = None
        self.last_transition: str | None = None

    def reset(self) -> None:
        self._history.clear()
        self._ema_prob = None
        self.consecutive_abnormal = 0
        self.current_smoothed = None
        self.last_transition = None

    def update(
        self,
        raw_prediction: int | None,
        *,
        prob_positive: float | None = None,
        source_timestamp: pd.Timestamp | None = None,
    ) -> SmoothedOutcome:
        """Update smoothing state with the latest prediction (past-only)."""
        if raw_prediction is None:
            return SmoothedOutcome(
                raw_prediction=None,
                smoothed_prediction=self.current_smoothed,
                smoothed_probability_positive=self._ema_prob,
                consecutive_abnormal_windows=self.consecutive_abnormal,
                last_state_transition=self.last_transition,
                monitoring_status="UNAVAILABLE_OR_ABSTAINED",
                method=self.method,
            )

        raw = int(raw_prediction)
        self._history.append(raw)
        if raw == 1:
            self.consecutive_abnormal += 1
        else:
            self.consecutive_abnormal = 0

        if prob_positive is not None:
            p = float(prob_positive)
            self._ema_prob = p if self._ema_prob is None else (
                self.ema_alpha * p + (1.0 - self.ema_alpha) * self._ema_prob
            )

        if self.method == "consecutive_abnormal":
            smoothed = 1 if self.consecutive_abnormal >= self.persistence_count else 0
        elif self.method == "rolling_majority":
            smoothed = 1 if sum(self._history) > (len(self._history) / 2.0) else 0
        else:  # ema_probability
            if self._ema_prob is not None:
                smoothed = 1 if self._ema_prob >= self.ema_threshold else 0
            else:
                smoothed = 1 if self.consecutive_abnormal >= self.persistence_count else 0

        if self.current_smoothed is not None and smoothed != self.current_smoothed:
            ts_str = str(source_timestamp) if source_timestamp is not None else "step"
            self.last_transition = f"{self.current_smoothed}->{smoothed}@{ts_str}"
        elif self.current_smoothed is None:
            ts_str = str(source_timestamp) if source_timestamp is not None else "init"
            self.last_transition = f"init->{smoothed}@{ts_str}"

        self.current_smoothed = smoothed
        status = "ABNORMAL_PERSISTENT" if smoothed == 1 else ("ISOLATED_ABNORMAL" if raw == 1 else "NORMAL_MONITORING")
        return SmoothedOutcome(
            raw_prediction=raw,
            smoothed_prediction=smoothed,
            smoothed_probability_positive=self._ema_prob,
            consecutive_abnormal_windows=self.consecutive_abnormal,
            last_state_transition=self.last_transition,
            monitoring_status=status,
            method=self.method,
        )
