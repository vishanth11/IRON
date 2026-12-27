"""Operational state definitions and hysteresis tracker for alert rules."""
from __future__ import annotations

from dataclasses import dataclass


OPERATIONAL_STATES = (
    "NORMAL",
    "OBSERVATION",
    "WARNING",
    "CRITICAL",
    "INSUFFICIENT_DATA",
    "SENSOR_UNAVAILABLE",
    "MODEL_UNAVAILABLE",
    "OUT_OF_DISTRIBUTION",
)


@dataclass
class RuleTracker:
    """Tracks per-rule activation persistence, recovery persistence, and cooldown."""

    rule_name: str
    active: bool = False
    active_alert_id: str | None = None
    consecutive_triggers: int = 0
    consecutive_clear: int = 0
    cooldown_remaining: int = 0

    def step(
        self,
        triggered: bool,
        *,
        activation_persistence: int = 1,
        recovery_persistence: int = 1,
        cooldown_windows: int = 0,
    ) -> str:
        """Advance state machine and return 'activate', 'sustain', 'recover', or 'idle'."""
        if self.cooldown_remaining > 0 and not self.active:
            self.cooldown_remaining -= 1

        if triggered:
            self.consecutive_clear = 0
            self.consecutive_triggers += 1
            if not self.active:
                if self.consecutive_triggers >= activation_persistence and self.cooldown_remaining == 0:
                    self.active = True
                    return "activate"
                return "pending"
            return "sustain"

        # Not triggered
        self.consecutive_triggers = 0
        if self.active:
            self.consecutive_clear += 1
            if self.consecutive_clear >= recovery_persistence:
                self.active = False
                self.consecutive_clear = 0
                self.cooldown_remaining = max(0, int(cooldown_windows))
                return "recover"
            return "sustain"
        return "idle"
