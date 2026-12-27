# Phase 5 Alarm Logic & Threshold Governance

**Configuration:** `configs/alarm_rules.yaml`  
**Implementation:** `src/monitoring/alarm_rules.py`, `src/monitoring/alarm_state.py`, `src/monitoring/alarm_manager.py`, `src/monitoring/event_manager.py`.

## Rule Categories & Provenance
1. `ai_classification`: `ai_isolated_abnormal` (`OBSERVATION`, user-configured), `ai_persistent_abnormal` (`WARNING`, persistence `2`, user-configured), `ai_high_score_persistent` (`WARNING`, threshold `0.85` uncalibrated score, `demonstration_only`).
2. `measurement_threshold`: `source_indicator_oti_alarm` (`CRITICAL`, `source_documented` from `OTI_A`/`OTI_T`), `oil_level_indicator_low_demo` (`WARNING`/`CRITICAL`, `demonstration_only`, units `unknown`).
3. `data_quality`: `sensor_incomplete_or_conflict` (`WARNING`, triggers on NaN/missing channels or Phase 2 conflicting duplicate-minute flags).
4. `sensor_health`: `sensor_data_stale` (`WARNING`, triggers when observation age exceeds synchronization tolerance).
5. `model_reliability`: `model_out_of_distribution` (`OBSERVATION`, persistence `3`) and `model_high_uncertainty` (`OBSERVATION`, entropy `> 0.55 nats`, persistence `3`).

## Hysteresis, Deduplication & Lifecycle
- `RuleTracker` prevents alert oscillation via separate activation persistence, recovery persistence (`recovery_windows`), and cooldown (`cooldown_windows = 2`).
- At most one active alert exists per rule at a time (`active_alerts` keyed cleanly and synced to SQLite).
- Alerts support `acknowledge_alert`, `resolve_alert`, and automatic `recovered` transitions with timestamped history.
- **Safety boundary:** Configurable AI and demonstration thresholds are not certified transformer protection relay limits.
