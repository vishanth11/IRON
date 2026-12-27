# Phase 5 Recorded-Data Replay Engine

**Implementation:** `src/runtime/replay_controller.py`, `src/runtime/stream_processor.py`, `src/runtime/ring_buffer.py`, `src/runtime/timestamp_manager.py`, `src/runtime/window_scheduler.py`.

## Timestamp Integrity
- **Source timestamp:** Preserved verbatim from `DeviceTimeStamp` in the recording; never overwritten with wall-clock time.
- **Processing timestamp:** Recorded separately in UTC when each event is processed.
- **Cadence & Pacing:** Playback speed (`0.25x` to `10x`, or `fast_mode=True`) scales inter-event display sleep (`delta_seconds / playback_speed` capped by `max_sleep_seconds` in non-fast mode) without modifying `source_timestamp` or synthesizing filler rows across gaps.

## Controls & State Restoration
- `start`, `pause`, `resume`, `stop`, `reset`, `step_forward`, `step_backward`, and `run_all` are supported on `ReplayController`.
- `step_backward(n)` clears only the active session's SQLite runtime rows (`clear_session_artifacts`) and deterministically replays indices `0 .. cursor - n` so sequential buffers, temporal smoothing, and hysteresis states remain leak-free and free of duplicate DB entries.

## Demonstration Scenarios (`configs/replay_scenarios/`)
1. `scenario_a_normal_validation.yaml`: `2019-07-20 00:00`–`12:00` (`49` rows, no recorded OTI alarm/trip).
2. `scenario_b_alarm_transition_validation.yaml`: `2019-07-16 12:00`–`16:00` (`17` rows, documented OTI alarm transition at `13:45` and `14:00`).
3. `scenario_c_conflicting_quality_validation.yaml`: `2019-07-18 11:00`–`17:00` (`20` rows, `2` conflicting duplicate-minute rows rejected).
4. `scenario_d_test_alarm_cluster.yaml`: `2019-08-16 08:00`–`15:00` (`29` rows, `5` recorded OTI alarms and `1` conflicting row rejected).
