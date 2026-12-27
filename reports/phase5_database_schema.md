# Phase 5 SQLite Monitoring Database Schema

**Implementation:** `src/monitoring/database.py` (default path `data/monitoring.db`, SQLite WAL mode, `SCHEMA_VERSION = 1`).

## Tables & Indexes
1. **`schema_migrations`:** Tracks applied schema version and timestamp.
2. **`replay_sessions`:** `session_id` (PK), `recording_id`, `dataset_version`, `model_version`, `start_time`, `end_time`, `playback_speed`, `records_processed`, `windows_generated`, `predictions_generated`, `alerts_generated`, `session_status`.
3. **`predictions`:** `prediction_id` (PK), `session_id`, `source_timestamp`, `processing_timestamp`, `raw_prediction`, `smoothed_prediction`, `class_probabilities` (JSON), `uncertainty` (predictive entropy), `reliability_status`, `data_quality_status`, `inference_latency`, `model_version`. Indexed on `(session_id, source_timestamp)`.
4. **`alerts`:** `alert_id` (PK), `session_id`, `source_timestamp`, `processing_timestamp`, `alert_category`, `severity`, `triggering_rule`, `condition`, `alert_message`, `supporting_values` (JSON), `model_version`, `reliability_status`, `acknowledgement_status`, `resolution_status`. Indexed on `(session_id, source_timestamp)`.
5. **`sensor_events`:** `event_id` (PK), `session_id`, `timestamp`, `sensor_name`, `event_type`, `event_description`. Indexed on `(session_id, timestamp)`.
6. **`system_events`:** `event_id` (PK), `session_id`, `timestamp`, `event_type`, `event_message`.
7. **`replay_snapshots`:** `snapshot_id` (PK), `session_id`, `source_timestamp`, `current_measurements` (JSON), `current_status`, `latest_prediction` (JSON). Indexed on `(session_id, source_timestamp)`.
