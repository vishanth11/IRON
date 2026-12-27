# Phase 6 Offline Operation Validation

**Test Module:** `tests/test_phase6_pipeline.py::test_offline_edge_service_api_and_sqlite`

## Simulated Offline Verification
- **Network Isolation:** `socket.getaddrinfo` was monkeypatched to block all non-loopback hosts (`host not in {'127.0.0.1', 'localhost', '::1'}`) across the test process.
- **Verified Local Capabilities Under Network Block:**
  1. `EdgeMonitoringService` loaded `models/exported/thermal_only__logistic_regression__seed42/model_fp32.npz` and verified SHA-256 hashes locally without network access.
  2. Authenticated local HTTP requests succeeded on `GET /health`, `/system/info`, `/model/info`, `/monitoring/status`, `/alerts/active`, `/alerts/history`, and `POST /inference/predict`.
  3. Invalid/incomplete feature payloads returned HTTP `422` (`INCOMPLETE_INPUT`) without fabricating predictions.
  4. Valid predictions (`numpy_fp32`, `uncalibrated`) persisted cleanly to local SQLite.
  5. Unauthenticated requests were rejected with HTTP `401`.
