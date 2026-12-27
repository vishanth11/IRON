# Monitoring & Edge API Documentation

## 1. Phase 5 Replay API (`src/api/monitoring_api.py`)
- `GET /api/status`, `/api/transformer/current`, `/api/measurements/recent`
- `GET /api/predictions/latest`, `/api/predictions/history`
- `GET /api/alerts/active`, `/api/alerts/history`
- `POST /api/alerts/{alert_id}/acknowledge`, `/api/alerts/{alert_id}/resolve`
- `GET /api/replay/status`, `POST /api/replay/{start,pause,resume,stop,reset}`
- `GET /api/metrics/runtime`

## 2. Phase 6 Standalone Edge Service (`src/deployment/edge_service.py`)
- `GET /health`, `/system/info`, `/model/info`, `/inference/metrics`, `/monitoring/status`, `/alerts/active`, `/alerts/history`
- `POST /inference/predict` (validates `features` dict, returns `422` on incomplete/NaN input, persists locally)
- `POST /alerts/{alert_id}/acknowledge`
- Supports optional `Authorization: Bearer <token>` and runs over stdlib `ThreadingHTTPServer` or optional FastAPI.
