# Phase 6 Raspberry Pi 5 Deployment Guide

**Bundle Location:** `deployment/raspberry_pi/`  
**Hardware Verification Status:** **Prepared for transfer; not yet executed on physical Raspberry Pi 5 hardware.**

## Included Files
- `deployment/raspberry_pi/README.md` — 8-step installation, service management, logging, and recovery instructions.
- `deployment/raspberry_pi/install.sh` — Creates `.venv-edge` on ARM64 Linux and installs `requirements-edge.txt`.
- `deployment/raspberry_pi/run.sh` — Runs `EdgeMonitoringService` locally offline (`127.0.0.1:8085` by default).
- `deployment/raspberry_pi/start_service.sh` — Background launcher with PID file (`logs/edge_service.pid`) and log file (`logs/edge_service.log`).
- `deployment/raspberry_pi/runtime_config.yaml` — Portable relative-path runtime configuration.
- `deployment/raspberry_pi/health_check.py` & `system_info.py` — Bundle integrity, `/health` endpoint probe, and ARM64 platform diagnostics.

## Model Versioning & Rollback
`models/exported/deployment_manifest.json` records `active_model_version`, `previous_working_version`, SHA-256 hashes, `feature_schema_version`, and `preprocessing_version`. `load_exported_metadata()` blocks loading on hash or schema mismatches, and `resolve_rollback_model()` provides deterministic rollback.
