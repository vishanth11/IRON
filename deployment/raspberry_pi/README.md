# IRON Edge Deployment Bundle — Raspberry Pi 5 (ARM64)

> **Important Status:** This portable bundle is prepared for transfer and native installation on a Raspberry Pi 5 (64-bit Raspberry Pi OS / Debian Bookworm+ ARM64). It has **not** yet been benchmarked on physical Raspberry Pi 5 hardware.

## Runtime Scope (Training-Free & Offline)
Included in edge runtime:
- Exported model artifacts (`models/exported/thermal_only__logistic_regression__seed42/`)
- Training-free edge inference (`src/deployment/edge_inference_engine.py`, `numpy_fp32` default or `onnxruntime` on ARM64)
- Vectorized Mahalanobis OOD + predictive entropy + `AlarmManager` (`configs/alarm_rules.yaml`)
- SQLite WAL persistence (`src/monitoring/database.py`)
- Standalone local service (`src/deployment/edge_service.py`)

Excluded from edge runtime:
- Model training libraries (`scikit-learn` fitting, `torch`, `matplotlib`, `pytest`, `streamlit`, `kaggle`) unless optionally added for development/UI hosting on a separate workstation.

## Step-by-Step Installation on Raspberry Pi 5
1. **OS Preparation:** Use 64-bit Raspberry Pi OS (Debian Bookworm or newer) with `python3` (>= 3.11), `python3-venv`, and `sqlite3`.
2. **Transfer Project Bundle:** Copy the project repository (`src/`, `configs/`, `models/exported/`, `deployment/raspberry_pi/`) to e.g. `/opt/iron-edge` (avoid copying Windows `.venv` or `__pycache__`).
3. **Create ARM64 Virtual Environment & Install Dependencies:**
   ```bash
   cd /opt/iron-edge
   bash deployment/raspberry_pi/install.sh
   ```
4. **Verify System & Configuration:**
   ```bash
   .venv-edge/bin/python deployment/raspberry_pi/system_info.py
   ```
   Review `deployment/raspberry_pi/runtime_config.yaml` (binds to `127.0.0.1:8085` by default). Set `IRON_EDGE_TOKEN` before binding to a LAN interface.
5. **Start Service (Foreground or Background Daemon):**
   ```bash
   bash deployment/raspberry_pi/run.sh
   # or daemonized with log & PID tracking:
   bash deployment/raspberry_pi/start_service.sh
   ```
6. **Health Check:**
   ```bash
   .venv-edge/bin/python deployment/raspberry_pi/health_check.py
   ```
7. **Database & Logs:** SQLite database resides at `data/monitoring.db` (WAL mode); service logs write to `logs/edge_service.log`.
8. **Graceful Shutdown & Restart:** `kill -TERM $(cat logs/edge_service.pid)` triggers SQLite connection close; use a `systemd` unit with `Restart=on-failure` for automatic recovery after power loss.
