#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PY_BIN="${ROOT_DIR}/.venv-edge/bin/python"
if [ ! -x "${PY_BIN}" ]; then
  PY_BIN="python3"
fi

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}"
exec "${PY_BIN}" -c "
import os, signal, sys
from src.deployment.edge_service import EdgeMonitoringService, start_edge_http_server

cfg_path = 'deployment/raspberry_pi/runtime_config.yaml'
token = os.environ.get('IRON_EDGE_TOKEN')
svc = EdgeMonitoringService(config_path=cfg_path, root='.', auth_token=token)
host = svc.cfg.get('service', {}).get('host', '127.0.0.1')
port = int(svc.cfg.get('service', {}).get('port', 8085))
server, _ = start_edge_http_server(svc, host=host, port=port)
print(f'[IRON Edge] Serving locally on http://{host}:{port} (offline_only=True)', flush=True)

def shutdown(signum, frame):
    server.shutdown()
    svc.close()
    sys.exit(0)

signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGINT, shutdown)
signal.pause()
"
