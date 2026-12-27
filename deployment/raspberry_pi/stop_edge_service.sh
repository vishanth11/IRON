#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PID_FILE="${ROOT_DIR}/logs/edge_service.pid"

if [ -f "${PID_FILE}" ]; then
  PID="$(cat "${PID_FILE}")"
  if kill -0 "${PID}" 2>/dev/null; then
    kill -TERM "${PID}"
    echo "[IRON Edge] Sent SIGTERM to PID ${PID}"
  fi
  rm -f "${PID_FILE}"
else
  echo "[IRON Edge] No PID file found at ${PID_FILE}"
fi
