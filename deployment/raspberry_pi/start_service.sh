#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

PID_FILE="${LOG_DIR}/edge_service.pid"
LOG_FILE="${LOG_DIR}/edge_service.log"

if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "[IRON Edge] Service already running with PID $(cat "${PID_FILE}")"
  exit 0
fi

nohup bash "${SCRIPT_DIR}/run.sh" >> "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"
echo "[IRON Edge] Started service PID $(cat "${PID_FILE}"), logging to ${LOG_FILE}"
