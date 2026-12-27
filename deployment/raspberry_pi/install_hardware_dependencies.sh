#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv-edge"

if [ ! -d "${VENV_DIR}" ]; then
  bash "${SCRIPT_DIR}/install.sh"
fi

"${VENV_DIR}/bin/pip" install pyserial>=3.5
echo "[IRON Hardware] Installed pyserial. Install paho-mqtt only if MQTT transport is configured."
