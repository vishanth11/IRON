#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv-edge"

echo "[IRON Edge] Installing ARM64 Python runtime in ${VENV_DIR}"
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${SCRIPT_DIR}/requirements-edge.txt"

mkdir -p "${ROOT_DIR}/data" "${ROOT_DIR}/logs"
"${VENV_DIR}/bin/python" "${SCRIPT_DIR}/system_info.py"
echo "[IRON Edge] Installation complete."
