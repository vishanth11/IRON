#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PY_BIN="${ROOT_DIR}/.venv-edge/bin/python"
if [ ! -x "${PY_BIN}" ]; then
  PY_BIN="python3"
fi

exec "${PY_BIN}" "${SCRIPT_DIR}/health_check.py"
