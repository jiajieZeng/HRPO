#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="${PYTHON}"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
elif [[ -x /root/miniconda3/bin/python ]]; then
  PYTHON_BIN="/root/miniconda3/bin/python"
else
  echo "Cannot find a Python interpreter. Set PYTHON=/path/to/python and retry." >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" -m vis.app --host "${HOST}" --port "${PORT}" "$@"
