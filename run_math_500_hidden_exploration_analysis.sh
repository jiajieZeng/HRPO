#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <run_dir> [extra args for analyze_rollout_hidden_exploration.py]"
  exit 1
fi

RUN_DIR="$1"
shift

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" "$REPO_ROOT/analysis_scripts/analyze_rollout_hidden_exploration.py" \
  --run-dir "${RUN_DIR}" \
  "$@"
