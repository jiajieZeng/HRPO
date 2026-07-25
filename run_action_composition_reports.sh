#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <run_dir> [report_dir]" >&2
  exit 1
fi

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
HRPO_RUN_DIR="$(cd -- "$1" && pwd)"
HRPO_REPORT_DIR="${2:-$HRPO_RUN_DIR/hidden_state_action_composition_report}"
BUNDLE_DIR="$HRPO_RUN_DIR/first_round_exploration_bundle_20260407"
LABELS_PATH="$BUNDLE_DIR/report_data/llm_labels_500q.json"

export HRPO_RUN_DIR HRPO_REPORT_DIR

if [[ ! -f "$BUNDLE_DIR/report_data/answer_features.csv" ]]; then
  echo "[error] missing first-round bundle: $BUNDLE_DIR" >&2
  echo "Run analysis_scripts/prepare_500q_analysis_bundle.py first." >&2
  exit 1
fi

if [[ ! -f "$LABELS_PATH" ]]; then
  echo "[error] missing semantic labels: $LABELS_PATH" >&2
  echo "Run analysis_scripts/label_rollout_answers_with_llm.py first." >&2
  exit 1
fi

echo "[setup] run_dir=$HRPO_RUN_DIR"
echo "[setup] bundle_dir=$BUNDLE_DIR"
echo "[setup] report_dir=$HRPO_REPORT_DIR"

"$PYTHON_BIN" "$REPO_ROOT/analysis_scripts/generate_hidden_state_talks_report.py" \
  --run-dir "$HRPO_RUN_DIR" \
  --bundle-dir "$BUNDLE_DIR" \
  --output-dir "$HRPO_REPORT_DIR"

scripts=(
  generate_intuitive_action_report.py
  generate_semantic_pair_report_500q.py
  generate_semantic_pair_report_500q_pool005.py
  generate_semantic_pair_report_500q_pool005_prefix.py
  generate_semantic_pair_report_500q_paragraph_prefix.py
  generate_semantic_pair_report_500q_paragraph_pool.py
  generate_semantic_pair_report_500q_paragraph_prefix_10bin.py
  generate_semantic_pair_report_500q_paragraph_pool_10bin.py
  generate_semantic_pair_report_500q_progress01.py
  generate_semantic_pair_report_500q_pool01.py
  generate_semantic_text_pair_reports_18_19.py
  generate_semantic_text_pair_reports_20_21_qwen3.py
  generate_semantic_pair_report_500q_paragraph_pool_10bin_qprog_centered.py
  generate_semantic_pair_report_500q_paragraph_pool_lastpad.py
  generate_semantic_pair_report_500q_paragraph_pool_lastpad_normlen.py
  generate_semantic_pair_report_500q_paragraph_pool_10bin_v2.py
  generate_15_add_semantic_pair_counterexample_text_report.py
  generate_15_add2_semantic_pair_success_text_report.py
  generate_route_pair_report_500q_paragraph_pool_10bin_v1.py
  generate_path_pair_report_500q_paragraph_pool_10bin_v1.py
)

for script in "${scripts[@]}"; do
  echo "[run] $script"
  "$PYTHON_BIN" "$REPO_ROOT/analysis_scripts/$script"
done

echo "[done] report_dir=$HRPO_REPORT_DIR"

