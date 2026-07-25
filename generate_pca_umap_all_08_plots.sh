#!/usr/bin/env bash

set -euo pipefail

DEFAULT_ANALYSIS_DIRS=(
  "/root/autodl-tmp/HRPO/outputs/gsm8k_qwen25_3b_multi_answer_traj"
  "/root/autodl-tmp/HRPO/outputs/gsm8k_qwen25_7b_multi_answer_traj"
  "/root/autodl-tmp/HRPO/outputs/math_qwen25_3b_multi_answer_traj"
  "/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_multi_answer_traj"
)

run_one() {
  local analysis_dir="$1"
  local output_dir="${2:-$analysis_dir/trajectory_plots}"

  if [ ! -d "$analysis_dir" ]; then
    echo "analysis_dir not found: $analysis_dir" >&2
    return 1
  fi

  if [ ! -f "$analysis_dir/summary.json" ]; then
    echo "summary.json not found under: $analysis_dir" >&2
    return 1
  fi

  echo "[run] analysis_dir=$analysis_dir"
  echo "[run] output_dir=$output_dir"

  python /root/autodl-tmp/HRPO/plot_gsm8k_question_trajectories.py     --analysis_dir "$analysis_dir"     --output_dir "$output_dir"     --projection_methods pca umap     --coordinate_smooth_window 5     --coordinate_smooth_rounds 2
}

if [ "$#" -eq 0 ]; then
  for analysis_dir in "${DEFAULT_ANALYSIS_DIRS[@]}"; do
    run_one "$analysis_dir"
  done
  exit 0
fi

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 [ANALYSIS_DIR [OUTPUT_DIR]]" >&2
  echo "No arguments: run gsm8k/math x 3b/7b default analysis dirs." >&2
  echo "Example: $0 /root/autodl-tmp/HRPO/outputs/gsm8k_qwen25_7b_multi_answer_traj" >&2
  exit 1
fi

run_one "$1" "${2:-}"
