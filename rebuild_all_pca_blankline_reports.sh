#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/hrpo/bin/python}"
REPO_ROOT="/root/autodl-tmp/HRPO"
OUTPUT_ROOT="$REPO_ROOT/outputs"

NUM_QUESTIONS="${NUM_QUESTIONS:-8}"
ANSWERS_PER_QUESTION="${ANSWERS_PER_QUESTION:-8}"
QUESTION_SAMPLE_SEED="${QUESTION_SAMPLE_SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-2048}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-3072}"
MEAN_POOL_SIZE="${MEAN_POOL_SIZE:-16}"
STRIDE_K="${STRIDE_K:-10}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"

REPORT_MD="$OUTPUT_ROOT/trajectory_trust_report_pca.md"
REPORT_JSON="$OUTPUT_ROOT/trajectory_trust_report_pca.json"

run_analysis() {
  local model_path="$1"
  local dataset_type="$2"
  local dataset_name="$3"
  local output_dir="$4"

  echo
  echo "[analysis] model=$model_path dataset_type=$dataset_type output_dir=$output_dir"

  rm -rf "$output_dir"

  "$PYTHON_BIN" "$REPO_ROOT/run_gsm8k_analysis.py" \
    --model_name_or_path "$model_path" \
    --dataset_type "$dataset_type" \
    --dataset_name "$dataset_name" \
    --dataset_split test \
    --output_dir "$output_dir" \
    --num_questions "$NUM_QUESTIONS" \
    --answers_per_question "$ANSWERS_PER_QUESTION" \
    --question_sample_seed "$QUESTION_SAMPLE_SEED" \
    --batch_size "$BATCH_SIZE" \
    --max_input_length "$MAX_INPUT_LENGTH" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --do_sample \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --mean_pool_size "$MEAN_POOL_SIZE" \
    --stride_k "$STRIDE_K" \
    --trust_remote_code \
    --torch_dtype "$TORCH_DTYPE" \
    --device_map "$DEVICE_MAP"

  "$PYTHON_BIN" "$REPO_ROOT/export_question_answer_texts.py" \
    --analysis_dir "$output_dir"

  PYTHONWARNINGS=ignore::FutureWarning "$PYTHON_BIN" \
    "$REPO_ROOT/plot_gsm8k_question_trajectories.py" \
    --analysis_dir "$output_dir" \
    --output_dir "$output_dir/trajectory_plots" \
    --projection_methods pca \
    --coordinate_smooth_window 5 \
    --coordinate_smooth_rounds 2
}

echo "[setup] repo_root=$REPO_ROOT"
echo "[setup] output_root=$OUTPUT_ROOT"
echo "[setup] batch_size=$BATCH_SIZE max_input_length=$MAX_INPUT_LENGTH max_new_tokens=$MAX_NEW_TOKENS"
echo "[setup] newline segmentation is blank-line based (split on \\n\\n)"
echo "[setup] fixed/equal-length segmentation is the existing mean_pool_before/after family"

run_analysis \
  /root/autodl-tmp/models/Qwen2.5-3B-Instruct \
  gsm8k \
  /root/autodl-tmp/datasets/gsm8k \
  "$OUTPUT_ROOT/gsm8k_qwen25_3b_multi_answer_traj"

run_analysis \
  /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  gsm8k \
  /root/autodl-tmp/datasets/gsm8k \
  "$OUTPUT_ROOT/gsm8k_qwen25_7b_multi_answer_traj"

run_analysis \
  /root/autodl-tmp/models/Qwen2.5-3B-Instruct \
  math \
  /root/autodl-tmp/datasets/MATH \
  "$OUTPUT_ROOT/math_qwen25_3b_multi_answer_traj"

run_analysis \
  /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  math \
  /root/autodl-tmp/datasets/MATH \
  "$OUTPUT_ROOT/math_qwen25_7b_multi_answer_traj"

echo
echo "[report] recomputing PCA retain/loss/trust report"

PYTHONWARNINGS=ignore::FutureWarning "$PYTHON_BIN" \
  "$REPO_ROOT/summarize_trajectory_trust.py" \
  --methods pca \
  --output_md "$REPORT_MD" \
  --output_json "$REPORT_JSON"

echo
echo "[done] report_md=$REPORT_MD"
echo "[done] report_json=$REPORT_JSON"
