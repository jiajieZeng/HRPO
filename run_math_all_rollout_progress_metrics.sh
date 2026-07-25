#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/hrpo/bin/python}"
REPO_ROOT="/root/autodl-tmp/HRPO"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/Qwen2.5-7B-Instruct}"
DATASET_NAME="${DATASET_NAME:-/root/autodl-tmp/datasets/MATH}"
DATASET_CONFIG_NAME="${DATASET_CONFIG_NAME:-}"
DATASET_SPLIT="${DATASET_SPLIT:-test}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs}"

ANSWERS_PER_QUESTION="${ANSWERS_PER_QUESTION:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-2048}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-3072}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
HIDDEN_STATE_SAVE_DTYPE="${HIDDEN_STATE_SAVE_DTYPE:-float16}"
MEAN_POOL_SIZE="${MEAN_POOL_SIZE:-16}"
STRIDE_K="${STRIDE_K:-10}"
QUESTION_SAMPLE_SEED="${QUESTION_SAMPLE_SEED:-20260406}"
PROGRESS_POINTS="${PROGRESS_POINTS:-41}"
MAX_ROLLOUTS_PER_GROUP="${MAX_ROLLOUTS_PER_GROUP:-256}"
PRE_POOL_SEGMENT_SIZE="${PRE_POOL_SEGMENT_SIZE:-1}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%d_%H%M%S)}"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/math_qwen25_7b_all_rollout_progress_${RUN_TAG}}"
PLOT_DIR="${PLOT_DIR:-$OUTPUT_DIR/progress_metric_plots}"

echo "[setup] repo_root=$REPO_ROOT"
echo "[setup] model_path=$MODEL_PATH"
echo "[setup] dataset_name=$DATASET_NAME split=$DATASET_SPLIT"
echo "[setup] output_dir=$OUTPUT_DIR"

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "[error] output already exists: $OUTPUT_DIR" >&2
  exit 1
fi

cd "$REPO_ROOT"

export DATASET_NAME DATASET_CONFIG_NAME DATASET_SPLIT

QUESTION_COUNT="$("$PYTHON_BIN" - <<'PY'
import os

from gsm8k_analysis.dataset import load_analysis_dataset

dataset = load_analysis_dataset(
    dataset_name=os.environ["DATASET_NAME"],
    dataset_config_name=os.environ["DATASET_CONFIG_NAME"],
    split=os.environ["DATASET_SPLIT"],
    max_samples=None,
)
print(len(dataset))
PY
)"

if [[ "$QUESTION_COUNT" -le 0 ]]; then
  echo "[error] dataset is empty" >&2
  exit 1
fi

echo "[setup] question_count=$QUESTION_COUNT"
echo "[setup] answers_per_question=$ANSWERS_PER_QUESTION"

"$PYTHON_BIN" "$REPO_ROOT/run_gsm8k_analysis.py" \
  --model_name_or_path "$MODEL_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --dataset_type math \
  --dataset_name "$DATASET_NAME" \
  --dataset_config_name "$DATASET_CONFIG_NAME" \
  --dataset_split "$DATASET_SPLIT" \
  --num_questions "$QUESTION_COUNT" \
  --question_sample_seed "$QUESTION_SAMPLE_SEED" \
  --answers_per_question "$ANSWERS_PER_QUESTION" \
  --batch_size "$BATCH_SIZE" \
  --max_input_length "$MAX_INPUT_LENGTH" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --do_sample \
  --temperature "$TEMPERATURE" \
  --top_p "$TOP_P" \
  --torch_dtype "$TORCH_DTYPE" \
  --device_map "$DEVICE_MAP" \
  --hidden_state_save_dtype "$HIDDEN_STATE_SAVE_DTYPE" \
  --mean_pool_size "$MEAN_POOL_SIZE" \
  --stride_k "$STRIDE_K" \
  --trust_remote_code

"$PYTHON_BIN" "$REPO_ROOT/analysis_scripts/plot_math_rollout_progress_metrics.py" \
  --summary_json "$OUTPUT_DIR/summary.json" \
  --output_dir "$PLOT_DIR" \
  --progress_points "$PROGRESS_POINTS" \
  --max_rollouts_per_group "$MAX_ROLLOUTS_PER_GROUP" \
  --pre_pool_segment_size "$PRE_POOL_SEGMENT_SIZE" \
  --label_source recompute

echo "[done] output_dir=$OUTPUT_DIR"
echo "[done] plot_dir=$PLOT_DIR"
