#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
DATASET_NAME="${DATASET_NAME:-}"
DATASET_CONFIG_NAME="${DATASET_CONFIG_NAME:-}"
DATASET_SPLIT="${DATASET_SPLIT:-test}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031}"

if [[ -z "$DATASET_NAME" ]]; then
  echo "[error] DATASET_NAME must point to the same MATH dataset used by the original run." >&2
  exit 1
fi

NUM_QUESTIONS="${NUM_QUESTIONS:-500}"
ANSWERS_PER_QUESTION="${ANSWERS_PER_QUESTION:-8}"
BATCH_SIZE="${BATCH_SIZE:-1}"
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

echo "[setup] repo_root=$REPO_ROOT"
echo "[setup] model_path=$MODEL_PATH"
echo "[setup] dataset_name=$DATASET_NAME split=$DATASET_SPLIT"
echo "[setup] output_dir=$OUTPUT_DIR"
echo "[setup] num_questions=$NUM_QUESTIONS"
echo "[setup] answers_per_question=$ANSWERS_PER_QUESTION"

cd "$REPO_ROOT"

"$PYTHON_BIN" "$REPO_ROOT/migrate_save_only_output_layout.py" \
  --output_dir "$OUTPUT_DIR" \
  --answers_per_question "$ANSWERS_PER_QUESTION"

COMPLETED_PREFIX="$("$PYTHON_BIN" - <<'PY' "$OUTPUT_DIR" "$ANSWERS_PER_QUESTION"
import json
import pathlib
import sys

output_dir = pathlib.Path(sys.argv[1]).resolve()
answers_per_question = int(sys.argv[2])
questions_dir = output_dir / "questions"

def complete(question_dir: pathlib.Path) -> bool:
    qrec = question_dir / "question_record.json"
    if not qrec.exists():
        return False
    for answer_index in range(answers_per_question):
        answer_dir = question_dir / "answers" / f"answer_{answer_index:02d}"
        required = [
            answer_dir / "answer_record.json",
            answer_dir / "response_hidden_states.pt",
            answer_dir / "raw_response.txt",
            answer_dir / "trimmed_response.txt",
            answer_dir / "raw_state_mapping.json",
        ]
        if not all(path.exists() for path in required):
            return False
    return True

question_dirs = sorted(path for path in questions_dir.glob("question_*") if path.is_dir())
seen_complete_after_gap = False
prefix = 0
for index in range(500000):
    question_dir = questions_dir / f"question_{index:05d}"
    if complete(question_dir):
        if seen_complete_after_gap:
            raise SystemExit(f"non-contiguous complete question detected: {question_dir}")
        prefix += 1
        continue
    later_complete = any(complete(path) for path in question_dirs if path.name > question_dir.name)
    if later_complete:
        raise SystemExit(f"found complete questions after a gap starting at {question_dir}")
    break
print(prefix)
PY
)"

if [[ "$COMPLETED_PREFIX" -gt "$NUM_QUESTIONS" ]]; then
  echo "[error] completed prefix exceeds requested num_questions: $COMPLETED_PREFIX > $NUM_QUESTIONS" >&2
  exit 1
fi

REMAINING_QUESTIONS=$((NUM_QUESTIONS - COMPLETED_PREFIX))
echo "[setup] completed_prefix=$COMPLETED_PREFIX"
echo "[setup] remaining_questions=$REMAINING_QUESTIONS"

if [[ "$REMAINING_QUESTIONS" -gt 0 ]]; then
  "$PYTHON_BIN" "$REPO_ROOT/run_gsm8k_analysis.py" \
    --model_name_or_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --dataset_type math \
    --dataset_name "$DATASET_NAME" \
    --dataset_config_name "$DATASET_CONFIG_NAME" \
    --dataset_split "$DATASET_SPLIT" \
    --num_questions "$NUM_QUESTIONS" \
    --question_index_start "$COMPLETED_PREFIX" \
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
    --save_only \
    --trust_remote_code
fi

"$PYTHON_BIN" "$REPO_ROOT/rebuild_save_only_summary.py" \
  --output_dir "$OUTPUT_DIR" \
  --answers_per_question "$ANSWERS_PER_QUESTION" \
  --model_name_or_path "$MODEL_PATH" \
  --dataset_type math \
  --dataset_name "$DATASET_NAME" \
  --dataset_config_name "$DATASET_CONFIG_NAME" \
  --dataset_split "$DATASET_SPLIT" \
  --question_sample_seed "$QUESTION_SAMPLE_SEED" \
  --mean_pool_size "$MEAN_POOL_SIZE" \
  --stride_k "$STRIDE_K"

echo "[done] output_dir=$OUTPUT_DIR"
echo "[done] resumed_from_question_index=$COMPLETED_PREFIX"
