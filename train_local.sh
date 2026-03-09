#!/usr/bin/env bash
set -euo pipefail

# Required paths
PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/HRPO}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct}"
DATASET_ROOT="${DATASET_ROOT:-/root/autodl-tmp/datasets/gsm8k}"

# Training args
CUDA_DEVICES="${CUDA_DEVICES:-0}"
RESIDUAL_R_MIN="${RESIDUAL_R_MIN:-0.98}"
GROUP_SIZE="${GROUP_SIZE:-4}"
LORA_RANK="${LORA_RANK:-32}"
TEMPERATURE="${TEMPERATURE:-0.5}"
USE_THINKING_RESIDUAL="${USE_THINKING_RESIDUAL:-0}"

if [[ ! -d "$PROJECT_ROOT" ]]; then
  echo "[ERROR] PROJECT_ROOT not found: $PROJECT_ROOT"
  exit 1
fi
if [[ ! -e "$MODEL_PATH" ]]; then
  echo "[ERROR] MODEL_PATH not found: $MODEL_PATH"
  exit 1
fi
if [[ ! -e "$DATASET_ROOT" ]]; then
  echo "[ERROR] DATASET_ROOT not found: $DATASET_ROOT"
  exit 1
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# Avoid libgomp startup warning if host env sets invalid OMP_NUM_THREADS.
if [[ -z "${OMP_NUM_THREADS:-}" || ! "${OMP_NUM_THREADS}" =~ ^[1-9][0-9]*$ ]]; then
  export OMP_NUM_THREADS=1
fi

# Offline mode: only local model/dataset
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

# W&B setup:
# - Set your key below to hardcode it into this script.
# - If WANDB_API_KEY env is already set, it takes priority.
HARDCODED_WANDB_API_KEY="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"
if [[ -z "${WANDB_API_KEY:-}" && -n "$HARDCODED_WANDB_API_KEY" ]]; then
  export WANDB_API_KEY="$HARDCODED_WANDB_API_KEY"
fi

# - If WANDB_API_KEY is available, use online logging.
# - If not, disable W&B to avoid interactive prompts.
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
  if command -v wandb >/dev/null 2>&1; then
    wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1 || true
  fi
else
  export WANDB_MODE=disabled
fi

# Unsloth hard requirement: unsloth_zoo must be installed in current env.
if ! python -c "import importlib.metadata as m; m.version('unsloth_zoo')" >/dev/null 2>&1; then
  echo "[ERROR] Missing dependency: unsloth_zoo"
  echo "[ERROR] Install first: pip install --upgrade --no-cache-dir --no-deps unsloth_zoo"
  exit 1
fi

echo "[INFO] PROJECT_ROOT=$PROJECT_ROOT"
echo "[INFO] MODEL_PATH=$MODEL_PATH"
echo "[INFO] DATASET_ROOT=$DATASET_ROOT"
echo "[INFO] WANDB_MODE=$WANDB_MODE"
echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_DEVICES"
echo "[INFO] OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "[INFO] USE_THINKING_RESIDUAL=$USE_THINKING_RESIDUAL"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" python hrpo_gsm8k.py \
  --model_name "$MODEL_PATH" \
  --dataset_root "$DATASET_ROOT" \
  --residual_r_min "$RESIDUAL_R_MIN" \
  --group_size "$GROUP_SIZE" \
  --lora_rank "$LORA_RANK" \
  --use_thinking_residual "$USE_THINKING_RESIDUAL"
