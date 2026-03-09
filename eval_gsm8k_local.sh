#!/usr/bin/env bash
set -euo pipefail

# =========================
# 显式写死配置（需要换 checkpoint 时，直接改这里）
# =========================
PROJECT_ROOT="/root/autodl-tmp/HRPO"
MODEL_PATH="/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct"
DATASET_ROOT="/root/autodl-tmp/datasets/gsm8k"
# 评测模式：
# - lora: 评测 LoRA adapter（需要 CHECKPOINT_PATH）
# - base: 只评测基础模型（忽略 CHECKPOINT_PATH）
EVAL_MODE="base"
CHECKPOINT_PATH="/root/autodl-tmp/HRPO/experiments/Qwen2.5-1.5B-Instruct-gsm8k-group4-lora32-rmin0.98-temp0.5/checkpoint-500"
TEMPERATURE=0.5
SPEED_ONLY=1

# A800 单卡评测
CUDA_DEVICES=0
BATCH_SIZE=16

if [[ ! -d "$PROJECT_ROOT" ]]; then
  echo "[ERROR] PROJECT_ROOT not found: $PROJECT_ROOT"
  exit 1
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# Avoid libgomp startup warning if host env sets invalid OMP_NUM_THREADS.
if [[ -z "${OMP_NUM_THREADS:-}" || ! "${OMP_NUM_THREADS}" =~ ^[1-9][0-9]*$ ]]; then
  export OMP_NUM_THREADS=1
fi

# 本地离线评测（模型和数据都走本地目录）
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

if [[ ! -e "$MODEL_PATH" ]]; then
  echo "[ERROR] MODEL_PATH not found: $MODEL_PATH"
  exit 1
fi
if [[ ! -e "$DATASET_ROOT" ]]; then
  echo "[ERROR] DATASET_ROOT not found: $DATASET_ROOT"
  exit 1
fi
if [[ "$EVAL_MODE" != "lora" && "$EVAL_MODE" != "base" ]]; then
  echo "[ERROR] EVAL_MODE must be 'lora' or 'base', got: $EVAL_MODE"
  exit 1
fi

EXTRA_ARGS=(
  --model_path "$MODEL_PATH"
  --batch_size "$BATCH_SIZE"
  --dataset_root "$DATASET_ROOT"
  --temperature "$TEMPERATURE"
)

if [[ "$SPEED_ONLY" == "1" ]]; then
  EXTRA_ARGS+=(--speed_only)
fi

if [[ "$EVAL_MODE" == "lora" ]]; then
  if [[ ! -d "$CHECKPOINT_PATH" ]]; then
    echo "[ERROR] CHECKPOINT_PATH directory not found: $CHECKPOINT_PATH"
    exit 1
  fi
  if [[ ! -f "$CHECKPOINT_PATH/adapter_model.safetensors" ]]; then
    echo "[ERROR] adapter_model.safetensors not found in: $CHECKPOINT_PATH"
    echo "[ERROR] Please point CHECKPOINT_PATH to a valid checkpoint-* directory."
    exit 1
  fi
  EXTRA_ARGS+=(--checkpoint_path "$CHECKPOINT_PATH")
fi

echo "[INFO] PROJECT_ROOT=$PROJECT_ROOT"
echo "[INFO] EVAL_MODE=$EVAL_MODE"
echo "[INFO] CHECKPOINT_PATH=$CHECKPOINT_PATH"
echo "[INFO] MODEL_PATH=$MODEL_PATH"
echo "[INFO] DATASET_ROOT=$DATASET_ROOT"
echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_DEVICES"
echo "[INFO] BATCH_SIZE=$BATCH_SIZE"
echo "[INFO] TEMPERATURE=$TEMPERATURE"
echo "[INFO] SPEED_ONLY=$SPEED_ONLY"
echo "[INFO] OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "[INFO] HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo "[INFO] HF_DATASETS_OFFLINE=$HF_DATASETS_OFFLINE"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" python eval_gsm8k.py "${EXTRA_ARGS[@]}"
