#!/usr/bin/env bash

set -euo pipefail

TARGET_DIR="${1:-}"
DRY_RUN="${DRY_RUN:-1}"
ARCHIVE_SUBDIR="${ARCHIVE_SUBDIR:-non_shared_newline_plots}"

if [[ -z "$TARGET_DIR" ]]; then
  echo "Usage: $0 /root/autodl-tmp/HRPO/outputs/math_qwen25_7b_multi_answer_traj_extra_2026..."
  echo "Optional: DRY_RUN=0 $0 <target_dir>"
  exit 1
fi

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "[error] target dir not found: $TARGET_DIR" >&2
  exit 1
fi

ARCHIVE_DIR="$TARGET_DIR/$ARCHIVE_SUBDIR"

echo "[info] target_dir=$TARGET_DIR"
echo "[info] dry_run=$DRY_RUN"
echo "[info] archive_dir=$ARCHIVE_DIR"
echo

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$ARCHIVE_DIR"
fi

find "$TARGET_DIR" -type f -name '*.png' | while read -r file; do
  if [[ "$file" == "$ARCHIVE_DIR"/* ]]; then
    continue
  fi

  base="$(basename "$file")"

  if [[ "$base" == *"question_shared_newline_mean_pool_before"* ]] || \
     [[ "$base" == *"question_shared_newline_mean_pool_after"* ]]; then
    echo "[keep] $file"
    continue
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[move] $file -> $ARCHIVE_DIR/"
  else
    mv "$file" "$ARCHIVE_DIR/"
    echo "[moved] $file -> $ARCHIVE_DIR/"
  fi
done
