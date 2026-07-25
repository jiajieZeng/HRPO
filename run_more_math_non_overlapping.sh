#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/hrpo/bin/python}"
REPO_ROOT="/root/autodl-tmp/HRPO"
OUTPUT_ROOT="$REPO_ROOT/outputs"
DATASET_ROOT="${DATASET_ROOT:-/root/autodl-tmp/datasets/MATH}"
EXISTING_SELECTED_ANALYSIS_DIR="${EXISTING_SELECTED_ANALYSIS_DIR:-$OUTPUT_ROOT/selected_math_qwen7b}"

EXTRA_QUESTION_COUNT="${EXTRA_QUESTION_COUNT:-6}"
ANSWERS_PER_QUESTION="${ANSWERS_PER_QUESTION:-8}"
QUESTION_PICK_SEED="${QUESTION_PICK_SEED:-20260331}"
QUESTION_SAMPLE_SEED="${QUESTION_SAMPLE_SEED:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-2048}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-3072}"
MEAN_POOL_SIZE="${MEAN_POOL_SIZE:-16}"
STRIDE_K="${STRIDE_K:-10}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%d_%H%M%S)}"

SELECTION_DIR="$OUTPUT_ROOT/math_non_overlapping_dataset_${RUN_TAG}"
OUT_7B="$OUTPUT_ROOT/math_qwen25_7b_multi_answer_traj_extra_${RUN_TAG}"

echo "[setup] repo_root=$REPO_ROOT"
echo "[setup] output_root=$OUTPUT_ROOT"
echo "[setup] dataset_root=$DATASET_ROOT"
echo "[setup] existing_selected_analysis_dir=$EXISTING_SELECTED_ANALYSIS_DIR"
echo "[setup] run_tag=$RUN_TAG"
echo "[setup] extra_question_count=$EXTRA_QUESTION_COUNT answers_per_question=$ANSWERS_PER_QUESTION"
echo "[setup] batch_size=$BATCH_SIZE max_input_length=$MAX_INPUT_LENGTH max_new_tokens=$MAX_NEW_TOKENS"

cd "$REPO_ROOT"

if [[ -e "$SELECTION_DIR" || -e "$OUT_7B" ]]; then
  echo "[error] target path already exists for run_tag=$RUN_TAG" >&2
  exit 1
fi

export REPO_ROOT OUTPUT_ROOT DATASET_ROOT SELECTION_DIR EXTRA_QUESTION_COUNT QUESTION_PICK_SEED EXISTING_SELECTED_ANALYSIS_DIR

"$PYTHON_BIN" - <<'PY'
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from gsm8k_analysis.dataset import load_analysis_dataset

dataset_root = os.environ["DATASET_ROOT"]
output_root = Path(os.environ["OUTPUT_ROOT"])
selection_dir = Path(os.environ["SELECTION_DIR"])
extra_question_count = int(os.environ["EXTRA_QUESTION_COUNT"])
pick_seed = int(os.environ["QUESTION_PICK_SEED"])
existing_selected_analysis_dir = Path(os.environ["EXISTING_SELECTED_ANALYSIS_DIR"])

dataset = load_analysis_dataset(
    dataset_name=dataset_root,
    dataset_config_name="",
    split="test",
    max_samples=None,
)
total = len(dataset)
analysis_metrics_path = existing_selected_analysis_dir / "analysis_metrics.json"
if not analysis_metrics_path.exists():
    raise SystemExit(f"[error] missing required analysis_metrics.json: {analysis_metrics_path}")

metrics_payload = json.loads(analysis_metrics_path.read_text(encoding="utf-8"))
selected_entries: list[tuple[int, int]] = []
for question_id, question_payload in metrics_payload.items():
    if not isinstance(question_payload, dict):
        continue
    if "dataset_index" not in question_payload:
        continue
    selected_entries.append((int(question_id), int(question_payload["dataset_index"])))

if not selected_entries:
    raise SystemExit(f"[error] no dataset_index found in {analysis_metrics_path}")

selected_entries.sort()
existing_indices = [dataset_index for _, dataset_index in selected_entries]

used_indices: set[int] = set(existing_indices)
used_sources: dict[int, list[str]] = {int(index): [str(existing_selected_analysis_dir)] for index in existing_indices}

for summary_path in sorted(output_root.rglob("summary.json")):
    if not summary_path.parent.name.startswith("math_qwen25_7b_multi_answer_traj"):
        continue
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    indices = payload.get("summary", {}).get("sampled_dataset_indices", [])
    for index in indices:
        index_int = int(index)
        used_indices.add(index_int)
        used_sources.setdefault(index_int, []).append(str(summary_path.parent))

available_by_level: dict[int, list[int]] = defaultdict(list)
for index in range(total):
    if index in used_indices:
        continue
    level = int(dataset[index]["level"])
    available_by_level[level].append(index)

if not available_by_level:
    raise SystemExit("[error] no unused math questions remain for extra selection")

rng = random.Random(pick_seed)
for indices in available_by_level.values():
    rng.shuffle(indices)

level_order = sorted(available_by_level)
rng.shuffle(level_order)
extra_indices: list[int] = []
extra_level_counts: dict[int, int] = {level: 0 for level in level_order}

while len(extra_indices) < extra_question_count:
    progressed = False
    for level in level_order:
        pool = available_by_level[level]
        if not pool:
            continue
        extra_indices.append(pool.pop())
        extra_level_counts[level] += 1
        progressed = True
        if len(extra_indices) >= extra_question_count:
            break
    if not progressed:
        break

if len(extra_indices) < extra_question_count:
    raise SystemExit(
        f"[error] only found {len(extra_indices)} extra unused questions, fewer than requested {extra_question_count}"
    )

selection_mode = "existing_plus_balanced_level_extra"
chosen_original_indices = existing_indices + extra_indices
sample_size = len(chosen_original_indices)
chosen_rows = []
for dataset_index in chosen_original_indices:
    row = dict(dataset[int(dataset_index)])
    row["original_dataset_index"] = int(dataset_index)
    row["selection_group"] = "existing" if dataset_index in existing_indices else "extra"
    chosen_rows.append(row)

selection_dir.mkdir(parents=True, exist_ok=False)
test_jsonl_path = selection_dir / "test.jsonl"
with test_jsonl_path.open("w", encoding="utf-8") as handle:
    for row in chosen_rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

(selection_dir / "selection_metadata.json").write_text(
    json.dumps(
        {
            "selection_mode": selection_mode,
            "source_dataset_root": dataset_root,
            "total_dataset_size": total,
            "question_pick_seed": pick_seed,
            "existing_question_count": len(existing_indices),
            "requested_extra_question_count": extra_question_count,
            "selected_question_count": sample_size,
            "existing_original_dataset_indices": existing_indices,
            "extra_original_dataset_indices": extra_indices,
            "chosen_original_dataset_indices": chosen_original_indices,
            "difficulty_field": "level",
            "extra_level_counts": {str(level): count for level, count in sorted(extra_level_counts.items()) if count > 0},
            "existing_selected_analysis_dir": str(existing_selected_analysis_dir),
            "existing_selected_analysis_metrics_file": str(analysis_metrics_path),
            "used_original_dataset_indices": sorted(used_indices),
            "used_source_dirs": {str(key): value for key, value in sorted(used_sources.items())},
            "test_jsonl": str(test_jsonl_path),
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print(f"[select] dataset_size={total}")
print(f"[select] selection_mode={selection_mode}")
print(f"[select] existing_indices={existing_indices}")
print(f"[select] extra_level_order={level_order}")
print(f"[select] extra_level_counts={dict(sorted(extra_level_counts.items()))}")
print(f"[select] extra_indices={extra_indices}")
print(f"[select] used_count={len(used_indices)}")
print(f"[select] selected_count={sample_size}")
print(f"[select] selected_original_indices={chosen_original_indices}")
print(f"[select] selection_dir={selection_dir}")

PY

ACTUAL_NUM_QUESTIONS="$("$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

selection_dir = Path(os.environ["SELECTION_DIR"])
payload = json.loads((selection_dir / "selection_metadata.json").read_text(encoding="utf-8"))
print(int(payload["selected_question_count"]))
PY
)"

if [[ "$ACTUAL_NUM_QUESTIONS" -le 0 ]]; then
  echo "[error] selected question count is zero" >&2
  exit 1
fi

patch_original_indices() {
  local output_dir="$1"

  SELECTION_DIR="$SELECTION_DIR" TARGET_OUTPUT_DIR="$output_dir" "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

selection_dir = Path(os.environ["SELECTION_DIR"])
output_dir = Path(os.environ["TARGET_OUTPUT_DIR"])

metadata = json.loads((selection_dir / "selection_metadata.json").read_text(encoding="utf-8"))
mapping = {int(local_index): int(original_index) for local_index, original_index in enumerate(metadata["chosen_original_dataset_indices"])}


def format_metric_value(value):
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def display_prediction(value, max_length=48):
    text = str(value).replace("\\n", " ").replace("\n", " ").strip()
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def mean_numeric_column(answer_records, extractor):
    values = [float(extractor(answer_record)) for answer_record in answer_records]
    return sum(values) / len(values) if values else 0.0


def build_markdown_table(answer_records, columns, mean_columns):
    lines = []
    lines.append("| " + " | ".join(label for label, _ in columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for answer_record in answer_records:
        row = [format_metric_value(extractor(answer_record)) for _, extractor in columns]
        lines.append("| " + " | ".join(row) + " |")
    if mean_columns:
        mean_row = []
        for index, (label, extractor) in enumerate(columns):
            if index == 0:
                mean_row.append("Mean")
            elif label in mean_columns:
                mean_row.append(format_metric_value(mean_numeric_column(answer_records, extractor)))
            else:
                mean_row.append("-")
        lines.append("| " + " | ".join(mean_row) + " |")
    return lines


def extract_token_metric_summary(answer_record):
    token_metrics = answer_record["token_metrics"]
    return {
        "entropy_mean": float(token_metrics["entropy_mean"]),
        "top5_entropy_mean": float(token_metrics["top5_entropy_mean"]),
        "nll_mean": float(token_metrics["nll_mean"]),
        "perplexity": float(token_metrics["perplexity"]),
        "l2_mean": float(token_metrics["l2_mean"]),
        "cosine_mean": float(token_metrics["cosine_mean"]),
        "js_divergence_mean": float(token_metrics["js_divergence_mean"]),
    }


def build_analysis_metrics_manifest(output_dir, question_results, summary):
    manifest = {}
    for question_record in question_results:
        question_id = f"{int(question_record['question_index']):05d}"
        answers_payload = {}
        for answer_record in sorted(question_record["answers"], key=lambda item: int(item["answer_index"])):
            answer_label = f"A{int(answer_record['answer_index'])}"
            answers_payload[answer_label] = {
                "correct": bool(answer_record["correct"]),
                "predicted_answer": answer_record["predicted_answer"],
                "reference_answer": answer_record["reference_answer"],
                "response_tokens": int(answer_record["sequence_lengths"]["response_tokens"]),
                "token_metrics": extract_token_metric_summary(answer_record),
                "hidden_state_metrics": answer_record["hidden_state_metrics"],
            }
        manifest[question_id] = {
            "question_index": int(question_record["question_index"]),
            "dataset_index": int(question_record["dataset_index"]),
            "question": question_record["question"],
            "reference_answer": question_record["reference_answer"],
            "root": str(output_dir),
            "aggregate_token_metrics": question_record["aggregate_token_metrics"],
            "aggregate_hidden_state_metrics": question_record["aggregate_hidden_state_metrics"],
            "question_projection_files": question_record["question_artifacts"]["trajectory_projection_files"],
            "answers": answers_payload,
        }
    manifest["_meta"] = {
        "output_dir": str(output_dir),
        "sampled_question_count": int(summary["sampled_question_count"]),
        "answers_per_question": int(summary["answers_per_question"]),
        "trajectory_variants": list(summary["trajectory_variants"]),
        "trajectory_processing": dict(summary["trajectory_processing"]),
        "aggregate_token_metrics": dict(summary["aggregate_token_metrics"]),
        "aggregate_hidden_state_metrics": dict(summary["aggregate_hidden_state_metrics"]),
    }
    return manifest


def build_rollout_metric_tables_markdown(question_results):
    overview_columns = [
        ("Answer", lambda answer: f"A{int(answer['answer_index'])}"),
        ("Correct", lambda answer: bool(answer["correct"])),
        ("Pred", lambda answer: display_prediction(answer["predicted_answer"])),
        ("RespTokens", lambda answer: int(answer["sequence_lengths"]["response_tokens"])),
        ("MeanPoolPts", lambda answer: int(answer["hidden_state_metrics"]["mean_pool"]["point_count"])),
    ]
    token_raw_columns = [
        ("Answer", lambda answer: f"A{int(answer['answer_index'])}"),
        ("L2Mean", lambda answer: float(answer["token_metrics"]["l2_mean"])),
        ("CosineMean", lambda answer: float(answer["token_metrics"]["cosine_mean"])),
        ("JSMean", lambda answer: float(answer["token_metrics"]["js_divergence_mean"])),
        ("RawEntropy", lambda answer: float(answer["hidden_state_metrics"]["raw"]["entropy"])),
        ("RawERank", lambda answer: float(answer["hidden_state_metrics"]["raw"]["effective_rank"])),
        ("RawAnisotropy", lambda answer: float(answer["hidden_state_metrics"]["raw"]["anisotropy"])),
        ("RawID", lambda answer: float(answer["hidden_state_metrics"]["raw"]["intrinsic_dimension"])),
    ]
    mean_pool_columns = [
        ("Answer", lambda answer: f"A{int(answer['answer_index'])}"),
        ("MeanPoolEntropy", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["entropy"])),
        ("MeanPoolERank", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["effective_rank"])),
        ("MeanPoolAnisotropy", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["anisotropy"])),
        ("MeanPoolID", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["intrinsic_dimension"])),
        (
            "MeanPoolCosDistSum",
            lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["consecutive_cosine_distance_sum"]),
        ),
        (
            "EndpointMeanCosDist",
            lambda answer: float(
                answer["hidden_state_metrics"]["mean_pool"]["endpoint_mean_cosine_distance_to_other_answers"]
            ),
        ),
    ]

    lines = []
    lines.append("# Rollout Metric Tables")
    lines.append("")
    lines.append("每道题分成概览、Token/Raw 指标、MeanPool 指标三张表；每张表末尾带该题的均值行。")
    lines.append("")
    lines.append("## 指标说明")
    lines.append("")
    lines.append("- `Answer`: 第几条 rollout，`A0/A1/...`。")
    lines.append("- `Correct`: 这一条 rollout 的最终答案是否判对。")
    lines.append("- `Pred`: 模型抽取出的最终答案文本，表里会截断显示。")
    lines.append("- `RespTokens`: 这条 rollout 的 response token 数。")
    lines.append("- `MeanPoolPts`: 这条 rollout 在 `mean_pool` 之后的轨迹点数。")
    lines.append("- `L2Mean`: 相邻 token hidden state 的平均 L2 距离。")
    lines.append("- `CosineMean`: 相邻 token hidden state 的平均 cosine distance，也就是 `1 - cosine similarity`。")
    lines.append("- `JSMean`: 相邻 token 预测分布的平均 Jensen-Shannon divergence。")
    lines.append("- `RawEntropy`: 直接用整条 hidden-state 轨迹矩阵计算的谱熵。")
    lines.append("- `RawERank`: 直接用整条 hidden-state 轨迹矩阵计算的 effective rank。")
    lines.append("- `RawAnisotropy`: 直接用整条 hidden-state 轨迹矩阵计算的各向异性。")
    lines.append("- `RawID`: 直接用整条 hidden-state 轨迹矩阵估计的 intrinsic dimension。")
    lines.append("- `MeanPoolEntropy`: 对 hidden states 做 `mean_pool` 后计算的谱熵。")
    lines.append("- `MeanPoolERank`: 对 hidden states 做 `mean_pool` 后计算的 effective rank。")
    lines.append("- `MeanPoolAnisotropy`: 对 hidden states 做 `mean_pool` 后计算的各向异性。")
    lines.append("- `MeanPoolID`: 对 hidden states 做 `mean_pool` 后估计的 intrinsic dimension。")
    lines.append("- `MeanPoolCosDistSum`: `mean_pool` 后相邻轨迹点的 cosine distance 之和。")
    lines.append("- `EndpointMeanCosDist`: 这条 rollout 的 `mean_pool` 终点向量，到同题其他 rollout 终点向量的平均 cosine distance。")
    lines.append("- `Mean` 行: 该题这一段表里所有 rollout 在对应数值列上的平均值。")
    lines.append("")
    for question_record in question_results:
        question_index = int(question_record["question_index"])
        dataset_index = int(question_record["dataset_index"])
        answer_records = sorted(question_record["answers"], key=lambda item: int(item["answer_index"]))
        lines.append(f"## Q{question_index:05d}")
        lines.append("")
        lines.append(f"- dataset_index: `{dataset_index}`")
        lines.append(f"- reference_answer: `{question_record['reference_answer']}`")
        lines.append(f"- question: {str(question_record['question']).replace('|', '\\|').replace(chr(10), ' ')}")
        lines.append("")
        lines.append("### Overview")
        lines.extend(build_markdown_table(answer_records, overview_columns, {"RespTokens", "MeanPoolPts"}))
        lines.append("")
        lines.append("### Token And Raw")
        lines.extend(
            build_markdown_table(
                answer_records,
                token_raw_columns,
                {"L2Mean", "CosineMean", "JSMean", "RawEntropy", "RawERank", "RawAnisotropy", "RawID"},
            )
        )
        lines.append("")
        lines.append("### MeanPool")
        lines.extend(
            build_markdown_table(
                answer_records,
                mean_pool_columns,
                {
                    "MeanPoolEntropy",
                    "MeanPoolERank",
                    "MeanPoolAnisotropy",
                    "MeanPoolID",
                    "MeanPoolCosDistSum",
                    "EndpointMeanCosDist",
                },
            )
        )
        lines.append("")
    return "\n".join(lines) + "\n"

summary_path = output_dir / "summary.json"
payload = json.loads(summary_path.read_text(encoding="utf-8"))

for local_idx, original_idx in enumerate(payload["summary"].get("sampled_dataset_indices", [])):
    pass

payload["summary"]["sampled_dataset_indices"] = [
    mapping[int(local_index)]
    for local_index in payload["summary"]["sampled_dataset_indices"]
]
payload["summary"]["source_dataset_indices_are_original"] = True
payload["summary"]["selection_metadata_file"] = str(selection_dir / "selection_metadata.json")

for question_record in payload["questions"]:
    local_dataset_index = int(question_record["dataset_index"])
    original_dataset_index = mapping[local_dataset_index]
    question_record["dataset_index"] = original_dataset_index
    question_record.setdefault("metadata", {})
    question_record["metadata"]["original_dataset_index"] = original_dataset_index

    question_dir = Path(question_record["question_dir"])
    question_record_path = question_dir / "question_record.json"
    answer_text_index_path = question_dir / "answer_text_index.json"

    for answer_record in question_record["answers"]:
        answer_record["dataset_index"] = original_dataset_index
        answer_dir = question_dir / "answers" / f"answer_{int(answer_record['answer_index']):02d}"
        answer_record_path = answer_dir / "answer_record.json"
        if answer_record_path.exists():
            answer_payload = json.loads(answer_record_path.read_text(encoding="utf-8"))
            answer_payload["dataset_index"] = original_dataset_index
            answer_record_path.write_text(json.dumps(answer_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if question_record_path.exists():
        stored_question_record = json.loads(question_record_path.read_text(encoding="utf-8"))
        stored_question_record["dataset_index"] = original_dataset_index
        stored_question_record.setdefault("metadata", {})
        stored_question_record["metadata"]["original_dataset_index"] = original_dataset_index
        for answer_record in stored_question_record.get("answers", []):
            answer_record["dataset_index"] = original_dataset_index
        question_record_path.write_text(json.dumps(stored_question_record, indent=2, ensure_ascii=False), encoding="utf-8")

    if answer_text_index_path.exists():
        answer_text_index = json.loads(answer_text_index_path.read_text(encoding="utf-8"))
        answer_text_index["dataset_index"] = original_dataset_index
        for answer_record in answer_text_index.get("answers", []):
            answer_record["dataset_index"] = original_dataset_index
        answer_text_index_path.write_text(json.dumps(answer_text_index, indent=2, ensure_ascii=False), encoding="utf-8")

summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
analysis_metrics_path = output_dir / "analysis_metrics.json"
analysis_metrics_payload = build_analysis_metrics_manifest(
    output_dir=output_dir,
    question_results=payload["questions"],
    summary=payload["summary"],
)
analysis_metrics_path.write_text(
    json.dumps(analysis_metrics_payload, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

metric_tables_path = output_dir / "rollout_metric_tables.md"
metric_tables_path.write_text(
    build_rollout_metric_tables_markdown(payload["questions"]),
    encoding="utf-8",
)
print(f"[patch] output_dir={output_dir}")
PY
}

run_analysis() {
  local model_path="$1"
  local output_dir="$2"

  echo
  echo "[analysis] model=$model_path output_dir=$output_dir"

  "$PYTHON_BIN" "$REPO_ROOT/run_gsm8k_analysis.py" \
    --model_name_or_path "$model_path" \
    --dataset_type math \
    --dataset_name "$SELECTION_DIR" \
    --dataset_split test \
    --output_dir "$output_dir" \
    --num_questions "$ACTUAL_NUM_QUESTIONS" \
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

  patch_original_indices "$output_dir"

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

run_analysis \
  /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  "$OUT_7B"

echo
echo "[done] selection_dir=$SELECTION_DIR"
echo "[done] output_7b=$OUT_7B"
