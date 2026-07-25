from __future__ import annotations

import json
import math
import re
import shutil
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as base  # noqa: E402


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
REPORT_DIR = Path(os.environ.get("HRPO_REPORT_DIR", str(RUN_DIR / "hidden_state_action_composition_report_20260407")))
PLOTS_SUBDIR = "plots_paragraph_pool_10bin_qprog_centered"
PLOTS_DIR = REPORT_DIR / PLOTS_SUBDIR
REPORT_DATA_DIR = REPORT_DIR / "report_data"
SCRIPTS_DIR = REPORT_DIR / "scripts"

FULL_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
DOC_PATH = REPORT_DIR / "22_semantic_pair_report_500q_paragraph_pool_10bin_qprog_centered.md"
SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_paragraph_pool_10bin_qprog_centered_summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_semantic_pair_report_500q_paragraph_pool_10bin_qprog_centered.py"
REPRESENTATIVE_TRI_TYPE_QUESTIONS = ["question_00442", "question_00487", "question_00161"]

ALIGN_SEGMENTS = 10
ALIGN_BIN_STARTS = [idx / float(ALIGN_SEGMENTS) for idx in range(ALIGN_SEGMENTS)]
ALIGN_BIN_CENTERS = [(idx + 0.5) / float(ALIGN_SEGMENTS) for idx in range(ALIGN_SEGMENTS)]
EARLY_INDICES = [idx for idx, start in enumerate(ALIGN_BIN_STARTS) if start <= 0.30]
MIDLATE_INDICES = [idx for idx, start in enumerate(ALIGN_BIN_STARTS) if start >= 0.35]
LATE_INDICES = [idx for idx, start in enumerate(ALIGN_BIN_STARTS) if start >= 0.70]


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.5))


def scalar_summary(curve: list[float]) -> dict[str, float]:
    return {
        "early": mean([curve[idx] for idx in EARLY_INDICES]),
        "midlate": mean([curve[idx] for idx in MIDLATE_INDICES]),
        "late": mean([curve[idx] for idx in LATE_INDICES]),
        "endpoint": curve[-1],
    }


_QUESTION_RECORD_CACHE: dict[str, dict] = {}
_PARAGRAPH_SPAN_CACHE: dict[str, list[tuple[int, int]]] = {}
_TEXT_PARAGRAPH_COUNT_CACHE: dict[str, int] = {}
_CENTERED_SEQUENCE_CACHE: dict[str, dict[int, torch.Tensor]] = {}


def load_question_record(question_id: str) -> dict:
    cached = _QUESTION_RECORD_CACHE.get(question_id)
    if cached is not None:
        return cached
    record = base.load_question_record(question_id)
    _QUESTION_RECORD_CACHE[question_id] = record
    return record


def answer_record_for_answer(question_id: str, answer_index: int) -> dict:
    record = load_question_record(question_id)
    for answer in record["answers"]:
        if int(answer["answer_index"]) == int(answer_index):
            return answer
    raise KeyError(f"Missing answer record for {question_id} answer {answer_index}")


def hidden_state_file_for_answer(question_id: str, answer_index: int) -> str:
    return str(answer_record_for_answer(question_id, answer_index)["hidden_state_artifacts"]["response_hidden_state_file"])


def raw_mapping_file_for_answer(question_id: str, answer_index: int) -> Path:
    answer_dir = Path(hidden_state_file_for_answer(question_id, answer_index)).parent
    return answer_dir / "raw_state_mapping.json"


def trimmed_text_file_for_answer(question_id: str, answer_index: int) -> Path:
    answer_dir = Path(hidden_state_file_for_answer(question_id, answer_index)).parent
    return answer_dir / "trimmed_response.txt"


def load_raw_response_points(question_id: str, answer_index: int) -> list[dict]:
    mapping = json.loads(raw_mapping_file_for_answer(question_id, answer_index).read_text(encoding="utf-8"))
    points = [point for point in mapping["points"] if point["segment"] == "response"]
    return points


def normalize_text_newline_markers(text: str) -> str:
    return re.sub(r"\\n(?![A-Za-z])", "\n", text)


def split_text_into_paragraphs(text: str) -> list[str]:
    normalized = normalize_text_newline_markers(text)
    return [part for part in re.split(r"\n\s*\n+", normalized) if part.strip()]


def text_paragraph_count_for_answer(question_id: str, answer_index: int) -> int:
    key = f"{question_id}:{answer_index}"
    cached = _TEXT_PARAGRAPH_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    text = trimmed_text_file_for_answer(question_id, answer_index).read_text(encoding="utf-8")
    count = len(split_text_into_paragraphs(text))
    count = max(1, count)
    _TEXT_PARAGRAPH_COUNT_CACHE[key] = count
    return count


def normalize_token_newline_markers(token_text: str) -> str:
    return normalize_text_newline_markers(str(token_text)).replace("Ċ", "\n")


def is_newline_only_token(token_text: str) -> bool:
    stripped = normalize_token_newline_markers(token_text).replace("\n", "").strip()
    return stripped == ""


def trim_span(points: list[dict], start: int, end: int) -> tuple[int, int]:
    while start < end and is_newline_only_token(str(points[start]["token_text"])):
        start += 1
    while end > start and is_newline_only_token(str(points[end - 1]["token_text"])):
        end -= 1
    return start, end


def leading_newline_count(text: str) -> int:
    count = 0
    while count < len(text) and text[count] == "\n":
        count += 1
    return count


def trailing_newline_count(text: str) -> int:
    count = 0
    while count < len(text) and text[len(text) - 1 - count] == "\n":
        count += 1
    return count


def token_has_non_newline_content(text: str) -> bool:
    return text.replace("\n", "").strip() != ""


def paragraph_spans_from_points(points: list[dict]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    current_start = 0
    current_span_has_content = False
    pending_newline_run = 0

    for idx, point in enumerate(points):
        token_text = normalize_token_newline_markers(str(point["token_text"]))
        has_content = token_has_non_newline_content(token_text)
        if not has_content:
            pending_newline_run += token_text.count("\n")
            continue

        if current_span_has_content and pending_newline_run >= 2:
            start, end = trim_span(points, current_start, idx)
            if end > start:
                spans.append((start, end))
            current_start = idx
            current_span_has_content = False
        pending_newline_run = 0

        lead_count = leading_newline_count(token_text)
        if current_span_has_content and lead_count >= 2:
            start, end = trim_span(points, current_start, idx)
            if end > start:
                spans.append((start, end))
            current_start = idx
            current_span_has_content = False

        current_span_has_content = True
        trailing_count = trailing_newline_count(token_text)
        pending_newline_run = trailing_count
        if pending_newline_run >= 2:
            start, end = trim_span(points, current_start, idx + 1)
            if end > start:
                spans.append((start, end))
            current_start = idx + 1
            current_span_has_content = False
            pending_newline_run = 0

    start, end = trim_span(points, current_start, len(points))
    if end > start:
        spans.append((start, end))
    if not spans and points:
        spans = [(0, len(points))]
    return spans


def paragraph_spans_for_answer(question_id: str, answer_index: int) -> list[tuple[int, int]]:
    key = f"{question_id}:{answer_index}"
    cached = _PARAGRAPH_SPAN_CACHE.get(key)
    if cached is not None:
        return cached
    spans = paragraph_spans_from_points(load_raw_response_points(question_id, answer_index))
    _PARAGRAPH_SPAN_CACHE[key] = spans
    return spans


def load_paragraph_pooled_sequence(question_id: str, answer_index: int) -> torch.Tensor:
    hidden_state_file = hidden_state_file_for_answer(question_id, answer_index)
    tensor = base.load_tensor(hidden_state_file).detach().to(torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    spans = paragraph_spans_for_answer(question_id, answer_index)
    point_count = max(end for _start, end in spans) if spans else int(tensor.size(0))
    if int(tensor.size(0)) != point_count:
        usable = min(int(tensor.size(0)), point_count)
        tensor = tensor[:usable]
        spans = [(start, min(end, usable)) for start, end in spans if start < usable and min(end, usable) > start]
    pooled_rows = []
    for start, end in spans:
        pooled_rows.append(tensor[start:end].mean(dim=0))
    return torch.stack(pooled_rows, dim=0)


def align_paragraph_sequence(paragraph_seq: torch.Tensor) -> torch.Tensor:
    paragraph_seq = paragraph_seq.detach().to(torch.float32)
    count = int(paragraph_seq.size(0))
    if count <= 0:
        raise ValueError("Empty paragraph sequence")
    aligned_rows = []
    for idx in range(ALIGN_SEGMENTS):
        frac = float(idx + 1) / float(ALIGN_SEGMENTS)
        target = max(1, int(math.ceil(frac * count)))
        aligned_rows.append(paragraph_seq[target - 1])
    return torch.stack(aligned_rows, dim=0)


def load_paragraph_aligned_sequence(question_id: str, answer_index: int) -> torch.Tensor:
    paragraph_pooled = load_paragraph_pooled_sequence(question_id, answer_index)
    return align_paragraph_sequence(paragraph_pooled)


def cosine_distance_safe(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.detach().to(torch.float32)
    right = right.detach().to(torch.float32)
    left_norm = float(torch.linalg.norm(left))
    right_norm = float(torch.linalg.norm(right))
    if left_norm < 1e-12 and right_norm < 1e-12:
        return 0.0
    if left_norm < 1e-12 or right_norm < 1e-12:
        return 1.0
    cosine = float(torch.nn.functional.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0), dim=1)[0])
    cosine = max(-1.0, min(1.0, cosine))
    return 1.0 - cosine


def build_question_centered_sequences(answer_rows: list[dict[str, str]]) -> dict[str, dict[int, torch.Tensor]]:
    if _CENTERED_SEQUENCE_CACHE:
        return _CENTERED_SEQUENCE_CACHE
    by_question: dict[str, list[int]] = defaultdict(list)
    for row in answer_rows:
        by_question[row["question_id"]].append(int(row["answer_index"]))
    for question_id, answer_indexes in by_question.items():
        uniq = sorted(set(answer_indexes))
        raw_map = {answer_index: load_paragraph_aligned_sequence(question_id, answer_index) for answer_index in uniq}
        stacked = torch.stack([raw_map[idx] for idx in uniq], dim=0)
        question_progress_mean = stacked.mean(dim=0)
        _CENTERED_SEQUENCE_CACHE[question_id] = {
            idx: raw_map[idx] - question_progress_mean
            for idx in uniq
        }
    return _CENTERED_SEQUENCE_CACHE


def cosine_curve_from_sequences(left: torch.Tensor, right: torch.Tensor) -> list[float]:
    return [cosine_distance_safe(left[idx], right[idx]) for idx in range(ALIGN_SEGMENTS)]


def paragraph_count_for_answer(question_id: str, answer_index: int) -> int:
    return text_paragraph_count_for_answer(question_id, answer_index)


def inferred_paragraph_count_for_answer(question_id: str, answer_index: int) -> int:
    return int(load_paragraph_pooled_sequence(question_id, answer_index).size(0))


def compute_paragraph_alignment_stats(answer_rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    all_text_counts = []
    all_inferred_counts = []
    correct_text_counts = []
    correct_inferred_counts = []
    for row in answer_rows:
        question_id = row["question_id"]
        answer_index = int(row["answer_index"])
        text_count = text_paragraph_count_for_answer(question_id, answer_index)
        inferred_count = inferred_paragraph_count_for_answer(question_id, answer_index)
        all_text_counts.append(text_count)
        all_inferred_counts.append(inferred_count)
        if row["correct"] == "1":
            correct_text_counts.append(text_count)
            correct_inferred_counts.append(inferred_count)

    def build_stats(text_counts: list[int], inferred_counts: list[int]) -> dict[str, float]:
        abs_errors = [abs(int(a) - int(b)) for a, b in zip(text_counts, inferred_counts)]
        exact = [1.0 if int(a) == int(b) else 0.0 for a, b in zip(text_counts, inferred_counts)]
        return {
            "count": len(text_counts),
            "exact_match_fraction": mean(exact),
            "mae": mean([float(x) for x in abs_errors]),
            "text_mean": mean([float(x) for x in text_counts]),
            "text_median": median([float(x) for x in text_counts]),
            "text_min": min(text_counts) if text_counts else 0,
            "text_max": max(text_counts) if text_counts else 0,
            "inferred_mean": mean([float(x) for x in inferred_counts]),
            "inferred_median": median([float(x) for x in inferred_counts]),
        }

    return {
        "all_rollouts": build_stats(all_text_counts, all_inferred_counts),
        "correct_rollouts": build_stats(correct_text_counts, correct_inferred_counts),
    }


def build_pooled_question_rows(answer_rows: list[dict[str, str]], base_question_rows: list[dict]) -> list[dict]:
    question_meta = {row["question_id"]: row for row in base_question_rows}
    by_question: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in answer_rows:
        by_question[row["question_id"]].append(row)

    pooled_question_rows = []
    for question_id, rows in sorted(by_question.items()):
        meta = dict(question_meta[question_id])
        correct_rows = [row for row in rows if row["correct"] == "1"]
        centered_cache = build_question_centered_sequences(answer_rows)[question_id]
        seqs = {
            int(row["answer_index"]): centered_cache[int(row["answer_index"])]
            for row in correct_rows
        }
        paragraph_counts = [paragraph_count_for_answer(question_id, int(row["answer_index"])) for row in rows]

        if int(meta["cluster_count"]) >= 2 and len(correct_rows) >= 2:
            within_curve = []
            between_curve = []
            for bin_idx in range(ALIGN_SEGMENTS):
                within = []
                between = []
                for left_pos in range(len(correct_rows)):
                    for right_pos in range(left_pos + 1, len(correct_rows)):
                        left_row = correct_rows[left_pos]
                        right_row = correct_rows[right_pos]
                        value = cosine_distance_safe(
                            seqs[int(left_row["answer_index"])][bin_idx],
                            seqs[int(right_row["answer_index"])][bin_idx],
                        )
                        if left_row["cluster_label"] == right_row["cluster_label"]:
                            within.append(value)
                        else:
                            between.append(value)
                within_curve.append(mean(within))
                between_curve.append(mean(between))
        else:
            within_curve = [0.0 for _ in range(ALIGN_SEGMENTS)]
            between_curve = [0.0 for _ in range(ALIGN_SEGMENTS)]

        meta["within_curve"] = within_curve
        meta["between_curve"] = between_curve
        meta["paragraph_count_mean"] = mean(paragraph_counts)
        meta["paragraph_count_median"] = median(paragraph_counts)
        meta["paragraph_count_min"] = min(paragraph_counts) if paragraph_counts else 0
        meta["paragraph_count_max"] = max(paragraph_counts) if paragraph_counts else 0
        pooled_question_rows.append(meta)
    return pooled_question_rows


def plot_global_within_between_gap(question_rows: list[dict], out_path: Path) -> dict[str, float]:
    multi_rows = [row for row in question_rows if int(row["cluster_count"]) >= 2 and int(row["correct_count"]) >= 2]
    within_curves = np.asarray([row["within_curve"] for row in multi_rows], dtype=np.float64)
    between_curves = np.asarray([row["between_curve"] for row in multi_rows], dtype=np.float64)
    gap_curves = between_curves - within_curves

    within_mean = within_curves.mean(axis=0)
    between_mean = between_curves.mean(axis=0)
    gap_mean = gap_curves.mean(axis=0)
    gap_std = gap_curves.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax = axes[0]
    ax.plot(ALIGN_BIN_CENTERS, within_mean, color="#287271", linewidth=2.4, label="same-route mean")
    ax.plot(ALIGN_BIN_CENTERS, between_mean, color="#c5283d", linewidth=2.4, label="different-route mean")
    ax.set_xlabel("normalized paragraph progress")
    ax.set_ylabel("cosine distance")
    ax.set_title("Q-progress centered paragraph-pooled: same-route vs different-route")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(ALIGN_BIN_CENTERS, gap_mean, color="#ee964b", linewidth=2.4, label="gap = different-route - same-route")
    ax.fill_between(ALIGN_BIN_CENTERS, gap_mean - gap_std, gap_mean + gap_std, color="#ee964b", alpha=0.18)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xlabel("normalized paragraph progress")
    ax.set_ylabel("distance gap")
    ax.set_title("Q-progress centered paragraph-pooled: separation margin")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    gap_midlate = [mean(list((between_curves[idx] - within_curves[idx])[MIDLATE_INDICES[0] :])) for idx in range(len(multi_rows))]
    gap_late = [mean(list((between_curves[idx] - within_curves[idx])[LATE_INDICES[0] :])) for idx in range(len(multi_rows))]
    paragraph_means = [float(row["paragraph_count_mean"]) for row in question_rows]

    return {
        "multi_question_count": len(multi_rows),
        "gap_midlate_mean": mean(gap_midlate),
        "gap_midlate_median": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.5)) if gap_midlate else 0.0,
        "gap_midlate_q25": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.25)) if gap_midlate else 0.0,
        "gap_midlate_q75": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.75)) if gap_midlate else 0.0,
        "gap_midlate_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_midlate]),
        "gap_late_mean": mean(gap_late),
        "gap_late_median": float(np.quantile(np.asarray(gap_late, dtype=np.float64), 0.5)) if gap_late else 0.0,
        "gap_late_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_late]),
        "paragraph_count_mean_over_questions": mean(paragraph_means),
        "paragraph_count_median_over_questions": median(paragraph_means),
    }


def compute_pair_type_stats(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_scalars: dict[str, list[dict[str, float]]] = defaultdict(list)
    paragraph_count_rows: list[dict[str, float | int | str]] = []

    centered_cache = build_question_centered_sequences(answer_rows)
    for block in label_blocks:
        question_id = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = [
            answer_index
            for answer_index, row in sorted(by_question_answer[question_id].items())
            if row["correct"] == "1" and answer_index in labels
        ]
        if len(correct_indexes) < 2:
            continue
        seqs = {idx: centered_cache[question_id][idx] for idx in correct_indexes}
        para_counts = {idx: paragraph_count_for_answer(question_id, idx) for idx in correct_indexes}
        for idx in correct_indexes:
            paragraph_count_rows.append(
                {
                    "question_id": question_id,
                    "answer_index": idx,
                    "paragraph_count": para_counts[idx],
                }
            )

        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                label_left = labels[left]
                label_right = labels[right]
                row_left = by_question_answer[question_id][left]
                row_right = by_question_answer[question_id][right]
                same_family = label_left["method_family"] == label_right["method_family"]
                same_route = row_left["cluster_label"] == row_right["cluster_label"]
                if same_family and same_route:
                    pair_type = "same_family_same_route"
                elif same_family and not same_route:
                    pair_type = "same_family_diff_route"
                else:
                    pair_type = "diff_family"

                curve = cosine_curve_from_sequences(seqs[left], seqs[right])
                pair_type_curves[pair_type].append(curve)
                scalar = scalar_summary(curve)
                scalar["left_paragraph_count"] = float(para_counts[left])
                scalar["right_paragraph_count"] = float(para_counts[right])
                scalar["paragraph_count_gap"] = abs(float(para_counts[left] - para_counts[right]))
                pair_type_scalars[pair_type].append(scalar)

    return {
        "pair_type_curves": {key: [list(map(float, curve)) for curve in value] for key, value in pair_type_curves.items()},
        "pair_type_scalars": pair_type_scalars,
        "paragraph_count_rows": paragraph_count_rows,
    }


def compute_ordering_stats(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    centered_cache = build_question_centered_sequences(answer_rows)
    question_values = []
    for block in label_blocks:
        question_id = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = [
            idx for idx, row in by_question_answer[question_id].items() if row["correct"] == "1" and idx in labels
        ]
        if len(correct_indexes) < 2:
            continue

        seq_cache = {idx: centered_cache[question_id][idx] for idx in correct_indexes}
        type_to_values: dict[str, list[float]] = defaultdict(list)
        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                label_left = labels[left]
                label_right = labels[right]
                row_left = by_question_answer[question_id][left]
                row_right = by_question_answer[question_id][right]
                same_family = label_left["method_family"] == label_right["method_family"]
                same_route = row_left["cluster_label"] == row_right["cluster_label"]
                if same_family and same_route:
                    pair_type = "same_family_same_route"
                elif same_family and not same_route:
                    pair_type = "same_family_diff_route"
                else:
                    pair_type = "diff_family"
                curve = cosine_curve_from_sequences(seq_cache[left], seq_cache[right])
                type_to_values[pair_type].append(mean([curve[idx] for idx in MIDLATE_INDICES]))

        question_values.append(
            {
                "question_id": question_id,
                "same_family_same_route": mean(type_to_values["same_family_same_route"]) if type_to_values["same_family_same_route"] else None,
                "same_family_diff_route": mean(type_to_values["same_family_diff_route"]) if type_to_values["same_family_diff_route"] else None,
                "diff_family": mean(type_to_values["diff_family"]) if type_to_values["diff_family"] else None,
            }
        )

    comparable_same = [row for row in question_values if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None]
    comparable_method = [
        row
        for row in question_values
        if row["diff_family"] is not None and any(row[key] is not None for key in ["same_family_same_route", "same_family_diff_route"])
    ]

    return {
        "question_values": question_values,
        "comparable_same_count": len(comparable_same),
        "comparable_method_count": len(comparable_method),
        "same_diff_gt_same_same_fraction": mean(
            [1.0 if row["same_family_diff_route"] > row["same_family_same_route"] else 0.0 for row in comparable_same]
        ),
        "diff_family_gt_same_family_fraction": mean(
            [
                1.0
                if row["diff_family"] > mean([row[key] for key in ["same_family_same_route", "same_family_diff_route"] if row[key] is not None])
                else 0.0
                for row in comparable_method
            ]
        ),
        "diff_family_gt_same_diff_fraction": mean(
            [1.0 if row["diff_family"] > row["same_family_diff_route"] else 0.0 for row in question_values if row["diff_family"] is not None and row["same_family_diff_route"] is not None]
        ),
    }


def filter_complete_label_blocks(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
) -> tuple[list[dict], list[dict]]:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    kept = []
    skipped = []
    for block in label_blocks:
        question_id = block["question_id"]
        label_indexes = {int(item["answer_index"]) for item in block.get("labels", [])}
        correct_indexes = {
            idx for idx, row in by_question_answer[question_id].items() if row["correct"] == "1"
        }
        missing = sorted(correct_indexes - label_indexes)
        if missing:
            skipped.append(
                {
                    "question_id": question_id,
                    "missing_correct_answer_indexes": missing,
                    "label_count": len(label_indexes),
                    "correct_count": len(correct_indexes),
                }
            )
            continue
        kept.append(block)
    return kept, skipped


def plot_ordering_stats(ordering_stats: dict, out_path: Path) -> None:
    labels = ["same-diff > same-same", "diff-family > same-family", "extra: diff-family > same-diff"]
    values = [
        ordering_stats["same_diff_gt_same_same_fraction"],
        ordering_stats["diff_family_gt_same_family_fraction"],
        ordering_stats["diff_family_gt_same_diff_fraction"],
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    colors = ["#ee964b", "#c5283d", "#287271"]
    ax.bar(range(len(values)), values, color=colors, width=0.68)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0.0, 1.0)
    for idx, value in enumerate(values):
        ax.text(idx, min(0.98, value + 0.03), f"{value * 100:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("question fraction")
    ax.set_title("500 labeled questions: paragraph-pooled per-question ordering")
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pair_type_curves_500(pair_type_curves: dict[str, list[list[float]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        ax.plot(
            ALIGN_BIN_CENTERS,
            curve_mean,
            linewidth=2.4,
            color=base.PAIR_TYPE_COLORS[pair_type],
            label={
                "same_family_same_route": f"same family + same route (n={len(curves)})",
                "same_family_diff_route": f"same family + different route (n={len(curves)})",
                "diff_family": f"different family (n={len(curves)})",
            }[pair_type],
        )
        ax.fill_between(
            ALIGN_BIN_CENTERS,
            curve_mean - curve_std,
            curve_mean + curve_std,
            color=base.PAIR_TYPE_COLORS[pair_type],
            alpha=0.16,
        )
    ax.set_xlabel("normalized paragraph progress")
    ax.set_ylabel("pair cosine distance after q-progress centering")
    ax.set_title("500 labeled questions: q-progress centered paragraph-pooled pair distance curves")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pair_type_summary_500(pair_type_scalars: dict[str, list[dict[str, float]]], out_path: Path) -> dict[str, dict[str, float]]:
    metrics = ["early", "midlate", "late", "endpoint"]
    summary = {}
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2))
    for metric_idx, metric in enumerate(metrics):
        ax = axes[metric_idx]
        heights = []
        colors = []
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            rows = pair_type_scalars[pair_type]
            values = [float(row[metric]) for row in rows]
            summary.setdefault(pair_type, {})[metric] = mean(values)
            heights.append(mean(values))
            colors.append(base.PAIR_TYPE_COLORS[pair_type])
        ax.bar(range(len(heights)), heights, color=colors, width=0.72)
        ax.set_xticks(range(len(heights)))
        ax.set_xticklabels(["same/same", "same/diff", "diff"], rotation=0)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("500 labeled questions: q-progress centered paragraph-pooled average pair distance summaries", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def plot_paragraph_count_histogram(paragraph_count_rows: list[dict[str, float | int | str]], out_path: Path) -> dict[str, float]:
    counts = [int(row["paragraph_count"]) for row in paragraph_count_rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bins = np.arange(0.5, max(counts) + 1.6, 1.0) if counts else np.arange(0.5, 2.0, 1.0)
    ax.hist(counts, bins=bins, color="#4C78A8", alpha=0.9, edgecolor="white")
    ax.set_xlabel("paragraph count per answer")
    ax.set_ylabel("answer count")
    ax.set_title("Correct rollout paragraph-count distribution")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return {
        "count": len(counts),
        "mean": mean([float(x) for x in counts]),
        "median": median([float(x) for x in counts]),
        "min": min(counts) if counts else 0,
        "max": max(counts) if counts else 0,
    }


def add_direction_arrows(ax, xs: np.ndarray, ys: np.ndarray, color: str) -> None:
    if len(xs) < 4:
        return
    arrow_positions = sorted({max(1, len(xs) // 3), max(2, (2 * len(xs)) // 3)})
    for idx in arrow_positions:
        if idx >= len(xs):
            continue
        ax.annotate(
            "",
            xy=(xs[idx], ys[idx]),
            xytext=(xs[idx - 1], ys[idx - 1]),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.8, shrinkA=0, shrinkB=0, alpha=0.9),
        )


def plot_case_pair_curves(case_data: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for idx, pair in enumerate(case_data["pairs"]):
        ax.plot(
            ALIGN_BIN_CENTERS,
            pair["curve"],
            linewidth=2.5,
            color=base.PAIR_PANEL_COLORS[idx % len(base.PAIR_PANEL_COLORS)],
            label=f"{pair['name']}: A{pair['answers'][0]} vs A{pair['answers'][1]}",
        )
    ax.set_xlabel("normalized paragraph progress")
    ax.set_ylabel("pair cosine distance after q-progress centering")
    ax.set_title(f"{case_data['question_id']}: q-progress centered paragraph pair distance curves")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_case_pair_trajectory(case_data: dict, pair: dict, out_path: Path) -> None:
    question_id = case_data["question_id"]
    answer_rows = base.read_csv(base.ANSWER_METRICS_PATH)
    centered_cache = build_question_centered_sequences(answer_rows)[question_id]
    seq_map = {}
    for answer_index in pair["answers"]:
        seq_map[int(answer_index)] = centered_cache[int(answer_index)]

    ordered = [int(pair["answers"][0]), int(pair["answers"][1])]
    projections = base.project_sequences_shared_pca({idx: seq_map[idx] for idx in ordered})

    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    pair_colors = [base.PAIR_PANEL_COLORS[0], base.PAIR_PANEL_COLORS[1]]
    for color, answer_index in zip(pair_colors, ordered):
        coords = projections[answer_index]
        ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=2.4, alpha=0.95, label=f"A{answer_index}")
        add_direction_arrows(ax, coords[:, 0], coords[:, 1], color)
        ax.scatter(coords[0, 0], coords[0, 1], s=34, color=color, marker="o", edgecolors="black", linewidths=0.35)
        ax.scatter(coords[-1, 0], coords[-1, 1], s=46, color=color, marker="X", edgecolors="black", linewidths=0.35)
        ax.text(coords[-1, 0], coords[-1, 1], f"A{answer_index}", fontsize=9)

    ax.set_title(f"{question_id}: {pair['name']} (q-progress centered)")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.24)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def redraw_case_trajectory(question_id: str, by_question_answer: dict[str, dict[int, dict[str, str]]], out_path: Path) -> None:
    record = base.load_question_record(question_id)
    answer_rows = base.read_csv(base.ANSWER_METRICS_PATH)
    centered_cache = build_question_centered_sequences(answer_rows)[question_id]
    hydrated = []
    for answer in record["answers"]:
        answer_index = int(answer["answer_index"])
        hydrated.append(
            {
                "answer_index": answer_index,
                "coords_source": centered_cache[answer_index],
                "cluster_label": by_question_answer[question_id][answer_index]["cluster_label"],
                "correct": by_question_answer[question_id][answer_index]["correct"] == "1",
            }
        )
    sequences = {row["answer_index"]: row["coords_source"] for row in hydrated if row["coords_source"].size(0) > 0}
    projections = base.project_sequences_shared_pca(sequences)

    fig, ax = plt.subplots(figsize=(7, 7))
    for row in hydrated:
        coords = projections[row["answer_index"]]
        cluster_offset = max(0, ord(str(row["cluster_label"])[0]) - ord("A"))
        color = base.CLUSTER_COLORS[cluster_offset % len(base.CLUSTER_COLORS)] if row["correct"] else base.STATUS_COLORS["wrong"]
        linestyle = "-" if row["correct"] else "--"
        ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=2.0, linestyle=linestyle, alpha=0.92)
        ax.scatter(coords[0, 0], coords[0, 1], s=26, color=color, marker="o", edgecolors="black", linewidths=0.3)
        ax.scatter(coords[-1, 0], coords[-1, 1], s=40, color=color, marker="X", edgecolors="black", linewidths=0.3)
        ax.text(coords[-1, 0], coords[-1, 1], f"A{row['answer_index']}", fontsize=8)
    ax.set_title(f"{question_id}: q-progress centered paragraph states")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_case_data(question_id: str, label_block: dict, by_question_answer: dict[str, dict[int, dict[str, str]]]) -> dict:
    record = base.load_question_record(question_id)
    labels = {int(item["answer_index"]): item for item in label_block["labels"]}
    question_answer_rows = by_question_answer[question_id]
    centered_cache = build_question_centered_sequences(base.read_csv(base.ANSWER_METRICS_PATH))[question_id]
    seq_cache = {}
    paragraph_counts = {}
    for answer in record["answers"]:
        answer_index = int(answer["answer_index"])
        seq_cache[answer_index] = centered_cache[answer_index]
        paragraph_counts[answer_index] = paragraph_count_for_answer(question_id, answer_index)

    case_cfg = next(item for item in base.CASE_CONFIG if item["question_id"] == question_id)
    pair_rows = []
    for pair in case_cfg["pairs"]:
        left, right = pair["answers"]
        curve = cosine_curve_from_sequences(seq_cache[left], seq_cache[right])
        pair_rows.append(
            {
                "name": pair["name"],
                "answers": (left, right),
                "curve": curve,
                "summary": scalar_summary(curve),
                "left_family": labels[left]["method_family"],
                "right_family": labels[right]["method_family"],
                "left_cluster": question_answer_rows[left]["cluster_label"],
                "right_cluster": question_answer_rows[right]["cluster_label"],
                "left_paragraph_count": paragraph_counts[left],
                "right_paragraph_count": paragraph_counts[right],
                "trajectory_plot": f"{question_id}_pairtraj_paragraph_pool_{len(pair_rows)}.png",
            }
        )

    return {
        "question_id": question_id,
        "question_text": record["question"],
        "pairs": pair_rows,
    }


def build_markdown(
    global_stats: dict[str, float],
    pair_stats: dict,
    pair_type_summary: dict[str, dict[str, float]],
    ordering_stats: dict,
    case_bundle: list[dict],
    label_question_count: int,
    skipped_blocks: list[dict],
    answer_rows: list[dict[str, str]],
    paragraph_count_stats: dict[str, float],
    paragraph_alignment_stats: dict[str, dict[str, float]],
) -> str:
    rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows.append(
            [
                base.PAIR_TYPE_LABELS_ZH[pair_type],
                str(len(pair_stats["pair_type_scalars"][pair_type])),
                fmt(pair_type_summary[pair_type]["early"]),
                fmt(pair_type_summary[pair_type]["midlate"]),
                fmt(pair_type_summary[pair_type]["late"]),
                fmt(pair_type_summary[pair_type]["endpoint"], 4),
            ]
        )

    total_questions = len({row["question_id"] for row in answer_rows})
    total_rollouts = len(answer_rows)
    total_correct = sum(1 for row in answer_rows if row["correct"] == "1")
    alignment_all = paragraph_alignment_stats["all_rollouts"]
    alignment_correct = paragraph_alignment_stats["correct_rollouts"]

    lines: list[str] = []
    lines.append("# 500 题语义版 Pair 曲线报告（`\\n\\n` 段落 mean-pool + question-progress centered 版）")
    lines.append("")
    lines.append("这份文档延续 [15_semantic_pair_report_500q_paragraph_pool_10bin.md](15_semantic_pair_report_500q_paragraph_pool_10bin.md) 的三类语义 pair 逻辑和 `\\n\\n` 段落对齐方式，但把距离口径改成了 **question-progress centered**。")
    lines.append("")
    lines.append("新的口径是：")
    lines.append("")
    lines.append("- 每道题把 `8` 个 rollout 一起送进 LLM，统一标注 `method_family`。")
    lines.append("- 只在正确 rollout 之间做 pair。")
    lines.append("- pair 类型分三类：")
    lines.append("- `同方法同走法`：`method_family` 相同，hidden cluster 也相同。")
    lines.append("- `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。")
    lines.append("- `不同方法`：`method_family` 不同。")
    lines.append("- 每条回答先在文本侧把字面量 `\\n` 还原成换行，再按空段切分；每一段内部对对应 token hidden states mean pool；再把段落级 hidden state 序列对齐到统一的 `10` 个 normalized progress 点。")
    lines.append("- 对每道题、每个 progress 点，再对该题全部 `8` 条 rollout 的对齐向量求均值，并让每条 rollout 减去这个题内共享均值；之后才计算 pair 距离。")
    lines.append("")
    lines.append("## 1. 这次的语义分析已经是 500 题口径")
    lines.append("")
    lines.append(md_table(
        ["量", "数值"],
        [
            ["LLM 标注题数", str(label_question_count)],
            ["用于语义 pair 统计的题数", str(label_question_count - len(skipped_blocks))],
            ["因缺失标签而跳过的题数", str(len(skipped_blocks))],
            ["全量题数", str(total_questions)],
            ["全量 rollout 数", str(total_rollouts)],
            ["正确 rollout 数", str(total_correct)],
            ["自动成多簇的正确题数", str(int(global_stats["multi_question_count"]))],
            ["正确 rollout 平均段落数", fmt(paragraph_count_stats["mean"])],
            ["正确 rollout 段落数中位数", fmt(paragraph_count_stats["median"])],
            ["正确 rollout 段落数范围", f"{int(paragraph_count_stats['min'])} - {int(paragraph_count_stats['max'])}"],
            ["全部 rollout 真实段落数均值", fmt(alignment_all["text_mean"])],
            ["全部 rollout 真实段落数中位数", fmt(alignment_all["text_median"])],
        ],
    ))
    lines.append("")
    lines.append("这次不是把 24 道题的趋势图简单重画一遍，而是直接在 500 题全量语义标签上，用 `\\n\\n` 段落 mean-pool + question-progress centered distance 重新统计三类 pair。")
    if skipped_blocks:
        lines.append("")
        lines.append("这批里有极少数题因为 LLM 返回缺标签而被自动跳过，不进入三类 pair 统计。当前实际跳过的是：")
        lines.append("")
        for item in skipped_blocks:
            miss = ", ".join(f"A{idx}" for idx in item["missing_correct_answer_indexes"])
            lines.append(f"- `{item['question_id']}`：缺失 `{miss}` 的语义标签")
    lines.append("")
    lines.append("## 2. 段落数不对齐时，我怎么对齐")
    lines.append("")
    lines.append("这一步是这版报告最关键的区别。不同 rollout 的段落数并不一样，不能直接按“第 3 段对第 3 段”去比，所以我用了两层处理：")
    lines.append("")
    lines.append("1. 文本侧的真实段落数：")
    lines.append("- 先把 `trimmed_response.txt` 里的字面量 `\\n` 还原成真实换行。")
    lines.append("- 再用 `\\n\\s*\\n+` 这种空段规则切分段落。")
    lines.append("- 所以真实段落数不是旧版直接 `split(\"\\n\\n\")` 的结果；旧版会漏掉一批写成字面量 `\\n\\n` 的段落。")
    lines.append("")
    lines.append("2. token 侧的段落边界：")
    lines.append("- 先把 token 里的 `Ċ` 和字面量 `\\n` 都统一看成换行。")
    lines.append("- 然后只在“相邻内容块之间累计出现至少 2 个换行”时切段。")
    lines.append("- 这一步避免把公式内部、单个换行、列表换行误判成新段落。")
    lines.append("")
    lines.append("3. 文本侧和 token 侧不完全一致时：")
    lines.append("- 段落数分布一律以文本侧的真实段落数为准。")
    lines.append("- hidden pooling 一律以 token 侧推断出来的段落边界为准。")
    lines.append("- 这套修正后，在全 `4000` 条 rollout 上，token 侧段落数与文本侧真实段落数的 exact-match 是 `"
                 + fmt(alignment_all["exact_match_fraction"] * 100, 1)
                 + "%`，MAE 是 `"
                 + fmt(alignment_all["mae"], 3)
                 + "`；只看正确 rollout，则 exact-match 是 `"
                 + fmt(alignment_correct["exact_match_fraction"] * 100, 1)
                 + "%`，MAE 是 `"
                 + fmt(alignment_correct["mae"], 3)
                 + "`。")
    lines.append("")
    lines.append("4. 对跨 rollout 对齐：")
    lines.append("- 不直接按绝对段号比较。")
    lines.append("- 而是把每条 rollout 的段落级 trajectory 按“完成了多少比例的段落”重采样到统一的 `10` 个 normalized progress 点。")
    lines.append("- 段数少的 rollout 会在多个 progress 点上重复同一个段落 pooled state，这表示它的段落动作本来就更粗。")
    lines.append("")
    lines.append("所以这版曲线的横轴不是“第几段”，而是“段落进度比例”；纵轴是在去掉题内共享骨架之后，对应段落 pooled residual hidden state 之间的距离。")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/paragraph_count_histogram.png)")
    lines.append("")
    lines.append("## 3. 500 题语义 pair 的 progress 曲线")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_paragraph_pool.png)")
    lines.append("")
    lines.append("图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append("这张图对应的是全量 500 题标注后的正确 pair，但距离口径不再是原始 cosine，而是：先按 `\\n\\n` 分段并对齐到 `10` 个 progress 点，再减去同题同 progress 的 8-answer 均值，再在 residual 上比较 cosine distance。")
    lines.append("")
    lines.append("- `同方法同走法` 最低，说明同一路线内主要是小扰动。")
    lines.append("- `同方法不同走法` 更高，说明组织方式 / 动作组合的变化在段落级动作上也能稳定拉开 hidden route。")
    lines.append("- `不同方法` 的高度则告诉我们，高层方法变化在段落级 pooled 口径下还有多强。")
    lines.append("")
    lines.append("但直接把所有 pair 混在一起平均，还是会受不同题目距离尺度不同的影响。下面三张新图都改成“先题内比较，再跨题汇总”的口径。")
    lines.append("")
    lines.append("## 3.1 先题内平均，再跨题平均")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_question_avg_paragraph_pool.png)")
    lines.append("")
    lines.append("这张图先在每道题内部求三类 pair 的题内均值曲线，再把题当作单位跨题平均。")
    lines.append("")
    lines.append("## 3.2 每个 progress 点上，有多少题满足题内不等式")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_ordering_fraction_curve_paragraph_pool.png)")
    lines.append("")
    lines.append("这张图逐 progress 统计题内不等式成立率，更能说明“规律不是平均幻觉”。")
    lines.append("这里保留两条主比较，并额外展示 `不同方法 > 同方法不同走法` 作为补充观察，不再讲 `full chain`。")
    lines.append("")
    lines.append("## 3.3 直接画题内 gap")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_question_internal_gap_curve_paragraph_pool.png)")
    lines.append("")
    lines.append("这里直接看 `gap1` 和 `gap2`，弱化不同题目绝对距离尺度不同的问题。")
    lines.append("")
    lines.append("## 4. 500 题语义 pair 的标量摘要")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_summary_paragraph_pool.png)")
    lines.append("")
    lines.append(md_table(["Pair 类型", "Pair 数", "前段均值", "中后段均值", "后段均值", "终点均值"], rows))
    lines.append("")
    lines.append("这张表最值得看的还是中后段：")
    lines.append("")
    lines.append(f"- `同方法同走法`：`{fmt(pair_type_summary['same_family_same_route']['midlate'])}`")
    lines.append(f"- `同方法不同走法`：`{fmt(pair_type_summary['same_family_diff_route']['midlate'])}`")
    lines.append(f"- `不同方法`：`{fmt(pair_type_summary['diff_family']['midlate'])}`")
    lines.append("")
    lines.append("这一步回答的是：改成真实段落动作以后，稳定分叉到底更多体现为哪一类 pair。")
    lines.append("")
    lines.append("## 5. 不只看均值：逐题排序在多少题里成立")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_ordering_paragraph_pool.png)")
    lines.append("")
    lines.append(md_table(
        ["检验", "可比较题数", "成立占比"],
        [
            ["同方法不同走法 > 同方法同走法", str(ordering_stats["comparable_same_count"]), fmt(ordering_stats["same_diff_gt_same_same_fraction"] * 100, 1) + "%"],
            ["不同方法 > 同方法", str(ordering_stats["comparable_method_count"]), fmt(ordering_stats["diff_family_gt_same_family_fraction"] * 100, 1) + "%"],
            ["额外：不同方法 > 同方法不同走法", str(len([row for row in ordering_stats["question_values"] if row["diff_family"] is not None and row["same_family_diff_route"] is not None])), fmt(ordering_stats["diff_family_gt_same_diff_fraction"] * 100, 1) + "%"],
        ],
    ))
    lines.append("")
    lines.append("这一步比只看均值更硬，因为它直接问：在逐题层面，段落级动作组合差异是不是仍然比同路扰动更远；而不同方法又是不是稳定地再远一层。")
    lines.append("")
    lines.append("上面的成立率曲线如果在大部分 progress 点上都维持较高，就说明这个规律不是靠少数极端题拉出来的。")
    lines.append("")
    lines.append("## 6. 这和 500 题几何规律怎么对上")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/global_within_between_gap_curve_paragraph_pool.png)")
    lines.append("")
    lines.append("图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append(
        "几何层面，在 question-progress centered 的段落 mean-pool distance 口径下，500 题里 `"
        + str(int(global_stats["multi_question_count"]))
        + "` 道多簇正确题的中后段分离余量均值是 `"
        + fmt(global_stats["gap_midlate_mean"])
        + "`，正值占比是 `"
        + fmt(global_stats["gap_midlate_positive_fraction"] * 100, 1)
        + "%`。"
    )
    lines.append("")
    lines.append("语义层面，这次的 500 题标注告诉我们：这种分离不仅可能对应完全不同的方法，也经常对应同方法下的新动作组合；而且这里的“动作组合”现在就是按 `\\n\\n` 段落显式切开的文本动作。")
    lines.append("")
    lines.append("## 7. 几道题内三类均值曲线例子")
    lines.append("")
    for qid in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        lines.append(f"### `{qid}` 题内三类均值曲线")
        lines.append("")
        lines.append(f"![]({PLOTS_SUBDIR}/{qid}_tri_type_question_curve_paragraph_pool.png)")
        lines.append("")
        lines.append("这张图只看单题内部。如果一题内已经能看到三层分化，那它就是“先题内成立，再扩到 500 题”的直接证据。")
        lines.append("")
    lines.append("## 8. 三道经典题仍然只作为例子，不再承担全局结论")
    lines.append("")
    lines.append("下面三道题现在只负责帮助直观理解，不再承担全局趋势证明的责任。")
    lines.append("")
    for idx, case in enumerate(case_bundle, start=1):
        qid = case["question_id"]
        title = next(item["title_zh"] for item in base.CASE_CONFIG if item["question_id"] == qid)
        lines.append(f"### 8.{idx} `{qid}`：{title}")
        lines.append("")
        lines.append("> " + case["question_text"])
        lines.append("")
        for pair in case["pairs"]:
            lines.append(
                f"#### {base.CASE_PAIR_NAME_ZH.get(pair['name'], pair['name'])}：A{pair['answers'][0]} vs A{pair['answers'][1]} "
                f"（段落数 {pair['left_paragraph_count']} vs {pair['right_paragraph_count']}）"
            )
            lines.append("")
            lines.append(f"![]({PLOTS_SUBDIR}/{pair['trajectory_plot']})")
            lines.append("")
        lines.append(f"![]({PLOTS_SUBDIR}/{qid}_pair_intuitive_paragraph_pool.png)")
        lines.append("")
    lines.append("## 9. 这对 intrinsic reward 的意义")
    lines.append("")
    lines.append("这次扩到 500 题并把距离改成 `\\n\\n` 段落 mean-pool 口径以后，reward 的解释会更贴近“动作组合”这个概念：")
    lines.append("")
    lines.append("- `trajectory distance matrix` 负责刻画组内 rollout 之间的段落级动作差异。")
    lines.append("- 这类差异既可能来自不同方法，也可能只是同方法下不同的段落组织与检查顺序。")
    lines.append("- `classifier(prefix)` 负责判断这条探索到当前段落进度为止是否仍有效，而不是负责定义探索本身。")
    lines.append("")
    lines.append("如果把这页结论直接压成一个可训练的 reward 公式，我依然推荐写成：")
    lines.append("")
    lines.append("$$")
    lines.append(r"D_{ij}=d_{traj}(i,j)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"s_i=\frac{1}{G-1}\sum_{j\neq i}D_{ij}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"G_i=\mathrm{mean}_{0\le p\le 1.0}P(\text{最终正确}\mid \text{当前 prefix}_i(p))")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"r_i^{int}=z_{\mathrm{group}}(s_i)\cdot \mathrm{stopgrad}(G_i)")
    lines.append("$$")
    lines.append("")
    lines.append("只是这里的 progress 不再是固定 token 比例，而是“对齐到统一 progress 网格的段落 pooled state 序列”。")
    lines.append("")
    lines.append("> 在同一道题的一组 rollout 里，某条正确轨迹是否在段落级动作上相对于组内其他正确轨迹持续保持一条非重复的有效 hidden route，依然是最值得奖励的探索。")
    lines.append("")
    return "\n".join(lines) + "\n"


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    addition = "- [22_semantic_pair_report_500q_paragraph_pool_10bin_qprog_centered.md](22_semantic_pair_report_500q_paragraph_pool_10bin_qprog_centered.md)\n"
    if addition not in text:
        text += addition
        base.write_text(readme_path, text)


def main() -> None:
    if not FULL_LABELS_PATH.exists():
        raise FileNotFoundError(f"Missing full label file: {FULL_LABELS_PATH}")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    base_question_rows = base.read_json(base.QUESTION_METRICS_PATH)
    answer_rows = base.read_csv(base.ANSWER_METRICS_PATH)
    label_blocks = base.read_json(FULL_LABELS_PATH)
    usable_label_blocks, skipped_blocks = filter_complete_label_blocks(answer_rows, label_blocks)
    centered_cache = build_question_centered_sequences(answer_rows)

    pooled_question_rows = build_pooled_question_rows(answer_rows, base_question_rows)

    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    global_stats = plot_global_within_between_gap(pooled_question_rows, PLOTS_DIR / "global_within_between_gap_curve_paragraph_pool.png")
    pair_stats = compute_pair_type_stats(answer_rows, usable_label_blocks)
    question_curve_rows = base.compute_question_pair_type_curve_rows(
        answer_rows,
        usable_label_blocks,
        lambda question_id, answer_index: centered_cache[question_id][int(answer_index)],
        cosine_curve_from_sequences,
    )
    plot_pair_type_curves_500(pair_stats["pair_type_curves"], PLOTS_DIR / "labeled500_pair_type_curves_paragraph_pool.png")
    base.plot_question_level_pair_type_curves(
        question_curve_rows,
        ALIGN_BIN_CENTERS,
        PLOTS_DIR / "labeled500_pair_type_curves_question_avg_paragraph_pool.png",
        "500 labeled questions: q-progress centered paragraph pooled, question-first average",
    )
    ordering_fraction_rows = base.compute_progress_ordering_fraction_rows(question_curve_rows)
    base.plot_progress_ordering_fraction_curves(
        ordering_fraction_rows,
        ALIGN_BIN_CENTERS,
        PLOTS_DIR / "labeled500_ordering_fraction_curve_paragraph_pool.png",
        "500 labeled questions: q-progress centered paragraph pooled, within-question ordering fraction",
    )
    base.plot_question_gap_curves(
        question_curve_rows,
        ALIGN_BIN_CENTERS,
        PLOTS_DIR / "labeled500_question_internal_gap_curve_paragraph_pool.png",
        "500 labeled questions: q-progress centered paragraph pooled, within-question gap curves",
    )
    pair_type_summary = plot_pair_type_summary_500(pair_stats["pair_type_scalars"], PLOTS_DIR / "labeled500_pair_type_summary_paragraph_pool.png")
    ordering_stats = compute_ordering_stats(answer_rows, usable_label_blocks)
    plot_ordering_stats(ordering_stats, PLOTS_DIR / "labeled500_pair_type_ordering_paragraph_pool.png")
    paragraph_count_stats = plot_paragraph_count_histogram(pair_stats["paragraph_count_rows"], PLOTS_DIR / "paragraph_count_histogram.png")

    label_lookup = {row["question_id"]: row for row in usable_label_blocks}
    case_bundle = []
    for question_id in base.ALL_CASE_TRAJECTORY_IDS:
        redraw_case_trajectory(question_id, by_question_answer, PLOTS_DIR / f"{question_id}_trajectory_paragraph_pool.png")
    for case_cfg in base.CASE_CONFIG:
        case_data = build_case_data(case_cfg["question_id"], label_lookup[case_cfg["question_id"]], by_question_answer)
        for pair in case_data["pairs"]:
            plot_case_pair_trajectory(case_data, pair, PLOTS_DIR / pair["trajectory_plot"])
        plot_case_pair_curves(case_data, PLOTS_DIR / f"{case_cfg['question_id']}_pair_intuitive_paragraph_pool.png")
        case_bundle.append(case_data)
    for question_id in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        if question_id not in label_lookup:
            continue
        tri_row = base.build_single_question_pair_type_curve_row(question_id, answer_rows, label_lookup[question_id], load_paragraph_aligned_sequence, cosine_curve_from_sequences)
        base.plot_single_question_pair_type_curve(
            tri_row,
            ALIGN_BIN_CENTERS,
            PLOTS_DIR / f"{question_id}_tri_type_question_curve_paragraph_pool.png",
            f"{question_id}: paragraph pooled, within-question pair-type mean curves",
        )

    paragraph_alignment_stats = compute_paragraph_alignment_stats(answer_rows)
    markdown = build_markdown(
        global_stats=global_stats,
        pair_stats=pair_stats,
        pair_type_summary=pair_type_summary,
        ordering_stats=ordering_stats,
        case_bundle=case_bundle,
        label_question_count=len(label_blocks),
        skipped_blocks=skipped_blocks,
        answer_rows=answer_rows,
        paragraph_count_stats=paragraph_count_stats,
        paragraph_alignment_stats=paragraph_alignment_stats,
    )
    base.write_text(DOC_PATH, markdown)

    summary = {
        "align_segments": ALIGN_SEGMENTS,
        "global_stats": global_stats,
        "pair_type_summary": pair_type_summary,
        "ordering_stats": ordering_stats,
        "label_question_count": len(label_blocks),
        "usable_label_question_count": len(usable_label_blocks),
        "skipped_blocks": skipped_blocks,
        "paragraph_count_stats": paragraph_count_stats,
        "paragraph_alignment_stats": paragraph_alignment_stats,
    }
    base.write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2))
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    update_readme()


if __name__ == "__main__":
    main()
