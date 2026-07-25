from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gsm8k_analysis.analysis import (
    build_newline_spans,
    hidden_state_anisotropy,
    hidden_state_effective_rank,
    hidden_state_entropy,
    hidden_state_intrinsic_dimension,
    mean_pool_sequence_by_spans,
    project_hidden_states_pca,
)


RAW_STRUCTURE_PROGRESS = [0.0, 0.25, 0.50, 0.75, 1.0]
DENSE_PROGRESS = [i / 20.0 for i in range(21)]
LATE_PROGRESS_START_INDEX = 15
STYLE_MIN_GROUP_SIZE = 4
STYLE_MIN_SCORE_RANGE = 1.2
STYLE_THRESHOLD = 0.8

STATUS_COLORS = {
    "correct": "#2E7D32",
    "wrong": "#C62828",
}

STYLE_COLORS = {
    "concise": "#54A24B",
    "standard": "#4C78A8",
    "detailed": "#E45756",
}

STYLE_ORDER = {
    "concise": 0,
    "standard": 1,
    "detailed": 2,
}

CLUSTER_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
]

FINAL_METRIC_SPECS = [
    ("raw_erank", "Raw ER"),
    ("raw_entropy", "Raw Entropy"),
    ("raw_anisotropy", "Raw Anisotropy"),
    ("raw_id", "Raw ID"),
    ("raw_cosdistsum", "Raw CosDistSum"),
    ("raw_avgcosdistsum", "Raw AvgCosDistSum"),
    ("raw_endpoint_peer_all", "Raw EndpointDist"),
    ("newline_avgcosdistsum", "Newline AvgCosDistSum"),
    ("equal_avgcosdistsum", "Equal AvgCosDistSum"),
    ("nn_traj_novelty_all", "NN Traj Novelty"),
    ("nn_late_traj_novelty_all", "NN LateTraj Novelty"),
    ("nn_endpoint_novelty_all", "NN Endpoint Novelty"),
]

STRUCTURE_FINAL_METRICS = [
    ("raw_erank", "Raw ER"),
    ("raw_entropy", "Raw Entropy"),
    ("raw_anisotropy", "Raw Anisotropy"),
    ("raw_id", "Raw ID"),
]

AVG_COS_FINAL_METRICS = [
    ("raw_avgcosdistsum", "Raw AvgCosDistSum"),
    ("equal_avgcosdistsum", "Equal AvgCosDistSum"),
    ("newline_avgcosdistsum", "Newline AvgCosDistSum"),
]

REWARD_CANDIDATES = [
    ("nn_traj_novelty_all", "NN Traj Novelty", "组内去重主候选"),
    ("nn_late_traj_novelty_all", "NN LateTraj Novelty", "后段探索候选"),
    ("nn_endpoint_novelty_all", "NN Endpoint Novelty", "终点辅助候选"),
    ("newline_avgcosdistsum", "Newline AvgCosDistSum", "详细程度诊断"),
    ("raw_entropy", "Raw Entropy", "结构诊断 / classifier 特征"),
    ("raw_id", "Raw ID", "结构诊断 / classifier 特征"),
    ("raw_anisotropy", "Raw Anisotropy", "结构诊断 / classifier 特征"),
]


@dataclass(slots=True)
class OutputPaths:
    root: Path
    plots: Path
    questions: Path
    report_data: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze saved rollout hidden states for 500-question exploration studies.",
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="Output directory produced by run_math_500_rollout_save_hidden_states.sh",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write the analysis report. Defaults to <run-dir>/hidden_exploration_analysis_<timestamp>",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Optional cap for faster smoke tests.",
    )
    parser.add_argument(
        "--selected-question-count",
        type=int,
        default=24,
        help="How many question markdown pages to render when question-pages-mode=selected.",
    )
    parser.add_argument(
        "--question-pages-mode",
        choices=["selected", "all", "none"],
        default="selected",
        help="Whether to render selected question pages, all pages, or none.",
    )
    parser.add_argument(
        "--structure-max-points",
        type=int,
        default=128,
        help="Max raw hidden states used when computing ER / Entropy / ID / Anisotropy on long prefixes.",
    )
    parser.add_argument(
        "--equal-pool-segments",
        type=int,
        default=20,
        help="Target segment count for equal-length mean pooling.",
    )
    return parser.parse_args()


def fmt(value: float | int | str | None, digits: int = 3) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if value is None:
        return "-"
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return "-"
    return f"{value:.{digits}f}"


def escape_md(text: str | int | float) -> str:
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def relpath(path: Path, start_file: Path) -> str:
    return os.path.relpath(str(path), str(start_file.parent))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return 0.5 * float(ordered[mid - 1] + ordered[mid])


def std(values: list[float]) -> float:
    if not values:
        return 0.0
    mu = mean(values)
    return (sum((v - mu) ** 2 for v in values) / len(values)) ** 0.5


def zscores(values: list[float]) -> list[float]:
    if not values:
        return []
    mu = mean(values)
    sigma = std(values) or 1.0
    return [(value - mu) / sigma for value in values]


def corrcoef(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    if std(xs) <= 1e-12 or std(ys) <= 1e-12:
        return 0.0
    return float(np.corrcoef(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))[0, 1])


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_tensor(path: str | Path) -> torch.Tensor:
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    return tensor.detach().to(torch.float32)


def cosine_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.ndim != 1:
        left = left.reshape(-1)
    if right.ndim != 1:
        right = right.reshape(-1)
    value = float((1.0 - F.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0), dim=-1)).item())
    return min(2.0, max(0.0, value))


def pick_progress_vec(sequence: torch.Tensor, frac: float) -> torch.Tensor:
    if sequence.size(0) == 1:
        return sequence[0].float()
    pos = float(frac) * float(sequence.size(0) - 1)
    left = int(math.floor(pos))
    right = int(math.ceil(pos))
    if left == right:
        return sequence[left].float()
    weight = pos - left
    return ((1.0 - weight) * sequence[left] + weight * sequence[right]).float()


def prefix_index(length: int, frac: float) -> int:
    if length <= 1:
        return 0
    frac = min(1.0, max(0.0, float(frac)))
    return int(round(frac * float(length - 1)))


def cumulative_cosine_path(sequence: torch.Tensor) -> torch.Tensor:
    sequence = sequence.detach().to(torch.float32)
    if sequence.ndim != 2 or sequence.size(0) == 0:
        return torch.zeros(0, dtype=torch.float32)
    if sequence.size(0) == 1:
        return torch.zeros(1, dtype=torch.float32)
    distances = 1.0 - F.cosine_similarity(sequence[1:], sequence[:-1], dim=-1)
    return torch.cat([torch.zeros(1, dtype=torch.float32), distances.cumsum(dim=0)], dim=0)


def subsample_evenly(sequence: torch.Tensor, max_points: int) -> torch.Tensor:
    sequence = sequence.detach().to(torch.float32)
    if sequence.size(0) <= max_points:
        return sequence
    indices = torch.linspace(0, sequence.size(0) - 1, steps=max_points)
    indices = torch.round(indices).to(torch.long).unique(sorted=True)
    if int(indices[-1].item()) != sequence.size(0) - 1:
        indices = torch.cat([indices, torch.tensor([sequence.size(0) - 1], dtype=torch.long)])
    return sequence[indices]


def compute_structure_metrics(sequence: torch.Tensor, max_points: int) -> dict[str, float | int]:
    clipped = subsample_evenly(sequence, max_points=max_points)
    return {
        "point_count": int(clipped.size(0)),
        "hidden_size": int(clipped.size(1)) if clipped.numel() > 0 else 0,
        "entropy": hidden_state_entropy(clipped),
        "effective_rank": hidden_state_effective_rank(clipped),
        "anisotropy": hidden_state_anisotropy(clipped),
        "intrinsic_dimension": hidden_state_intrinsic_dimension(clipped),
    }


def build_equal_count_spans(length: int, target_segments: int) -> list[tuple[int, int]]:
    if length <= 0:
        return []
    segments = max(1, min(int(target_segments), int(length)))
    boundaries = [0]
    for index in range(1, segments):
        boundaries.append(int(round(index * float(length) / float(segments))))
    boundaries.append(length)
    spans = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end <= start:
            continue
        spans.append((start, end))
    if not spans:
        return [(0, length)]
    if spans[-1][1] != length:
        spans[-1] = (spans[-1][0], length)
    return spans


def decode_text_blocks(token_text_pieces: list[str], spans: list[tuple[int, int]]) -> list[str]:
    blocks = []
    for start, end in spans:
        text = "".join(token_text_pieces[start:end]).strip()
        if text:
            blocks.append(text)
    return blocks


def count_formula_blocks(blocks: list[str]) -> int:
    count = 0
    for block in blocks:
        if any(marker in block for marker in ["=", "\\frac", "\\sqrt", "\\begin", "->", "=>"]):
            count += 1
    return count


def clean_excerpt(text: str, limit: int = 180) -> str:
    text = " ".join(text.replace("\n", " ").split()).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def status_label(correct: bool) -> str:
    return "correct" if correct else "wrong"


def style_rule_text() -> str:
    return (
        "在同一题、同一正确性 bucket 内，定义 "
        "style_score=(z_tok+z_textstep+z_formulastep)/3。"
        f"只有当成员数>={STYLE_MIN_GROUP_SIZE} 且 score_range>={STYLE_MIN_SCORE_RANGE} 时，"
        "才把 style_score <= -0.8 记为 concise、>= 0.8 记为 detailed，其余记为 standard；"
        "否则全部记为 standard。"
    )


def dense_metric_rows_for_sequence(
    sequence: torch.Tensor,
    progress_grid: list[float],
    *,
    include_structure: bool,
    structure_max_points: int,
    end_indices: list[int] | None = None,
) -> list[dict[str, float | int]]:
    sequence = sequence.detach().to(torch.float32)
    if sequence.ndim != 2 or sequence.size(0) == 0:
        return []
    path_cumsum = cumulative_cosine_path(sequence)
    rows: list[dict[str, float | int]] = []
    for checkpoint_index, frac in enumerate(progress_grid, start=1):
        end = prefix_index(int(sequence.size(0)), frac)
        prefix = sequence[: end + 1]
        row = {
            "checkpoint": checkpoint_index,
            "progress": float(frac),
            "point_count": int(prefix.size(0)),
            "prefix_end_index": int(end),
            "cosdistsum": float(path_cumsum[end].item()),
            "avgcosdistsum": float(path_cumsum[end].item()) / max(1.0, float(prefix.size(0))),
        }
        if end_indices is not None and checkpoint_index - 1 < len(end_indices):
            row["raw_end_index"] = int(end_indices[checkpoint_index - 1])
        if include_structure:
            stats = compute_structure_metrics(prefix, max_points=structure_max_points)
            row["effective_rank"] = float(stats["effective_rank"])
            row["entropy"] = float(stats["entropy"])
            row["anisotropy"] = float(stats["anisotropy"])
            row["intrinsic_dimension"] = float(stats["intrinsic_dimension"])
        rows.append(row)
    return rows


def shared_progress_distances(left: torch.Tensor, right: torch.Tensor, progress_grid: list[float]) -> list[float]:
    return [float(cosine_distance(pick_progress_vec(left, frac), pick_progress_vec(right, frac))) for frac in progress_grid]


def endpoint_peer_distance(
    sequence: torch.Tensor,
    peer_sequences: list[torch.Tensor],
) -> float:
    if not peer_sequences:
        return 0.0
    endpoint = sequence[-1].float()
    return mean([cosine_distance(endpoint, peer[-1].float()) for peer in peer_sequences if peer.size(0) > 0])


def attach_peer_progress_rows(
    answers: list[dict],
    *,
    seq_key: str,
    row_key: str,
    progress_grid: list[float],
) -> None:
    if len(answers) < 2:
        for answer in answers:
            for row in answer[row_key]:
                row["peer_all_dist"] = 0.0
                row["peer_correct_dist"] = 0.0
                row["peer_wrong_dist"] = 0.0
        return

    for answer in answers:
        sequence = answer[seq_key]
        peers_all = [peer[seq_key] for peer in answers if peer["answer_index"] != answer["answer_index"]]
        peers_correct = [
            peer[seq_key]
            for peer in answers
            if peer["answer_index"] != answer["answer_index"] and peer["correct"]
        ]
        peers_wrong = [
            peer[seq_key]
            for peer in answers
            if peer["answer_index"] != answer["answer_index"] and not peer["correct"]
        ]
        for row in answer[row_key]:
            frac = float(row["progress"])
            current = pick_progress_vec(sequence, frac)
            row["peer_all_dist"] = mean([cosine_distance(current, pick_progress_vec(peer, frac)) for peer in peers_all])
            row["peer_correct_dist"] = mean(
                [cosine_distance(current, pick_progress_vec(peer, frac)) for peer in peers_correct]
            )
            row["peer_wrong_dist"] = mean(
                [cosine_distance(current, pick_progress_vec(peer, frac)) for peer in peers_wrong]
            )


def attach_endpoint_peer_metrics(answers: list[dict], *, seq_key: str, prefix: str) -> None:
    for answer in answers:
        peers_all = [peer[seq_key] for peer in answers if peer["answer_index"] != answer["answer_index"]]
        peers_correct = [
            peer[seq_key]
            for peer in answers
            if peer["answer_index"] != answer["answer_index"] and peer["correct"]
        ]
        peers_wrong = [
            peer[seq_key]
            for peer in answers
            if peer["answer_index"] != answer["answer_index"] and not peer["correct"]
        ]
        answer[f"{prefix}_endpoint_peer_all"] = endpoint_peer_distance(answer[seq_key], peers_all)
        answer[f"{prefix}_endpoint_peer_correct"] = endpoint_peer_distance(answer[seq_key], peers_correct)
        answer[f"{prefix}_endpoint_peer_wrong"] = endpoint_peer_distance(answer[seq_key], peers_wrong)


def silhouette_from_distance_matrix(distance_matrix: list[list[float]], labels: list[int]) -> float:
    n = len(labels)
    if n <= 1:
        return 0.0
    clusters = defaultdict(list)
    for index, label in enumerate(labels):
        clusters[int(label)].append(index)
    if len(clusters) <= 1:
        return 0.0
    scores = []
    for index in range(n):
        own_label = int(labels[index])
        own_cluster = clusters[own_label]
        if len(own_cluster) <= 1:
            return 0.0
        a = mean([distance_matrix[index][peer] for peer in own_cluster if peer != index])
        b = min(
            mean([distance_matrix[index][peer] for peer in peers])
            for label, peers in clusters.items()
            if label != own_label
        )
        denom = max(a, b)
        if denom <= 1e-12:
            scores.append(0.0)
        else:
            scores.append((b - a) / denom)
    return mean(scores)


def best_medoid_clustering(distance_matrix: list[list[float]]) -> dict:
    n = len(distance_matrix)
    if n < 4:
        return {
            "cluster_count": 1,
            "labels": [0 for _ in range(n)],
            "silhouette": 0.0,
        }

    best = {
        "cluster_count": 1,
        "labels": [0 for _ in range(n)],
        "silhouette": 0.0,
    }
    candidate_indices = list(range(n))
    for k in range(2, min(3, n - 1) + 1):
        for medoids in combinations(candidate_indices, k):
            labels = []
            for index in candidate_indices:
                nearest_label = 0
                nearest_value = None
                for medoid_label, medoid_index in enumerate(medoids):
                    value = distance_matrix[index][medoid_index]
                    if nearest_value is None or value < nearest_value:
                        nearest_value = value
                        nearest_label = medoid_label
                labels.append(nearest_label)
            cluster_sizes = defaultdict(int)
            for label in labels:
                cluster_sizes[int(label)] += 1
            if min(cluster_sizes.values()) < 2:
                continue
            score = silhouette_from_distance_matrix(distance_matrix, labels)
            if score > float(best["silhouette"]):
                best = {
                    "cluster_count": k,
                    "labels": labels,
                    "silhouette": score,
                }
    if float(best["silhouette"]) < 0.08:
        return {
            "cluster_count": 1,
            "labels": [0 for _ in range(n)],
            "silhouette": float(best["silhouette"]),
        }
    return best


def assign_status_style_labels(answers: list[dict]) -> dict[str, dict[str, int | float]]:
    output: dict[str, dict[str, int | float]] = {}
    for bucket in ["correct", "wrong"]:
        subset = [answer for answer in answers if status_label(answer["correct"]) == bucket]
        for answer in subset:
            answer["style_code"] = "standard"
            answer["style_label"] = "Standard"
            answer["style_score"] = 0.0
            answer["style_scope"] = bucket
        if len(subset) < STYLE_MIN_GROUP_SIZE:
            output[bucket] = {"split_count": 0, "score_range": 0.0}
            continue
        tok_z = zscores([float(answer["response_token_count"]) for answer in subset])
        step_z = zscores([float(answer["text_step_count"]) for answer in subset])
        formula_z = zscores([float(answer["formula_step_count"]) for answer in subset])
        scores = []
        for answer, z_tok, z_step, z_formula in zip(subset, tok_z, step_z, formula_z):
            score = (z_tok + z_step + z_formula) / 3.0
            answer["style_score"] = float(score)
            scores.append(float(score))
        score_range = max(scores) - min(scores) if scores else 0.0
        if score_range < STYLE_MIN_SCORE_RANGE:
            output[bucket] = {"split_count": 0, "score_range": score_range}
            continue
        split_count = 0
        for answer in subset:
            if float(answer["style_score"]) >= STYLE_THRESHOLD:
                answer["style_code"] = "detailed"
                answer["style_label"] = "Detailed"
                split_count += 1
            elif float(answer["style_score"]) <= -STYLE_THRESHOLD:
                answer["style_code"] = "concise"
                answer["style_label"] = "Concise"
                split_count += 1
            else:
                answer["style_code"] = "standard"
                answer["style_label"] = "Standard"
        if not any(answer["style_code"] == "concise" for answer in subset):
            for answer in subset:
                answer["style_code"] = "standard"
                answer["style_label"] = "Standard"
            split_count = 0
        if not any(answer["style_code"] == "detailed" for answer in subset):
            for answer in subset:
                answer["style_code"] = "standard"
                answer["style_label"] = "Standard"
            split_count = 0
        output[bucket] = {"split_count": split_count, "score_range": score_range}
    return output


def build_progress_end_indices(length: int, progress_grid: list[float]) -> list[int]:
    return [prefix_index(length, frac) for frac in progress_grid]


def analyze_answer_record(
    answer: dict,
    *,
    structure_max_points: int,
    equal_pool_segments: int,
) -> dict:
    hidden_path = str(answer["hidden_state_artifacts"]["response_hidden_state_file"])
    raw_sequence = load_tensor(hidden_path)
    token_text_pieces = list(answer.get("response_token_text_pieces", []))
    newline_spans = build_newline_spans(token_text_pieces)
    if not newline_spans:
        newline_spans = [(0, int(raw_sequence.size(0)))]
    equal_spans = build_equal_count_spans(int(raw_sequence.size(0)), equal_pool_segments)
    equal_sequence, equal_spans = mean_pool_sequence_by_spans(raw_sequence, equal_spans)
    newline_sequence, newline_spans = mean_pool_sequence_by_spans(raw_sequence, newline_spans)
    newline_blocks = decode_text_blocks(token_text_pieces, newline_spans)
    if not newline_blocks:
        newline_blocks = [str(answer.get("trimmed_response_text", "")).strip()]

    raw_stats = compute_structure_metrics(raw_sequence, max_points=structure_max_points)
    raw_path = cumulative_cosine_path(raw_sequence)
    equal_path = cumulative_cosine_path(equal_sequence)
    newline_path = cumulative_cosine_path(newline_sequence)

    raw_progress_rows = dense_metric_rows_for_sequence(
        raw_sequence,
        RAW_STRUCTURE_PROGRESS,
        include_structure=True,
        structure_max_points=structure_max_points,
        end_indices=build_progress_end_indices(int(raw_sequence.size(0)), RAW_STRUCTURE_PROGRESS),
    )
    equal_progress_rows = dense_metric_rows_for_sequence(
        equal_sequence,
        RAW_STRUCTURE_PROGRESS,
        include_structure=False,
        structure_max_points=structure_max_points,
    )
    newline_progress_rows = dense_metric_rows_for_sequence(
        newline_sequence,
        RAW_STRUCTURE_PROGRESS,
        include_structure=False,
        structure_max_points=structure_max_points,
    )
    equal_dense_rows = dense_metric_rows_for_sequence(
        equal_sequence,
        DENSE_PROGRESS,
        include_structure=False,
        structure_max_points=structure_max_points,
    )
    newline_dense_rows = dense_metric_rows_for_sequence(
        newline_sequence,
        DENSE_PROGRESS,
        include_structure=False,
        structure_max_points=structure_max_points,
    )

    return {
        "answer_index": int(answer["answer_index"]),
        "correct": bool(answer["correct"]),
        "status": status_label(bool(answer["correct"])),
        "hidden_state_file": hidden_path,
        "text": str(answer.get("trimmed_response_text", "")),
        "text_excerpt": clean_excerpt(str(answer.get("trimmed_response_text", ""))),
        "predicted_answer": str(answer.get("predicted_answer", "")),
        "reference_answer": str(answer.get("reference_answer", "")),
        "response_token_count": int(raw_sequence.size(0)),
        "text_step_count": len(newline_blocks),
        "formula_step_count": count_formula_blocks(newline_blocks),
        "char_count": len(str(answer.get("trimmed_response_text", ""))),
        "raw_seq": raw_sequence,
        "equal_seq": equal_sequence,
        "newline_seq": newline_sequence,
        "raw_erank": float(raw_stats["effective_rank"]),
        "raw_entropy": float(raw_stats["entropy"]),
        "raw_anisotropy": float(raw_stats["anisotropy"]),
        "raw_id": float(raw_stats["intrinsic_dimension"]),
        "raw_cosdistsum": float(raw_path[-1].item()) if raw_path.numel() else 0.0,
        "raw_avgcosdistsum": float(raw_path[-1].item()) / max(1.0, float(raw_sequence.size(0))),
        "equal_cosdistsum": float(equal_path[-1].item()) if equal_path.numel() else 0.0,
        "equal_avgcosdistsum": float(equal_path[-1].item()) / max(1.0, float(equal_sequence.size(0))),
        "newline_cosdistsum": float(newline_path[-1].item()) if newline_path.numel() else 0.0,
        "newline_avgcosdistsum": float(newline_path[-1].item()) / max(1.0, float(newline_sequence.size(0))),
        "raw_progress_rows": raw_progress_rows,
        "equal_progress_rows": equal_progress_rows,
        "newline_progress_rows": newline_progress_rows,
        "equal_dense_rows": equal_dense_rows,
        "newline_dense_rows": newline_dense_rows,
        "style_code": "standard",
        "style_label": "Standard",
        "style_score": 0.0,
        "cluster_label": "A",
        "cluster_count": 1,
        "equal_pool_segments": int(equal_pool_segments),
        "nn_traj_novelty_all": 0.0,
        "mean_traj_novelty_all": 0.0,
        "far_traj_novelty_all": 0.0,
        "nn_late_traj_novelty_all": 0.0,
        "nn_endpoint_novelty_all": 0.0,
    }


def compute_pairwise_for_answers(answers: list[dict]) -> tuple[list[dict], list[list[float]], list[list[float]], list[list[float]]]:
    pair_rows = []
    n = len(answers)
    traj_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    late_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    endpoint_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    for left_idx, right_idx in combinations(range(n), 2):
        left = answers[left_idx]
        right = answers[right_idx]
        traj_dists = shared_progress_distances(left["raw_seq"], right["raw_seq"], DENSE_PROGRESS)
        traj_dist = mean(traj_dists)
        late_dist = mean(traj_dists[LATE_PROGRESS_START_INDEX:])
        endpoint_dist = cosine_distance(left["raw_seq"][-1], right["raw_seq"][-1])
        traj_matrix[left_idx][right_idx] = traj_matrix[right_idx][left_idx] = traj_dist
        late_matrix[left_idx][right_idx] = late_matrix[right_idx][left_idx] = late_dist
        endpoint_matrix[left_idx][right_idx] = endpoint_matrix[right_idx][left_idx] = endpoint_dist
        pair_rows.append(
            {
                "left_answer": int(left["answer_index"]),
                "right_answer": int(right["answer_index"]),
                "left_status": left["status"],
                "right_status": right["status"],
                "same_status": left["status"] == right["status"],
                "traj_dist": traj_dist,
                "late_traj_dist": late_dist,
                "endpoint_dist": endpoint_dist,
            }
        )
    return pair_rows, traj_matrix, late_matrix, endpoint_matrix


def attach_novelty_metrics(answers: list[dict], traj_matrix: list[list[float]], late_matrix: list[list[float]], endpoint_matrix: list[list[float]]) -> None:
    if len(answers) < 2:
        return
    for index, answer in enumerate(answers):
        traj_values = [traj_matrix[index][peer] for peer in range(len(answers)) if peer != index]
        late_values = [late_matrix[index][peer] for peer in range(len(answers)) if peer != index]
        endpoint_values = [endpoint_matrix[index][peer] for peer in range(len(answers)) if peer != index]
        if traj_values:
            answer["nn_traj_novelty_all"] = min(traj_values)
            answer["mean_traj_novelty_all"] = mean(traj_values)
            answer["far_traj_novelty_all"] = max(traj_values)
        if late_values:
            answer["nn_late_traj_novelty_all"] = min(late_values)
        if endpoint_values:
            answer["nn_endpoint_novelty_all"] = min(endpoint_values)


def assign_correct_clusters(correct_answers: list[dict], traj_matrix: list[list[float]], late_matrix: list[list[float]], endpoint_matrix: list[list[float]]) -> dict:
    if len(correct_answers) < 2:
        if correct_answers:
            correct_answers[0]["cluster_label"] = "A"
            correct_answers[0]["cluster_count"] = 1
        return {
            "cluster_count": 1,
            "silhouette": 0.0,
            "traj_ratio": 0.0,
            "late_ratio": 0.0,
            "endpoint_ratio": 0.0,
            "cluster_rows": [],
        }

    clustering = best_medoid_clustering(traj_matrix)
    labels = list(clustering["labels"])
    cluster_count = int(clustering["cluster_count"])
    cluster_names = [chr(ord("A") + idx) for idx in range(cluster_count)]
    for answer, label in zip(correct_answers, labels):
        answer["cluster_label"] = cluster_names[int(label)]
        answer["cluster_count"] = cluster_count

    within_traj = []
    between_traj = []
    within_late = []
    between_late = []
    within_endpoint = []
    between_endpoint = []
    cluster_rows = []
    for left_idx, right_idx in combinations(range(len(correct_answers)), 2):
        same_cluster = labels[left_idx] == labels[right_idx]
        traj_value = traj_matrix[left_idx][right_idx]
        late_value = late_matrix[left_idx][right_idx]
        endpoint_value = endpoint_matrix[left_idx][right_idx]
        if same_cluster:
            within_traj.append(traj_value)
            within_late.append(late_value)
            within_endpoint.append(endpoint_value)
        else:
            between_traj.append(traj_value)
            between_late.append(late_value)
            between_endpoint.append(endpoint_value)
        cluster_rows.append(
            {
                "left_answer": int(correct_answers[left_idx]["answer_index"]),
                "right_answer": int(correct_answers[right_idx]["answer_index"]),
                "left_cluster": cluster_names[int(labels[left_idx])],
                "right_cluster": cluster_names[int(labels[right_idx])],
                "same_cluster": same_cluster,
                "traj_dist": traj_value,
                "late_traj_dist": late_value,
                "endpoint_dist": endpoint_value,
            }
        )

    def ratio(between: list[float], within: list[float]) -> float:
        if not between or not within:
            return 0.0
        denom = mean(within)
        return mean(between) / denom if denom > 1e-12 else 0.0

    return {
        "cluster_count": cluster_count,
        "silhouette": float(clustering["silhouette"]),
        "traj_ratio": ratio(between_traj, within_traj),
        "late_ratio": ratio(between_late, within_late),
        "endpoint_ratio": ratio(between_endpoint, within_endpoint),
        "within_traj_mean": mean(within_traj),
        "between_traj_mean": mean(between_traj),
        "within_late_mean": mean(within_late),
        "between_late_mean": mean(between_late),
        "within_endpoint_mean": mean(within_endpoint),
        "between_endpoint_mean": mean(between_endpoint),
        "cluster_rows": cluster_rows,
    }


def summarize_question(question_record: dict, *, structure_max_points: int, equal_pool_segments: int) -> dict:
    answers = [
        analyze_answer_record(
            answer,
            structure_max_points=structure_max_points,
            equal_pool_segments=equal_pool_segments,
        )
        for answer in question_record["answers"]
    ]
    assign_status_style_labels(answers)

    attach_peer_progress_rows(answers, seq_key="raw_seq", row_key="raw_progress_rows", progress_grid=RAW_STRUCTURE_PROGRESS)
    attach_peer_progress_rows(answers, seq_key="equal_seq", row_key="equal_progress_rows", progress_grid=RAW_STRUCTURE_PROGRESS)
    attach_peer_progress_rows(answers, seq_key="newline_seq", row_key="newline_progress_rows", progress_grid=RAW_STRUCTURE_PROGRESS)
    attach_peer_progress_rows(answers, seq_key="equal_seq", row_key="equal_dense_rows", progress_grid=DENSE_PROGRESS)
    attach_peer_progress_rows(answers, seq_key="newline_seq", row_key="newline_dense_rows", progress_grid=DENSE_PROGRESS)
    attach_endpoint_peer_metrics(answers, seq_key="raw_seq", prefix="raw")
    attach_endpoint_peer_metrics(answers, seq_key="equal_seq", prefix="equal")
    attach_endpoint_peer_metrics(answers, seq_key="newline_seq", prefix="newline")

    for answer in answers:
        answer["raw_endpoint_peer_all"] = float(answer["raw_endpoint_peer_all"])
        answer["equal_endpoint_peer_all"] = float(answer["equal_endpoint_peer_all"])
        answer["newline_endpoint_peer_all"] = float(answer["newline_endpoint_peer_all"])

    pair_rows, traj_matrix, late_matrix, endpoint_matrix = compute_pairwise_for_answers(answers)
    attach_novelty_metrics(answers, traj_matrix, late_matrix, endpoint_matrix)

    correct_answers = [answer for answer in answers if answer["correct"]]
    correct_pair_rows = []
    cluster_summary = {
        "cluster_count": 0,
        "silhouette": 0.0,
        "traj_ratio": 0.0,
        "late_ratio": 0.0,
        "endpoint_ratio": 0.0,
        "cluster_rows": [],
    }
    if correct_answers:
        index_lookup = {int(answer["answer_index"]): idx for idx, answer in enumerate(answers)}
        correct_indices = [index_lookup[int(answer["answer_index"])] for answer in correct_answers]
        correct_traj = [[traj_matrix[i][j] for j in correct_indices] for i in correct_indices]
        correct_late = [[late_matrix[i][j] for j in correct_indices] for i in correct_indices]
        correct_endpoint = [[endpoint_matrix[i][j] for j in correct_indices] for i in correct_indices]
        cluster_summary = assign_correct_clusters(correct_answers, correct_traj, correct_late, correct_endpoint)
        correct_pair_rows = cluster_summary["cluster_rows"]

    correct_count = sum(1 for answer in answers if answer["correct"])
    wrong_count = len(answers) - correct_count
    style_split_correct = any(
        answer["correct"] and answer["style_code"] != "standard"
        for answer in answers
    )
    style_split_wrong = any(
        (not answer["correct"]) and answer["style_code"] != "standard"
        for answer in answers
    )

    for answer in answers:
        answer.pop("raw_seq", None)
        answer.pop("equal_seq", None)
        answer.pop("newline_seq", None)

    return {
        "question_index": int(question_record["question_index"]),
        "dataset_index": int(question_record["dataset_index"]),
        "question_id": f"question_{int(question_record['question_index']):05d}",
        "question_text": str(question_record["question"]),
        "reference_answer": str(question_record.get("reference_answer", "")),
        "question_dir": str(question_record.get("question_dir", "")),
        "answers": answers,
        "pair_rows": pair_rows,
        "correct_pair_rows": correct_pair_rows,
        "correct_count": correct_count,
        "wrong_count": wrong_count,
        "style_split_correct": style_split_correct,
        "style_split_wrong": style_split_wrong,
        "cluster_summary": cluster_summary,
        "selected_score": float(cluster_summary.get("traj_ratio", 0.0)) + (2.0 if style_split_correct else 0.0),
    }


def question_record_paths(run_dir: Path) -> list[Path]:
    questions_dir = run_dir / "questions"
    paths = sorted(questions_dir.glob("question_*/question_record.json"))
    if paths:
        return paths
    raise FileNotFoundError(f"No question_record.json files under {questions_dir}")


def ensure_output_dirs(root: Path) -> OutputPaths:
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    plots = root / "plots"
    questions = root / "questions"
    report_data = root / "report_data"
    plots.mkdir(parents=True, exist_ok=True)
    questions.mkdir(parents=True, exist_ok=True)
    report_data.mkdir(parents=True, exist_ok=True)
    return OutputPaths(root=root, plots=plots, questions=questions, report_data=report_data)


def average_progress_rows(answers: list[dict], row_key: str, metric_keys: list[str]) -> list[dict]:
    if not answers:
        return []
    first_rows = answers[0][row_key]
    rows = []
    for index in range(len(first_rows)):
        row = {
            "progress": float(first_rows[index]["progress"]),
            "checkpoint": int(first_rows[index]["checkpoint"]),
        }
        for metric_key in metric_keys:
            row[metric_key] = mean([float(answer[row_key][index].get(metric_key, 0.0)) for answer in answers])
        rows.append(row)
    return rows


def average_metric_by_status(question_summaries: list[dict], metric_key: str) -> dict[str, float]:
    buckets = {"correct": [], "wrong": []}
    for question in question_summaries:
        for answer in question["answers"]:
            buckets[answer["status"]].append(float(answer.get(metric_key, 0.0)))
    return {status: mean(values) for status, values in buckets.items()}


def paired_style_deltas(question_summaries: list[dict], *, status: str, metric_key: str) -> list[float]:
    deltas = []
    for question in question_summaries:
        concise = [answer for answer in question["answers"] if answer["status"] == status and answer["style_code"] == "concise"]
        detailed = [answer for answer in question["answers"] if answer["status"] == status and answer["style_code"] == "detailed"]
        if concise and detailed:
            deltas.append(mean([float(answer[metric_key]) for answer in detailed]) - mean([float(answer[metric_key]) for answer in concise]))
    return deltas


def structure_progress_by_status(question_summaries: list[dict], status: str) -> dict[str, list[float]]:
    answers = [answer for question in question_summaries for answer in question["answers"] if answer["status"] == status]
    rows = average_progress_rows(
        answers,
        row_key="raw_progress_rows",
        metric_keys=["effective_rank", "entropy", "anisotropy", "intrinsic_dimension", "cosdistsum", "avgcosdistsum", "peer_all_dist"],
    )
    return {
        "progress": [float(row["progress"]) for row in rows],
        "effective_rank": [float(row["effective_rank"]) for row in rows],
        "entropy": [float(row["entropy"]) for row in rows],
        "anisotropy": [float(row["anisotropy"]) for row in rows],
        "intrinsic_dimension": [float(row["intrinsic_dimension"]) for row in rows],
        "cosdistsum": [float(row["cosdistsum"]) for row in rows],
        "avgcosdistsum": [float(row["avgcosdistsum"]) for row in rows],
        "peer_all_dist": [float(row["peer_all_dist"]) for row in rows],
    }


def dense_avgcos_by_status(question_summaries: list[dict], row_key: str, status: str) -> dict[str, list[float]]:
    answers = [answer for question in question_summaries for answer in question["answers"] if answer["status"] == status]
    rows = average_progress_rows(answers, row_key=row_key, metric_keys=["avgcosdistsum", "peer_all_dist"])
    return {
        "progress": [float(row["progress"]) for row in rows],
        "avgcosdistsum": [float(row["avgcosdistsum"]) for row in rows],
        "peer_all_dist": [float(row["peer_all_dist"]) for row in rows],
    }


def dense_avgcos_by_style(question_summaries: list[dict], row_key: str, status: str, style_code: str) -> dict[str, list[float]]:
    answers = [
        answer
        for question in question_summaries
        for answer in question["answers"]
        if answer["status"] == status and answer["style_code"] == style_code
    ]
    rows = average_progress_rows(answers, row_key=row_key, metric_keys=["avgcosdistsum", "peer_all_dist"])
    return {
        "progress": [float(row["progress"]) for row in rows],
        "avgcosdistsum": [float(row["avgcosdistsum"]) for row in rows],
        "peer_all_dist": [float(row["peer_all_dist"]) for row in rows],
    }


def plot_correct_wrong_final_metrics(question_summaries: list[dict], output_path: Path) -> None:
    metrics = [spec[0] for spec in FINAL_METRIC_SPECS]
    labels = [spec[1] for spec in FINAL_METRIC_SPECS]
    correct_means = [average_metric_by_status(question_summaries, metric)["correct"] for metric in metrics]
    wrong_means = [average_metric_by_status(question_summaries, metric)["wrong"] for metric in metrics]
    x = np.arange(len(metrics))
    width = 0.38
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - width / 2, correct_means, width, label="Correct", color=STATUS_COLORS["correct"])
    ax.bar(x + width / 2, wrong_means, width, label="Wrong", color=STATUS_COLORS["wrong"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean")
    ax.set_title("Final Metrics by Correctness")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_correct_wrong_raw_progress(question_summaries: list[dict], output_path: Path) -> None:
    correct = structure_progress_by_status(question_summaries, "correct")
    wrong = structure_progress_by_status(question_summaries, "wrong")
    metrics = [
        ("effective_rank", "ER"),
        ("entropy", "Entropy"),
        ("anisotropy", "Anisotropy"),
        ("intrinsic_dimension", "ID"),
        ("cosdistsum", "CosDistSum"),
        ("peer_all_dist", "PeerDist"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    axes = axes.flatten()
    for axis, (metric_key, title) in zip(axes, metrics):
        axis.plot(correct["progress"], correct[metric_key], color=STATUS_COLORS["correct"], label="Correct", linewidth=2.0)
        axis.plot(wrong["progress"], wrong[metric_key], color=STATUS_COLORS["wrong"], label="Wrong", linewidth=2.0, linestyle="--")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.set_xlabel("Progress")
    axes[0].legend()
    fig.suptitle("Raw Prefix Metrics by Correctness", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_avgcos_dual_by_status(question_summaries: list[dict], output_path: Path) -> None:
    eq_correct = dense_avgcos_by_status(question_summaries, "equal_dense_rows", "correct")
    eq_wrong = dense_avgcos_by_status(question_summaries, "equal_dense_rows", "wrong")
    nl_correct = dense_avgcos_by_status(question_summaries, "newline_dense_rows", "correct")
    nl_wrong = dense_avgcos_by_status(question_summaries, "newline_dense_rows", "wrong")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    axes[0].plot(eq_correct["progress"], eq_correct["avgcosdistsum"], color=STATUS_COLORS["correct"], linewidth=2.0, label="Correct")
    axes[0].plot(eq_wrong["progress"], eq_wrong["avgcosdistsum"], color=STATUS_COLORS["wrong"], linewidth=2.0, linestyle="--", label="Wrong")
    axes[0].set_title("Equal AvgCosDistSum")
    axes[0].set_xlabel("Progress")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(nl_correct["progress"], nl_correct["avgcosdistsum"], color=STATUS_COLORS["correct"], linewidth=2.0, label="Correct")
    axes[1].plot(nl_wrong["progress"], nl_wrong["avgcosdistsum"], color=STATUS_COLORS["wrong"], linewidth=2.0, linestyle="--", label="Wrong")
    axes[1].set_title("Newline AvgCosDistSum")
    axes[1].set_xlabel("Progress")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle("AvgCosDistSum by Correctness", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_style_progress(question_summaries: list[dict], output_path: Path, *, status: str) -> None:
    style_rows = {}
    for style_code in ["concise", "standard", "detailed"]:
        style_rows[style_code] = average_progress_rows(
            [
                answer
                for question in question_summaries
                for answer in question["answers"]
                if answer["status"] == status and answer["style_code"] == style_code
            ],
            row_key="raw_progress_rows",
            metric_keys=["effective_rank", "entropy", "anisotropy", "intrinsic_dimension"],
        )
    if not any(style_rows[style_code] for style_code in style_rows):
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    metrics = [
        ("effective_rank", "ER"),
        ("entropy", "Entropy"),
        ("anisotropy", "Anisotropy"),
        ("intrinsic_dimension", "ID"),
    ]
    axes = axes.flatten()
    for axis, (metric_key, title) in zip(axes, metrics):
        for style_code in ["concise", "standard", "detailed"]:
            rows = style_rows[style_code]
            if not rows:
                continue
            axis.plot(
                [float(row["progress"]) for row in rows],
                [float(row[metric_key]) for row in rows],
                label=style_code.capitalize(),
                color=STYLE_COLORS[style_code],
                linewidth=2.0,
            )
        axis.set_title(title)
        axis.set_xlabel("Progress")
        axis.grid(alpha=0.25)
    axes[0].legend()
    fig.suptitle(f"Raw Prefix Metrics by Style ({status})", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_style_avgcos_dual(question_summaries: list[dict], output_path: Path, *, status: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    any_line = False
    for style_code in ["concise", "standard", "detailed"]:
        eq_rows = dense_avgcos_by_style(question_summaries, "equal_dense_rows", status, style_code)
        nl_rows = dense_avgcos_by_style(question_summaries, "newline_dense_rows", status, style_code)
        if eq_rows["progress"]:
            axes[0].plot(eq_rows["progress"], eq_rows["avgcosdistsum"], label=style_code.capitalize(), color=STYLE_COLORS[style_code], linewidth=2.0)
            any_line = True
        if nl_rows["progress"]:
            axes[1].plot(nl_rows["progress"], nl_rows["avgcosdistsum"], label=style_code.capitalize(), color=STYLE_COLORS[style_code], linewidth=2.0)
            any_line = True
    if not any_line:
        plt.close(fig)
        return
    axes[0].set_title(f"Equal AvgCosDistSum ({status})")
    axes[1].set_title(f"Newline AvgCosDistSum ({status})")
    for axis in axes:
        axis.set_xlabel("Progress")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_novelty_by_status(question_summaries: list[dict], output_path: Path) -> None:
    metrics = [
        ("nn_traj_novelty_all", "NN Traj"),
        ("nn_late_traj_novelty_all", "NN Late"),
        ("nn_endpoint_novelty_all", "NN Endpoint"),
        ("far_traj_novelty_all", "Far Traj"),
    ]
    correct_values = [[float(answer[key]) for question in question_summaries for answer in question["answers"] if answer["correct"]] for key, _ in metrics]
    wrong_values = [[float(answer[key]) for question in question_summaries for answer in question["answers"] if not answer["correct"]] for key, _ in metrics]
    x = np.arange(len(metrics))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - width / 2, [mean(values) for values in correct_values], width, color=STATUS_COLORS["correct"], label="Correct")
    ax.bar(x + width / 2, [mean(values) for values in wrong_values], width, color=STATUS_COLORS["wrong"], label="Wrong")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_title("Novelty Metrics by Correctness")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_pairwise_cluster_ratios(question_summaries: list[dict], output_path: Path) -> None:
    rows = [question for question in question_summaries if int(question["cluster_summary"].get("cluster_count", 0)) > 1]
    if not rows:
        return
    labels = [question["question_id"].replace("question_", "Q") for question in rows]
    traj = [float(question["cluster_summary"]["traj_ratio"]) for question in rows]
    late = [float(question["cluster_summary"]["late_ratio"]) for question in rows]
    endpoint = [float(question["cluster_summary"]["endpoint_ratio"]) for question in rows]
    x = np.arange(len(rows))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(10, 0.8 * len(rows)), 5))
    ax.bar(x - width, traj, width, label="TrajRatio", color="#4C78A8")
    ax.bar(x, late, width, label="LateRatio", color="#F58518")
    ax.bar(x + width, endpoint, width, label="EndpointRatio", color="#54A24B")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Between / Within")
    ax.set_title("Correct-Cluster Separation Ratios")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_length_correlations(question_summaries: list[dict], output_path: Path) -> None:
    answers = [answer for question in question_summaries for answer in question["answers"]]
    tokens = [float(answer["response_token_count"]) for answer in answers]
    labels = []
    values = []
    for metric_key, label, _role in REWARD_CANDIDATES:
        labels.append(label)
        values.append(corrcoef(tokens, [float(answer.get(metric_key, 0.0)) for answer in answers]))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ["#E45756" if abs(value) >= 0.6 else "#4C78A8" for value in values]
    ax.bar(np.arange(len(values)), values, color=colors)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("corr(tokens, metric)")
    ax.set_title("Length Correlations of Candidate Signals")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def project_question_sequences(answers: list[dict], seq_key: str) -> dict[int, np.ndarray]:
    sequences = [answer[seq_key] for answer in answers if int(answer[seq_key].size(0)) > 0]
    if not sequences:
        return {}
    fit_source = torch.cat([seq.detach().to(torch.float32) for seq in sequences], dim=0)
    projections = {}
    for answer in answers:
        coords, _ = project_hidden_states_pca(answer[seq_key].detach().to(torch.float32), fit_hidden_states=fit_source)
        projections[int(answer["answer_index"])] = coords.numpy()
    return projections


def load_equal_sequence_from_file(hidden_state_file: str, equal_pool_segments: int) -> torch.Tensor:
    raw_sequence = load_tensor(hidden_state_file)
    spans = build_equal_count_spans(int(raw_sequence.size(0)), int(equal_pool_segments))
    pooled, _ = mean_pool_sequence_by_spans(raw_sequence, spans)
    return pooled


def load_raw_sequence_from_file(hidden_state_file: str) -> torch.Tensor:
    return load_tensor(hidden_state_file)


def plot_question_trajectory(question_summary: dict, output_path: Path) -> None:
    answers = question_summary["answers"]
    hydrated_answers = []
    for answer in answers:
        equal_seq = load_equal_sequence_from_file(str(answer["hidden_state_file"]), int(answer.get("equal_pool_segments", 20)))
        hydrated = dict(answer)
        hydrated["equal_seq"] = equal_seq
        hydrated_answers.append(hydrated)
    projections = project_question_sequences(hydrated_answers, seq_key="equal_seq")
    if not projections:
        return
    fig, ax = plt.subplots(figsize=(7, 7))
    for answer in answers:
        answer_index = int(answer["answer_index"])
        coords = projections.get(answer_index)
        if coords is None or coords.shape[0] == 0:
            continue
        color = STATUS_COLORS[answer["status"]]
        if answer["correct"] and int(question_summary["cluster_summary"].get("cluster_count", 0)) > 1:
            cluster_offset = max(0, ord(str(answer["cluster_label"])[0]) - ord("A"))
            color = CLUSTER_COLORS[cluster_offset % len(CLUSTER_COLORS)]
        line_style = "-" if answer["correct"] else "--"
        ax.plot(coords[:, 0], coords[:, 1], color=color, linestyle=line_style, linewidth=1.8, alpha=0.9)
        ax.scatter(coords[0, 0], coords[0, 1], s=28, color=color, marker="o", edgecolors="black", linewidths=0.3)
        ax.scatter(coords[-1, 0], coords[-1, 1], s=42, color=color, marker="X", edgecolors="black", linewidths=0.3)
        ax.text(coords[-1, 0], coords[-1, 1], f"A{answer_index}", fontsize=8)
    ax.set_title(f"{question_summary['question_id']} Equal-Pool Shared PCA")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_question_status_progress(question_summary: dict, output_path: Path) -> None:
    correct = [answer for answer in question_summary["answers"] if answer["correct"]]
    wrong = [answer for answer in question_summary["answers"] if not answer["correct"]]
    correct_rows = average_progress_rows(correct, "raw_progress_rows", ["effective_rank", "entropy", "anisotropy", "intrinsic_dimension", "peer_all_dist"])
    wrong_rows = average_progress_rows(wrong, "raw_progress_rows", ["effective_rank", "entropy", "anisotropy", "intrinsic_dimension", "peer_all_dist"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    metrics = [
        ("effective_rank", "ER"),
        ("entropy", "Entropy"),
        ("anisotropy", "Anisotropy"),
        ("intrinsic_dimension", "ID"),
        ("peer_all_dist", "PeerDist"),
        ("avgcosdistsum", "AvgCosDistSum"),
    ]
    axes = axes.flatten()
    for axis, (metric_key, title) in zip(axes, metrics):
        if correct_rows:
            source = correct_rows if metric_key != "avgcosdistsum" else average_progress_rows(correct, "raw_progress_rows", ["avgcosdistsum"])
            axis.plot([row["progress"] for row in source], [row[metric_key] for row in source], color=STATUS_COLORS["correct"], linewidth=2.0, label="Correct")
        if wrong_rows:
            source = wrong_rows if metric_key != "avgcosdistsum" else average_progress_rows(wrong, "raw_progress_rows", ["avgcosdistsum"])
            axis.plot([row["progress"] for row in source], [row[metric_key] for row in source], color=STATUS_COLORS["wrong"], linewidth=2.0, linestyle="--", label="Wrong")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.set_xlabel("Progress")
    axes[0].legend()
    fig.suptitle(f"{question_summary['question_id']} Raw Prefix Status Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_question_avgcos_dual(question_summary: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    any_line = False
    for status in ["correct", "wrong"]:
        answers = [answer for answer in question_summary["answers"] if answer["status"] == status]
        if not answers:
            continue
        eq_rows = average_progress_rows(answers, "equal_dense_rows", ["avgcosdistsum"])
        nl_rows = average_progress_rows(answers, "newline_dense_rows", ["avgcosdistsum"])
        color = STATUS_COLORS[status]
        line_style = "-" if status == "correct" else "--"
        axes[0].plot([row["progress"] for row in eq_rows], [row["avgcosdistsum"] for row in eq_rows], color=color, linestyle=line_style, linewidth=2.0, label=status.capitalize())
        axes[1].plot([row["progress"] for row in nl_rows], [row["avgcosdistsum"] for row in nl_rows], color=color, linestyle=line_style, linewidth=2.0, label=status.capitalize())
        any_line = True
    if not any_line:
        plt.close(fig)
        return
    axes[0].set_title("Equal AvgCosDistSum")
    axes[1].set_title("Newline AvgCosDistSum")
    for axis in axes:
        axis.set_xlabel("Progress")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle(f"{question_summary['question_id']} AvgCosDistSum Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_question_pairwise_heatmap(question_summary: dict, output_path: Path) -> None:
    answers = sorted(question_summary["answers"], key=lambda item: int(item["answer_index"]))
    hydrated_answers = []
    for answer in answers:
        hydrated = dict(answer)
        hydrated["raw_seq"] = load_raw_sequence_from_file(str(answer["hidden_state_file"]))
        hydrated_answers.append(hydrated)
    _, traj_matrix, _, _ = compute_pairwise_for_answers(hydrated_answers)
    labels = [f"A{int(answer['answer_index'])}" for answer in answers]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    matrix = np.asarray(traj_matrix, dtype=np.float32)
    image = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_title(f"{question_summary['question_id']} Pairwise TrajDist")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def export_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        write_text(path, "")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_answer_feature_rows(question_summaries: list[dict]) -> list[dict]:
    rows = []
    for question in question_summaries:
        for answer in question["answers"]:
            rows.append(
                {
                    "question_id": question["question_id"],
                    "question_index": int(question["question_index"]),
                    "dataset_index": int(question["dataset_index"]),
                    "answer_index": int(answer["answer_index"]),
                    "correct": int(answer["correct"]),
                    "status": answer["status"],
                    "style_code": answer["style_code"],
                    "style_score": float(answer["style_score"]),
                    "cluster_label": str(answer.get("cluster_label", "A")),
                    "cluster_count": int(answer.get("cluster_count", 1)),
                    "response_token_count": int(answer["response_token_count"]),
                    "text_step_count": int(answer["text_step_count"]),
                    "formula_step_count": int(answer["formula_step_count"]),
                    "raw_erank": float(answer["raw_erank"]),
                    "raw_entropy": float(answer["raw_entropy"]),
                    "raw_anisotropy": float(answer["raw_anisotropy"]),
                    "raw_id": float(answer["raw_id"]),
                    "raw_cosdistsum": float(answer["raw_cosdistsum"]),
                    "raw_avgcosdistsum": float(answer["raw_avgcosdistsum"]),
                    "equal_avgcosdistsum": float(answer["equal_avgcosdistsum"]),
                    "newline_avgcosdistsum": float(answer["newline_avgcosdistsum"]),
                    "raw_endpoint_peer_all": float(answer["raw_endpoint_peer_all"]),
                    "equal_endpoint_peer_all": float(answer["equal_endpoint_peer_all"]),
                    "newline_endpoint_peer_all": float(answer["newline_endpoint_peer_all"]),
                    "nn_traj_novelty_all": float(answer["nn_traj_novelty_all"]),
                    "mean_traj_novelty_all": float(answer["mean_traj_novelty_all"]),
                    "far_traj_novelty_all": float(answer["far_traj_novelty_all"]),
                    "nn_late_traj_novelty_all": float(answer["nn_late_traj_novelty_all"]),
                    "nn_endpoint_novelty_all": float(answer["nn_endpoint_novelty_all"]),
                    "hidden_state_file": answer["hidden_state_file"],
                    "predicted_answer": answer["predicted_answer"],
                    "reference_answer": answer["reference_answer"],
                    "text_excerpt": answer["text_excerpt"],
                }
            )
    return rows


def build_prefix_feature_rows(question_summaries: list[dict]) -> list[dict]:
    rows = []
    for question in question_summaries:
        for answer in question["answers"]:
            for split_name, row_key in [
                ("raw", "raw_progress_rows"),
                ("equal", "equal_progress_rows"),
                ("newline", "newline_progress_rows"),
            ]:
                for row in answer[row_key]:
                    rows.append(
                        {
                            "question_id": question["question_id"],
                            "answer_index": int(answer["answer_index"]),
                            "correct": int(answer["correct"]),
                            "status": answer["status"],
                            "split": split_name,
                            "checkpoint": int(row["checkpoint"]),
                            "progress": float(row["progress"]),
                            "point_count": int(row["point_count"]),
                            "prefix_end_index": int(row["prefix_end_index"]),
                            "raw_end_index": int(row.get("raw_end_index", row["prefix_end_index"])),
                            "effective_rank": float(row.get("effective_rank", 0.0)),
                            "entropy": float(row.get("entropy", 0.0)),
                            "anisotropy": float(row.get("anisotropy", 0.0)),
                            "intrinsic_dimension": float(row.get("intrinsic_dimension", 0.0)),
                            "cosdistsum": float(row["cosdistsum"]),
                            "avgcosdistsum": float(row["avgcosdistsum"]),
                            "peer_all_dist": float(row.get("peer_all_dist", 0.0)),
                            "peer_correct_dist": float(row.get("peer_correct_dist", 0.0)),
                            "peer_wrong_dist": float(row.get("peer_wrong_dist", 0.0)),
                            "style_code": answer["style_code"],
                            "style_score": float(answer["style_score"]),
                            "cluster_label": str(answer.get("cluster_label", "A")),
                            "hidden_state_file": answer["hidden_state_file"],
                        }
                    )
            for split_name, row_key in [
                ("equal_dense", "equal_dense_rows"),
                ("newline_dense", "newline_dense_rows"),
            ]:
                for row in answer[row_key]:
                    rows.append(
                        {
                            "question_id": question["question_id"],
                            "answer_index": int(answer["answer_index"]),
                            "correct": int(answer["correct"]),
                            "status": answer["status"],
                            "split": split_name,
                            "checkpoint": int(row["checkpoint"]),
                            "progress": float(row["progress"]),
                            "point_count": int(row["point_count"]),
                            "prefix_end_index": int(row["prefix_end_index"]),
                            "raw_end_index": int(row.get("raw_end_index", row["prefix_end_index"])),
                            "effective_rank": 0.0,
                            "entropy": 0.0,
                            "anisotropy": 0.0,
                            "intrinsic_dimension": 0.0,
                            "cosdistsum": float(row["cosdistsum"]),
                            "avgcosdistsum": float(row["avgcosdistsum"]),
                            "peer_all_dist": float(row.get("peer_all_dist", 0.0)),
                            "peer_correct_dist": float(row.get("peer_correct_dist", 0.0)),
                            "peer_wrong_dist": float(row.get("peer_wrong_dist", 0.0)),
                            "style_code": answer["style_code"],
                            "style_score": float(answer["style_score"]),
                            "cluster_label": str(answer.get("cluster_label", "A")),
                            "hidden_state_file": answer["hidden_state_file"],
                        }
                    )
    return rows


def build_pair_feature_rows(question_summaries: list[dict]) -> list[dict]:
    rows = []
    for question in question_summaries:
        for pair_row in question["pair_rows"]:
            rows.append(
                {
                    "question_id": question["question_id"],
                    **pair_row,
                }
            )
    return rows


def build_question_feature_rows(question_summaries: list[dict]) -> list[dict]:
    rows = []
    for question in question_summaries:
        cluster_summary = question["cluster_summary"]
        rows.append(
            {
                "question_id": question["question_id"],
                "question_index": int(question["question_index"]),
                "dataset_index": int(question["dataset_index"]),
                "correct_count": int(question["correct_count"]),
                "wrong_count": int(question["wrong_count"]),
                "style_split_correct": int(question["style_split_correct"]),
                "style_split_wrong": int(question["style_split_wrong"]),
                "cluster_count": int(cluster_summary.get("cluster_count", 0)),
                "cluster_silhouette": float(cluster_summary.get("silhouette", 0.0)),
                "traj_ratio": float(cluster_summary.get("traj_ratio", 0.0)),
                "late_ratio": float(cluster_summary.get("late_ratio", 0.0)),
                "endpoint_ratio": float(cluster_summary.get("endpoint_ratio", 0.0)),
            }
        )
    return rows


def select_question_summaries(question_summaries: list[dict], limit: int) -> list[dict]:
    unique = {}
    top_cluster = sorted(question_summaries, key=lambda item: float(item["cluster_summary"].get("traj_ratio", 0.0)), reverse=True)
    top_style = sorted(question_summaries, key=lambda item: (int(item["style_split_correct"]), int(item["style_split_wrong"]), float(item["selected_score"])), reverse=True)
    top_gap = sorted(question_summaries, key=lambda item: abs(int(item["correct_count"]) - int(item["wrong_count"])), reverse=True)
    ordered = top_cluster[: limit] + top_style[: limit] + top_gap[: limit]
    for question in ordered:
        unique[question["question_id"]] = question
        if len(unique) >= limit:
            break
    return list(unique.values())


def write_metric_definitions(paths: OutputPaths) -> None:
    text = f"""# 指标定义

这套脚本面向 `run_math_500_rollout_save_hidden_states.sh` 的输出，所有定义都以同一题内的 8 条 rollout 为比较单位。

## 1. 原始 hidden state 结构指标

- `Raw ER`：对原始 response hidden states 做奇异值分解后得到的 Effective Rank。
- `Raw Entropy`：奇异值能量分布的熵。
- `Raw Anisotropy`：最大奇异值能量占比。
- `Raw ID`：基于 2-NN 比值估计的 intrinsic dimension。

注意：为了让 500 题规模可跑，长序列在算这些结构指标时不会做 mean pool，但会先做**等间距子采样**，默认最多保留 `128` 个 raw hidden states。路径类指标仍然使用完整序列。

## 2. 路径类指标

- `CosDistSum`：相邻 hidden state 余弦距离的累加和。
- `AvgCosDistSum`：`CosDistSum / 当前点数`。这里严格按“段数 / 点数”做平均，不按 transition 数做平均。
- `Raw AvgCosDistSum`：直接在 raw hidden states 上算。
- `Equal AvgCosDistSum`：先把序列切成等长段，再对每段 mean pool 后计算。
- `Newline AvgCosDistSum`：按 `\\n\\n` 文本分段 mean pool 后计算。

## 3. Progress

- `Raw Prefix Progress`：固定 5 个 shared progress 点 `0, 0.25, 0.5, 0.75, 1.0`，对 raw prefix 计算结构指标和路径指标。
- `Equal/Newline Dense Progress`：固定 21 个 shared progress 点 `0, 0.05, ..., 1.0`，重点看 `AvgCosDistSum` 和 peer distance 的走势。

## 4. Peer Distance / Endpoint

- `PeerDist`：同一道题里，把某个 progress 上的 hidden vector 与其他 rollout 在同一 progress 上的 hidden vector 做平均余弦距离。
- `Raw EndpointDist`：最后一个 raw hidden state 到同题其他 rollout 最后一个 raw hidden state 的平均余弦距离。
- `Equal / Newline EndpointDist`：最后一个 mean-pooled 段的 hidden state 到同题其他 rollout 最后一个对应段 hidden state 的平均余弦距离。

## 5. Novelty

- `NN Traj Novelty`：同题内，把一条 rollout 与其他 rollout 的 shared-progress trajectory 距离取最近邻。
- `NN LateTraj Novelty`：只看后 6 个 progress 点的最近邻 trajectory 距离。
- `NN Endpoint Novelty`：只看终点 hidden state 的最近邻距离。
- `Far Traj Novelty`：trajectory 距离的最远邻版本，用于观察“是否只是被一条极端轨迹拉大”。

## 6. 正确轨迹聚类

- 只在同题的正确 rollout 内部做。
- 先计算所有正确 rollout 的 pairwise `TrajDist`。
- 再用穷举 medoid 的小规模聚类（最多 3 类）自动分成 `Group A / B / C`。
- 如果最佳 silhouette 太低，视为单簇，不强行解释为多方法。

## 7. concise / detailed 规则

{style_rule_text()}
"""
    write_text(paths.root / "01_metric_definitions.md", text)


def build_global_summary(question_summaries: list[dict]) -> dict:
    answers = [answer for question in question_summaries for answer in question["answers"]]
    correct_answers = [answer for answer in answers if answer["correct"]]
    wrong_answers = [answer for answer in answers if not answer["correct"]]
    question_rows = build_question_feature_rows(question_summaries)
    tokens = [float(answer["response_token_count"]) for answer in answers]
    correct_count = len(correct_answers)
    wrong_count = len(wrong_answers)
    summary = {
        "question_count": len(question_summaries),
        "answer_count": len(answers),
        "correct_answer_count": correct_count,
        "wrong_answer_count": wrong_count,
        "correct_rate": correct_count / len(answers) if answers else 0.0,
        "style_split_correct_questions": sum(1 for question in question_summaries if question["style_split_correct"]),
        "style_split_wrong_questions": sum(1 for question in question_summaries if question["style_split_wrong"]),
        "multi_cluster_correct_questions": sum(1 for row in question_rows if int(row["cluster_count"]) > 1),
        "candidate_metrics": [],
    }
    for metric_key, label, role in REWARD_CANDIDATES:
        summary["candidate_metrics"].append(
            {
                "metric_key": metric_key,
                "label": label,
                "role": role,
                "corr_tokens": corrcoef(tokens, [float(answer.get(metric_key, 0.0)) for answer in answers]),
                "correct_minus_wrong": mean([float(answer.get(metric_key, 0.0)) for answer in correct_answers])
                - mean([float(answer.get(metric_key, 0.0)) for answer in wrong_answers]),
                "correct_detailed_minus_concise": mean(paired_style_deltas(question_summaries, status="correct", metric_key=metric_key)),
                "wrong_detailed_minus_concise": mean(paired_style_deltas(question_summaries, status="wrong", metric_key=metric_key)),
            }
        )
    cluster_questions = [question for question in question_summaries if int(question["cluster_summary"].get("cluster_count", 0)) > 1]
    summary["cluster_ratio_medians"] = {
        "traj_ratio": median([float(question["cluster_summary"]["traj_ratio"]) for question in cluster_questions]),
        "late_ratio": median([float(question["cluster_summary"]["late_ratio"]) for question in cluster_questions]),
        "endpoint_ratio": median([float(question["cluster_summary"]["endpoint_ratio"]) for question in cluster_questions]),
    }
    return summary


def write_overview(paths: OutputPaths, question_summaries: list[dict], global_summary: dict) -> None:
    plot_refs = {
        "final_metrics": paths.plots / "global_correct_wrong_final_metrics.png",
        "raw_progress": paths.plots / "global_correct_wrong_raw_progress.png",
        "avgcos_dual": paths.plots / "global_avgcos_dual_by_status.png",
        "novelty": paths.plots / "global_novelty_by_status.png",
        "ratios": paths.plots / "global_pairwise_cluster_ratios.png",
        "length_corr": paths.plots / "global_length_correlations.png",
        "style_correct": paths.plots / "global_style_progress_correct.png",
        "style_wrong": paths.plots / "global_style_progress_wrong.png",
        "style_avgcos_correct": paths.plots / "global_style_avgcos_correct.png",
        "style_avgcos_wrong": paths.plots / "global_style_avgcos_wrong.png",
    }

    overview_path = paths.root / "00_overview.md"
    headers = ["Metric", "Role", "corr(tokens, x)", "Correct - Wrong", "Correct Detailed - Concise", "Wrong Detailed - Concise"]
    rows = []
    for row in global_summary["candidate_metrics"]:
        rows.append(
            [
                escape_md(row["label"]),
                escape_md(row["role"]),
                fmt(row["corr_tokens"]),
                fmt(row["correct_minus_wrong"]),
                fmt(row["correct_detailed_minus_concise"]),
                fmt(row["wrong_detailed_minus_concise"]),
            ]
        )

    multi_cluster_rows = [
        [
            escape_md(question["question_id"]),
            fmt(question["cluster_summary"]["silhouette"]),
            fmt(question["cluster_summary"]["traj_ratio"]),
            fmt(question["cluster_summary"]["late_ratio"]),
            fmt(question["cluster_summary"]["endpoint_ratio"]),
        ]
        for question in sorted(
            [question for question in question_summaries if int(question["cluster_summary"].get("cluster_count", 0)) > 1],
            key=lambda item: float(item["cluster_summary"]["traj_ratio"]),
            reverse=True,
        )[:20]
    ]

    text = f"""# 500 题 rollout hidden-state 分析总览

## 1. 数据规模

- 题目数：`{global_summary['question_count']}`
- rollout 数：`{global_summary['answer_count']}`
- 正确 rollout：`{global_summary['correct_answer_count']}`
- 错误 rollout：`{global_summary['wrong_answer_count']}`
- 正确率：`{fmt(global_summary['correct_rate'])}`
- 正确 bucket 里能稳定切出 concise / detailed 的题数：`{global_summary['style_split_correct_questions']}`
- 错误 bucket 里能稳定切出 concise / detailed 的题数：`{global_summary['style_split_wrong_questions']}`
- 正确 rollout 自动聚成多簇的题数：`{global_summary['multi_cluster_correct_questions']}`

## 2. 你最关心的三层输出

1. `report_data/prefix_features.csv`
   这是给后面 classifier / latent reward model 用的前缀特征表。每一行对应“一条 rollout 在某个 progress checkpoint 上”的特征。
2. `report_data/answer_features.csv`
   这是 answer-level 的最终特征表，适合先做正确/错误、concise/detailed、novelty 的统计。
3. `report_data/pair_features.csv`
   这是组内 pairwise 轨迹距离表，适合做 GRPO 组内 exploration / collapse 分析。

## 3. 正误差异

- 图：[global_correct_wrong_final_metrics.png]({escape_md(relpath(plot_refs['final_metrics'], overview_path))})
- 图：[global_correct_wrong_raw_progress.png]({escape_md(relpath(plot_refs['raw_progress'], overview_path))})
- 图：[global_avgcos_dual_by_status.png]({escape_md(relpath(plot_refs['avgcos_dual'], overview_path))})

这一层主要回答两个问题：

1. 正确 rollout 和错误 rollout 在原始结构指标上有什么整体差异。
2. `Equal AvgCosDistSum` 和 `Newline AvgCosDistSum` 是不是只在“写得更长”时升高，还是在正确轨迹中也有额外结构信号。

## 4. concise / detailed 差异

- 图：[global_style_progress_correct.png]({escape_md(relpath(plot_refs['style_correct'], overview_path))})
- 图：[global_style_progress_wrong.png]({escape_md(relpath(plot_refs['style_wrong'], overview_path))})
- 图：[global_style_avgcos_correct.png]({escape_md(relpath(plot_refs['style_avgcos_correct'], overview_path))})
- 图：[global_style_avgcos_wrong.png]({escape_md(relpath(plot_refs['style_avgcos_wrong'], overview_path))})

这里不再按“全体对半切”，而是在**同题、同正确性 bucket 内**按 `{escape_md(style_rule_text())}` 自动切出 concise / detailed。

## 5. 组内探索 / novelty / 多簇分叉

- 图：[global_novelty_by_status.png]({escape_md(relpath(plot_refs['novelty'], overview_path))})
- 图：[global_pairwise_cluster_ratios.png]({escape_md(relpath(plot_refs['ratios'], overview_path))})

多簇题里，`TrajRatio / LateRatio / EndpointRatio` 的中位数分别是：

- `TrajRatio`: `{fmt(global_summary['cluster_ratio_medians']['traj_ratio'])}`
- `LateRatio`: `{fmt(global_summary['cluster_ratio_medians']['late_ratio'])}`
- `EndpointRatio`: `{fmt(global_summary['cluster_ratio_medians']['endpoint_ratio'])}`

注意：这里的 `> 1` 不是绝对阈值，只表示“组间平均距离大于组内平均距离”；最终解释仍然要结合原始 `within / between` 数值、文本差异、以及 question page 上的图一起看。

### 自动聚类得到的多簇正确题

{md_table(['Question', 'Silhouette', 'TrajRatio', 'LateRatio', 'EndpointRatio'], multi_cluster_rows or [['-', '-', '-', '-', '-']])}

## 6. 候选 intrinsic reward / classifier 特征证据表

图：[global_length_correlations.png]({escape_md(relpath(plot_refs['length_corr'], overview_path))})

{md_table(headers, rows)}

这张表的用法是：

- `corr(tokens, x)` 很高：更像长度代理，不适合直接做探索主奖励。
- `Correct - Wrong` 明显：有望做“有效性”诊断或 classifier 特征。
- `Detailed - Concise` 明显：更像 style / 展开程度信号。
- `NN Traj Novelty / NN LateTraj Novelty` 这类组内相对指标，更适合做 GRPO 里的 exploration 候选，因为它们天然是 prompt 内比较，不会直接退化成“越长越高”。

## 7. 下一步怎么用在 GRPO

建议先从这三个出口开始：

1. `NN Traj Novelty`：做主 exploration 候选，鼓励组内非重复轨迹。
2. classifier 前缀分数：判断“这段 progress 是否仍有机会通向正确答案”。
3. `NN Endpoint Novelty`：只做很弱的辅助 bonus，不单独作为主奖励。

对应的数据都已经在 `report_data/` 里导出，可以直接接后续 classifier 训练和 reward ablation。
"""
    write_text(overview_path, text)


def write_reward_notes(paths: OutputPaths, question_summaries: list[dict], global_summary: dict) -> None:
    note_path = paths.root / "02_reward_and_classifier_notes.md"
    lines = [
        "# GRPO / Classifier 分析脚本说明",
        "",
        "## 1. 这套脚本已经为后续两件事准备好了数据",
        "",
        "1. 训练一个像 LTO 那样的 prefix classifier：输入前缀 hidden states 或其手工特征，预测“到这个 progress 还能不能通向正确答案”。",
        "2. 在 GRPO rollout 一组 8 条答案时，利用组内 pairwise trajectory novelty 量化探索，再用 classifier 判断这种探索是否仍然有效。",
        "",
        "## 2. 已导出的三类表",
        "",
        "- `answer_features.csv`：answer-level 指标，适合做正确/错误、style、novelty 的总分析。",
        "- `prefix_features.csv`：前缀级别指标，适合训练 classifier 或做 progress 曲线诊断。",
        "- `pair_features.csv`：组内两两距离表，适合做 collapse / exploration 分析。",
        "",
        "## 3. 推荐你先看的候选量",
        "",
    ]
    for row in global_summary["candidate_metrics"]:
        lines.append(
            f"- `{row['label']}`：role=`{row['role']}`，corr(tokens)=`{fmt(row['corr_tokens'])}`，correct-wrong=`{fmt(row['correct_minus_wrong'])}`。"
        )
    lines.extend(
        [
            "",
            "## 4. 一个务实的后续实验顺序",
            "",
            "1. 用 `prefix_features.csv` 先训练一个轻量 classifier，标签就是 `final_correct`。",
            "2. 对每个 progress 输出 `p_correct(prefix)`。",
            "3. 在 GRPO 一组 rollout 内，先算 `NN Traj Novelty` 或 `NN LateTraj Novelty`。",
            "4. 再用 classifier 分数 gating：只奖励“新”，但不奖励明显无效的漂移。",
            "",
            "## 5. 为什么不建议一上来做大杂烩 reward",
            "",
            "- `AvgCosDistSum` 很容易吸附长度和展开程度。",
            "- `Entropy / ID / Anisotropy` 更适合作为 classifier 特征，不宜直接硬加成主奖励。",
            "- `Endpoint` 更适合做 confirmation，而不是主证据。",
            "",
            "所以更推荐的顺序是：",
            "",
            "1. 主 exploration：`NN Traj Novelty` 或 `NN LateTraj Novelty`。",
            "2. 主有效性：classifier 输出的 `p_correct(prefix)`。",
            "3. 辅助项：很弱的 endpoint bonus 或 newline avgcos 诊断，不直接主导训练。",
        ]
    )
    write_text(note_path, "\n".join(lines))


def write_question_page(paths: OutputPaths, question_summary: dict) -> None:
    question_path = paths.questions / f"{question_summary['question_id']}.md"
    trajectory_plot = paths.plots / f"{question_summary['question_id']}_trajectory.png"
    status_progress_plot = paths.plots / f"{question_summary['question_id']}_status_progress.png"
    avgcos_plot = paths.plots / f"{question_summary['question_id']}_avgcos_dual.png"
    heatmap_plot = paths.plots / f"{question_summary['question_id']}_pairwise_heatmap.png"
    plot_question_trajectory(question_summary, trajectory_plot)
    plot_question_status_progress(question_summary, status_progress_plot)
    plot_question_avgcos_dual(question_summary, avgcos_plot)
    plot_question_pairwise_heatmap(question_summary, heatmap_plot)

    answer_rows = []
    for answer in sorted(question_summary["answers"], key=lambda item: int(item["answer_index"])):
        answer_rows.append(
            [
                f"A{int(answer['answer_index'])}",
                "对" if answer["correct"] else "错",
                escape_md(str(answer["cluster_label"])),
                escape_md(str(answer["style_label"])),
                fmt(answer["response_token_count"]),
                fmt(answer["text_step_count"]),
                fmt(answer["formula_step_count"]),
                fmt(answer["raw_erank"]),
                fmt(answer["raw_entropy"]),
                fmt(answer["raw_anisotropy"]),
                fmt(answer["raw_id"]),
                fmt(answer["raw_avgcosdistsum"]),
                fmt(answer["newline_avgcosdistsum"]),
                fmt(answer["raw_endpoint_peer_all"]),
                fmt(answer["nn_traj_novelty_all"]),
                escape_md(answer["text_excerpt"]),
            ]
        )

    cluster_summary = question_summary["cluster_summary"]
    cluster_table = md_table(
        ["ClusterCount", "Silhouette", "TrajRatio", "LateRatio", "EndpointRatio"],
        [[
            fmt(cluster_summary.get("cluster_count", 0)),
            fmt(cluster_summary.get("silhouette", 0.0)),
            fmt(cluster_summary.get("traj_ratio", 0.0)),
            fmt(cluster_summary.get("late_ratio", 0.0)),
            fmt(cluster_summary.get("endpoint_ratio", 0.0)),
        ]],
    )
    text = f"""# {question_summary['question_id']}

## 1. 题目摘要

- 题号：`{question_summary['question_id']}`
- dataset index：`{question_summary['dataset_index']}`
- 正确 rollout：`{question_summary['correct_count']}`
- 错误 rollout：`{question_summary['wrong_count']}`
- 正确 bucket 是否切出 style：`{'是' if question_summary['style_split_correct'] else '否'}`
- 错误 bucket 是否切出 style：`{'是' if question_summary['style_split_wrong'] else '否'}`
- 正确自动聚类簇数：`{fmt(cluster_summary.get('cluster_count', 0))}`

题目文本：

> {question_summary['question_text']}

## 2. 图

- 轨迹图：[trajectory]({escape_md(relpath(trajectory_plot, question_path))})
- 正误 progress 图：[status_progress]({escape_md(relpath(status_progress_plot, question_path))})
- AvgCos 双口径图：[avgcos_dual]({escape_md(relpath(avgcos_plot, question_path))})
- Pairwise TrajDist 热图：[pairwise_heatmap]({escape_md(relpath(heatmap_plot, question_path))})

## 3. 正确轨迹自动聚类摘要

{cluster_table}

## 4. rollout 总表

{md_table(
    ["Answer", "对错", "Cluster", "Style", "Tok", "TextStep", "Formula", "ER", "Entropy", "Anis", "ID", "RawAvg", "NewlineAvg", "Endpoint", "NN Traj", "Excerpt"],
    answer_rows,
)}

## 5. 读图提示

- 如果 `TrajRatio` 和 `LateRatio` 一起明显抬高，再加上轨迹图上正确 rollout 分成多簇，才更像“方法探索”。
- 如果 `AvgCosDistSum` 抬高但 ratio 不明显，更像写法长度 / 详细程度差异。
- 如果 `EndpointRatio` 单独抬高，而前面两项不明显，更适合把终点当辅助确认，而不是主探索证据。
"""
    write_text(question_path, text)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        _ = load_json(summary_path)

    output_dir = args.output_dir.resolve() if args.output_dir else run_dir / f"hidden_exploration_analysis_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    paths = ensure_output_dirs(output_dir)
    write_metric_definitions(paths)

    records = question_record_paths(run_dir)
    if args.max_questions is not None:
        records = records[: int(args.max_questions)]

    question_summaries = []
    question_json_rows = []
    total_records = len(records)
    for record_index, record_path in enumerate(records, start=1):
        question_record = load_json(record_path)
        question_summary = summarize_question(
            question_record,
            structure_max_points=int(args.structure_max_points),
            equal_pool_segments=int(args.equal_pool_segments),
        )
        question_summaries.append(question_summary)
        question_json_rows.append(
            {
                "question_id": question_summary["question_id"],
                "question_index": int(question_summary["question_index"]),
                "dataset_index": int(question_summary["dataset_index"]),
                "correct_count": int(question_summary["correct_count"]),
                "wrong_count": int(question_summary["wrong_count"]),
                "style_split_correct": bool(question_summary["style_split_correct"]),
                "style_split_wrong": bool(question_summary["style_split_wrong"]),
                "cluster_summary": question_summary["cluster_summary"],
            }
        )
        if record_index % 20 == 0 or record_index == total_records:
            print(
                json.dumps(
                    {
                        "progress": f"{record_index}/{total_records}",
                        "question_id": question_summary["question_id"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    answer_rows = build_answer_feature_rows(question_summaries)
    prefix_rows = build_prefix_feature_rows(question_summaries)
    pair_rows = build_pair_feature_rows(question_summaries)
    question_rows = build_question_feature_rows(question_summaries)
    global_summary = build_global_summary(question_summaries)

    export_csv(paths.report_data / "answer_features.csv", answer_rows)
    export_csv(paths.report_data / "prefix_features.csv", prefix_rows)
    export_csv(paths.report_data / "pair_features.csv", pair_rows)
    export_csv(paths.report_data / "question_features.csv", question_rows)
    write_text(paths.report_data / "question_summaries.json", json.dumps(question_json_rows, ensure_ascii=False, indent=2))
    write_text(paths.report_data / "global_summary.json", json.dumps(global_summary, ensure_ascii=False, indent=2))

    plot_correct_wrong_final_metrics(question_summaries, paths.plots / "global_correct_wrong_final_metrics.png")
    plot_correct_wrong_raw_progress(question_summaries, paths.plots / "global_correct_wrong_raw_progress.png")
    plot_avgcos_dual_by_status(question_summaries, paths.plots / "global_avgcos_dual_by_status.png")
    plot_novelty_by_status(question_summaries, paths.plots / "global_novelty_by_status.png")
    plot_pairwise_cluster_ratios(question_summaries, paths.plots / "global_pairwise_cluster_ratios.png")
    plot_length_correlations(question_summaries, paths.plots / "global_length_correlations.png")
    plot_style_progress(question_summaries, paths.plots / "global_style_progress_correct.png", status="correct")
    plot_style_progress(question_summaries, paths.plots / "global_style_progress_wrong.png", status="wrong")
    plot_style_avgcos_dual(question_summaries, paths.plots / "global_style_avgcos_correct.png", status="correct")
    plot_style_avgcos_dual(question_summaries, paths.plots / "global_style_avgcos_wrong.png", status="wrong")

    write_overview(paths, question_summaries, global_summary)
    write_reward_notes(paths, question_summaries, global_summary)

    if args.question_pages_mode != "none":
        selected = question_summaries if args.question_pages_mode == "all" else select_question_summaries(question_summaries, int(args.selected_question_count))
        for question_summary in selected:
            write_question_page(paths, question_summary)

    print(json.dumps({"output_dir": str(paths.root), "question_count": len(question_summaries)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
