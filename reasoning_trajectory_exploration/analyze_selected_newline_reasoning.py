from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gsm8k_analysis.analysis import (
    build_newline_spans,
    build_question_shared_newline_mean_pool_before_pca_payload,
    mean_pool_sequence_by_spans,
    summarize_prompt_hidden_states,
)


DEFAULT_SELECTED = REPO_ROOT / "outputs" / "selected_math_qwen7b" / "analysis_metrics.json"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "selected_math_qwen7b" / "reasoning_trajectory_exploration"
DEFAULT_REPLOT_DIR = REPO_ROOT / "outputs" / "selected_math_qwen7b" / "replots_with_prompt"

STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "this",
    "then",
    "thus",
    "therefore",
    "from",
    "into",
    "have",
    "has",
    "had",
    "need",
    "needs",
    "using",
    "use",
    "used",
    "step",
    "steps",
    "will",
    "can",
    "our",
    "are",
    "was",
    "were",
    "how",
    "what",
    "when",
    "which",
    "where",
    "here",
    "there",
    "them",
    "they",
    "their",
    "find",
    "solve",
    "problem",
    "answer",
    "final",
    "let",
    "lets",
    "start",
    "first",
    "next",
    "now",
    "follow",
    "following",
    "follows",
    "given",
    "show",
    "shows",
    "shown",
    "get",
    "gets",
    "obtain",
    "obtained",
}


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _relpath(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _resolve_selected_root(root_value: str, root_prefix: Path | None) -> Path:
    raw = Path(root_value)
    if raw.is_absolute() and raw.exists():
        return raw
    if raw.exists():
        return raw.resolve()
    if root_prefix is not None and root_value.startswith("outputs/"):
        suffix = root_value.split("outputs/", 1)[1]
        candidate = root_prefix / suffix
        if candidate.exists():
            return candidate.resolve()
    candidate = REPO_ROOT / root_value
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve selected root: {root_value}")


def _resolve_artifact_path(path_value: str, source_root: Path) -> Path:
    candidate = Path(path_value)
    if candidate.exists():
        return candidate.resolve()
    text = path_value
    needle = "/outputs/"
    if needle in text:
        suffix = text.split(needle, 1)[1]
        alt = REPO_ROOT / "outputs" / "old2" / suffix
        if alt.exists():
            return alt.resolve()
        alt = REPO_ROOT / "outputs" / suffix
        if alt.exists():
            return alt.resolve()
    if "questions/" in text:
        suffix = text.split("questions/", 1)[1]
        alt = source_root / "questions" / suffix
        if alt.exists():
            return alt.resolve()
    if candidate.is_absolute():
        raise FileNotFoundError(f"Cannot resolve artifact path: {path_value}")
    alt = (REPO_ROOT / candidate).resolve()
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Cannot resolve artifact path: {path_value}")


def _excerpt(text: str, limit: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _load_tensor(path: Path) -> torch.Tensor:
    tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected tensor at {path}, got {type(tensor).__name__}")
    return tensor.detach().to(torch.float32)


def _pairwise_euclidean(points: np.ndarray) -> np.ndarray:
    diff = points[:, None, :] - points[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix.copy()
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return matrix / safe


def _pairwise_cosine_distance(vectors: np.ndarray) -> np.ndarray:
    normalized = _normalize_rows(vectors)
    sim = normalized @ normalized.T
    return 1.0 - np.clip(sim, -1.0, 1.0)


def _rowwise_cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = _normalize_rows(left)
    right_norm = _normalize_rows(right)
    cosines = np.sum(left_norm * right_norm, axis=1)
    return 1.0 - np.clip(cosines, -1.0, 1.0)


def _nonzero_median(values: list[float], default: float = 1.0) -> float:
    nonzero = [float(value) for value in values if float(value) > 1e-12]
    if not nonzero:
        return default
    return float(np.median(nonzero))


def _connected_components(distance_matrix: np.ndarray, threshold: float) -> list[list[int]]:
    n = int(distance_matrix.shape[0])
    seen: set[int] = set()
    components: list[list[int]] = []
    for start in range(n):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            neighbors = np.where(distance_matrix[node] <= threshold)[0].tolist()
            for neighbor in neighbors:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=lambda comp: (len(comp), comp), reverse=True)


def _adaptive_graph_clusters(
    distance_matrix: np.ndarray,
    factor: float,
) -> tuple[list[list[int]], float]:
    n = int(distance_matrix.shape[0])
    if n <= 1:
        return [[0]], 0.0
    nearest: list[float] = []
    for row in distance_matrix:
        nonzero = row[row > 1e-9]
        nearest.append(float(nonzero.min()) if nonzero.size else 0.0)
    threshold = float(np.median(nearest) * factor)
    if threshold <= 0.0:
        threshold = 1e-6
    clusters = _connected_components(distance_matrix, threshold)
    return clusters, threshold


def _polyline_with_prompt(prompt_segment: np.ndarray | None, coordinates: np.ndarray) -> np.ndarray:
    points: list[np.ndarray] = []
    if prompt_segment is not None and prompt_segment.size:
        points.append(prompt_segment.reshape(1, -1)[0])
    for row in coordinates:
        points.append(np.asarray(row, dtype=np.float64))
    if not points:
        return np.zeros((0, coordinates.shape[1] if coordinates.ndim == 2 else 2), dtype=np.float64)
    return np.stack(points, axis=0)


def _curve_length(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    diffs = np.diff(points, axis=0)
    return float(np.linalg.norm(diffs, axis=1).sum())


def _resample_curve(points: np.ndarray, bins: int) -> np.ndarray:
    if points.shape[0] == 0:
        return np.zeros((bins + 1, 2), dtype=np.float64)
    if points.shape[0] == 1:
        return np.repeat(points, bins + 1, axis=0)
    diffs = np.diff(points, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        return np.repeat(points[:1], bins + 1, axis=0)
    targets = np.linspace(0.0, total, bins + 1)
    sampled: list[np.ndarray] = []
    for target in targets:
        index = int(np.searchsorted(cumulative, target, side="right") - 1)
        index = min(max(index, 0), len(seg_lengths) - 1)
        left = cumulative[index]
        right = cumulative[index + 1]
        if right - left <= 1e-12:
            sampled.append(points[index].copy())
            continue
        alpha = (target - left) / (right - left)
        sampled.append(points[index] * (1.0 - alpha) + points[index + 1] * alpha)
    return np.stack(sampled, axis=0)


def _curve_profile(points: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    sampled = _resample_curve(points, bins=bins)
    diffs = np.diff(sampled, axis=0)
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    unit = diffs / np.where(norms > 1e-12, norms, 1.0)
    return sampled, unit


def _direction_divergence(unit_a: np.ndarray, unit_b: np.ndarray) -> tuple[float, list[float]]:
    cosines = np.sum(unit_a * unit_b, axis=1)
    stage = (1.0 - np.clip(cosines, -1.0, 1.0)).tolist()
    return float(np.mean(stage)) if stage else 0.0, [float(value) for value in stage]


def _turning_angles(points: np.ndarray) -> dict[str, float]:
    if points.shape[0] < 3:
        return {"mean_turn_radians": 0.0, "mean_turn_degrees": 0.0}
    diffs = np.diff(points, axis=0)
    turns: list[float] = []
    for left, right in zip(diffs[:-1], diffs[1:]):
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denom <= 1e-12:
            turns.append(0.0)
            continue
        cosine = float(np.dot(left, right) / denom)
        angle = math.acos(max(-1.0, min(1.0, cosine)))
        turns.append(angle)
    mean_turn = float(np.mean(turns)) if turns else 0.0
    return {
        "mean_turn_radians": mean_turn,
        "mean_turn_degrees": math.degrees(mean_turn),
    }


def _stage_text(segment_texts: list[str], stage_index: int, bins: int) -> str:
    if not segment_texts:
        return ""
    target = min(len(segment_texts) - 1, int(round(((stage_index + 0.5) / bins) * (len(segment_texts) - 1))))
    return segment_texts[target]


def _stage_excerpts(segment_texts: list[str], bins: int) -> dict[str, str]:
    if bins <= 0:
        return {"early": "", "middle": "", "late": ""}
    indices = {
        "early": 0,
        "middle": bins // 2,
        "late": bins - 1,
    }
    return {
        key: _excerpt(_stage_text(segment_texts, stage_index=value, bins=bins), 180)
        for key, value in indices.items()
    }


def _tokenize_for_ngrams(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def _text_ngrams(text: str, max_n: int = 3) -> set[str]:
    tokens = _tokenize_for_ngrams(text)
    grams: set[str] = set()
    for n in range(1, max_n + 1):
        for index in range(0, len(tokens) - n + 1):
            piece = tokens[index : index + n]
            if all(token in STOPWORDS for token in piece):
                continue
            grams.add(" ".join(piece))
    return grams


def _cluster_text_motifs(
    answer_texts: dict[int, str],
    members: list[int],
    top_k: int = 6,
) -> dict[str, list[str]]:
    if not members:
        return {"common": [], "distinctive": []}
    member_sets = {index: _text_ngrams(answer_texts[index]) for index in members}
    outside = [index for index in answer_texts if index not in members]
    outside_sets = {index: _text_ngrams(answer_texts[index]) for index in outside}

    in_counts: Counter[str] = Counter()
    out_counts: Counter[str] = Counter()
    for grams in member_sets.values():
        in_counts.update(grams)
    for grams in outside_sets.values():
        out_counts.update(grams)

    member_count = len(members)
    outside_count = max(1, len(outside))
    support_threshold = member_count if member_count <= 2 else max(2, math.ceil(member_count * 0.6))

    common_candidates = []
    distinctive_candidates = []
    for gram, count in in_counts.items():
        in_support = count / member_count
        out_support = out_counts.get(gram, 0) / outside_count
        score = in_support - out_support
        entry = (score, count, len(gram.split()), gram)
        if count >= support_threshold:
            common_candidates.append(entry)
        if score > 0:
            distinctive_candidates.append(entry)

    common_candidates.sort(reverse=True)
    distinctive_candidates.sort(reverse=True)

    return {
        "common": [item[3] for item in common_candidates[:top_k]],
        "distinctive": [item[3] for item in distinctive_candidates[:top_k]],
    }


def _cluster_medoid(distance_matrix: np.ndarray, members: list[int]) -> int:
    if len(members) == 1:
        return members[0]
    sub = distance_matrix[np.ix_(members, members)]
    mean_dist = sub.mean(axis=1)
    return members[int(np.argmin(mean_dist))]


def _within_pair_values(distance_matrix: np.ndarray, members: list[int]) -> list[float]:
    return [
        float(distance_matrix[i, j])
        for i in members
        for j in members
        if i < j
    ]


def _between_pair_values(distance_matrix: np.ndarray, left: list[int], right: list[int]) -> list[float]:
    return [
        float(distance_matrix[i, j])
        for i in left
        for j in right
    ]


def _cluster_prediction_purity(predicted_answers: list[str]) -> float:
    if not predicted_answers:
        return 0.0
    counts = Counter(predicted_answers)
    return float(max(counts.values()) / len(predicted_answers))


def _cluster_correctness_purity(correct_flags: list[bool]) -> float:
    if not correct_flags:
        return 0.0
    true_count = sum(1 for flag in correct_flags if flag)
    false_count = len(correct_flags) - true_count
    return float(max(true_count, false_count) / len(correct_flags))


def _label_map_from_clusters(clusters: list[dict[str, Any]]) -> dict[int, str]:
    lookup: dict[int, str] = {}
    for cluster in clusters:
        for index in cluster["answer_indices"]:
            lookup[int(index)] = str(cluster["cluster_label"])
    return lookup


def _pair_partition_agreement(left: dict[int, str], right: dict[int, str], n: int) -> float:
    total = 0
    agree = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            if (left.get(i) == left.get(j)) == (right.get(i) == right.get(j)):
                agree += 1
    if total == 0:
        return 1.0
    return float(agree / total)


def _overlap_table(
    left_clusters: list[dict[str, Any]],
    right_label_map: dict[int, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cluster in left_clusters:
        counts: Counter[str] = Counter(right_label_map[index] for index in cluster["answer_indices"])
        rows.append(
            {
                "left_cluster_label": cluster["cluster_label"],
                "distribution": [
                    {"right_cluster_label": label, "count": int(count)}
                    for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
                ],
            }
        )
    return rows


def _format_overlap_line(row: dict[str, Any]) -> str:
    payload = ", ".join(
        f"{item['right_cluster_label']}({item['count']})"
        for item in row["distribution"]
    )
    return f"- `{row['left_cluster_label']}` -> {payload}"


def _cluster_payloads(
    clusters: list[list[int]],
    label_prefix: str,
    answers: list[dict[str, Any]],
    distance_matrix: np.ndarray,
    aux_distance_matrix: np.ndarray | None,
    trajectory_bins: int,
    text_field: str,
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    text_lookup = {answer["answer_index"]: str(answer[text_field]) for answer in answers}
    final_lookup = {answer["answer_index"]: str(answer["segment_texts"][-1]) if answer["segment_texts"] else "" for answer in answers}
    payloads: list[dict[str, Any]] = []
    label_map: dict[int, str] = {}

    for cluster_id, members in enumerate(clusters):
        label = f"{label_prefix}{cluster_id}"
        for member in members:
            label_map[member] = label
        within = _within_pair_values(distance_matrix, members)
        within_aux = _within_pair_values(aux_distance_matrix, members) if aux_distance_matrix is not None else []
        predicted_answers = [str(answers[index]["predicted_answer"]) for index in members]
        correct_flags = [bool(answers[index]["correct"]) for index in members]
        medoid = _cluster_medoid(distance_matrix, members)
        medoid_answer = answers[medoid]
        text_motifs = _cluster_text_motifs(text_lookup, members)
        final_motifs = _cluster_text_motifs(final_lookup, members)
        payloads.append(
            {
                "cluster_label": label,
                "size": len(members),
                "answer_indices": members,
                "correct_count": int(sum(correct_flags)),
                "predicted_answers": predicted_answers,
                "prediction_purity": _cluster_prediction_purity(predicted_answers),
                "correctness_purity": _cluster_correctness_purity(correct_flags),
                "mean_within_distance": float(np.mean(within)) if within else 0.0,
                "mean_within_aux_distance": float(np.mean(within_aux)) if within_aux else 0.0,
                "medoid_answer_index": int(medoid_answer["answer_index"]),
                "medoid_predicted_answer": medoid_answer["predicted_answer"],
                "medoid_stage_excerpts": _stage_excerpts(medoid_answer["segment_texts"], trajectory_bins),
                "medoid_final_excerpt": _excerpt(medoid_answer["segment_texts"][-1] if medoid_answer["segment_texts"] else "", 180),
                "common_response_motifs": text_motifs["common"],
                "distinctive_response_motifs": text_motifs["distinctive"],
                "common_final_motifs": final_motifs["common"],
                "distinctive_final_motifs": final_motifs["distinctive"],
                "segment_count_min": int(min(answers[index]["segment_count"] for index in members)),
                "segment_count_max": int(max(answers[index]["segment_count"] for index in members)),
                "mean_turn_degrees": float(np.mean([answers[index]["mean_turn_degrees"] for index in members])),
            }
        )
    return payloads, label_map


def _endpoint_pair_comparisons(
    endpoint_clusters: list[dict[str, Any]],
    endpoint_distance_2d: np.ndarray,
    endpoint_hidden_cos: np.ndarray,
    answers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    fallback_within = _nonzero_median(
        [cluster["mean_within_distance"] for cluster in endpoint_clusters],
        default=1.0,
    )
    for left_index in range(len(endpoint_clusters)):
        for right_index in range(left_index + 1, len(endpoint_clusters)):
            left = endpoint_clusters[left_index]
            right = endpoint_clusters[right_index]
            between_2d = _between_pair_values(endpoint_distance_2d, left["answer_indices"], right["answer_indices"])
            between_hidden = _between_pair_values(endpoint_hidden_cos, left["answer_indices"], right["answer_indices"])
            within_baseline = 0.5 * (left["mean_within_distance"] + right["mean_within_distance"])
            safe_baseline = max(within_baseline, fallback_within, 1e-6)
            comparisons.append(
                {
                    "cluster_pair": f"{left['cluster_label']} vs {right['cluster_label']}",
                    "between_mean_distance_2d": float(np.mean(between_2d)) if between_2d else 0.0,
                    "between_mean_distance_hidden": float(np.mean(between_hidden)) if between_hidden else 0.0,
                    "contrast_ratio_2d": float(np.mean(between_2d) / safe_baseline) if between_2d else 0.0,
                    "left_final_excerpt": left["medoid_final_excerpt"],
                    "right_final_excerpt": right["medoid_final_excerpt"],
                    "left_predicted_answers": left["predicted_answers"],
                    "right_predicted_answers": right["predicted_answers"],
                }
            )
    comparisons.sort(
        key=lambda item: (item["contrast_ratio_2d"], item["between_mean_distance_hidden"]),
        reverse=True,
    )
    return comparisons


def _trajectory_pair_comparisons(
    trajectory_clusters: list[dict[str, Any]],
    trajectory_distance_matrix: np.ndarray,
    stage_direction_lookup: dict[tuple[int, int], list[float]],
    answers: list[dict[str, Any]],
    bins: int,
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    fallback_within = _nonzero_median(
        [cluster["mean_within_distance"] for cluster in trajectory_clusters],
        default=1.0,
    )
    for left_index in range(len(trajectory_clusters)):
        for right_index in range(left_index + 1, len(trajectory_clusters)):
            left = trajectory_clusters[left_index]
            right = trajectory_clusters[right_index]
            between = _between_pair_values(trajectory_distance_matrix, left["answer_indices"], right["answer_indices"])
            within_baseline = 0.5 * (left["mean_within_distance"] + right["mean_within_distance"])
            safe_baseline = max(within_baseline, fallback_within, 1e-6)
            stage_scores = [[] for _ in range(bins)]
            for a in left["answer_indices"]:
                for b in right["answer_indices"]:
                    stage_profile = stage_direction_lookup[(a, b)]
                    for stage_index, value in enumerate(stage_profile):
                        stage_scores[stage_index].append(float(value))
            mean_stage_scores = [float(np.mean(values)) if values else 0.0 for values in stage_scores]
            stage_order = np.argsort(mean_stage_scores)[::-1].tolist()[:2]
            left_medoid = answers[left["medoid_answer_index"]]
            right_medoid = answers[right["medoid_answer_index"]]
            comparisons.append(
                {
                    "cluster_pair": f"{left['cluster_label']} vs {right['cluster_label']}",
                    "between_mean_distance": float(np.mean(between)) if between else 0.0,
                    "contrast_ratio": float(np.mean(between) / safe_baseline) if between else 0.0,
                    "stage_divergence_profile": mean_stage_scores,
                    "top_divergent_stages": [
                        {
                            "stage_index": int(stage_index),
                            "stage_divergence": float(mean_stage_scores[stage_index]),
                            "left_excerpt": _excerpt(_stage_text(left_medoid["segment_texts"], stage_index, bins), 180),
                            "right_excerpt": _excerpt(_stage_text(right_medoid["segment_texts"], stage_index, bins), 180),
                        }
                        for stage_index in stage_order
                    ],
                }
            )
    comparisons.sort(
        key=lambda item: (item["contrast_ratio"], item["between_mean_distance"]),
        reverse=True,
    )
    return comparisons


def _global_stage_variance(stage_direction_lookup: dict[tuple[int, int], list[float]], n_answers: int, bins: int) -> list[float]:
    values = [[] for _ in range(bins)]
    for i in range(n_answers):
        for j in range(i + 1, n_answers):
            stage_profile = stage_direction_lookup[(i, j)]
            for stage_index, value in enumerate(stage_profile):
                values[stage_index].append(float(value))
    return [float(np.mean(bucket)) if bucket else 0.0 for bucket in values]


def _high_variance_stage_examples(
    stage_variance: list[float],
    answers: list[dict[str, Any]],
    bins: int,
) -> list[dict[str, Any]]:
    top = np.argsort(stage_variance)[::-1].tolist()[:3]
    result: list[dict[str, Any]] = []
    for stage_index in top:
        medoid_like = min(
            answers,
            key=lambda answer: abs(answer["segment_count"] - (stage_index + 1)),
        )
        result.append(
            {
                "stage_index": int(stage_index),
                "variance": float(stage_variance[stage_index]),
                "example_excerpt": _excerpt(_stage_text(medoid_like["segment_texts"], stage_index, bins), 180),
            }
        )
    return result


def _predicted_answer_to_clusters(answers: list[dict[str, Any]], label_map: dict[int, str]) -> list[dict[str, Any]]:
    groups: defaultdict[str, set[str]] = defaultdict(set)
    for answer in answers:
        groups[str(answer["predicted_answer"])].add(str(label_map[int(answer["answer_index"])]))
    payload: list[dict[str, Any]] = []
    for predicted_answer, labels in sorted(groups.items(), key=lambda item: (len(item[1]), item[0]), reverse=True):
        payload.append(
            {
                "predicted_answer": predicted_answer,
                "cluster_labels": sorted(labels),
                "cluster_count": len(labels),
            }
        )
    return payload


def _mixed_clusters(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for cluster in clusters:
        unique_predictions = sorted(set(cluster["predicted_answers"]))
        if len(unique_predictions) > 1:
            payload.append(
                {
                    "cluster_label": cluster["cluster_label"],
                    "predicted_answers": unique_predictions,
                    "size": cluster["size"],
                }
            )
    return payload


def _build_reward_signals(
    answers: list[dict[str, Any]],
    endpoint_hidden_cos: np.ndarray,
    trajectory_distance_2d: np.ndarray,
    trajectory_distance_hidden: np.ndarray,
    trajectory_clusters_2d: list[dict[str, Any]],
    stage_variance: list[float],
    stage_direction_lookup: dict[tuple[int, int], list[float]],
) -> list[dict[str, Any]]:
    cluster_lookup = _label_map_from_clusters(trajectory_clusters_2d)
    cluster_size_lookup = {
        cluster["cluster_label"]: int(cluster["size"])
        for cluster in trajectory_clusters_2d
    }
    top_stage_indices = np.argsort(stage_variance)[::-1].tolist()[: max(1, min(3, len(stage_variance)))]
    reward_rows: list[dict[str, Any]] = []
    for answer in answers:
        index = int(answer["answer_index"])
        other_indices = [other for other in range(len(answers)) if other != index]
        endpoint_nearest = min(float(endpoint_hidden_cos[index, other]) for other in other_indices) if other_indices else 0.0
        trajectory_2d_mean = float(np.mean([trajectory_distance_2d[index, other] for other in other_indices])) if other_indices else 0.0
        trajectory_hidden_mean = float(np.mean([trajectory_distance_hidden[index, other] for other in other_indices])) if other_indices else 0.0
        stage_branch_score = 0.0
        if other_indices:
            stage_values = []
            for stage_index in top_stage_indices:
                comparisons = []
                for other in other_indices:
                    comparisons.append(stage_direction_lookup[(index, other)][stage_index])
                stage_values.append(float(np.mean(comparisons)) if comparisons else 0.0)
            stage_branch_score = float(np.mean(stage_values)) if stage_values else 0.0
        cluster_label = cluster_lookup[index]
        cluster_size = cluster_size_lookup[cluster_label]
        anti_collapse = float(math.log((len(answers) + 1e-6) / max(cluster_size, 1)))
        reward_rows.append(
            {
                "answer_index": index,
                "predicted_answer": answer["predicted_answer"],
                "trajectory_cluster_label": cluster_label,
                "endpoint_nearest_hidden_cosine": endpoint_nearest,
                "trajectory_distance_2d_mean": trajectory_2d_mean,
                "trajectory_distance_hidden_mean": trajectory_hidden_mean,
                "branch_stage_score": stage_branch_score,
                "anti_collapse_bonus": anti_collapse,
            }
        )
    return reward_rows


def _analysis_conclusion(question_result: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    endpoint_clusters = question_result["endpoint_clusters_2d"]
    trajectory_clusters = question_result["trajectory_clusters_2d"]
    endpoint_to_traj = question_result["endpoint_to_trajectory_overlap"]
    hidden_agreement = question_result["trajectory_cluster_pair_agreement_2d_vs_hidden"]
    endpoint_agreement = question_result["endpoint_cluster_pair_agreement_2d_vs_hidden"]

    lines.append(
        f"终点可见聚类数是 `{len(endpoint_clusters)}`，2D 轨迹聚类数是 `{len(trajectory_clusters)}`，"
        f"两者的 pair agreement 是 `{question_result['endpoint_vs_trajectory_pair_agreement']:.3f}`。"
    )
    if hidden_agreement >= endpoint_agreement:
        lines.append(
            f"终点 2D/hidden 一致性是 `{endpoint_agreement:.3f}`，轨迹 2D/hidden 一致性是 `{hidden_agreement:.3f}`。"
            " 这道题里 trajectory 的分叉在原始 hidden space 里同样成立，适合拿来做探索奖励。"
        )
    else:
        lines.append(
            f"终点 2D/hidden 一致性是 `{endpoint_agreement:.3f}`，轨迹 2D/hidden 一致性是 `{hidden_agreement:.3f}`。"
            " 这道题的终点结构比路径结构更稳定，所以奖励设计要更偏向 hidden trajectory，而不是只看 2D 图。"
        )

    same_answer_multiple_trajectory = [
        row for row in question_result["predicted_answer_to_trajectory_clusters"]
        if row["cluster_count"] > 1
    ]
    if same_answer_multiple_trajectory:
        example = same_answer_multiple_trajectory[0]
        lines.append(
            f"同一个最终答案 `{example['predicted_answer']}` 同时出现在多个 trajectory cluster"
            f"（`{', '.join(example['cluster_labels'])}`）里，说明这道题存在“同答不同过程”。"
        )

    mixed_traj_clusters = _mixed_clusters(trajectory_clusters)
    if mixed_traj_clusters:
        example = mixed_traj_clusters[0]
        lines.append(
            f"trajectory cluster `{example['cluster_label']}` 内同时含有多个预测答案"
            f"（`{', '.join(example['predicted_answers'])}`），这更像“同一大过程里后段局部算错/格式偏掉”，"
            "而不是从一开始就走了完全不同的方法。"
        )

    split_rows = [
        row for row in endpoint_to_traj
        if len(row["distribution"]) > 1
    ]
    if split_rows:
        example = split_rows[0]
        distribution = ", ".join(
            f"{item['right_cluster_label']}({item['count']})"
            for item in example["distribution"]
        )
        lines.append(
            f"终点 cluster `{example['left_cluster_label']}` 被 trajectory clustering 拆成 `{distribution}`，"
            "说明“终点接近”不等于“中途过程相同”。"
        )

    top_stage = question_result["global_high_variance_stages"][0]
    lines.append(
        f"全局方向方差最大的阶段是 `{top_stage['stage_index']}`，方差值 `{top_stage['variance']:.3f}`。"
        " 这个阶段最适合拿来设计 branch-level intrinsic reward。"
    )
    return lines


def _markdown_motif_list(values: list[str]) -> str:
    if not values:
        return "无明显稳定 motifs"
    return " | ".join(f"`{value}`" for value in values[:6])


def _write_cluster_section(
    lines: list[str],
    title: str,
    clusters: list[dict[str, Any]],
    pair_comparisons: list[dict[str, Any]] | None,
) -> None:
    lines.extend([f"## {title}", ""])
    for cluster in clusters:
        members = ", ".join(f"A{index}" for index in cluster["answer_indices"])
        preds = ", ".join(cluster["predicted_answers"])
        lines.extend(
            [
                f"### {cluster['cluster_label']}",
                "",
                f"- 成员：`{members}`",
                f"- 预测答案：`{preds}`",
                f"- 正确数：`{cluster['correct_count']}/{cluster['size']}`",
                f"- prediction purity：`{cluster['prediction_purity']:.3f}`",
                f"- correctness purity：`{cluster['correctness_purity']:.3f}`",
                f"- 类内主距离均值：`{cluster['mean_within_distance']:.4f}`",
                f"- 类内辅距离均值：`{cluster['mean_within_aux_distance']:.4f}`",
                f"- 段数范围：`{cluster['segment_count_min']} - {cluster['segment_count_max']}`",
                f"- 平均转向角：`{cluster['mean_turn_degrees']:.1f}` 度",
                f"- 代表答案：`A{cluster['medoid_answer_index']}`，预测 `{cluster['medoid_predicted_answer']}`",
                f"- 共同 response motifs：{_markdown_motif_list(cluster['common_response_motifs'])}",
                f"- 区分性 response motifs：{_markdown_motif_list(cluster['distinctive_response_motifs'])}",
                f"- 共同末段 motifs：{_markdown_motif_list(cluster['common_final_motifs'])}",
                f"- 早期代表段：{cluster['medoid_stage_excerpts']['early']}",
                f"- 中期代表段：{cluster['medoid_stage_excerpts']['middle']}",
                f"- 后期代表段：{cluster['medoid_stage_excerpts']['late']}",
                f"- 代表末段：{cluster['medoid_final_excerpt']}",
                "",
            ]
        )
    if pair_comparisons:
        lines.extend(["### 类间对比", ""])
        for pair in pair_comparisons[:3]:
            lines.append(f"- `{pair['cluster_pair']}`")
            if "between_mean_distance_2d" in pair:
                lines.append(
                    f"- 终点 2D 类间均值：`{pair['between_mean_distance_2d']:.4f}`，"
                    f"hidden 终点均值：`{pair['between_mean_distance_hidden']:.4f}`，"
                    f"对比倍率：`{pair['contrast_ratio_2d']:.4f}`"
                )
                lines.append(f"- 左类末段：{pair['left_final_excerpt']}")
                lines.append(f"- 右类末段：{pair['right_final_excerpt']}")
            else:
                lines.append(
                    f"- 轨迹类间均值：`{pair['between_mean_distance']:.4f}`，"
                    f"对比倍率：`{pair['contrast_ratio']:.4f}`"
                )
                for stage in pair["top_divergent_stages"]:
                    lines.append(
                        f"- 分叉阶段 `{stage['stage_index']}`，差异 `{stage['stage_divergence']:.4f}`"
                    )
                    lines.append(f"- 左类代表段：{stage['left_excerpt']}")
                    lines.append(f"- 右类代表段：{stage['right_excerpt']}")
            lines.append("")


def _question_level_report(question_result: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# 题目 {question_result['selected_question_id']}",
        "",
        f"- 数据集索引：`{question_result['dataset_index']}`",
        f"- 源目录：`{question_result['source_root']}`",
        f"- 图像：`{question_result['replot_image']}`",
        f"- 方向分段数：`{question_result['trajectory_bins']}`",
        "",
        "## 题目",
        "",
        question_result["question_text"],
        "",
        "## 高层结论",
        "",
    ]
    for item in question_result["analysis_conclusion"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## 聚类关系总览",
            "",
            f"- 终点 2D / hidden pair agreement：`{question_result['endpoint_cluster_pair_agreement_2d_vs_hidden']:.3f}`",
            f"- 轨迹 2D / hidden pair agreement：`{question_result['trajectory_cluster_pair_agreement_2d_vs_hidden']:.3f}`",
            f"- 终点 2D / 轨迹 2D pair agreement：`{question_result['endpoint_vs_trajectory_pair_agreement']:.3f}`",
            "",
            "### 终点 cluster 被 trajectory cluster 如何拆开",
            "",
        ]
    )
    for row in question_result["endpoint_to_trajectory_overlap"]:
        lines.append(_format_overlap_line(row))
    lines.extend(["", "### trajectory cluster 内的最终答案分布", ""])
    for cluster in question_result["trajectory_clusters_2d"]:
        counts = Counter(cluster["predicted_answers"])
        payload = ", ".join(f"{answer}:{count}" for answer, count in counts.items())
        lines.append(f"- `{cluster['cluster_label']}` -> {payload}")
    lines.extend(["", "### 同一最终答案跨多少个 trajectory cluster", ""])
    for row in question_result["predicted_answer_to_trajectory_clusters"]:
        lines.append(
            f"- `{row['predicted_answer']}` -> `{', '.join(row['cluster_labels'])}`"
            f"（cluster 数 `{row['cluster_count']}`）"
        )
    lines.extend(["", "## 全局高方差阶段", ""])
    for row in question_result["global_high_variance_stages"]:
        lines.append(
            f"- 阶段 `{row['stage_index']}`，方差 `{row['variance']:.4f}`，示例：{row['example_excerpt']}"
        )
    lines.append("")

    _write_cluster_section(
        lines=lines,
        title="终点聚类（共享 PCA 的 2D 终点）",
        clusters=question_result["endpoint_clusters_2d"],
        pair_comparisons=question_result["endpoint_pair_comparisons"],
    )
    _write_cluster_section(
        lines=lines,
        title="终点聚类（降维前 hidden 终点）",
        clusters=question_result["endpoint_clusters_hidden"],
        pair_comparisons=None,
    )
    _write_cluster_section(
        lines=lines,
        title="轨迹聚类（共享 PCA 的 2D 轨迹）",
        clusters=question_result["trajectory_clusters_2d"],
        pair_comparisons=question_result["trajectory_pair_comparisons_2d"],
    )
    _write_cluster_section(
        lines=lines,
        title="轨迹聚类（降维前 hidden trajectory）",
        clusters=question_result["trajectory_clusters_hidden"],
        pair_comparisons=None,
    )

    lines.extend(["## 可用于 Intrinsic Reward 的逐样本信号", ""])
    for row in sorted(question_result["reward_signals"], key=lambda item: item["answer_index"]):
        lines.append(
            f"- A{row['answer_index']} | 预测 `{row['predicted_answer']}` | traj `{row['trajectory_cluster_label']}`"
            f" | endpoint 最近邻 `{row['endpoint_nearest_hidden_cosine']:.4f}`"
            f" | traj2d 均值 `{row['trajectory_distance_2d_mean']:.4f}`"
            f" | trajH 均值 `{row['trajectory_distance_hidden_mean']:.4f}`"
            f" | branch score `{row['branch_stage_score']:.4f}`"
            f" | anti-collapse `{row['anti_collapse_bonus']:.4f}`"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def analyze_question(
    selected_question_id: str,
    source_root: Path,
    question_record: dict[str, Any],
    output_dir: Path,
    trajectory_bins: int,
    replot_dir: Path,
) -> dict[str, Any]:
    answer_entries: list[dict[str, Any]] = []
    answer_records: list[dict[str, Any]] = []

    for answer in sorted(question_record["answers"], key=lambda item: int(item["answer_index"])):
        hidden_artifacts = answer["hidden_state_artifacts"]
        text_artifacts = answer["text_artifacts"]
        response_path = _resolve_artifact_path(hidden_artifacts["response_hidden_state_file"], source_root)
        prompt_path = _resolve_artifact_path(hidden_artifacts["prompt_hidden_state_file"], source_root)

        response_hidden_states = _load_tensor(response_path)
        prompt_hidden_states = _load_tensor(prompt_path)
        response_token_text_pieces = list(answer["response_token_text_pieces"])
        spans = build_newline_spans(response_token_text_pieces)
        pooled_hidden_states, spans = mean_pool_sequence_by_spans(response_hidden_states, spans)
        prompt_segment_hidden = summarize_prompt_hidden_states(
            prompt_hidden_states,
            hidden_size=int(response_hidden_states.size(-1)),
        )
        prompt_segment_np = prompt_segment_hidden.detach().cpu().numpy() if prompt_segment_hidden.numel() else np.zeros((0, int(response_hidden_states.size(-1))), dtype=np.float32)
        pooled_hidden_np = pooled_hidden_states.detach().cpu().numpy()
        hidden_polyline = _polyline_with_prompt(prompt_segment_np, pooled_hidden_np)
        segment_texts = ["".join(response_token_text_pieces[start:end]).strip() for start, end in spans]

        answer_entries.append(
            {
                "answer_index": int(answer["answer_index"]),
                "correct": bool(answer["correct"]),
                "prompt_token_count": len(answer["prompt_tokens"]),
                "response_hidden_states": response_hidden_states,
                "prompt_hidden_states": prompt_hidden_states,
                "response_token_text_pieces": response_token_text_pieces,
            }
        )
        answer_records.append(
            {
                "answer_index": int(answer["answer_index"]),
                "correct": bool(answer["correct"]),
                "predicted_answer": str(answer.get("predicted_answer")),
                "trimmed_response_text": str(answer.get("trimmed_response_text", "")),
                "segment_count": len(segment_texts),
                "segment_texts": segment_texts,
                "segment_excerpts": [_excerpt(segment, 180) for segment in segment_texts],
                "prompt_text_file": _relpath(_resolve_artifact_path(text_artifacts["prompt_text_file"], source_root)),
                "trimmed_response_text_file": _relpath(_resolve_artifact_path(text_artifacts["trimmed_response_text_file"], source_root)),
                "hidden_polyline": hidden_polyline,
                "final_hidden": pooled_hidden_np[-1].copy(),
            }
        )

    shared_payload = build_question_shared_newline_mean_pool_before_pca_payload(answer_entries)
    replot_image = replot_dir / f"question_{selected_question_id}_question_shared_newline_mean_pool_before_pca_traj_08.png"

    trajectories_2d: list[np.ndarray] = []
    sampled_2d: list[np.ndarray] = []
    direction_2d: list[np.ndarray] = []
    sampled_hidden: list[np.ndarray] = []
    direction_hidden: list[np.ndarray] = []
    endpoints_2d: list[np.ndarray] = []
    final_hidden_vectors: list[np.ndarray] = []
    path_lengths_2d: list[float] = []
    stage_direction_lookup: dict[tuple[int, int], list[float]] = {}

    answers: list[dict[str, Any]] = []
    for payload_answer, record in zip(shared_payload["answers"], answer_records):
        prompt_segment_payload = payload_answer.get("prompt_segment")
        prompt_2d = None
        if prompt_segment_payload is not None:
            prompt_2d = np.asarray(prompt_segment_payload["coordinates"], dtype=np.float64).reshape(1, -1)
        coordinates_2d = np.asarray(payload_answer["coordinates"], dtype=np.float64)
        polyline_2d = _polyline_with_prompt(prompt_2d, coordinates_2d)
        trajectories_2d.append(polyline_2d)
        endpoints_2d.append(polyline_2d[-1])
        final_hidden_vectors.append(record["final_hidden"])
        path_lengths_2d.append(_curve_length(polyline_2d))
        sampled_curve_2d, unit_curve_2d = _curve_profile(polyline_2d, bins=trajectory_bins)
        sampled_curve_hidden, unit_curve_hidden = _curve_profile(record["hidden_polyline"], bins=trajectory_bins)
        sampled_2d.append(sampled_curve_2d)
        direction_2d.append(unit_curve_2d)
        sampled_hidden.append(sampled_curve_hidden)
        direction_hidden.append(unit_curve_hidden)
        turning = _turning_angles(polyline_2d)
        answers.append(
            {
                "answer_index": record["answer_index"],
                "correct": record["correct"],
                "predicted_answer": record["predicted_answer"],
                "segment_count": record["segment_count"],
                "segment_texts": record["segment_texts"],
                "segment_excerpts": record["segment_excerpts"],
                "trimmed_response_text": record["trimmed_response_text"],
                "trajectory_2d": polyline_2d.tolist(),
                "endpoint_2d": polyline_2d[-1].tolist(),
                "path_length_2d": float(path_lengths_2d[-1]),
                "mean_turn_radians": turning["mean_turn_radians"],
                "mean_turn_degrees": turning["mean_turn_degrees"],
                "prompt_text_file": record["prompt_text_file"],
                "trimmed_response_text_file": record["trimmed_response_text_file"],
            }
        )

    n_answers = len(answers)
    endpoints_matrix = np.asarray(endpoints_2d, dtype=np.float64)
    final_hidden_matrix = np.asarray(final_hidden_vectors, dtype=np.float64)

    endpoint_distance_2d = _pairwise_euclidean(endpoints_matrix)
    endpoint_hidden_cos = _pairwise_cosine_distance(final_hidden_matrix)
    endpoint_clusters_2d_raw, endpoint_threshold_2d = _adaptive_graph_clusters(endpoint_distance_2d, factor=1.35)
    endpoint_clusters_hidden_raw, endpoint_threshold_hidden = _adaptive_graph_clusters(endpoint_hidden_cos, factor=1.35)

    trajectory_position_distance_2d = np.zeros((n_answers, n_answers), dtype=np.float64)
    trajectory_direction_distance_2d = np.zeros((n_answers, n_answers), dtype=np.float64)
    trajectory_length_distance_2d = np.zeros((n_answers, n_answers), dtype=np.float64)
    trajectory_point_cos_hidden = np.zeros((n_answers, n_answers), dtype=np.float64)
    trajectory_direction_hidden = np.zeros((n_answers, n_answers), dtype=np.float64)

    pos_values: list[float] = []
    len_values: list[float] = []
    for i in range(n_answers):
        for j in range(i + 1, n_answers):
            point_distance = float(np.linalg.norm(sampled_2d[i] - sampled_2d[j], axis=1).mean())
            direction_distance, stage_profile = _direction_divergence(direction_2d[i], direction_2d[j])
            length_gap = abs(path_lengths_2d[i] - path_lengths_2d[j])
            point_cos_hidden = float(_rowwise_cosine_distance(sampled_hidden[i], sampled_hidden[j]).mean())
            direction_hidden_score, _ = _direction_divergence(direction_hidden[i], direction_hidden[j])

            trajectory_position_distance_2d[i, j] = point_distance
            trajectory_position_distance_2d[j, i] = point_distance
            trajectory_direction_distance_2d[i, j] = direction_distance
            trajectory_direction_distance_2d[j, i] = direction_distance
            trajectory_length_distance_2d[i, j] = length_gap
            trajectory_length_distance_2d[j, i] = length_gap
            trajectory_point_cos_hidden[i, j] = point_cos_hidden
            trajectory_point_cos_hidden[j, i] = point_cos_hidden
            trajectory_direction_hidden[i, j] = direction_hidden_score
            trajectory_direction_hidden[j, i] = direction_hidden_score
            stage_direction_lookup[(i, j)] = stage_profile
            stage_direction_lookup[(j, i)] = stage_profile

            pos_values.append(point_distance)
            len_values.append(length_gap)

    pos_scale = _nonzero_median(pos_values, default=1.0)
    len_scale = _nonzero_median(len_values, default=1.0)
    trajectory_distance_2d = (
        (trajectory_position_distance_2d / pos_scale)
        + trajectory_direction_distance_2d
        + 0.25 * (trajectory_length_distance_2d / len_scale)
    )
    trajectory_distance_hidden = trajectory_point_cos_hidden + 0.5 * trajectory_direction_hidden

    trajectory_clusters_2d_raw, trajectory_threshold_2d = _adaptive_graph_clusters(trajectory_distance_2d, factor=1.25)
    trajectory_clusters_hidden_raw, trajectory_threshold_hidden = _adaptive_graph_clusters(trajectory_distance_hidden, factor=1.25)

    endpoint_clusters_2d, endpoint_label_map_2d = _cluster_payloads(
        clusters=endpoint_clusters_2d_raw,
        label_prefix="E2D-C",
        answers=answers,
        distance_matrix=endpoint_distance_2d,
        aux_distance_matrix=endpoint_hidden_cos,
        trajectory_bins=trajectory_bins,
        text_field="trimmed_response_text",
    )
    endpoint_clusters_hidden, endpoint_label_map_hidden = _cluster_payloads(
        clusters=endpoint_clusters_hidden_raw,
        label_prefix="EH-C",
        answers=answers,
        distance_matrix=endpoint_hidden_cos,
        aux_distance_matrix=endpoint_distance_2d,
        trajectory_bins=trajectory_bins,
        text_field="trimmed_response_text",
    )
    trajectory_clusters_2d, trajectory_label_map_2d = _cluster_payloads(
        clusters=trajectory_clusters_2d_raw,
        label_prefix="T2D-C",
        answers=answers,
        distance_matrix=trajectory_distance_2d,
        aux_distance_matrix=trajectory_distance_hidden,
        trajectory_bins=trajectory_bins,
        text_field="trimmed_response_text",
    )
    trajectory_clusters_hidden, trajectory_label_map_hidden = _cluster_payloads(
        clusters=trajectory_clusters_hidden_raw,
        label_prefix="TH-C",
        answers=answers,
        distance_matrix=trajectory_distance_hidden,
        aux_distance_matrix=trajectory_distance_2d,
        trajectory_bins=trajectory_bins,
        text_field="trimmed_response_text",
    )

    for answer in answers:
        index = int(answer["answer_index"])
        answer["endpoint_cluster_label_2d"] = endpoint_label_map_2d[index]
        answer["endpoint_cluster_label_hidden"] = endpoint_label_map_hidden[index]
        answer["trajectory_cluster_label_2d"] = trajectory_label_map_2d[index]
        answer["trajectory_cluster_label_hidden"] = trajectory_label_map_hidden[index]

    endpoint_pair_comparisons = _endpoint_pair_comparisons(
        endpoint_clusters=endpoint_clusters_2d,
        endpoint_distance_2d=endpoint_distance_2d,
        endpoint_hidden_cos=endpoint_hidden_cos,
        answers=answers,
    )
    trajectory_pair_comparisons_2d = _trajectory_pair_comparisons(
        trajectory_clusters=trajectory_clusters_2d,
        trajectory_distance_matrix=trajectory_distance_2d,
        stage_direction_lookup=stage_direction_lookup,
        answers=answers,
        bins=trajectory_bins,
    )

    stage_variance = _global_stage_variance(stage_direction_lookup, n_answers=n_answers, bins=trajectory_bins)
    high_variance_stages = _high_variance_stage_examples(stage_variance, answers=answers, bins=trajectory_bins)

    reward_signals = _build_reward_signals(
        answers=answers,
        endpoint_hidden_cos=endpoint_hidden_cos,
        trajectory_distance_2d=trajectory_distance_2d,
        trajectory_distance_hidden=trajectory_distance_hidden,
        trajectory_clusters_2d=trajectory_clusters_2d,
        stage_variance=stage_variance,
        stage_direction_lookup=stage_direction_lookup,
    )

    question_result = {
        "selected_question_id": selected_question_id,
        "dataset_index": int(question_record["dataset_index"]),
        "source_root": _relpath(source_root),
        "question_index": int(question_record["question_index"]),
        "question_text": question_record["question"],
        "reference_answer": str(question_record.get("reference_answer")),
        "replot_image": _relpath(replot_image),
        "trajectory_bins": int(trajectory_bins),
        "endpoint_cluster_threshold_2d": float(endpoint_threshold_2d),
        "endpoint_cluster_threshold_hidden": float(endpoint_threshold_hidden),
        "trajectory_cluster_threshold_2d": float(trajectory_threshold_2d),
        "trajectory_cluster_threshold_hidden": float(trajectory_threshold_hidden),
        "endpoint_distance_matrix_2d": endpoint_distance_2d.tolist(),
        "endpoint_cosine_distance_matrix_hidden": endpoint_hidden_cos.tolist(),
        "trajectory_position_distance_matrix_2d": trajectory_position_distance_2d.tolist(),
        "trajectory_direction_distance_matrix_2d": trajectory_direction_distance_2d.tolist(),
        "trajectory_distance_matrix_2d": trajectory_distance_2d.tolist(),
        "trajectory_point_cosine_distance_matrix_hidden": trajectory_point_cos_hidden.tolist(),
        "trajectory_direction_distance_matrix_hidden": trajectory_direction_hidden.tolist(),
        "trajectory_distance_matrix_hidden": trajectory_distance_hidden.tolist(),
        "global_stage_variance": stage_variance,
        "global_high_variance_stages": high_variance_stages,
        "endpoint_clusters_2d": endpoint_clusters_2d,
        "endpoint_clusters_hidden": endpoint_clusters_hidden,
        "trajectory_clusters_2d": trajectory_clusters_2d,
        "trajectory_clusters_hidden": trajectory_clusters_hidden,
        "endpoint_pair_comparisons": endpoint_pair_comparisons,
        "trajectory_pair_comparisons_2d": trajectory_pair_comparisons_2d,
        "endpoint_cluster_pair_agreement_2d_vs_hidden": _pair_partition_agreement(
            endpoint_label_map_2d, endpoint_label_map_hidden, n_answers
        ),
        "trajectory_cluster_pair_agreement_2d_vs_hidden": _pair_partition_agreement(
            trajectory_label_map_2d, trajectory_label_map_hidden, n_answers
        ),
        "endpoint_vs_trajectory_pair_agreement": _pair_partition_agreement(
            endpoint_label_map_2d, trajectory_label_map_2d, n_answers
        ),
        "endpoint_to_trajectory_overlap": _overlap_table(endpoint_clusters_2d, trajectory_label_map_2d),
        "trajectory_to_endpoint_overlap": _overlap_table(trajectory_clusters_2d, endpoint_label_map_2d),
        "predicted_answer_to_trajectory_clusters": _predicted_answer_to_clusters(answers, trajectory_label_map_2d),
        "reward_signals": reward_signals,
        "answers": answers,
    }
    question_result["analysis_conclusion"] = _analysis_conclusion(question_result)

    question_dir = output_dir / f"question_{selected_question_id}"
    _write_json(question_dir / "analysis.json", question_result)
    _write_text(question_dir / "report.md", _question_level_report(question_result))

    del answer_entries
    del answer_records
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return question_result


def build_main_report(results: list[dict[str, Any]], output_dir: Path) -> None:
    lines: list[str] = [
        "# Selected 数学题的 Trajectory / Endpoint 聚类分析",
        "",
        "这份报告针对 selected 里的 6 道题，分析对象是已经拼接 prompt 的",
        "`question_shared_newline_mean_pool_before_pca` 轨迹。",
        "",
        "这次报告和上一版的区别是：",
        "",
        "- 把终点聚类和轨迹聚类彻底拆开讨论。",
        "- 终点同时看共享 PCA 的 2D 终点和降维前 hidden 终点。",
        "- 轨迹同时看共享 PCA 的 2D trajectory 和降维前 hidden trajectory。",
        "- 每个 cluster 都补了文本 motifs、代表段落、类内纯度和类间分叉阶段。",
        "- 额外给出可直接用于 GRPO intrinsic reward 的逐样本信号。",
        "",
        "方法文档：`reasoning_trajectory_exploration/METHODOLOGY.md`",
        "Reward 文档：`reasoning_trajectory_exploration/REWARD_DESIGN.md`",
        "",
        "## 跨题总体观察",
        "",
    ]

    endpoint_agreements = [result["endpoint_cluster_pair_agreement_2d_vs_hidden"] for result in results]
    trajectory_agreements = [result["trajectory_cluster_pair_agreement_2d_vs_hidden"] for result in results]
    endpoint_vs_traj = [result["endpoint_vs_trajectory_pair_agreement"] for result in results]
    lines.extend(
        [
            f"- 终点 2D/hidden pair agreement 平均值：`{float(np.mean(endpoint_agreements)):.3f}`",
            f"- 轨迹 2D/hidden pair agreement 平均值：`{float(np.mean(trajectory_agreements)):.3f}`",
            f"- 终点 2D / 轨迹 2D pair agreement 平均值：`{float(np.mean(endpoint_vs_traj)):.3f}`",
            "- 如果某题的轨迹 2D/hidden 一致性高，而终点/轨迹一致性低，说明那道题更适合用“路径多样性”而不是“终点多样性”做 intrinsic reward。",
            "",
            "## 分题摘要",
            "",
        ]
    )

    for result in results:
        lines.extend(
            [
                f"### 题目 {result['selected_question_id']}",
                "",
                f"- 详细报告：`{_relpath(output_dir / f'question_{result['selected_question_id']}' / 'report.md')}`",
            ]
        )
        for conclusion in result["analysis_conclusion"]:
            lines.append(f"- {conclusion}")
        strongest_pair = result["trajectory_pair_comparisons_2d"][0] if result["trajectory_pair_comparisons_2d"] else None
        if strongest_pair is not None:
            lines.append(
                f"- 轨迹分叉最强的 cluster pair 是 `{strongest_pair['cluster_pair']}`，"
                f"对比倍率 `{strongest_pair['contrast_ratio']:.3f}`。"
            )
            for stage in strongest_pair["top_divergent_stages"][:1]:
                lines.append(
                    f"- 最关键的分叉阶段是 `{stage['stage_index']}`："
                    f"左类 `{stage['left_excerpt']}`；右类 `{stage['right_excerpt']}`"
                )
        lines.append("")

    _write_text(output_dir / "report.md", "\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected_metrics", type=Path, default=DEFAULT_SELECTED)
    parser.add_argument("--root_prefix", type=Path, default=REPO_ROOT / "outputs" / "old2")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--replot_dir", type=Path, default=DEFAULT_REPLOT_DIR)
    parser.add_argument("--trajectory_bins", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_metrics = _read_json(args.selected_metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for selected_question_id in sorted(selected_metrics):
        selected_entry = selected_metrics[selected_question_id]
        source_root = _resolve_selected_root(str(selected_entry["root"]), args.root_prefix)
        summary = _read_json(source_root / "summary.json")
        question_record = next(
            question
            for question in summary["questions"]
            if str(question["dataset_index"]) == str(selected_entry["dataset_index"])
        )
        result = analyze_question(
            selected_question_id=selected_question_id,
            source_root=source_root,
            question_record=question_record,
            output_dir=args.output_dir,
            trajectory_bins=args.trajectory_bins,
            replot_dir=args.replot_dir,
        )
        results.append(result)

    summary_payload = {
        "selected_metrics": _relpath(args.selected_metrics.resolve()),
        "root_prefix": _relpath(args.root_prefix.resolve()),
        "output_dir": _relpath(args.output_dir.resolve()),
        "replot_dir": _relpath(args.replot_dir.resolve()),
        "question_count": len(results),
        "questions": [
            {
                "selected_question_id": result["selected_question_id"],
                "dataset_index": result["dataset_index"],
                "source_root": result["source_root"],
                "question_report": _relpath(args.output_dir / f"question_{result['selected_question_id']}" / "report.md"),
                "analysis_json": _relpath(args.output_dir / f"question_{result['selected_question_id']}" / "analysis.json"),
            }
            for result in results
        ],
    }
    _write_json(args.output_dir / "summary.json", summary_payload)
    build_main_report(results, args.output_dir)


if __name__ == "__main__":
    main()
