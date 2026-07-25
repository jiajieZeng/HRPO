from __future__ import annotations

import argparse
import gc
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reasoning_trajectory_exploration.analyze_selected_newline_reasoning import (
    _adaptive_graph_clusters,
    _cluster_payloads,
    _excerpt,
    _load_tensor,
    _overlap_table,
    _pair_partition_agreement,
    _polyline_with_prompt,
    _read_json,
    _relpath,
    _resolve_artifact_path,
    _resolve_selected_root,
    _turning_angles,
    _write_json,
    _write_text,
)
from gsm8k_analysis.analysis import (
    build_newline_spans,
    mean_pool_sequence_by_spans,
    summarize_prompt_hidden_states,
)


DEFAULT_SELECTED = REPO_ROOT / "outputs" / "selected_math_qwen7b_2" / "analysis_metrics.json"
DEFAULT_ANALYSIS_ROOT = REPO_ROOT / "outputs" / "selected_math_qwen7b_2" / "reasoning_trajectory_exploration"
DEFAULT_OUTPUT_DIR = DEFAULT_ANALYSIS_ROOT / "dtw_no_resample_analysis"
DEFAULT_ROOT_PREFIX = REPO_ROOT / "outputs"


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix.copy()
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return matrix / safe


def _unit_directions(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 2:
        width = int(points.shape[1]) if points.ndim == 2 else 0
        return np.zeros((0, width), dtype=np.float64)
    diffs = np.diff(points, axis=0)
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    return diffs / np.where(norms > 1e-12, norms, 1.0)


def _cosine_cost_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape[0] == 0 or right.shape[0] == 0:
        return np.zeros((left.shape[0], right.shape[0]), dtype=np.float64)
    left_norm = _normalize_rows(left)
    right_norm = _normalize_rows(right)
    return 1.0 - np.clip(left_norm @ right_norm.T, -1.0, 1.0)


def _dtw_with_path(cost_matrix: np.ndarray) -> tuple[float, list[tuple[int, int]], np.ndarray]:
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 and n_cols == 0:
        return 0.0, [], np.zeros((1, 1), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        penalty = float(max(n_rows, n_cols))
        return penalty, [], np.full((n_rows + 1, n_cols + 1), np.inf, dtype=np.float64)

    dp = np.full((n_rows + 1, n_cols + 1), np.inf, dtype=np.float64)
    back = np.full((n_rows + 1, n_cols + 1), -1, dtype=np.int8)
    dp[0, 0] = 0.0

    for i in range(1, n_rows + 1):
        for j in range(1, n_cols + 1):
            choices = (
                dp[i - 1, j - 1],
                dp[i - 1, j],
                dp[i, j - 1],
            )
            move = int(np.argmin(choices))
            best = choices[move]
            dp[i, j] = cost_matrix[i - 1, j - 1] + best
            back[i, j] = move

    path: list[tuple[int, int]] = []
    i = n_rows
    j = n_cols
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        move = int(back[i, j])
        if move == 0:
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        elif move == 2:
            j -= 1
        else:
            break
    path.reverse()
    normalizer = max(1, len(path))
    return float(dp[n_rows, n_cols] / normalizer), path, dp


def _dtw_distance(left: np.ndarray, right: np.ndarray) -> tuple[float, list[tuple[int, int]], np.ndarray]:
    cost_matrix = _cosine_cost_matrix(left, right)
    distance, path, _ = _dtw_with_path(cost_matrix)
    return distance, path, cost_matrix


def _segment_labels(segment_texts: list[str]) -> tuple[list[str], list[str]]:
    point_labels = ["[PROMPT]"] + [segment if segment else "[EMPTY]" for segment in segment_texts]
    direction_labels = [segment if segment else "[EMPTY]" for segment in segment_texts]
    return point_labels, direction_labels


def _load_question_sequences(
    question_record: dict[str, Any],
    source_root: Path,
) -> list[dict[str, Any]]:
    answers: list[dict[str, Any]] = []

    for answer in sorted(question_record["answers"], key=lambda item: int(item["answer_index"])):
        hidden_artifacts = answer["hidden_state_artifacts"]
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
        prompt_segment_np = (
            prompt_segment_hidden.detach().cpu().numpy()
            if prompt_segment_hidden.numel()
            else np.zeros((0, int(response_hidden_states.size(-1))), dtype=np.float32)
        )
        pooled_hidden_np = pooled_hidden_states.detach().cpu().numpy()
        hidden_polyline = _polyline_with_prompt(prompt_segment_np, pooled_hidden_np)
        direction_sequence = _unit_directions(hidden_polyline)
        turning = _turning_angles(hidden_polyline)
        segment_texts = ["".join(response_token_text_pieces[start:end]).strip() for start, end in spans]
        point_labels, direction_labels = _segment_labels(segment_texts)

        answers.append(
            {
                "answer_index": int(answer["answer_index"]),
                "correct": bool(answer["correct"]),
                "predicted_answer": str(answer.get("predicted_answer")),
                "trimmed_response_text": str(answer.get("trimmed_response_text", "")),
                "segment_count": len(segment_texts),
                "segment_texts": segment_texts,
                "segment_excerpts": [_excerpt(segment, 180) for segment in segment_texts],
                "mean_turn_degrees": float(turning["mean_turn_degrees"]),
                "point_sequence": hidden_polyline.astype(np.float64),
                "direction_sequence": direction_sequence.astype(np.float64),
                "point_labels": point_labels,
                "direction_labels": direction_labels,
            }
        )

        del response_hidden_states
        del prompt_hidden_states
        del pooled_hidden_states
        gc.collect()

    return answers


def _pairwise_dtw(
    answers: list[dict[str, Any]],
    key: str,
) -> tuple[np.ndarray, dict[tuple[int, int], list[tuple[int, int]]], dict[tuple[int, int], np.ndarray]]:
    n_answers = len(answers)
    distance = np.zeros((n_answers, n_answers), dtype=np.float64)
    paths: dict[tuple[int, int], list[tuple[int, int]]] = {}
    costs: dict[tuple[int, int], np.ndarray] = {}

    for i in range(n_answers):
        paths[(i, i)] = [(idx, idx) for idx in range(min(answers[i][key].shape[0], answers[i][key].shape[0]))]
        costs[(i, i)] = np.zeros((answers[i][key].shape[0], answers[i][key].shape[0]), dtype=np.float64)
        for j in range(i + 1, n_answers):
            score, path, cost = _dtw_distance(answers[i][key], answers[j][key])
            distance[i, j] = score
            distance[j, i] = score
            paths[(i, j)] = path
            paths[(j, i)] = [(right, left) for left, right in path]
            costs[(i, j)] = cost
            costs[(j, i)] = cost.T.copy()
    return distance, paths, costs


def _label_map(clusters: list[dict[str, Any]]) -> dict[int, str]:
    result: dict[int, str] = {}
    for cluster in clusters:
        for answer_index in cluster["answer_indices"]:
            result[int(answer_index)] = str(cluster["cluster_label"])
    return result


def _overlap_lookup(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {str(row["left_cluster_label"]): list(row["distribution"]) for row in rows}


def _format_distribution(items: list[dict[str, Any]]) -> str:
    if not items:
        return "无"
    return ", ".join(f"{item['right_cluster_label']}({item['count']})" for item in items)


def _top_prediction_counts(cluster: dict[str, Any]) -> str:
    counts = Counter(str(item) for item in cluster["predicted_answers"])
    return ", ".join(f"{answer}:{count}" for answer, count in counts.most_common())


def _alignment_examples(
    left_answer: dict[str, Any],
    right_answer: dict[str, Any],
    path: list[tuple[int, int]],
    cost_matrix: np.ndarray,
    label_key: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    if not path:
        return []
    ranked = sorted(
        path,
        key=lambda pair: float(cost_matrix[pair[0], pair[1]]) if cost_matrix.size else 0.0,
        reverse=True,
    )
    unique: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pair in ranked:
        if pair in seen:
            continue
        seen.add(pair)
        unique.append(pair)
        if len(unique) >= top_k:
            break
    examples: list[dict[str, Any]] = []
    for left_index, right_index in unique:
        left_labels = left_answer[label_key]
        right_labels = right_answer[label_key]
        left_text = left_labels[left_index] if left_index < len(left_labels) else "[OOB]"
        right_text = right_labels[right_index] if right_index < len(right_labels) else "[OOB]"
        examples.append(
            {
                "left_index": int(left_index),
                "right_index": int(right_index),
                "local_cost": float(cost_matrix[left_index, right_index]) if cost_matrix.size else 0.0,
                "left_excerpt": _excerpt(left_text, 180),
                "right_excerpt": _excerpt(right_text, 180),
            }
        )
    return examples


def _dtw_cluster_pair_comparisons(
    clusters: list[dict[str, Any]],
    distance_matrix: np.ndarray,
    answers: list[dict[str, Any]],
    paths: dict[tuple[int, int], list[tuple[int, int]]],
    costs: dict[tuple[int, int], np.ndarray],
    label_key: str,
) -> list[dict[str, Any]]:
    answer_lookup = {int(answer["answer_index"]): answer for answer in answers}
    comparisons: list[dict[str, Any]] = []
    within_values = [
        float(cluster["mean_within_distance"])
        for cluster in clusters
        if float(cluster["mean_within_distance"]) > 1e-12
    ]
    fallback_within = float(np.median(within_values)) if within_values else 1.0

    for left_index in range(len(clusters)):
        for right_index in range(left_index + 1, len(clusters)):
            left = clusters[left_index]
            right = clusters[right_index]
            between = [
                float(distance_matrix[i, j])
                for i in left["answer_indices"]
                for j in right["answer_indices"]
            ]
            within_baseline = 0.5 * (left["mean_within_distance"] + right["mean_within_distance"])
            safe_baseline = max(within_baseline, fallback_within, 1e-6)
            left_medoid = answer_lookup[int(left["medoid_answer_index"])]
            right_medoid = answer_lookup[int(right["medoid_answer_index"])]
            medoid_path = paths.get((int(left["medoid_answer_index"]), int(right["medoid_answer_index"])), [])
            medoid_cost = costs.get(
                (int(left["medoid_answer_index"]), int(right["medoid_answer_index"])),
                np.zeros((0, 0), dtype=np.float64),
            )
            comparisons.append(
                {
                    "cluster_pair": f"{left['cluster_label']} vs {right['cluster_label']}",
                    "between_mean_distance": float(np.mean(between)) if between else 0.0,
                    "contrast_ratio": float(np.mean(between) / safe_baseline) if between else 0.0,
                    "alignment_high_cost_examples": _alignment_examples(
                        left_answer=left_medoid,
                        right_answer=right_medoid,
                        path=medoid_path,
                        cost_matrix=medoid_cost,
                        label_key=label_key,
                    ),
                }
            )
    comparisons.sort(
        key=lambda item: (item["contrast_ratio"], item["between_mean_distance"]),
        reverse=True,
    )
    return comparisons


def _question_result(
    qid: str,
    selected_entry: dict[str, Any],
    analysis_root: Path,
    root_prefix: Path,
) -> dict[str, Any]:
    source_root = _resolve_selected_root(str(selected_entry["root"]), root_prefix)
    summary = _read_json(source_root / "summary.json")
    main_analysis = _read_json(analysis_root / f"question_{qid}" / "analysis.json")
    question_record = next(
        question
        for question in summary["questions"]
        if str(question["dataset_index"]) == str(selected_entry["dataset_index"])
    )
    answers = _load_question_sequences(question_record=question_record, source_root=source_root)

    traj_distance, traj_paths, traj_costs = _pairwise_dtw(answers, key="point_sequence")
    traj_raw_clusters, traj_threshold = _adaptive_graph_clusters(traj_distance, factor=1.25)
    trajectory_clusters, trajectory_label_map = _cluster_payloads(
        clusters=traj_raw_clusters,
        label_prefix="TDTW-C",
        answers=answers,
        distance_matrix=traj_distance,
        aux_distance_matrix=None,
        trajectory_bins=6,
        text_field="trimmed_response_text",
    )

    dir_distance, dir_paths, dir_costs = _pairwise_dtw(answers, key="direction_sequence")
    dir_raw_clusters, dir_threshold = _adaptive_graph_clusters(dir_distance, factor=1.25)
    direction_clusters, direction_label_map = _cluster_payloads(
        clusters=dir_raw_clusters,
        label_prefix="DDTW-C",
        answers=answers,
        distance_matrix=dir_distance,
        aux_distance_matrix=None,
        trajectory_bins=6,
        text_field="trimmed_response_text",
    )

    endpoint_label_map = _label_map(main_analysis["endpoint_clusters_2d"])
    old_traj_label_map = _label_map(main_analysis["trajectory_clusters_2d"])

    trajectory_pair_comparisons = _dtw_cluster_pair_comparisons(
        clusters=trajectory_clusters,
        distance_matrix=traj_distance,
        answers=answers,
        paths=traj_paths,
        costs=traj_costs,
        label_key="point_labels",
    )
    direction_pair_comparisons = _dtw_cluster_pair_comparisons(
        clusters=direction_clusters,
        distance_matrix=dir_distance,
        answers=answers,
        paths=dir_paths,
        costs=dir_costs,
        label_key="direction_labels",
    )

    return {
        "selected_question_id": qid,
        "dataset_index": int(selected_entry["dataset_index"]),
        "source_root": _relpath(source_root),
        "question_text": str(question_record["question"]),
        "replot_image": str(main_analysis["replot_image"]),
        "trajectory_cluster_threshold_dtw_hidden": float(traj_threshold),
        "direction_cluster_threshold_dtw_hidden": float(dir_threshold),
        "trajectory_distance_matrix_dtw_hidden": traj_distance.tolist(),
        "direction_distance_matrix_dtw_hidden": dir_distance.tolist(),
        "trajectory_clusters_dtw_hidden": trajectory_clusters,
        "direction_clusters_dtw_hidden": direction_clusters,
        "trajectory_pair_comparisons_dtw_hidden": trajectory_pair_comparisons,
        "direction_pair_comparisons_dtw_hidden": direction_pair_comparisons,
        "trajectory_vs_original_trajectory_pair_agreement": _pair_partition_agreement(
            trajectory_label_map,
            old_traj_label_map,
            len(answers),
        ),
        "trajectory_vs_endpoint_pair_agreement": _pair_partition_agreement(
            trajectory_label_map,
            endpoint_label_map,
            len(answers),
        ),
        "direction_vs_dtw_trajectory_pair_agreement": _pair_partition_agreement(
            direction_label_map,
            trajectory_label_map,
            len(answers),
        ),
        "direction_vs_original_trajectory_pair_agreement": _pair_partition_agreement(
            direction_label_map,
            old_traj_label_map,
            len(answers),
        ),
        "direction_vs_endpoint_pair_agreement": _pair_partition_agreement(
            direction_label_map,
            endpoint_label_map,
            len(answers),
        ),
        "trajectory_to_endpoint_overlap": _overlap_table(trajectory_clusters, endpoint_label_map),
        "trajectory_to_original_trajectory_overlap": _overlap_table(trajectory_clusters, old_traj_label_map),
        "direction_to_dtw_trajectory_overlap": _overlap_table(direction_clusters, trajectory_label_map),
        "direction_to_original_trajectory_overlap": _overlap_table(direction_clusters, old_traj_label_map),
        "direction_to_endpoint_overlap": _overlap_table(direction_clusters, endpoint_label_map),
        "answers": [
            {
                "answer_index": answer["answer_index"],
                "correct": answer["correct"],
                "predicted_answer": answer["predicted_answer"],
                "segment_count": answer["segment_count"],
                "segment_texts": answer["segment_texts"],
                "mean_turn_degrees": answer["mean_turn_degrees"],
            }
            for answer in answers
        ],
    }


def _render_trajectory_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# DTW 不重采样轨迹聚类报告",
        "",
        "这份报告做的是：",
        "",
        "- 保留原始 newline mean pool 后的变长 hidden trajectory",
        "- 不再重采样到固定 bins",
        "- 直接用 DTW 比较两条轨迹",
        "- 再基于这个 DTW 距离做聚类",
        "",
        "局部代价用 hidden point 的 cosine distance：",
        "",
        "`c(i,j) = 1 - cos(h_a(i), h_b(j))`",
        "",
        "DTW 轨迹距离：",
        "",
        "`D_traj^DTW(a,b) = DTW({h_a(i)}, {h_b(j)})`",
        "",
        "这里的关键好处是：",
        "",
        "- 不强迫不同答案有相同段数",
        "- 允许一步对多步、多步对一步的错位对齐",
        "- 更贴近“同一个 reasoning step 被展开得更细”这种情况",
        "",
        "## 跨题结果",
        "",
    ]
    for result in results:
        lines.append(
            f"- `{result['selected_question_id']}`: dtw-traj clusters=`{len(result['trajectory_clusters_dtw_hidden'])}`, "
            f"vs 原 trajectory=`{result['trajectory_vs_original_trajectory_pair_agreement']:.3f}`, "
            f"vs endpoint=`{result['trajectory_vs_endpoint_pair_agreement']:.3f}`"
        )
    lines.extend(
        [
            "",
            "## 例题一：00007",
            "",
        ]
    )
    q00007 = next(result for result in results if result["selected_question_id"] == "00007")
    overlap_07 = _overlap_lookup(q00007["trajectory_to_original_trajectory_overlap"])
    lines.extend(
        [
            f"- 图：`{q00007['replot_image']}`",
            f"- DTW 轨迹聚类数：`{len(q00007['trajectory_clusters_dtw_hidden'])}`",
            f"- 和原 trajectory 聚类一致性：`{q00007['trajectory_vs_original_trajectory_pair_agreement']:.3f}`",
            "",
        ]
    )
    for cluster in q00007["trajectory_clusters_dtw_hidden"]:
        lines.append(
            f"- `{cluster['cluster_label']}` -> 成员 `A{', A'.join(str(idx) for idx in cluster['answer_indices'])}` "
            f"| 预测 `{_top_prediction_counts(cluster)}` | 对应原 trajectory `{_format_distribution(overlap_07.get(cluster['cluster_label'], []))}`"
        )
    lines.extend(
        [
            "",
            "读法：",
            "",
            "- 这题用 DTW 后，仍然能把 `逐组展开计算`、`直接 lookup`、`grouping 出错` 这些分支分开。",
            "- 这说明这些差异不是“被重采样硬拆出来的”，而是在原始变长轨迹上就真实存在。",
            "",
        ]
    )
    if q00007["trajectory_pair_comparisons_dtw_hidden"]:
        pair = q00007["trajectory_pair_comparisons_dtw_hidden"][0]
        lines.append(
            f"- 最强 cluster pair 是 `{pair['cluster_pair']}`，对比倍率 `{pair['contrast_ratio']:.3f}`。"
        )
        for item in pair["alignment_high_cost_examples"][:2]:
            lines.append(
                f"- 对齐中差异最大的片段：左 `{item['left_excerpt']}`；右 `{item['right_excerpt']}`"
            )
        lines.append("")

    lines.extend(
        [
            "## 例题二：00012",
            "",
        ]
    )
    q00012 = next(result for result in results if result["selected_question_id"] == "00012")
    overlap_12 = _overlap_lookup(q00012["trajectory_to_original_trajectory_overlap"])
    lines.extend(
        [
            f"- 图：`{q00012['replot_image']}`",
            f"- DTW 轨迹聚类数：`{len(q00012['trajectory_clusters_dtw_hidden'])}`",
            f"- 和原 trajectory 聚类一致性：`{q00012['trajectory_vs_original_trajectory_pair_agreement']:.3f}`",
            "",
        ]
    )
    for cluster in q00012["trajectory_clusters_dtw_hidden"]:
        lines.append(
            f"- `{cluster['cluster_label']}` -> 成员 `A{', A'.join(str(idx) for idx in cluster['answer_indices'])}` "
            f"| 预测 `{_top_prediction_counts(cluster)}` | 对应原 trajectory `{_format_distribution(overlap_12.get(cluster['cluster_label'], []))}`"
        )
    lines.extend(
        [
            "",
            "读法：",
            "",
            "- 这题用 DTW 轨迹聚类后，通常比 direction-only 更容易保留语义差异，因为它保留了整条路径在 hidden 空间里的位置和形状。",
            "- 如果两条答案都走“先建 meals/people 关系，再写公式”这个大框架，但具体中间变量不同，DTW trajectory 往往比 direction-only 更容易把它们拆开。",
            "",
            "## 总结",
            "",
            "- DTW trajectory clustering 可以替代“固定 bins 重采样”的 trajectory clustering。",
            "- 它更适合处理段数不同、展开粒度不同的答案。",
            "- 从解释性上看，它仍然能对上 reasoning 差异，而且不依赖强制对齐到统一阶段数。",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_direction_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# DTW 不重采样导数聚类报告",
        "",
        "这份报告做的是：",
        "",
        "- 先保留原始变长 hidden trajectory",
        "- 对相邻点做离散导数，得到变长 direction sequence",
        "- 不做固定 bins 重采样",
        "- 直接用 DTW 比较两条导数序列",
        "- 再基于这个 DTW 距离做 direction clustering",
        "",
        "方向向量定义：",
        "",
        "`v_a(t) = (h_a(t+1) - h_a(t)) / ||h_a(t+1) - h_a(t)||`",
        "",
        "局部代价：",
        "",
        "`c_dir(t,s) = 1 - cos(v_a(t), v_b(s))`",
        "",
        "DTW 导数距离：",
        "",
        "`D_dir^DTW(a,b) = DTW({v_a(t)}, {v_b(s)})`",
        "",
        "它看的不是“落到哪”，而是“怎么动”。",
        "",
        "## 跨题结果",
        "",
    ]
    for result in results:
        lines.append(
            f"- `{result['selected_question_id']}`: dtw-dir clusters=`{len(result['direction_clusters_dtw_hidden'])}`, "
            f"vs dtw-traj=`{result['direction_vs_dtw_trajectory_pair_agreement']:.3f}`, "
            f"vs 原 trajectory=`{result['direction_vs_original_trajectory_pair_agreement']:.3f}`, "
            f"vs endpoint=`{result['direction_vs_endpoint_pair_agreement']:.3f}`"
        )
    lines.extend(
        [
            "",
            "## 例题一：00007",
            "",
        ]
    )
    q00007 = next(result for result in results if result["selected_question_id"] == "00007")
    overlap_07 = _overlap_lookup(q00007["direction_to_dtw_trajectory_overlap"])
    lines.extend(
        [
            f"- 图：`{q00007['replot_image']}`",
            f"- DTW 导数聚类数：`{len(q00007['direction_clusters_dtw_hidden'])}`",
            f"- 和 DTW trajectory 一致性：`{q00007['direction_vs_dtw_trajectory_pair_agreement']:.3f}`",
            "",
        ]
    )
    for cluster in q00007["direction_clusters_dtw_hidden"]:
        lines.append(
            f"- `{cluster['cluster_label']}` -> 成员 `A{', A'.join(str(idx) for idx in cluster['answer_indices'])}` "
            f"| 预测 `{_top_prediction_counts(cluster)}` | 对应 DTW trajectory `{_format_distribution(overlap_07.get(cluster['cluster_label'], []))}`"
        )
    lines.extend(
        [
            "",
            "- 这题是正例。DTW 导数聚类基本还能把 `错误 grouping`、`逐组展开计算`、`直接 lookup` 这些局部模板分开。",
            "- 这说明有些 reasoning 差异主要体现在运动方向模式，而不一定非要看绝对位置。",
            "",
        ]
    )
    if q00007["direction_pair_comparisons_dtw_hidden"]:
        pair = q00007["direction_pair_comparisons_dtw_hidden"][0]
        lines.append(
            f"- 最强 direction cluster pair 是 `{pair['cluster_pair']}`，对比倍率 `{pair['contrast_ratio']:.3f}`。"
        )
        for item in pair["alignment_high_cost_examples"][:2]:
            lines.append(
                f"- 对齐中差异最大的动作片段：左 `{item['left_excerpt']}`；右 `{item['right_excerpt']}`"
            )
        lines.append("")

    lines.extend(
        [
            "## 例题二：00012",
            "",
        ]
    )
    q00012 = next(result for result in results if result["selected_question_id"] == "00012")
    overlap_12 = _overlap_lookup(q00012["direction_to_dtw_trajectory_overlap"])
    lines.extend(
        [
            f"- 图：`{q00012['replot_image']}`",
            f"- DTW 导数聚类数：`{len(q00012['direction_clusters_dtw_hidden'])}`",
            f"- 和 DTW trajectory 一致性：`{q00012['direction_vs_dtw_trajectory_pair_agreement']:.3f}`",
            "",
        ]
    )
    for cluster in q00012["direction_clusters_dtw_hidden"]:
        lines.append(
            f"- `{cluster['cluster_label']}` -> 成员 `A{', A'.join(str(idx) for idx in cluster['answer_indices'])}` "
            f"| 预测 `{_top_prediction_counts(cluster)}` | 对应 DTW trajectory `{_format_distribution(overlap_12.get(cluster['cluster_label'], []))}`"
        )
    lines.extend(
        [
            "",
            "- 这题是边界例子。DTW 导数聚类能稳稳抓住 `2/3` 比例链这种异常分支，但仍然可能把“正确的 8”和“错误的 12”合并，只因为它们的动作顺序类似。",
            "- 所以 direction-only 即使用 DTW 解决了变长对齐问题，也还是更像 process skeleton，而不是完整 semantic process。",
            "",
            "## 总结",
            "",
            "- DTW direction clustering 当然可以做，而且比固定 bins 更自然。",
            "- 但它仍然主要抓“动作模式”，不是完整的 reasoning 语义。",
            "- 真正稳的做法仍然是：direction 用来找分叉，trajectory 用来确认语义路径，endpoint 只做辅证。",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected_metrics", type=Path, default=DEFAULT_SELECTED)
    parser.add_argument("--analysis_root", type=Path, default=DEFAULT_ANALYSIS_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--root_prefix", type=Path, default=DEFAULT_ROOT_PREFIX)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_metrics = _read_json(args.selected_metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for qid in sorted(selected_metrics):
        result = _question_result(
            qid=qid,
            selected_entry=selected_metrics[qid],
            analysis_root=args.analysis_root,
            root_prefix=args.root_prefix,
        )
        results.append(result)
        question_dir = args.output_dir / f"question_{qid}"
        question_dir.mkdir(parents=True, exist_ok=True)
        _write_json(question_dir / "analysis.json", result)
        gc.collect()

    summary = {
        "selected_metrics": _relpath(args.selected_metrics.resolve()),
        "analysis_root": _relpath(args.analysis_root.resolve()),
        "question_count": len(results),
        "questions": [
            {
                "selected_question_id": result["selected_question_id"],
                "dataset_index": result["dataset_index"],
                "trajectory_cluster_count": len(result["trajectory_clusters_dtw_hidden"]),
                "direction_cluster_count": len(result["direction_clusters_dtw_hidden"]),
                "trajectory_vs_original_trajectory_pair_agreement": result["trajectory_vs_original_trajectory_pair_agreement"],
                "direction_vs_dtw_trajectory_pair_agreement": result["direction_vs_dtw_trajectory_pair_agreement"],
                "analysis_json": _relpath(args.output_dir / f"question_{result['selected_question_id']}" / "analysis.json"),
            }
            for result in results
        ],
    }
    _write_json(args.output_dir / "summary.json", summary)
    _write_text(args.output_dir / "TRAJECTORY_DTW_REPORT.md", _render_trajectory_report(results))
    _write_text(args.output_dir / "DIRECTION_DTW_REPORT.md", _render_direction_report(results))


if __name__ == "__main__":
    main()
