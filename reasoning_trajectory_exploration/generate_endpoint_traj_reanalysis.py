from __future__ import annotations

import argparse
import gc
import json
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
    DEFAULT_SELECTED,
    _curve_profile,
    _direction_divergence,
    _excerpt,
    _global_stage_variance,
    _high_variance_stage_examples,
    _load_tensor,
    _pairwise_cosine_distance,
    _read_json,
    _relpath,
    _resolve_artifact_path,
    _resolve_selected_root,
    _rowwise_cosine_distance,
    _stage_text,
    _turning_angles,
    _write_json,
    _write_text,
)
from gsm8k_analysis.analysis import (
    build_newline_spans,
    mean_pool_sequence_by_spans,
    summarize_prompt_hidden_states,
)

DEFAULT_ANALYSIS_ROOT = REPO_ROOT / "outputs" / "selected_math_qwen7b" / "reasoning_trajectory_exploration"
DEFAULT_OUTPUT_DIR = DEFAULT_ANALYSIS_ROOT / "reanalysis_v2"
DEFAULT_ROOT_PREFIX = REPO_ROOT / "outputs" / "old2"


def _load_selected_manifest(path: Path) -> dict[str, Any]:
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict selected manifest at {path}")
    return payload


def _polyline_with_prompt(prompt_segment: np.ndarray | None, coordinates: np.ndarray) -> np.ndarray:
    points: list[np.ndarray] = []
    if prompt_segment is not None and prompt_segment.size:
        points.append(prompt_segment.reshape(1, -1)[0])
    for row in coordinates:
        points.append(np.asarray(row, dtype=np.float64))
    if not points:
        width = int(coordinates.shape[1]) if coordinates.ndim == 2 else 0
        return np.zeros((0, width), dtype=np.float64)
    return np.stack(points, axis=0)


def _label_map(clusters: list[dict[str, Any]]) -> dict[int, str]:
    result: dict[int, str] = {}
    for cluster in clusters:
        for answer_index in cluster["answer_indices"]:
            result[int(answer_index)] = str(cluster["cluster_label"])
    return result


def _overlap_lookup(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        str(row["left_cluster_label"]): list(row["distribution"])
        for row in rows
    }


def _format_distribution(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "无"
    return ", ".join(
        f"{item['right_cluster_label']}({item['count']})"
        for item in rows
    )


def _top_prediction_counts(cluster: dict[str, Any]) -> str:
    counts = Counter(str(item) for item in cluster["predicted_answers"])
    return ", ".join(f"{answer}:{count}" for answer, count in counts.most_common())


def _cluster_reason_endpoint(
    cluster: dict[str, Any],
    overlap_rows: list[dict[str, Any]],
) -> list[str]:
    lines: list[str] = []
    unique_pred = sorted(set(str(item) for item in cluster["predicted_answers"]))
    if len(unique_pred) == 1:
        lines.append("这个 endpoint cluster 主要是被相同的最终语义状态拉在一起。")
    else:
        lines.append("这个 endpoint cluster 不是被完全相同的答案文本拉在一起，而是被相似的末端语义状态拉在一起。")

    if len(overlap_rows) > 1:
        lines.append("它在 trajectory 视角下会被拆开，说明这里共享的是 ending state，而不是完整 reasoning path。")
    else:
        lines.append("它在 trajectory 视角下没有被明显拆开，说明这批样本的末段和中后段都比较一致。")

    if cluster["prediction_purity"] >= 0.75:
        lines.append("预测答案纯度较高，说明这个簇更像同一类 final answer template。")
    else:
        lines.append("预测答案纯度不高，说明不同 answer surface 也可能收敛到相近的 endpoint hidden state。")
    return lines


def _cluster_reason_trajectory(
    cluster: dict[str, Any],
    overlap_rows: list[dict[str, Any]],
) -> list[str]:
    lines: list[str] = []
    unique_pred = sorted(set(str(item) for item in cluster["predicted_answers"]))
    if len(unique_pred) == 1:
        lines.append("这个 trajectory cluster 更像共享了同一条 reasoning scaffold。")
    else:
        lines.append("这个 trajectory cluster 内混有多个最终答案，说明共享的是中前段过程骨架，而不是最终数值本身。")

    if len(overlap_rows) > 1:
        lines.append("它对应多个 endpoint cluster，通常表示同一路径骨架在最后几段发生了局部算错、格式偏移或末段收束方式差异。")
    else:
        lines.append("它大多落到同一个 endpoint cluster，说明中后段收束方式也较稳定。")

    if cluster["segment_count_max"] > cluster["segment_count_min"]:
        lines.append("段数范围有变化，说明同一 reasoning scaffold 内仍有展开粒度差异。")
    else:
        lines.append("段数范围几乎不变，说明这个 cluster 连展开粒度都比较一致。")
    return lines


def _representative_same_answer_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in data["predicted_answer_to_trajectory_clusters"]:
        if int(row["cluster_count"]) > 1:
            rows.append(row)
    return rows


def _cluster_pair_hidden_direction_summary(
    clusters: list[dict[str, Any]],
    stage_direction_lookup_hidden: dict[tuple[int, int], list[float]],
    answers: list[dict[str, Any]],
    bins: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    answer_lookup = {int(answer["answer_index"]): answer for answer in answers}
    for left_index in range(len(clusters)):
        for right_index in range(left_index + 1, len(clusters)):
            left = clusters[left_index]
            right = clusters[right_index]
            stage_scores = [[] for _ in range(bins)]
            for a in left["answer_indices"]:
                for b in right["answer_indices"]:
                    profile = stage_direction_lookup_hidden[(int(a), int(b))]
                    for stage_index, value in enumerate(profile):
                        stage_scores[stage_index].append(float(value))
            mean_stage_scores = [float(np.mean(bucket)) if bucket else 0.0 for bucket in stage_scores]
            top_indices = np.argsort(mean_stage_scores)[::-1].tolist()[:3]
            left_medoid = answer_lookup[int(left["medoid_answer_index"])]
            right_medoid = answer_lookup[int(right["medoid_answer_index"])]
            results.append(
                {
                    "cluster_pair": f"{left['cluster_label']} vs {right['cluster_label']}",
                    "mean_hidden_direction_divergence": float(np.mean(mean_stage_scores)) if mean_stage_scores else 0.0,
                    "top_hidden_divergent_stages": [
                        {
                            "stage_index": int(stage_index),
                            "stage_divergence": float(mean_stage_scores[stage_index]),
                            "left_excerpt": _excerpt(_stage_text(left_medoid["segment_texts"], stage_index, bins), 180),
                            "right_excerpt": _excerpt(_stage_text(right_medoid["segment_texts"], stage_index, bins), 180),
                        }
                        for stage_index in top_indices
                    ],
                }
            )
    results.sort(key=lambda item: item["mean_hidden_direction_divergence"], reverse=True)
    return results


def _load_hidden_direction_metrics(
    question_record: dict[str, Any],
    source_root: Path,
    source_question_index: int,
    trajectory_bins: int,
) -> dict[str, Any]:
    answers: list[dict[str, Any]] = []
    sampled_hidden: list[np.ndarray] = []
    direction_hidden: list[np.ndarray] = []
    final_hidden_vectors: list[np.ndarray] = []
    mean_hidden_turn_degrees: list[float] = []

    question_dir = source_root / "questions" / f"question_{int(source_question_index):05d}" / "answers"
    answer_record_paths = sorted(question_dir.glob("answer_*/answer_record.json"))
    if not answer_record_paths:
        raise FileNotFoundError(f"No answer_record.json files under {question_dir}")

    for answer_record_path in answer_record_paths:
        answer = _read_json(answer_record_path)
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
        segment_texts = ["".join(response_token_text_pieces[start:end]).strip() for start, end in spans]

        sampled_curve_hidden, unit_curve_hidden = _curve_profile(hidden_polyline, bins=trajectory_bins)
        turning_hidden = _turning_angles(hidden_polyline)
        answers.append(
            {
                "answer_index": int(answer["answer_index"]),
                "predicted_answer": str(answer.get("predicted_answer")),
                "segment_texts": segment_texts,
                "segment_count": len(segment_texts),
                "mean_turn_degrees_hidden": float(turning_hidden["mean_turn_degrees"]),
            }
        )
        sampled_hidden.append(sampled_curve_hidden)
        direction_hidden.append(unit_curve_hidden)
        final_hidden_vectors.append(pooled_hidden_np[-1].copy())
        mean_hidden_turn_degrees.append(float(turning_hidden["mean_turn_degrees"]))

        del response_hidden_states
        del prompt_hidden_states
        del pooled_hidden_states
        gc.collect()

    n_answers = len(answers)
    endpoint_hidden_cos = _pairwise_cosine_distance(np.asarray(final_hidden_vectors, dtype=np.float64))
    point_hidden_cos = np.zeros((n_answers, n_answers), dtype=np.float64)
    direction_hidden_mean = np.zeros((n_answers, n_answers), dtype=np.float64)
    stage_direction_lookup_hidden: dict[tuple[int, int], list[float]] = {}

    for i in range(n_answers):
        stage_direction_lookup_hidden[(i, i)] = [0.0 for _ in range(trajectory_bins)]
        for j in range(i + 1, n_answers):
            point_cos = float(_rowwise_cosine_distance(sampled_hidden[i], sampled_hidden[j]).mean())
            direction_score, stage_profile = _direction_divergence(direction_hidden[i], direction_hidden[j])
            point_hidden_cos[i, j] = point_cos
            point_hidden_cos[j, i] = point_cos
            direction_hidden_mean[i, j] = direction_score
            direction_hidden_mean[j, i] = direction_score
            stage_direction_lookup_hidden[(i, j)] = stage_profile
            stage_direction_lookup_hidden[(j, i)] = stage_profile

    stage_variance_hidden = _global_stage_variance(
        stage_direction_lookup_hidden,
        n_answers=n_answers,
        bins=trajectory_bins,
    )
    high_variance_stages_hidden = _high_variance_stage_examples(
        stage_variance_hidden,
        answers=answers,
        bins=trajectory_bins,
    )
    return {
        "answers": answers,
        "endpoint_cosine_distance_matrix_hidden": endpoint_hidden_cos.tolist(),
        "trajectory_point_cosine_distance_matrix_hidden": point_hidden_cos.tolist(),
        "trajectory_direction_distance_matrix_hidden": direction_hidden_mean.tolist(),
        "hidden_stage_variance": stage_variance_hidden,
        "hidden_high_variance_stages": high_variance_stages_hidden,
        "hidden_mean_turn_degrees_over_answers": float(np.mean(mean_hidden_turn_degrees)) if mean_hidden_turn_degrees else 0.0,
        "stage_direction_lookup_hidden": stage_direction_lookup_hidden,
    }


def _question_summary_row(
    qid: str,
    result: dict[str, Any],
    hidden_metrics: dict[str, Any],
) -> dict[str, Any]:
    same_answer_rows = _representative_same_answer_rows(result)
    top_hidden_stage = hidden_metrics["hidden_high_variance_stages"][0] if hidden_metrics["hidden_high_variance_stages"] else None
    return {
        "selected_question_id": qid,
        "endpoint_cluster_count_2d": len(result["endpoint_clusters_2d"]),
        "trajectory_cluster_count_2d": len(result["trajectory_clusters_2d"]),
        "endpoint_vs_trajectory_pair_agreement": float(result["endpoint_vs_trajectory_pair_agreement"]),
        "endpoint_cluster_pair_agreement_2d_vs_hidden": float(result["endpoint_cluster_pair_agreement_2d_vs_hidden"]),
        "trajectory_cluster_pair_agreement_2d_vs_hidden": float(result["trajectory_cluster_pair_agreement_2d_vs_hidden"]),
        "same_answer_multi_trajectory_examples": same_answer_rows[:3],
        "top_hidden_stage": top_hidden_stage,
    }


def _render_question_report(
    qid: str,
    result: dict[str, Any],
    hidden_metrics: dict[str, Any],
    analysis_root: Path,
) -> str:
    endpoint_overlap = _overlap_lookup(result["endpoint_to_trajectory_overlap"])
    traj_overlap = _overlap_lookup(result["trajectory_to_endpoint_overlap"])
    hidden_pair_summaries = _cluster_pair_hidden_direction_summary(
        clusters=result["trajectory_clusters_2d"],
        stage_direction_lookup_hidden=hidden_metrics["stage_direction_lookup_hidden"],
        answers=hidden_metrics["answers"],
        bins=int(result["trajectory_bins"]),
    )
    same_answer_rows = _representative_same_answer_rows(result)
    hidden_stage_text = ", ".join(
        f"S{row['stage_index']}({row['variance']:.3f})"
        for row in hidden_metrics["hidden_high_variance_stages"]
    )

    lines = [
        f"# 题目 {qid} 的 Endpoint / Trajectory 重分析",
        "",
        f"- 原始分析 JSON：`{_relpath(analysis_root / f'question_{qid}' / 'analysis.json')}`",
        f"- 原始图：`{result['replot_image']}`",
        f"- 题目：{result['question_text']}",
        "",
        "## 1. 这道题里 endpoint cluster 和 trajectory cluster 各在回答什么问题",
        "",
        "- endpoint cluster 回答的是：这些答案最后落到的语义终点是不是相近。",
        "- trajectory cluster 回答的是：这些答案整条 reasoning polyline 的位置和方向是不是相近。",
        f"- 这题的 endpoint vs trajectory pair agreement 是 `{result['endpoint_vs_trajectory_pair_agreement']:.3f}`。数值越低，说明“终点相近”越不能代表“过程相近”。",
        f"- 这题的 trajectory 2D/hidden agreement 是 `{result['trajectory_cluster_pair_agreement_2d_vs_hidden']:.3f}`。数值越高，说明轨迹分叉在原始 hidden space 里也成立。",
        "",
        "## 2. Endpoint 聚类为什么会聚成这样",
        "",
    ]

    for cluster in result["endpoint_clusters_2d"]:
        overlap_rows = endpoint_overlap.get(cluster["cluster_label"], [])
        lines.extend(
            [
                f"### {cluster['cluster_label']}",
                "",
                f"- 成员：`{', '.join(f'A{idx}' for idx in cluster['answer_indices'])}`",
                f"- 预测答案分布：`{_top_prediction_counts(cluster)}`",
                f"- common final motifs：`{' | '.join(cluster['common_final_motifs']) if cluster['common_final_motifs'] else '无'}`",
                f"- late-stage excerpt：{cluster['medoid_stage_excerpts']['late']}",
                f"- 被 trajectory 拆成：`{_format_distribution(overlap_rows)}`",
            ]
        )
        for sentence in _cluster_reason_endpoint(cluster, overlap_rows):
            lines.append(f"- {sentence}")
        lines.append("")

    lines.extend(
        [
            "## 3. Trajectory 聚类为什么会聚成这样",
            "",
        ]
    )
    for cluster in result["trajectory_clusters_2d"]:
        overlap_rows = traj_overlap.get(cluster["cluster_label"], [])
        lines.extend(
            [
                f"### {cluster['cluster_label']}",
                "",
                f"- 成员：`{', '.join(f'A{idx}' for idx in cluster['answer_indices'])}`",
                f"- 预测答案分布：`{_top_prediction_counts(cluster)}`",
                f"- common response motifs：`{' | '.join(cluster['common_response_motifs']) if cluster['common_response_motifs'] else '无'}`",
                f"- early excerpt：{cluster['medoid_stage_excerpts']['early']}",
                f"- middle excerpt：{cluster['medoid_stage_excerpts']['middle']}",
                f"- 落到的 endpoint 分布：`{_format_distribution(overlap_rows)}`",
            ]
        )
        for sentence in _cluster_reason_trajectory(cluster, overlap_rows):
            lines.append(f"- {sentence}")
        lines.append("")

    lines.extend(
        [
            "## 4. Hidden state 的离散导数方向是否能衡量不同轨迹",
            "",
            "可以，而且它比只看终点更接近你想要的 reasoning 分叉。",
            "",
            "这里的做法是把每条答案按 newline mean pool 后的隐藏状态序列重采样成固定长度，再看相邻点差分的方向。",
            "",
            f"- 全题平均 hidden turning angle：`{hidden_metrics['hidden_mean_turn_degrees_over_answers']:.2f}` 度",
            f"- hidden 高方差阶段：`{hidden_stage_text}`",
            "",
            "这些高方差阶段可以理解成：在 hidden 空间里，很多答案在这些阶段的移动方向不再一致。",
            "",
        ]
    )

    if hidden_pair_summaries:
        best_pair = hidden_pair_summaries[0]
        lines.extend(
            [
                f"- 这题最强的 hidden 方向分叉 cluster pair 是 `{best_pair['cluster_pair']}`，"
                f"均值差异 `{best_pair['mean_hidden_direction_divergence']:.4f}`。",
                "",
                "### 代表性的 hidden 方向分叉阶段",
                "",
            ]
        )
        for stage in best_pair["top_hidden_divergent_stages"]:
            lines.extend(
                [
                    f"- 阶段 `S{stage['stage_index']}` hidden 方向差异：`{stage['stage_divergence']:.4f}`",
                    f"- 左类代表片段：{stage['left_excerpt']}",
                    f"- 右类代表片段：{stage['right_excerpt']}",
                    "",
                ]
            )

    lines.extend(
        [
            "## 5. 这道题最值得记住的现象",
            "",
        ]
    )
    if same_answer_rows:
        example = same_answer_rows[0]
        lines.append(
            f"- 同一个最终答案 `{example['predicted_answer']}` 跨 `{example['cluster_count']}` 个 trajectory cluster："
            f" `{', '.join(example['cluster_labels'])}`。这就是“同答不同过程”的直接证据。"
        )
    mixed_traj = [
        cluster for cluster in result["trajectory_clusters_2d"]
        if len(set(cluster["predicted_answers"])) > 1
    ]
    if mixed_traj:
        example = mixed_traj[0]
        lines.append(
            f"- trajectory cluster `{example['cluster_label']}` 内同时有多个最终答案 "
            f"(`{', '.join(sorted(set(example['predicted_answers'])))}`)，说明共享的是 reasoning scaffold，"
            "而不是最后 boxed answer。"
        )
    if result["endpoint_vs_trajectory_pair_agreement"] < 0.7:
        lines.append("- 这题不适合只用 endpoint novelty 做探索奖励，因为终点相近和过程相近明显不是一回事。")
    else:
        lines.append("- 这题的 endpoint 和 trajectory 相关性相对更高，但 trajectory 仍然能补充 endpoint 看不到的中段差异。")
    lines.append("")
    return "\n".join(lines) + "\n"


def _render_methodology(summary_rows: list[dict[str, Any]]) -> str:
    endpoint_rep = min(summary_rows, key=lambda row: row["endpoint_vs_trajectory_pair_agreement"])
    traj_rep = max(summary_rows, key=lambda row: row["trajectory_cluster_pair_agreement_2d_vs_hidden"])
    hidden_rep = max(
        summary_rows,
        key=lambda row: (
            row["top_hidden_stage"]["variance"] if row["top_hidden_stage"] is not None else -1.0
        ),
    )
    lines = [
        "# Endpoint / Trajectory / Hidden-Direction 说明文档",
        "",
        "这份文档是对当前 analysis root 的重分析版。",
        "重点不是重复旧摘要，而是明确三件事：",
        "",
        "- endpoint cluster 到底按什么聚。",
        "- trajectory cluster 到底按什么聚。",
        "- hidden state 的离散导数方向，能不能衡量 reasoning 过程的差异。",
        "",
        "## 1. Endpoint 聚类怎么聚",
        "",
        "对每个答案，只取最后一个 pooled hidden state 对应的点。",
        "",
        "2D endpoint 距离：",
        "",
        "`D_end^2D(a,b) = ||x^end_a - x^end_b||_2`",
        "",
        "hidden endpoint 距离：",
        "",
        "`D_end^H(a,b) = 1 - cos(h^end_a, h^end_b)`",
        "",
        "然后把 pairwise distance 变成图，阈值取最近邻距离中位数乘一个常数：",
        "",
        "`tau_end = median(nn_dist) * 1.35`",
        "",
        "再取 connected components 作为 endpoint clusters。",
        "",
        "这意味着 endpoint cluster 本质上是在问：最后落点是不是靠得近。",
        "它更接近 final semantic state，而不是完整 reasoning path。",
        "",
        f"- endpoint 最有代表性的题：`{endpoint_rep['selected_question_id']}`",
        f"- 原因：这题的 endpoint vs trajectory pair agreement 最低之一，为 `{endpoint_rep['endpoint_vs_trajectory_pair_agreement']:.3f}`，说明“终点靠近”最不能代表“路径相同”。",
        "",
        "## 2. Trajectory 聚类怎么聚",
        "",
        "每条答案先被重采样成固定长度的 polyline，然后同时比较位置、方向和长度。",
        "",
        "2D trajectory 位置差异：",
        "",
        "`D_pos^2D(a,b) = mean_t ||x_a(t) - x_b(t)||_2`",
        "",
        "2D trajectory 方向差异：",
        "",
        "`u_a(t) = (x_a(t+1) - x_a(t)) / ||x_a(t+1) - x_a(t)||`",
        "",
        "`D_dir^2D(a,b) = mean_t [1 - cos(u_a(t), u_b(t))]`",
        "",
        "轨迹长度差异：",
        "",
        "`D_len(a,b) = |L_a - L_b|`",
        "",
        "最终 2D trajectory 距离：",
        "",
        "`D_traj^2D(a,b) = D_pos^2D / median(D_pos^2D) + D_dir^2D + 0.25 * D_len / median(D_len)`",
        "",
        "hidden trajectory 距离：",
        "",
        "`D_point^H(a,b) = mean_t [1 - cos(h_a(t), h_b(t))]`",
        "",
        "`D_dir^H(a,b) = mean_t [1 - cos(v_a(t), v_b(t))]`",
        "",
        "其中 `v_a(t)` 是 hidden state 的离散导数方向：",
        "",
        "`v_a(t) = (h_a(t+1) - h_a(t)) / ||h_a(t+1) - h_a(t)||`",
        "",
        "最终 hidden trajectory 距离：",
        "",
        "`D_traj^H(a,b) = D_point^H(a,b) + 0.5 * D_dir^H(a,b)`",
        "",
        "聚类方式与 endpoint 相同，只是阈值系数是：",
        "",
        "`tau_traj = median(nn_dist) * 1.25`",
        "",
        f"- trajectory 最有代表性的题：`{traj_rep['selected_question_id']}`",
        f"- 原因：这题的 trajectory 2D/hidden agreement 最高，为 `{traj_rep['trajectory_cluster_pair_agreement_2d_vs_hidden']:.3f}`，说明路径分叉在原始 hidden space 里也成立。",
        "",
        "## 3. Hidden state 求导后的方向趋势能不能衡量不同轨迹",
        "",
        "可以，而且这是区分“只是最后一句不同”和“中段 reasoning 真的分叉”最有用的量之一。",
        "",
        "对每个阶段定义 hidden 方向差异：",
        "",
        "`delta_m^H(a,b) = 1 - cos(v_a(m), v_b(m))`",
        "",
        "对整道题定义阶段方差：",
        "",
        "`Var_m^H = mean_{a<b} delta_m^H(a,b)`",
        "",
        "如果某个阶段 `Var_m^H` 很高，说明很多答案在这个阶段的 hidden movement direction 开始分叉。",
        "这比 endpoint distance 更像你要的“探索了不同 reasoning path”。",
        "",
        "还可以定义 cluster pair 之间的阶段分叉：",
        "",
        "`Gamma_m^H(C_i, C_j) = mean_{a in C_i, b in C_j} delta_m^H(a,b)`",
        "",
        "它回答的是：两类轨迹究竟从哪一段开始方向上真的不一样。",
        "",
        "还可以看单条轨迹自己的转向强度：",
        "",
        "`theta_a(m) = arccos(<v_a(m), v_a(m+1)>)`",
        "",
        "如果 `theta_a(m)` 很大，说明这条轨迹在该阶段发生了明显转向。",
        "",
        f"- hidden-direction 最有代表性的题：`{hidden_rep['selected_question_id']}`",
        f"- 原因：它的最大 hidden stage variance 最高，代表 hidden 空间里的方向分叉最明显。",
        "",
        "## 4. 怎么理解“那些 endpoint 是一类，为什么；那些 trajectory 是一类，为什么”",
        "",
        "可以直接按下面的原则理解：",
        "",
        "- 如果一批样本在 endpoint 上是一类，但在 trajectory 上被拆开，说明它们共享的是末端语义状态，不共享完整过程。",
        "- 如果一批样本在 trajectory 上是一类，但 final answer 不完全相同，说明它们共享的是 reasoning scaffold，只是在末段局部算错或收束方式不同。",
        "- 如果 trajectory 2D/hidden agreement 很高，那么这种路径分叉更可信，不是投影造成的视觉假象。",
        "",
        "## 5. 对 GRPO intrinsic reward 的直接含义",
        "",
        "- endpoint novelty 适合做辅奖励，因为它更像 final-state novelty。",
        "- trajectory novelty 更适合做主奖励，因为它更像 process novelty。",
        "- hidden-direction stage divergence 最适合做 branch reward，因为它能抓住“从哪一段开始分叉”。",
        "",
    ]
    return "\n".join(lines) + "\n"


def _render_index(summary_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# 重分析索引",
        "",
        "这组文档重新回答三件事：",
        "",
        "- endpoint cluster 为什么会聚在一起",
        "- trajectory cluster 为什么会聚在一起",
        "- hidden state 的离散导数方向能否量化 reasoning 分叉",
        "",
        "## 总文档",
        "",
        "- `CLUSTERING_AND_DIRECTION_GUIDE.md`",
        "",
        "## 分题报告",
        "",
    ]
    for row in summary_rows:
        qid = row["selected_question_id"]
        lines.append(f"- `question_{qid}_reanalysis.md`")
    lines.append("")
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
    selected_manifest = _load_selected_manifest(args.selected_metrics)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    full_summary: dict[str, Any] = {"questions": []}

    for qid in sorted(selected_manifest.keys()):
        question_record = selected_manifest[qid]
        source_root = _resolve_selected_root(str(question_record["root"]), args.root_prefix)
        analysis_path = args.analysis_root / f"question_{qid}" / "analysis.json"
        result = _read_json(analysis_path)
        hidden_metrics = _load_hidden_direction_metrics(
            question_record=question_record,
            source_root=source_root,
            source_question_index=int(result["question_index"]),
            trajectory_bins=int(result["trajectory_bins"]),
        )
        question_report = _render_question_report(
            qid=qid,
            result=result,
            hidden_metrics=hidden_metrics,
            analysis_root=args.analysis_root,
        )
        _write_text(output_dir / f"question_{qid}_reanalysis.md", question_report)

        summary_row = _question_summary_row(qid=qid, result=result, hidden_metrics=hidden_metrics)
        summary_rows.append(summary_row)
        full_summary["questions"].append(
            {
                **summary_row,
                "hidden_high_variance_stages": hidden_metrics["hidden_high_variance_stages"],
                "hidden_mean_turn_degrees_over_answers": hidden_metrics["hidden_mean_turn_degrees_over_answers"],
            }
        )

        gc.collect()

    _write_text(output_dir / "CLUSTERING_AND_DIRECTION_GUIDE.md", _render_methodology(summary_rows))
    _write_text(output_dir / "README.md", _render_index(summary_rows))
    _write_json(output_dir / "summary.json", full_summary)


if __name__ == "__main__":
    main()
