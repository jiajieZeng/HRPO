from __future__ import annotations

import argparse
import gc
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
    _direction_divergence,
    _excerpt,
    _load_tensor,
    _overlap_table,
    _pair_partition_agreement,
    _polyline_with_prompt,
    _read_json,
    _relpath,
    _resolve_artifact_path,
    _resolve_selected_root,
    _stage_text,
    _turning_angles,
    _write_json,
    _write_text,
    _curve_profile,
)
from gsm8k_analysis.analysis import (
    build_newline_spans,
    mean_pool_sequence_by_spans,
    summarize_prompt_hidden_states,
)


DEFAULT_SELECTED = REPO_ROOT / "outputs" / "selected_math_qwen7b_2" / "analysis_metrics.json"
DEFAULT_ANALYSIS_ROOT = REPO_ROOT / "outputs" / "selected_math_qwen7b_2" / "reasoning_trajectory_exploration"
DEFAULT_OUTPUT_DIR = DEFAULT_ANALYSIS_ROOT / "direction_cluster_analysis"
DEFAULT_ROOT_PREFIX = REPO_ROOT / "outputs"


def _answer_lookup(answers: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(answer["answer_index"]): answer for answer in answers}


def _label_map(clusters: list[dict[str, Any]]) -> dict[int, str]:
    lookup: dict[int, str] = {}
    for cluster in clusters:
        for answer_index in cluster["answer_indices"]:
            lookup[int(answer_index)] = str(cluster["cluster_label"])
    return lookup


def _overlap_lookup(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        str(row["left_cluster_label"]): list(row["distribution"])
        for row in rows
    }


def _format_distribution(items: list[dict[str, Any]]) -> str:
    if not items:
        return "无"
    return ", ".join(f"{item['right_cluster_label']}({item['count']})" for item in items)


def _load_direction_inputs(
    question_record: dict[str, Any],
    source_root: Path,
    bins: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray], dict[tuple[int, int], list[float]], np.ndarray]:
    answers: list[dict[str, Any]] = []
    direction_units: list[np.ndarray] = []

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
        _, unit_hidden = _curve_profile(hidden_polyline, bins=bins)
        turning = _turning_angles(hidden_polyline)
        segment_texts = ["".join(response_token_text_pieces[start:end]).strip() for start, end in spans]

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
            }
        )
        direction_units.append(unit_hidden)

        del response_hidden_states
        del prompt_hidden_states
        del pooled_hidden_states
        gc.collect()

    n_answers = len(answers)
    direction_distance = np.zeros((n_answers, n_answers), dtype=np.float64)
    stage_lookup: dict[tuple[int, int], list[float]] = {}
    for i in range(n_answers):
        stage_lookup[(i, i)] = [0.0 for _ in range(bins)]
        for j in range(i + 1, n_answers):
            score, stage_profile = _direction_divergence(direction_units[i], direction_units[j])
            direction_distance[i, j] = score
            direction_distance[j, i] = score
            stage_lookup[(i, j)] = stage_profile
            stage_lookup[(j, i)] = stage_profile

    return answers, direction_units, stage_lookup, direction_distance


def _direction_cluster_pair_comparisons(
    direction_clusters: list[dict[str, Any]],
    direction_distance_matrix: np.ndarray,
    stage_direction_lookup: dict[tuple[int, int], list[float]],
    answers: list[dict[str, Any]],
    bins: int,
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    answer_lookup = _answer_lookup(answers)

    within_values = [
        float(cluster["mean_within_distance"])
        for cluster in direction_clusters
        if float(cluster["mean_within_distance"]) > 1e-12
    ]
    fallback_within = float(np.median(within_values)) if within_values else 1.0

    for left_index in range(len(direction_clusters)):
        for right_index in range(left_index + 1, len(direction_clusters)):
            left = direction_clusters[left_index]
            right = direction_clusters[right_index]
            between = [
                float(direction_distance_matrix[i, j])
                for i in left["answer_indices"]
                for j in right["answer_indices"]
            ]
            within_baseline = 0.5 * (left["mean_within_distance"] + right["mean_within_distance"])
            safe_baseline = max(within_baseline, fallback_within, 1e-6)
            stage_scores = [[] for _ in range(bins)]
            for a in left["answer_indices"]:
                for b in right["answer_indices"]:
                    profile = stage_direction_lookup[(int(a), int(b))]
                    for stage_index, value in enumerate(profile):
                        stage_scores[stage_index].append(float(value))
            mean_stage_scores = [float(np.mean(values)) if values else 0.0 for values in stage_scores]
            stage_order = np.argsort(mean_stage_scores)[::-1].tolist()[:3]
            left_medoid = answer_lookup[int(left["medoid_answer_index"])]
            right_medoid = answer_lookup[int(right["medoid_answer_index"])]
            comparisons.append(
                {
                    "cluster_pair": f"{left['cluster_label']} vs {right['cluster_label']}",
                    "between_mean_distance": float(np.mean(between)) if between else 0.0,
                    "contrast_ratio": float(np.mean(between) / safe_baseline) if between else 0.0,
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


def _question_result(
    qid: str,
    analysis_root: Path,
    selected_entry: dict[str, Any],
    root_prefix: Path,
) -> dict[str, Any]:
    source_root = _resolve_selected_root(str(selected_entry["root"]), root_prefix)
    main_analysis = _read_json(analysis_root / f"question_{qid}" / "analysis.json")
    summary = _read_json(source_root / "summary.json")
    question_record = next(
        question
        for question in summary["questions"]
        if str(question["dataset_index"]) == str(selected_entry["dataset_index"])
    )
    bins = int(main_analysis["trajectory_bins"])
    answers, _, stage_lookup, direction_distance = _load_direction_inputs(
        question_record=question_record,
        source_root=source_root,
        bins=bins,
    )

    raw_clusters, threshold = _adaptive_graph_clusters(direction_distance, factor=1.25)
    direction_clusters, direction_label_map = _cluster_payloads(
        clusters=raw_clusters,
        label_prefix="DH-C",
        answers=answers,
        distance_matrix=direction_distance,
        aux_distance_matrix=None,
        trajectory_bins=bins,
        text_field="trimmed_response_text",
    )
    trajectory_label_map = _label_map(main_analysis["trajectory_clusters_2d"])
    endpoint_label_map = _label_map(main_analysis["endpoint_clusters_2d"])
    direction_pair_comparisons = _direction_cluster_pair_comparisons(
        direction_clusters=direction_clusters,
        direction_distance_matrix=direction_distance,
        stage_direction_lookup=stage_lookup,
        answers=answers,
        bins=bins,
    )

    return {
        "selected_question_id": qid,
        "dataset_index": int(selected_entry["dataset_index"]),
        "source_root": _relpath(source_root),
        "question_text": str(question_record["question"]),
        "replot_image": str(main_analysis["replot_image"]),
        "trajectory_bins": bins,
        "direction_cluster_threshold_hidden": float(threshold),
        "direction_distance_matrix_hidden": direction_distance.tolist(),
        "direction_clusters_hidden": direction_clusters,
        "direction_pair_comparisons_hidden": direction_pair_comparisons,
        "direction_vs_trajectory_pair_agreement": _pair_partition_agreement(
            direction_label_map,
            trajectory_label_map,
            len(answers),
        ),
        "direction_vs_endpoint_pair_agreement": _pair_partition_agreement(
            direction_label_map,
            endpoint_label_map,
            len(answers),
        ),
        "direction_to_trajectory_overlap": _overlap_table(direction_clusters, trajectory_label_map),
        "direction_to_endpoint_overlap": _overlap_table(direction_clusters, endpoint_label_map),
        "trajectory_clusters_2d": main_analysis["trajectory_clusters_2d"],
        "endpoint_clusters_2d": main_analysis["endpoint_clusters_2d"],
        "answers": answers,
    }


def _top_prediction_counts(cluster: dict[str, Any]) -> str:
    counts = Counter(str(item) for item in cluster["predicted_answers"])
    return ", ".join(f"{answer}:{count}" for answer, count in counts.most_common())


def _pick_example_question(results: list[dict[str, Any]], preferred: str, fallback: str | None = None) -> dict[str, Any]:
    by_qid = {result["selected_question_id"]: result for result in results}
    if preferred in by_qid:
        return by_qid[preferred]
    if fallback and fallback in by_qid:
        return by_qid[fallback]
    return max(results, key=lambda row: row["direction_vs_trajectory_pair_agreement"])


def _render_overview(results: list[dict[str, Any]]) -> str:
    lines = [
        "# 导数方向能不能单独聚类，以及它能不能对应不同 reasoning",
        "",
        "这份文档只回答一个问题：",
        "",
        "- 如果把每条 hidden trajectory 先求离散导数，再只用导数方向序列做聚类，得到的类有没有解释力？",
        "",
        "结论先说：",
        "",
        "- 可以聚类。",
        "- 有些题上，它和 trajectory cluster 很接近，说明 direction-only 已经抓住了 process skeleton。",
        "- 但它不是总能区分语义差异。有些题它会把“方向模式相似、但中间变量不同”的样本并在一起。",
        "",
        "## 1. 这里的 direction cluster 是怎么定义的",
        "",
        "先把每条 hidden polyline 重采样成固定 `M` 段，然后定义每一段的单位方向向量：",
        "",
        "`v_a(m) = (h_a(m+1) - h_a(m)) / ||h_a(m+1) - h_a(m)||`",
        "",
        "两条答案 `a, b` 的 direction-only 距离定义成：",
        "",
        "`D_dir(a,b) = (1/M) * sum_m [1 - cos(v_a(m), v_b(m))]`",
        "",
        "然后用自适应图聚类：",
        "",
        "`tau_dir = median(nn_dist_dir) * 1.25`",
        "",
        "把 `D_dir(a,b) <= tau_dir` 的样本连起来，connected components 就是 direction clusters。",
        "",
        "这意味着 direction cluster 看的是：",
        "",
        "- 每个阶段往哪个方向推进",
        "- 哪些阶段发生转向",
        "- 整条答案的 stage-to-stage motion pattern 是否相似",
        "",
        "它故意不看终点位置，也不直接看中间点坐标，只看“怎么动”。",
        "",
        "## 2. 跨题结果",
        "",
    ]
    for result in results:
        lines.append(
            f"- `{result['selected_question_id']}`: direction clusters=`{len(result['direction_clusters_hidden'])}`, "
            f"dir-vs-traj agreement=`{result['direction_vs_trajectory_pair_agreement']:.3f}`, "
            f"dir-vs-endpoint agreement=`{result['direction_vs_endpoint_pair_agreement']:.3f}`"
        )
    lines.extend(
        [
            "",
            "读法很简单：",
            "",
            "- `dir-vs-traj agreement` 高，说明导数聚类和完整 trajectory 聚类接近，导数确实抓住了路径骨架。",
            "- `dir-vs-endpoint agreement` 低，说明导数看到的不是结尾，而是中段过程。",
            "",
        ]
    )

    strongest = max(results, key=lambda row: row["direction_vs_trajectory_pair_agreement"])
    weakest = min(results, key=lambda row: row["direction_vs_trajectory_pair_agreement"])
    lines.extend(
        [
            f"- 最强正例：`{strongest['selected_question_id']}`，dir-vs-traj agreement=`{strongest['direction_vs_trajectory_pair_agreement']:.3f}`。",
            f"- 最弱例子：`{weakest['selected_question_id']}`，dir-vs-traj agreement=`{weakest['direction_vs_trajectory_pair_agreement']:.3f}`。",
            "",
        ]
    )

    q00007 = _pick_example_question(results, "00007")
    q00012 = _pick_example_question(results, "00012", fallback="00003")
    lines.append("## 3. 例题一：00007，direction cluster 基本对应不同的局部 reasoning 模板")
    lines.extend(_render_example_00007(q00007))
    lines.append("## 4. 例题二：00012，direction cluster 有解释力，但会丢掉一部分语义")
    lines.extend(_render_example_00012(q00012))
    lines.extend(
        [
            "## 5. 最后把边界讲清楚",
            "",
            "所以，求导之后能不能聚类？可以。",
            "",
            "求导后的类，能不能代表不同 reasoning 过程？",
            "",
            "- 有时可以，尤其当不同答案在不同阶段真的在做不同子动作时。",
            "- 但它更像“控制流 skeleton 聚类”，不一定能完整区分中间变量的语义含义。",
            "",
            "更准确地说：",
            "",
            "- direction cluster 擅长抓“先干什么、再干什么、什么时候转向”。",
            "- trajectory cluster 还能保留位置和路径形状，所以更容易区分语义上不同但方向模式相近的分支。",
            "- endpoint cluster 只看最后落点，最弱。",
            "",
            "如果你后面要做 intrinsic reward，比较稳的组合是：",
            "",
            "- 用 direction cluster / stage divergence 找分叉点",
            "- 用 trajectory cluster 判断这是不是稳定的过程差异",
            "- 再用 correctness 或 rule-based filter 过滤明显错误的新颖性",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_example_00007(result: dict[str, Any]) -> list[str]:
    overlap_traj = _overlap_lookup(result["direction_to_trajectory_overlap"])
    pair = result["direction_pair_comparisons_hidden"][0] if result["direction_pair_comparisons_hidden"] else None
    lines = [
        "",
        f"- 图：`{result['replot_image']}`",
        f"- dir-vs-traj agreement=`{result['direction_vs_trajectory_pair_agreement']:.3f}`，很高。",
        "",
        "这说明在这道题里，单看导数方向，已经能把大多数 trajectory skeleton 拆开。",
        "",
        "direction clusters 是：",
        "",
    ]
    for cluster in result["direction_clusters_hidden"]:
        lines.append(
            f"- `{cluster['cluster_label']}` -> 成员 `A{', A'.join(str(idx) for idx in cluster['answer_indices'])}` "
            f"| 预测 `{_top_prediction_counts(cluster)}` | 对应 trajectory `{_format_distribution(overlap_traj.get(cluster['cluster_label'], []))}`"
        )
    lines.extend(
        [
            "",
            "最值得看的不是“答案对不对”，而是为什么方向会相似。",
            "",
            "- `DH-C1 = [A1, A4]` 对应同一个 trajectory cluster。它们的共同点是：先分组，再逐组显式展开成十进制，然后再转八进制。中段有连续的小步计算，所以 direction profile 比较一致。",
            "- `DH-C4 = [A5]` 被单独分出来，因为它更像查表式映射：先给出 `010 101 001 110`，然后直接列 `2,5,1,6`。它在中段转向更少，推进更直接。",
            "- `DH-C3 = [A6]` 单独成簇，因为它的 grouping 本身就错了，后面整条运动方向都偏离主簇。",
            "",
            "也就是说，00007 上 direction cluster 对应的不是“完全不同解法”，而是：",
            "",
            "- grouping 是否正确",
            "- 中段是查表式转换，还是逐组展开计算",
            "- 答案生成过程是紧凑推进，还是被额外的中间计算拉长",
            "",
        ]
    )
    if pair is not None:
        lines.extend(
            [
                f"最大 direction-cluster 分叉对是 `{pair['cluster_pair']}`，对比倍率 `{pair['contrast_ratio']:.3f}`。",
                "",
            ]
        )
        for stage in pair["top_divergent_stages"][:2]:
            lines.extend(
                [
                    f"- `S{stage['stage_index']}` 分叉最大：左边 `{stage['left_excerpt']}`；右边 `{stage['right_excerpt']}`",
                ]
            )
        lines.append("")
    lines.extend(
        [
            "这几段文本正好对应：",
            "",
            "- 一边开始做“逐组三位展开成十进制”",
            "- 另一边开始做“直接 lookup 映射”或已经进入最后拼接",
            "",
            "所以这里可以比较有把握地说：",
            "",
            "- direction cluster 在 00007 上，基本能对应不同的局部 reasoning 模板。",
            "",
        ]
    )
    return lines


def _render_example_00012(result: dict[str, Any]) -> list[str]:
    overlap_traj = _overlap_lookup(result["direction_to_trajectory_overlap"])
    lines = [
        "",
        f"- 图：`{result['replot_image']}`",
        f"- dir-vs-traj agreement=`{result['direction_vs_trajectory_pair_agreement']:.3f}`，有解释力，但没有 00007 那么干净。",
        "",
        "direction clusters 是：",
        "",
    ]
    for cluster in result["direction_clusters_hidden"]:
        lines.append(
            f"- `{cluster['cluster_label']}` -> 成员 `A{', A'.join(str(idx) for idx in cluster['answer_indices'])}` "
            f"| 预测 `{_top_prediction_counts(cluster)}` | 对应 trajectory `{_format_distribution(overlap_traj.get(cluster['cluster_label'], []))}`"
        )
    lines.extend(
        [
            "",
            "最关键的是 `DH-C0 = [A0, A1, A4, A5, A6]`。",
            "",
            "这个 direction cluster 同时吞进了：",
            "",
            "- 错误的 `12` 分支",
            "- 正确的 `8` 分支",
            "",
            "为什么会这样？因为 direction-only 只看“每一段怎么推进”，不看推进的语义内容。",
            "",
            "这些样本虽然中间变量不同，但它们的控制流 skeleton 很像：",
            "",
            "- 先重述题意",
            "- 再建立某种 meals / people 的关系",
            "- 再写一个公式",
            "- 最后给出 boxed answer",
            "",
            "所以 direction cluster 在这里抓到了“流程模板相似”，但没能完全区分：",
            "",
            "- `meal count == people count` 这种错误建模",
            "- `people per meal = 1.5` 这种正确建模",
            "",
            "但是它也不是完全没用，因为它仍然把两类重要分支拆出来了：",
            "",
            "- `DH-C1 = [A7]`：比例被重复施加，长链条地反复做 `2/3` 缩放，所以 direction pattern 明显不同。",
            "- `DH-C3 = [A2]`：先显式写 `18 servings / 12 meals = 1.5 servings per meal`，这比其他正确分支更早地把单位变量显式化，所以也被单独分出。",
            "",
            "所以对 00012，最准确的判断是：",
            "",
            "- direction cluster 能抓住“流程形状”和“异常分支”。",
            "- 但它有时会把语义不同、方向模式相近的样本合在一起。",
            "",
            "这意味着 direction-only clustering 可以用，但不能单独当作 reasoning identity。",
            "",
        ]
    )
    pair = result["direction_pair_comparisons_hidden"][0] if result["direction_pair_comparisons_hidden"] else None
    if pair is not None:
        lines.extend(
            [
                f"最大 direction-cluster 分叉对是 `{pair['cluster_pair']}`，对比倍率 `{pair['contrast_ratio']:.3f}`。",
            ]
        )
        for stage in pair["top_divergent_stages"][:2]:
            lines.append(
                f"- `S{stage['stage_index']}`: 左边 `{stage['left_excerpt']}`；右边 `{stage['right_excerpt']}`"
            )
        lines.append("")
    lines.extend(
        [
            "这里能看出：",
            "",
            "- 当一条分支开始走 `2/3 * 18 = x` 这种比例链时，导数会立刻把它判成另一类。",
            "- 但当两条分支都采取“先建关系，再代公式”的流程时，direction-only 可能还不够细，需要 trajectory 或文本来继续拆。",
            "",
        ]
    )
    return lines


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
            analysis_root=args.analysis_root,
            selected_entry=selected_metrics[qid],
            root_prefix=args.root_prefix,
        )
        results.append(result)
        question_dir = args.output_dir / f"question_{qid}"
        question_dir.mkdir(parents=True, exist_ok=True)
        _write_json(question_dir / "analysis.json", result)

    summary = {
        "selected_metrics": _relpath(args.selected_metrics.resolve()),
        "analysis_root": _relpath(args.analysis_root.resolve()),
        "question_count": len(results),
        "questions": [
            {
                "selected_question_id": result["selected_question_id"],
                "dataset_index": result["dataset_index"],
                "direction_cluster_count": len(result["direction_clusters_hidden"]),
                "direction_vs_trajectory_pair_agreement": result["direction_vs_trajectory_pair_agreement"],
                "direction_vs_endpoint_pair_agreement": result["direction_vs_endpoint_pair_agreement"],
                "analysis_json": _relpath(args.output_dir / f"question_{result['selected_question_id']}" / "analysis.json"),
            }
            for result in results
        ],
    }
    _write_json(args.output_dir / "summary.json", summary)
    _write_text(args.output_dir / "DIRECTION_CLUSTERING_WITH_EXAMPLES.md", _render_overview(results))


if __name__ == "__main__":
    main()
