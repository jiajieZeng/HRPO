from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _excerpt(text: str, limit: int = 180) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _stage_text(segment_texts: list[str], stage_index: int, bins: int) -> str:
    if not segment_texts:
        return ""
    target = min(
        len(segment_texts) - 1,
        int(round(((stage_index + 0.5) / bins) * (len(segment_texts) - 1))),
    )
    return str(segment_texts[target])


def _abs(path_text: str) -> str:
    path = Path(path_text)
    if path.is_absolute():
        return str(path)
    return str((REPO_ROOT / path).resolve())


def _format_distribution(items: list[dict[str, Any]]) -> str:
    return ", ".join(
        f"{item['right_cluster_label']}({item['count']})"
        for item in items
    )


def _find_cluster(clusters: list[dict[str, Any]], medoid_answer_index: int) -> dict[str, Any]:
    for cluster in clusters:
        if int(cluster["medoid_answer_index"]) == medoid_answer_index:
            return cluster
    raise KeyError(f"Cannot find cluster with medoid {medoid_answer_index}")


def _find_first_cluster(
    clusters: list[dict[str, Any]],
    predicate,
) -> dict[str, Any] | None:
    for cluster in clusters:
        if predicate(cluster):
            return cluster
    return None


def _sorted_clusters(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        clusters,
        key=lambda cluster: (-int(cluster["size"]), str(cluster["cluster_label"])),
    )


def _majority_prediction(cluster: dict[str, Any]) -> str:
    counts = Counter(str(item) for item in cluster.get("predicted_answers", []))
    if not counts:
        return ""
    return counts.most_common(1)[0][0]


def _has_prediction(cluster: dict[str, Any], value: str) -> bool:
    return value in {str(item) for item in cluster.get("predicted_answers", [])}


def _safe_distribution(
    overlap_lookup: dict[str, list[dict[str, Any]]],
    cluster_label: str,
) -> str:
    rows = overlap_lookup.get(cluster_label, [])
    if not rows:
        return "无"
    return _format_distribution(rows)


def _answer_lookup(data: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(answer["answer_index"]): answer for answer in data["answers"]}


def _overlap_lookup(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        str(row["left_cluster_label"]): list(row["distribution"])
        for row in rows
    }


def _answer_line(answer: dict[str, Any]) -> str:
    return (
        f"`A{answer['answer_index']}` | 预测 `{answer['predicted_answer']}` | "
        f"correct 标记 `{answer['correct']}` | 段数 `{answer['segment_count']}`"
    )


def _stage_block(answer: dict[str, Any], bins: int) -> list[str]:
    lines = [f"#### A{answer['answer_index']}"]
    lines.append("")
    lines.append(_answer_line(answer))
    lines.append("")
    for stage_index in range(bins):
        stage_text = _excerpt(_stage_text(answer["segment_texts"], stage_index, bins), 220)
        lines.append(f"- `S{stage_index}`: {stage_text}")
    lines.append("")
    return lines


def _render_endpoint_section(data: dict[str, Any]) -> list[str]:
    answer_by_index = _answer_lookup(data)
    endpoint_overlap = _overlap_lookup(data["endpoint_to_trajectory_overlap"])
    lines = [
        "## 一、终点聚类的细看",
        "",
        f"- 终点 2D cluster 数：`{len(data['endpoint_clusters_2d'])}`",
        f"- 终点 2D / hidden pair agreement：`{data['endpoint_cluster_pair_agreement_2d_vs_hidden']:.3f}`",
        f"- 终点 2D / trajectory 2D pair agreement：`{data['endpoint_vs_trajectory_pair_agreement']:.3f}`",
        "",
        "终点聚类只看最后落点，不看中间路径，所以它更像“最后落在哪一类语义状态”，不等于“中间 reasoning 过程相同”。",
        "",
    ]
    for cluster in data["endpoint_clusters_2d"]:
        lines.extend(
            [
                f"### {cluster['cluster_label']}",
                "",
                f"- 大小：`{cluster['size']}`",
                f"- 成员：`{', '.join(f'A{idx}' for idx in cluster['answer_indices'])}`",
                f"- 预测答案：`{', '.join(cluster['predicted_answers'])}`",
                f"- 中心 final line：`{cluster['medoid_final_excerpt']}`",
                f"- 对应的 trajectory 分布：`{_format_distribution(endpoint_overlap.get(cluster['cluster_label'], []))}`",
                "",
            ]
        )
        for answer_index in cluster["answer_indices"]:
            answer = answer_by_index[int(answer_index)]
            lines.append(
                f"- A{answer_index}: `{_excerpt(answer['segment_texts'][-1] if answer['segment_texts'] else '', 200)}`"
            )
        lines.append("")
    return lines


def _render_cluster_stage_alignment(
    cluster: dict[str, Any],
    answer_by_index: dict[int, dict[str, Any]],
    bins: int,
) -> list[str]:
    lines = [
        f"### {cluster['cluster_label']}",
        "",
        f"- 大小：`{cluster['size']}`",
        f"- 成员：`{', '.join(f'A{idx}' for idx in cluster['answer_indices'])}`",
        f"- 预测答案：`{', '.join(cluster['predicted_answers'])}`",
        f"- 中位轨迹答案：`A{cluster['medoid_answer_index']}`，预测 `{cluster['medoid_predicted_answer']}`",
        f"- 类内平均距离：`{cluster['mean_within_distance']:.4f}`",
        f"- 类内预测纯度：`{cluster['prediction_purity']:.3f}`",
        f"- 共同 motifs：`{', '.join(cluster['common_response_motifs'])}`",
        f"- 区分性 motifs：`{', '.join(cluster['distinctive_response_motifs'])}`",
        "",
    ]
    for answer_index in cluster["answer_indices"]:
        lines.extend(_stage_block(answer_by_index[int(answer_index)], bins))
    return lines


def _render_top_pair_comparisons(data: dict[str, Any], top_k: int = 4) -> list[str]:
    lines = [
        "## 三、最关键的类间分叉点",
        "",
    ]
    for pair in data["trajectory_pair_comparisons_2d"][:top_k]:
        lines.extend(
            [
                f"### {pair['cluster_pair']}",
                "",
                f"- 类间平均距离：`{pair['between_mean_distance']:.4f}`",
                f"- 对比倍率：`{pair['contrast_ratio']:.4f}`",
                "",
            ]
        )
        for stage in pair["top_divergent_stages"]:
            lines.extend(
                [
                    f"- 阶段 `S{stage['stage_index']}` 的方向分叉：`{stage['stage_divergence']:.4f}`",
                    f"- 左类代表片段：`{stage['left_excerpt']}`",
                    f"- 右类代表片段：`{stage['right_excerpt']}`",
                    "",
                ]
            )
    return lines


def _render_reward_rows(data: dict[str, Any]) -> list[str]:
    lines = [
        "## 四、对 Intrinsic Reward 的直接启发",
        "",
        "下面这些值已经在 `analysis.json` 里可直接读取。这里把当前两题最关键的样本列出来，方便后面做 GRPO 设计时核对。",
        "",
    ]
    for row in sorted(
        data["reward_signals"],
        key=lambda item: (
            float(item["branch_stage_score"]),
            float(item["trajectory_distance_hidden_mean"]),
            float(item["anti_collapse_bonus"]),
        ),
        reverse=True,
    ):
        lines.append(
            f"- A{row['answer_index']} | pred `{row['predicted_answer']}` | traj `{row['trajectory_cluster_label']}`"
            f" | trajH `{row['trajectory_distance_hidden_mean']:.4f}`"
            f" | branch `{row['branch_stage_score']:.4f}`"
            f" | anti-collapse `{row['anti_collapse_bonus']:.4f}`"
        )
    lines.append("")
    return lines


def _report_00007(data: dict[str, Any]) -> str:
    answer_by_index = _answer_lookup(data)
    trajectory_clusters = _sorted_clusters(data["trajectory_clusters_2d"])
    endpoint_clusters = _sorted_clusters(data["endpoint_clusters_2d"])
    traj_overlap = _overlap_lookup(data["trajectory_to_endpoint_overlap"])
    endpoint_overlap = _overlap_lookup(data["endpoint_to_trajectory_overlap"])
    stage_labels = ", ".join(
        f"S{row['stage_index']}"
        for row in data["global_high_variance_stages"]
    )

    main_traj = trajectory_clusters[0]
    alt_traj = trajectory_clusters[1] if len(trajectory_clusters) > 1 else None
    endpoint_main = endpoint_clusters[0]
    endpoint_5236 = _find_first_cluster(endpoint_clusters, lambda c: _has_prediction(c, "5236"))
    endpoint_2516_single = _find_first_cluster(
        endpoint_clusters,
        lambda c: c["cluster_label"] != endpoint_main["cluster_label"] and _has_prediction(c, "2516"),
    )
    main_correct = [
        answer_by_index[int(idx)]
        for idx in main_traj["answer_indices"]
        if answer_by_index[int(idx)]["predicted_answer"] == "2516"
    ]
    main_wrong = [
        answer_by_index[int(idx)]
        for idx in main_traj["answer_indices"]
        if answer_by_index[int(idx)]["predicted_answer"] != "2516"
    ]

    lines = [
        "# 题目 00007 的细粒度 Case Study",
        "",
        f"- 主图：`{data['replot_image']}`",
        f"- 主报告：`outputs/selected_math_qwen7b_2/reasoning_trajectory_exploration/question_00007/report.md`",
        f"- 结构化结果：`outputs/selected_math_qwen7b_2/reasoning_trajectory_exploration/question_00007/analysis.json`",
        "",
        "## 题目",
        "",
        data["question_text"],
        "",
        "## 先说结论",
        "",
        "- 这道题几乎没有真正意义上的“多种解法”。所有答案都在做同一件事：把二进制按三位分组，再映射成八进制。",
        "- 真正的分叉主要发生在三个地方：`分组是否正确`、`是否把每组三位逐个展开成十进制中间量`、`最后拼接时是否保持与前面分组一致`。",
        "- 所以这里的 trajectory diversity，更准确地说不是“不同数学策略”，而是“同一策略内部的不同展开模板 + 不同局部错误模式”。",
        "- 另外，这题的 `correct` 字段基本不能直接信，因为参考答案是 `2516_8`，而抽取到的预测答案多数是 `2516`。数学上这些 `2516` 应视为和参考等价，但当前标记仍是 `False`。",
        "",
    ]

    lines.extend(_render_endpoint_section(data))
    lines.extend(
        [
            "### 对终点聚类的解释",
            "",
            f"- 最大终点簇 `{endpoint_main['cluster_label']}` 的成员是 `A{endpoint_main['answer_indices'][0]}` 到 `A{endpoint_main['answer_indices'][-1]}` 这一组里的一大半，里面同时混有 `1247`、`2536`、`2516`。这说明终点位置更像“最后都在写 octal boxed answer”这一类末端语义，而不是“前面三位分组过程相同”。",
            f"- `{endpoint_main['cluster_label']}` 被轨迹簇进一步拆成 `{_safe_distribution(endpoint_overlap, endpoint_main['cluster_label'])}`。也就是说，末端状态相近，不代表中间路径只有一种。",
            (
                f"- `{endpoint_2516_single['cluster_label']}` 只包含一个 `2516` 样本。它和主终点簇在答案值上相同，但因为最后几段措辞更短、更像 summary，所以在终点上被单独拉开。"
                if endpoint_2516_single is not None
                else "- 这次没有再出现单独的 `2516` 小终点簇，说明这批样本的末端表述更收敛。"
            ),
            (
                f"- `{endpoint_5236['cluster_label']}` 包含 `5236` 这个明显错误的末端点。它是终点 outlier，但它在轨迹上并不一定形成独立大类。"
                if endpoint_5236 is not None
                else "- 这次终点簇里没有出现单独的大错误 outlier，说明错误样本更多是混在主终点簇附近。"
            ),
            "",
            "一句话概括终点聚类：它能抓到“最后写成什么样”，但抓不到“前面是怎样分组、怎样换算的”。",
            "",
            "## 二、轨迹聚类的细看",
            "",
            f"- 轨迹 2D cluster 数：`{len(trajectory_clusters)}`",
            f"- 轨迹 2D / hidden pair agreement：`{data['trajectory_cluster_pair_agreement_2d_vs_hidden']:.3f}`",
            f"- 全局高方差阶段：`{stage_labels}`",
            "",
            f"### {main_traj['cluster_label']}：主轨迹簇，表示“先分组，再批量换算，再给出 octal 结果”的共享 scaffold",
            "",
            f"- 对应 endpoint 分布：`{_safe_distribution(traj_overlap, main_traj['cluster_label'])}`",
            f"- 这个簇的成员占了 `{main_traj['size']}/8`。它不是“全都对”，而是共享同一个高层模板：先说明三位分组，再把每组映射到八进制，最后给出拼接结果。",
            (
                f"- 这个主簇内部同时包含正确 `2516` 和错误 `{', '.join(sorted({item['predicted_answer'] for item in main_wrong}))}`。所以同一条大轨迹骨架内部，仍然会因为某一组三位写错、某一步拼接错，而落到不同终点。"
                if main_wrong
                else "- 这个主簇内部几乎全是 `2516`，说明它在这批样本里已经接近稳定正确 scaffold。"
            ),
            (
                f"- 正确代表样本如 `{', '.join(f'A{item['answer_index']}' for item in main_correct[:3])}`，共同点是都保留了正确的 `010 / 101 / 001 / 110 -> 2 / 5 / 1 / 6`。"
                if main_correct
                else "- 这一簇里没有标准正确样本。"
            ),
            (
                f"- 错误代表样本如 `{', '.join(f'A{item['answer_index']}' for item in main_wrong[:3])}`，可以看到错误不是换了另一种数学方法，而是同一个方法内部的局部分组或映射出了偏差。"
                if main_wrong
                else "- 这一簇里没有明显的错误分支。"
            ),
            "",
        ]
    )
    lines.extend(_render_cluster_stage_alignment(main_traj, answer_by_index, data["trajectory_bins"]))
    if alt_traj is not None:
        lines.extend(
            [
                f"### {alt_traj['cluster_label']}：被单独分出的次轨迹簇",
                "",
                f"- 对应 endpoint 分布：`{_safe_distribution(traj_overlap, alt_traj['cluster_label'])}`",
                f"- 这个簇只有 `A{alt_traj['answer_indices'][0]}`，说明它和主簇的主要区别不在答案值，而在段落切分和表达组织方式。",
                "- 从文本看，它把 `grouping`、`lookup`、`concatenate` 分得更离散，因此二维轨迹上会出现一次更明显的转向。",
                "- 这类分支更接近“同一正确骨架下的不同展开风格”，比随机把 triplet 写错更值得当成 exploration。",
                "",
            ]
        )
        lines.extend(_render_cluster_stage_alignment(alt_traj, answer_by_index, data["trajectory_bins"]))
    lines.extend(_render_top_pair_comparisons(data))
    lines.extend(
        [
            "## 五、对 00007 的最终解释",
            "",
            "- 如果你只看终点，会误以为绝大多数样本差不多，因为它们都落在“最后输出一个八进制 boxed answer”的区域。",
            f"- 如果你看 trajectory，这批样本主要分成 `{len(trajectory_clusters)}` 类：一个大主簇，外加一个更离散的表达风格簇。真正的差异是 `grouping/lookup granularity` 和段落组织，而不是完全不同的数学方法。",
            "- 所以这题给 reward 的启发是：不要把最终数值不同直接当成高探索。更合理的是奖励“同一正确不变量下的不同展开模板”，同时对明显错误分组导致的伪新颖性降权。",
            "- 因此如果后面做 GRPO，最好把这题的 intrinsic reward 重点放在 `trajectory_distance_hidden_mean` 和 `branch_stage_score`，同时结合一个约束，避免把“错误分组导致的伪新颖性”也当成高奖励。",
            "",
        ]
    )
    lines.extend(_render_reward_rows(data))
    return "\n".join(lines) + "\n"


def _report_00012(data: dict[str, Any]) -> str:
    answer_by_index = _answer_lookup(data)
    trajectory_clusters = _sorted_clusters(data["trajectory_clusters_2d"])
    endpoint_clusters = _sorted_clusters(data["endpoint_clusters_2d"])
    traj_overlap = _overlap_lookup(data["trajectory_to_endpoint_overlap"])
    stage_labels = ", ".join(
        f"S{row['stage_index']}"
        for row in data["global_high_variance_stages"]
    )

    wrong_same_meals_cluster = _find_first_cluster(
        trajectory_clusters,
        lambda c: _majority_prediction(c) == "12" and int(c["size"]) >= 2,
    )
    correct_clusters = [
        cluster for cluster in trajectory_clusters if _majority_prediction(cluster) == "8"
    ]
    correct_people_per_meal_cluster = correct_clusters[0] if correct_clusters else None
    correct_servings_cluster = correct_clusters[1] if len(correct_clusters) > 1 else None
    wrong_double_scale_cluster = _find_first_cluster(
        trajectory_clusters,
        lambda c: _majority_prediction(c) == "2",
    )
    wrong_unit_cluster = _find_first_cluster(
        trajectory_clusters,
        lambda c: _majority_prediction(c) == "12"
        and (wrong_same_meals_cluster is None or c["cluster_label"] != wrong_same_meals_cluster["cluster_label"]),
    )

    endpoint_eight_mixed = _find_first_cluster(
        endpoint_clusters,
        lambda c: _has_prediction(c, "8") and _has_prediction(c, "2"),
    )
    endpoint_twelve_main = _find_first_cluster(
        endpoint_clusters,
        lambda c: _majority_prediction(c) == "12",
    )
    endpoint_twelve_single = _find_first_cluster(
        endpoint_clusters,
        lambda c: _majority_prediction(c) == "12"
        and endpoint_twelve_main is not None
        and c["cluster_label"] != endpoint_twelve_main["cluster_label"],
    )

    lines = [
        "# 题目 00012 的细粒度 Case Study",
        "",
        f"- 主图：`{data['replot_image']}`",
        f"- 主报告：`outputs/selected_math_qwen7b_2/reasoning_trajectory_exploration/question_00012/report.md`",
        f"- 结构化结果：`outputs/selected_math_qwen7b_2/reasoning_trajectory_exploration/question_00012/analysis.json`",
        "",
        "## 题目",
        "",
        data["question_text"],
        "",
        "## 先说结论",
        "",
        "- 这道题的真正关键不是“列比例式”还是“列方程”，而是你有没有抓住那个正确的中间量：`每一份 meal 实际对应 18/12 = 1.5 人份`。",
        "- 所有错误分支本质上都是单位或比例对象弄错了：要么把“12 份 meal”误当成“正好给 12 个人”，要么把“meal”和“person-serving”混成一个变量，要么把 `12/18` 这个比例额外又除了一次。",
        "- 因此这题比 00007 更适合作为 reward 设计的示范：这里的 trajectory 分叉，确实对应不同的中间变量建模方式，而不只是表达风格不同。",
        "",
    ]

    lines.extend(_render_endpoint_section(data))
    lines.extend(
        [
            "### 对终点聚类的解释",
            "",
            (
                f"- `{endpoint_eight_mixed['cluster_label']}` 同时包含 `8` 和 `2`。这说明“终点靠近正确答案附近”并不等于过程正确；`2` 这种错误分支也可能落在看起来不远的位置。"
                if endpoint_eight_mixed is not None
                else "- 这次没有出现显式的 `8/2` 混合终点簇，但终点仍然不能替代过程分析。"
            ),
            (
                f"- `{endpoint_twelve_main['cluster_label']}` 和 `{endpoint_twelve_single['cluster_label']}` 都输出 `12`，但它们代表的过程并不一样：一个是“meal 数和 people 数直接绑定”的主错误分支，另一个更接近单位建模极端化。"
                if endpoint_twelve_main is not None and endpoint_twelve_single is not None
                else "- 输出同一个 `12` 的样本在终点上也可能继续裂开，说明相同答案不保证相同 reasoning。"
            ),
            "- 所以这题再次说明：endpoint cluster 只能告诉你结尾状态相似，不足以替代 trajectory cluster。",
            "",
            "## 二、轨迹聚类的细看",
            "",
            f"- 轨迹 2D cluster 数：`{len(trajectory_clusters)}`",
            f"- 轨迹 2D / hidden pair agreement：`{data['trajectory_cluster_pair_agreement_2d_vs_hidden']:.3f}`",
            f"- 全局高方差阶段：`{stage_labels}`",
            "",
        ]
    )
    if wrong_same_meals_cluster is not None:
        lines.extend(
            [
                f"### {wrong_same_meals_cluster['cluster_label']}：把“12 meals”直接等同于“12 people”的错误主分支",
                "",
                f"- 对应 endpoint 分布：`{_safe_distribution(traj_overlap, wrong_same_meals_cluster['cluster_label'])}`",
                "- 这个类的共同点非常强：它们没有先恢复 `18/12 = 1.5 people per meal`，而是把现有 12 份 meal 当作给 12 个人的自然基线。",
                "- 这里共享的是一个错误不变量：`meal count == people count`。所以它们虽然文本长短不同，但方向上都在朝同一个错误语义状态收敛。",
                "",
            ]
        )
        lines.extend(_render_cluster_stage_alignment(wrong_same_meals_cluster, answer_by_index, data["trajectory_bins"]))
    if correct_people_per_meal_cluster is not None:
        lines.extend(
            [
                f"### {correct_people_per_meal_cluster['cluster_label']}：先恢复 `1.5 people per meal` 的正确主分支",
                "",
                f"- 对应 endpoint 分布：`{_safe_distribution(traj_overlap, correct_people_per_meal_cluster['cluster_label'])}`",
                "- 这一类都抓住了正确中间量：每份 meal 对应 1.5 人份，然后再求 `12 / 1.5 = 8`。",
                "- 这类差异主要体现在表达顺序，而不是数学不变量本身。它属于值得鼓励的真实探索。",
                "",
            ]
        )
        lines.extend(_render_cluster_stage_alignment(correct_people_per_meal_cluster, answer_by_index, data["trajectory_bins"]))
    if correct_servings_cluster is not None:
        lines.extend(
            [
                f"### {correct_servings_cluster['cluster_label']}：显式把 `servings per meal` 写成独立中间变量的正确分支",
                "",
                f"- 对应 endpoint 分布：`{_safe_distribution(traj_overlap, correct_servings_cluster['cluster_label'])}`",
                "- 这一类和上一类同样通向正确答案 `8`，但它更强调单位显式化：先写 `18 servings / 12 meals = 1.5 servings per meal`，再向后计算。",
                "- 这正是“同答不同过程”的有效版本，因为它引入了不同的中间变量表述方式。",
                "",
            ]
        )
        lines.extend(_render_cluster_stage_alignment(correct_servings_cluster, answer_by_index, data["trajectory_bins"]))
    if wrong_unit_cluster is not None:
        lines.extend(
            [
                f"### {wrong_unit_cluster['cluster_label']}：单位误建模的错误分支",
                "",
                f"- 对应 endpoint 分布：`{_safe_distribution(traj_overlap, wrong_unit_cluster['cluster_label'])}`",
                "- 这类样本的核心错误不在算术，而在单位定义本身。它把 `meal` 和 `person-serving` 的关系反着建模，所以后续推导即使形式完整，也会稳定落到错误答案。",
                "",
            ]
        )
        lines.extend(_render_cluster_stage_alignment(wrong_unit_cluster, answer_by_index, data["trajectory_bins"]))
    if wrong_double_scale_cluster is not None:
        lines.extend(
            [
                f"### {wrong_double_scale_cluster['cluster_label']}：比例被重复施加，最终掉到 `2` 的异常分支",
                "",
                f"- 对应 endpoint 分布：`{_safe_distribution(traj_overlap, wrong_double_scale_cluster['cluster_label'])}`",
                "- 这类轨迹往往先抓到 `12/18 = 2/3` 这个比例，但后面又把比例额外施加一次，导致出现“高分叉但低价值”的假探索。",
                "- 对 reward 来说，这正是应该过滤或软惩罚的那类 novelty。",
                "",
            ]
        )
        lines.extend(_render_cluster_stage_alignment(wrong_double_scale_cluster, answer_by_index, data["trajectory_bins"]))
    lines.extend(_render_top_pair_comparisons(data))
    lines.extend(
        [
            "## 五、对 00012 的最终解释",
            "",
            "- 这题最有价值的 trajectory diversity，不是输出 `12`、`8`、`2` 这些表面差异，而是“中间变量怎么定义”。",
            "- 正确分支的共同点是：都显式或隐式地恢复了 `1.5 人份 / meal` 这个量。",
            "- 错误分支也不是同一种：`T2D-C0` 是把 meal 数和 person 数直接绑定；`T2D-C3` 是单位反了；`T2D-C2` 是比例被重复施加。",
            "- 因此对 GRPO 更合理的奖励方式，是对“中间变量建模方式的多样性”给正奖励，同时对明显违反单位一致性的分支加一个过滤或软惩罚。否则模型会学到为了拿 novelty 分数，故意去制造量纲错误。",
            "",
        ]
    )
    lines.extend(_render_reward_rows(data))
    return "\n".join(lines) + "\n"


def _build_index(output_dir: Path, questions: list[str]) -> None:
    lines = [
        "# 细粒度 Case Studies",
        "",
        "这组文档只针对分叉最明显的题，做比主报告更细的逐段文本对齐分析。",
        "",
    ]
    for question_id in questions:
        lines.append(
            f"- `question_{question_id}_case_study.md`"
        )
    lines.append("")
    _write_text(output_dir / "README.md", "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analysis_root",
        type=Path,
        default=REPO_ROOT / "outputs" / "selected_math_qwen7b_2" / "reasoning_trajectory_exploration",
    )
    parser.add_argument(
        "--question_ids",
        nargs="+",
        default=["00007", "00012"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_dir = args.analysis_root / "case_studies"
    case_dir.mkdir(parents=True, exist_ok=True)

    renderers = {
        "00007": _report_00007,
        "00012": _report_00012,
    }

    for question_id in args.question_ids:
        if question_id not in renderers:
            raise ValueError(f"No renderer implemented for question {question_id}")
        data = _read_json(args.analysis_root / f"question_{question_id}" / "analysis.json")
        report = renderers[question_id](data)
        _write_text(case_dir / f"question_{question_id}_case_study.md", report)

    _build_index(case_dir, args.question_ids)


if __name__ == "__main__":
    main()
