from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/root/autodl-tmp/HRPO")
SELECTED_ROOT = ROOT / "outputs" / "selected_math_qwen7b"
REPORT_ROOT = SELECTED_ROOT / "analysis_reports_shared_v2"
QUESTION_IDS = ["00000", "00001", "00002", "00003", "00007", "00012"]
SOURCE_ROOTS = {
    "00000": ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260331_110919",
    "00001": ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj",
    "00002": ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj",
    "00003": ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj",
    "00007": ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj",
    "00012": ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260331_110919",
}
VARIANTS = {
    "shared_mean_pool": {
        "json_rel": "trajectory_projections/mean_pool_before/question_shared_mean_pool_before_pca.json",
        "display_name": "shared mean pool",
        "point_unit": "固定长度 token 块的 mean pool 点",
    },
    "shared_newline": {
        "json_rel": "trajectory_projections/mean_pool_before/question_shared_newline_mean_pool_before_pca.json",
        "display_name": "shared newline",
        "point_unit": "按换行切分后的段落 mean pool 点",
    },
}
RESAMPLE_POINTS = 32
MANUAL_VARIANT_NOTES = {
    "00000": {
        "shared_mean_pool": [
            "这一图里 `497` 的 A2 已经比大量 `1` 的答案更早脱开主路径，说明 mean-pool 视角能看到它开始做“单正根计数”这一步，只是边界没算全。",
            "A3 的 `2` 没有真正形成新解法家族，它更像仍留在“判别式双根”模板附近，只是在最后把 `k=0` 和 `k=8` 都算进去了。",
        ],
        "shared_newline": [
            "newline 视角下，A0 到 A6 基本共享同一段落骨架：先化成二次方程，再谈判别式或定义域，所以不同错误大多挤在同一主簇里。",
            "A2 的 `497` 虽然文本上已经接近真正探索，但在 shared newline 里还没有形成被别的轨迹支持的新家族，说明它是末段才偏出。",
        ],
    },
    "00001": {
        "shared_mean_pool": [
            "两簇都正确，但并不冗余。family 0 更像“直接模长路线”，family 1 更像“教学化拆步路线”，说明 shared 图能把回答风格而非对错拆开。",
            "A6 提到二项式，但几何上最终回到展开讲解簇，说明它只是局部扩展了叙述，并没有真的换掉主解法。",
        ],
        "shared_newline": [
            "family 0 是 A0/A3/A4/A6 这类多段展开答案：先交代模长定义，再说幂的性质，段与段之间有明显跳转，所以曲线更长、更折。",
            "family 1 是 A1/A2/A5/A7 这类压缩答案：直接写 `|1-i|=sqrt(2)` 再上到 8 次幂，段数少、轨迹更直。这里是非常典型的“同为正确，但存在稳定替代回答方式”。",
        ],
    },
    "00002": {
        "shared_mean_pool": [
            "这题几乎没有实质性的替代解法。绝大多数答案都在做同一件事：列出 284 的真因数，再列出 220 的真因数。",
            "A6 虽然几何上略偏，但文本没有形成新的算法家族，所以它更像节奏差异，而不是应被奖励的探索。",
        ],
        "shared_newline": [
            "shared newline 的小侧簇只反映段落切分方式不同，比如是把“分解质因数”和“列因数”拆成几段，而不是换了解题策略。",
            "这题适合作为 negative control：如果你的 intrinsic reward 在这里还给很多高分，说明指标在奖励表面几何波动而不是有效探索。",
        ],
    },
    "00003": {
        "shared_mean_pool": [
            "主簇同时包含正确答案和 `12th grade / 12th` 这类格式错误，说明这张图主要抓到的是“先比较 1.35 倍关系”的推理骨架，而不是最后规范化输出。",
            "A4 单独成簇，说明存在一条更紧凑的正确路线: 直接在百分比空间里比较误差，不怎么绕到额外文字解释里。",
        ],
        "shared_newline": [
            "A0/A2/A7 形成一个更像“直接比比例”的正确簇，A1/A3/A4/A5 形成“先转成 300 人里的实际人数再比较”的簇；A5 虽然输出格式错，但仍落在这个思路簇里。",
            "A6 是更冗长的格式错误离群点，说明 shared newline 能把“思路基本对，但输出和叙述拖长了”的情况单独挑出来。",
        ],
    },
    "00007": {
        "shared_mean_pool": [
            "这题的对错不是一开始就分开。很多轨迹先共享“分组三位并转换”的模板，只在某一组读错、顺序读反或最后一步滑掉时才分叉。",
            "A6 的 `2514_8` 很有代表性：大框架完全正确，只在 `110 -> 6` 这一步局部滑点，所以几何上靠近正确簇，只在后段偏离。",
        ],
        "shared_newline": [
            "newline 视角下大多数答案都共享同一段落骨架，所以正确和错误被压在一个主簇里；这说明只靠 family membership 不足以判断这题有没有探索。",
            "A3 是正确 singleton outlier，但它没有形成被复现的替代家族，所以更像个体表达差异，不应该像 supported alternative 那样高奖。",
        ],
    },
    "00012": {
        "shared_mean_pool": [
            "这题最关键的潜变量是“每餐能喂 1.5 人”或“只需要总量的 2/3”。能否引入这个变量，比最终对错更能解释曲线怎么分。",
            "A7 单独成簇，因为它把问题压缩成 `1.5x=12` 直接求解；这是一条正确而紧凑的替代路线。",
        ],
        "shared_newline": [
            "A1/A3/A5 共享“先设比例 / 先算总量比例”的段落骨架，但其中 A3 把比例用坏了，所以正确和错误仍混在同一家族。",
            "A0/A6 的 `12` 则更像始终没建立中间变量，只是把 meal 和 person 一一对应，因此虽然文本很像解释题意，轨迹却没有真正进入缩放推理。",
        ],
    },
}


def short_text(text: str, limit: int = 220) -> str:
    text = " ".join(text.strip().split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def resample_curve(points: list[list[float]], k: int = RESAMPLE_POINTS) -> np.ndarray:
    pts = np.array(points, dtype=float)
    if len(pts) == 1:
        return np.repeat(pts, k, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total == 0.0:
        return np.repeat(pts[:1], k, axis=0)
    target = np.linspace(0.0, total, k)
    out = []
    j = 0
    for t in target:
        while j < len(s) - 2 and s[j + 1] < t:
            j += 1
        left, right = s[j], s[j + 1]
        if right == left:
            out.append(pts[j].copy())
            continue
        alpha = (t - left) / (right - left)
        out.append((1.0 - alpha) * pts[j] + alpha * pts[j + 1])
    return np.array(out)


def pairwise_curve_distance(curves: list[np.ndarray]) -> np.ndarray:
    n = len(curves)
    dist = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(curves[i] - curves[j], axis=1).mean())
            dist[i, j] = d
            dist[j, i] = d
    return dist


def pairwise_endpoint_distance(curves: list[np.ndarray]) -> np.ndarray:
    n = len(curves)
    dist = np.zeros((n, n), dtype=float)
    ends = np.array([curve[-1] for curve in curves], dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(ends[i] - ends[j]))
            dist[i, j] = d
            dist[j, i] = d
    return dist


def average_silhouette(dist: np.ndarray, labels: list[int]) -> float:
    unique_labels = sorted(set(labels))
    if len(unique_labels) == 1:
        return -1.0
    values = []
    for i, label in enumerate(labels):
        same = [j for j, other in enumerate(labels) if other == label and j != i]
        a = float(dist[i, same].mean()) if same else 0.0
        b = min(
            float(dist[i, [j for j, other in enumerate(labels) if other == other_label]].mean())
            for other_label in unique_labels
            if other_label != label
        )
        denom = max(a, b)
        values.append((b - a) / denom if denom > 0 else 0.0)
    return float(np.mean(values))


def best_kmedoids(dist: np.ndarray, max_k: int = 4) -> dict[str, Any]:
    n = dist.shape[0]
    best = None
    for k in range(1, min(max_k, n) + 1):
        for medoids in itertools.combinations(range(n), k):
            labels: list[int] = []
            cost = 0.0
            for i in range(n):
                medoid_dists = [dist[i, medoid] for medoid in medoids]
                assign = int(np.argmin(medoid_dists))
                labels.append(assign)
                cost += medoid_dists[assign]
            silhouette = average_silhouette(dist, labels)
            size_list = [labels.count(cluster_id) for cluster_id in sorted(set(labels))]
            singleton_penalty = 0.08 * sum(1 for size in size_list if size == 1)
            score = silhouette - 0.05 * (k - 1) - singleton_penalty
            candidate = (score, silhouette, -cost, medoids, labels)
            if best is None or candidate > best:
                best = candidate
    assert best is not None
    score, silhouette, neg_cost, medoids, raw_labels = best
    order = sorted(
        set(raw_labels),
        key=lambda cluster_id: (-raw_labels.count(cluster_id), medoids[cluster_id]),
    )
    label_map = {old: new for new, old in enumerate(order)}
    labels = [label_map[label] for label in raw_labels]
    new_medoids = [medoids[old] for old in order]
    return {
        "score": float(score),
        "silhouette": float(silhouette),
        "medoids": new_medoids,
        "labels": labels,
        "k": len(new_medoids),
        "cost": float(-neg_cost),
    }


def stable_label_step(label_path: list[int]) -> float:
    final_label = label_path[-1]
    for idx in range(len(label_path)):
        if all(label == final_label for label in label_path[idx:]):
            return idx / max(1, len(label_path) - 1)
    return 1.0


def first_departure_from_majority(label_path: list[int], majority_label: int) -> float:
    for idx, label in enumerate(label_path):
        if label != majority_label:
            return idx / max(1, len(label_path) - 1)
    return 1.0


def smooth_trace(values: np.ndarray, window: int = 5) -> np.ndarray:
    if len(values) < 3 or window <= 1:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")


def smooth_label_path(label_path: list[int]) -> list[int]:
    smoothed = list(label_path)
    if len(smoothed) < 3:
        return smoothed
    changed = True
    while changed:
        changed = False
        for idx in range(1, len(smoothed) - 1):
            if smoothed[idx - 1] == smoothed[idx + 1] != smoothed[idx]:
                smoothed[idx] = smoothed[idx - 1]
                changed = True
    return smoothed


def grid_cells(curve: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> set[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    for x, y in curve:
        xi = min(max(int(np.searchsorted(x_edges, x, side="right") - 1), 0), len(x_edges) - 2)
        yi = min(max(int(np.searchsorted(y_edges, y, side="right") - 1), 0), len(y_edges) - 2)
        cells.add((xi, yi))
    return cells


def principal_tags(qid: str, predicted: str, text: str, point_count: int) -> list[str]:
    lowered = text.lower()
    tags: list[str] = []
    if qid == "00000":
        if predicted == "1":
            tags.extend(["判别式双根", "忽略单正根分支"])
        elif predicted == "497":
            tags.extend(["开始计数单正根", "边界遗漏"])
        elif predicted == "2":
            tags.extend(["只保留判别式", "把k=0也算进来"])
    elif qid == "00001":
        if "binomial theorem" in lowered:
            tags.append("提到二项式")
        if point_count <= 5:
            tags.append("压缩直达型")
        elif point_count >= 9:
            tags.append("展开讲解型")
        if "magnitude" in lowered or "modulus" in lowered:
            tags.append("模长性质")
    elif qid == "00002":
        if "prime factorization" in lowered:
            tags.append("先分解质因数")
        if point_count <= 7:
            tags.append("压缩枚举")
        else:
            tags.append("完整枚举")
    elif qid == "00003":
        if predicted in {"12thgrade", "12th"}:
            tags.append("推理对但输出格式错")
        if "ratio" in lowered and "300" not in lowered:
            tags.append("直接比比例")
        if "300" in lowered:
            tags.append("先转人数")
        if "difference" in lowered:
            tags.append("显式比较误差")
    elif qid == "00007":
        if predicted == "2516_8":
            tags.append("正确三位分组")
        elif predicted == "12470_8":
            tags.extend(["错误分组", "末尾多出悬空0"])
        elif predicted == "1152_8":
            tags.extend(["中间计算对", "最终读出顺序错"])
        elif predicted == "5236_8":
            tags.extend(["从左往右错分组", "群组对齐错"])
        elif predicted == "2514_8":
            tags.extend(["末组110误算成4", "局部算术滑点"])
    elif qid == "00012":
        if predicted == "12":
            tags.append("把meal和person一一对应")
        elif predicted == "4":
            tags.extend(["先算出2/3", "最后除法崩掉"])
        elif predicted == "8":
            tags.append("比例缩放到8餐")
        if "1.5" in lowered or "18/12" in lowered:
            tags.append("先求每餐产能")
        if "12/18" in lowered or "2/3" in lowered:
            tags.append("先求总量比例")
    return tags


def make_family_semantics(tag_counter: Counter[str]) -> str:
    if not tag_counter:
        return "没有明显文本标签"
    items = [tag for tag, _ in tag_counter.most_common(3)]
    return " / ".join(items)


def compute_variant_analysis(
    qid: str,
    qdata: dict[str, Any],
    variant_key: str,
    variant_payload: dict[str, Any],
) -> dict[str, Any]:
    answers = qdata["answers"]
    trajectories = variant_payload["answers"]
    raw_curves = [np.array(item["coordinates"], dtype=float) for item in trajectories]
    resampled_curves = [resample_curve(item["coordinates"], RESAMPLE_POINTS) for item in trajectories]
    curve_dist = pairwise_curve_distance(resampled_curves)
    endpoint_dist = pairwise_endpoint_distance(resampled_curves)
    curve_scale = float(np.median(curve_dist[curve_dist > 0])) if np.any(curve_dist > 0) else 1.0
    endpoint_scale = float(np.median(endpoint_dist[endpoint_dist > 0])) if np.any(endpoint_dist > 0) else 1.0
    combined_dist = curve_dist / curve_scale + 0.5 * endpoint_dist / endpoint_scale
    clustering = best_kmedoids(combined_dist)
    labels = clustering["labels"]
    families: dict[int, list[int]] = defaultdict(list)
    for answer_idx, label in enumerate(labels):
        families[label].append(answer_idx)

    family_prototypes: dict[int, np.ndarray] = {}
    family_roles: dict[int, str] = {}
    for label, members in families.items():
        family_prototypes[label] = np.mean([resampled_curves[idx] for idx in members], axis=0)
    majority_family = max(families.items(), key=lambda item: (len(item[1]), -item[0]))[0]
    for label, members in families.items():
        if label == majority_family:
            family_roles[label] = "majority"
        elif len(members) >= 2:
            family_roles[label] = "supported_alternative"
        else:
            family_roles[label] = "singleton_outlier"

    all_points = np.concatenate(resampled_curves, axis=0)
    x_min, y_min = all_points.min(axis=0)
    x_max, y_max = all_points.max(axis=0)
    x_edges = np.linspace(x_min, x_max + 1e-9, 11)
    y_edges = np.linspace(y_min, y_max + 1e-9, 11)
    trajectory_cells = [grid_cells(curve, x_edges, y_edges) for curve in resampled_curves]

    novelty_list = []
    commitment_list = []
    switch_list = []
    answer_rows: list[dict[str, Any]] = []
    for idx, (answer_meta, raw_curve, resampled_curve) in enumerate(
        zip(answers, raw_curves, resampled_curves)
    ):
        steps = np.linalg.norm(np.diff(raw_curve, axis=0), axis=1) if len(raw_curve) > 1 else np.array([0.0])
        path_length = float(steps.sum())
        displacement = float(np.linalg.norm(raw_curve[-1] - raw_curve[0])) if len(raw_curve) > 1 else 0.0
        tortuosity = path_length / displacement if displacement > 0 else 1.0
        max_step = float(steps.max()) if len(steps) else 0.0
        mean_step = float(steps.mean()) if len(steps) else 0.0
        bbox_area = float((raw_curve[:, 0].max() - raw_curve[:, 0].min()) * (raw_curve[:, 1].max() - raw_curve[:, 1].min()))
        heading = math.degrees(
            math.atan2(float(raw_curve[-1, 1] - raw_curve[0, 1]), float(raw_curve[-1, 0] - raw_curve[0, 0]))
        ) if len(raw_curve) > 1 else 0.0
        nearest_two = sorted(float(v) for j, v in enumerate(combined_dist[idx]) if j != idx)[:2]
        novelty = float(sum(nearest_two) / max(1, len(nearest_two)))
        endpoint_nearest_two = sorted(float(v) for j, v in enumerate(endpoint_dist[idx] / endpoint_scale) if j != idx)[:2]
        endpoint_novelty = float(sum(endpoint_nearest_two) / max(1, len(endpoint_nearest_two)))
        prototype_dists = {}
        for family_label, family_proto in family_prototypes.items():
            prototype_dists[family_label] = smooth_trace(
                np.linalg.norm(resampled_curve - family_proto, axis=1)
            )
        label_path = smooth_label_path(
            [
                min(prototype_dists, key=lambda family_label: float(prototype_dists[family_label][t]))
                for t in range(RESAMPLE_POINTS)
            ]
        )
        switch_count = sum(1 for a, b in zip(label_path, label_path[1:]) if a != b)
        stable_step = stable_label_step(label_path)
        departure_step = first_departure_from_majority(label_path, majority_family)
        own_family = labels[idx]
        own_proto = family_prototypes[own_family]
        majority_proto = family_prototypes[majority_family]
        own_dists = np.linalg.norm(resampled_curve - own_proto, axis=1)
        majority_dists = np.linalg.norm(resampled_curve - majority_proto, axis=1)
        peak_majority_dev = float(majority_dists.max())
        final_majority_dev = float(majority_dists[-1])
        reconvergence = (
            max(0.0, peak_majority_dev - final_majority_dev) / peak_majority_dev
            if peak_majority_dev > 0
            else 0.0
        )
        unique_cells = set(trajectory_cells[idx])
        for other_idx, other_cells in enumerate(trajectory_cells):
            if other_idx == idx:
                continue
            unique_cells -= other_cells
        unique_cell_ratio = len(unique_cells) / max(1, len(trajectory_cells[idx]))
        tags = principal_tags(qid, answer_meta["predicted_answer"], answer_meta["trimmed_response_text"], len(raw_curve))
        answer_rows.append(
            {
                "answer_index": idx,
                "answer_label": f"A{idx}",
                "correct": bool(answer_meta["correct"]),
                "predicted_answer": answer_meta["predicted_answer"],
                "reference_answer": qdata["reference_answer"],
                "text_preview": short_text(answer_meta["trimmed_response_text"]),
                "point_count": int(len(raw_curve)),
                "path_length": path_length,
                "displacement": displacement,
                "tortuosity": tortuosity,
                "max_step": max_step,
                "mean_step": mean_step,
                "bbox_area": bbox_area,
                "heading_deg": heading,
                "curve_novelty": novelty,
                "endpoint_novelty": endpoint_novelty,
                "family": int(own_family),
                "family_role": family_roles[own_family],
                "family_size": int(len(families[own_family])),
                "stable_commitment_step": stable_step,
                "departure_from_majority_step": departure_step,
                "switch_count": int(switch_count),
                "peak_majority_deviation": peak_majority_dev,
                "final_majority_deviation": final_majority_dev,
                "reconvergence_ratio": reconvergence,
                "unique_cell_ratio": unique_cell_ratio,
                "tags": tags,
            }
        )
        novelty_list.append(novelty)
        commitment_list.append(stable_step)
        switch_list.append(switch_count)

    novelty_median = float(np.median(novelty_list)) if novelty_list else 1.0
    commitment_median = float(np.median(commitment_list)) if commitment_list else 0.0
    switch_median = float(np.median(switch_list)) if switch_list else 0.0

    for row in answer_rows:
        novelty_norm = row["curve_novelty"] / novelty_median if novelty_median > 0 else 1.0
        support_bonus = min(1.0, (row["family_size"] - 1) / 2.0)
        stability_bonus = max(0.0, 1.0 - row["switch_count"] / 4.0)
        branch_bonus = row["stable_commitment_step"]
        reconvergence_bonus = row["reconvergence_ratio"]
        branch_reward = novelty_norm * support_bonus * max(0.25, branch_bonus) * max(0.25, stability_bonus)
        return_reward = novelty_norm * reconvergence_bonus * max(0.25, stability_bonus)
        noise_penalty = (1.0 if row["family_role"] == "singleton_outlier" else 0.0) * (
            0.5 + 0.25 * row["switch_count"]
        )
        row["curve_novelty_norm"] = novelty_norm
        row["branch_reward_component"] = branch_reward
        row["return_reward_component"] = return_reward
        row["noise_penalty_component"] = noise_penalty
        row["intrinsic_reward_candidate"] = branch_reward + 0.7 * return_reward - 0.5 * noise_penalty
        if row["family_role"] == "supported_alternative" and novelty_norm >= 1.05 and row["switch_count"] <= 2:
            row["trajectory_type"] = "supported_explorer"
        elif row["family_role"] == "majority" and row["reconvergence_ratio"] >= 0.35 and novelty_norm >= 0.95:
            row["trajectory_type"] = "returning_explorer"
        elif row["family_role"] == "singleton_outlier" and row["switch_count"] >= 2:
            row["trajectory_type"] = "unstable_outlier"
        elif novelty_norm <= 0.95 and row["stable_commitment_step"] <= 0.35:
            row["trajectory_type"] = "template_follower"
        else:
            row["trajectory_type"] = "middle_case"

    family_rows = []
    for label, members in sorted(families.items()):
        member_rows = [answer_rows[idx] for idx in members]
        tags = Counter(tag for row in member_rows for tag in row["tags"])
        family_rows.append(
            {
                "family": label,
                "role": family_roles[label],
                "members": [f"A{idx}" for idx in members],
                "member_indices": members,
                "size": len(members),
                "correct_count": sum(1 for row in member_rows if row["correct"]),
                "incorrect_count": sum(1 for row in member_rows if not row["correct"]),
                "correct_answers": [row["answer_label"] for row in member_rows if row["correct"]],
                "wrong_answers": [row["answer_label"] for row in member_rows if not row["correct"]],
                "dominant_tags": tags.most_common(5),
                "semantics": make_family_semantics(tags),
                "mean_novelty_norm": float(np.mean([row["curve_novelty_norm"] for row in member_rows])),
                "mean_commitment_step": float(np.mean([row["stable_commitment_step"] for row in member_rows])),
                "mean_switch_count": float(np.mean([row["switch_count"] for row in member_rows])),
                "mean_intrinsic_reward_candidate": float(
                    np.mean([row["intrinsic_reward_candidate"] for row in member_rows])
                ),
            }
        )

    family_rows.sort(key=lambda item: (-item["size"], item["family"]))
    return {
        "variant": variant_key,
        "display_name": VARIANTS[variant_key]["display_name"],
        "point_unit": VARIANTS[variant_key]["point_unit"],
        "explained_variance_ratio": variant_payload["explained_variance_ratio"],
        "resample_points": RESAMPLE_POINTS,
        "curve_distance_median": curve_scale,
        "endpoint_distance_median": endpoint_scale,
        "cluster_silhouette": clustering["silhouette"],
        "cluster_k": clustering["k"],
        "majority_family": majority_family,
        "families": family_rows,
        "answers": answer_rows,
        "novelty_median": novelty_median,
        "commitment_median": commitment_median,
        "switch_median": switch_median,
    }


def question_specific_takeaways(qid: str, variant_analysis: dict[str, Any]) -> list[str]:
    answers = variant_analysis["answers"]
    families = variant_analysis["families"]
    by_type = Counter(row["trajectory_type"] for row in answers)
    supported_correct = sum(
        1 for row in answers if row["trajectory_type"] == "supported_explorer" and row["correct"]
    )
    takeaways: list[str] = []

    if qid == "00000":
        if variant_analysis["variant"] == "shared_newline":
            takeaways.append("这一图几乎没有正确解法簇，主簇里同时塞着 `1 / 2 / 497` 三种错误，说明 shared newline 在这里先反映了共同的解题模板，再在末端才分出不同错误。")
        else:
            takeaways.append("shared mean pool 已经把 `497` 的近正确分支、`2` 的双根计数分支、以及大量 `1` 的判别式模板分成了不同家族。")
    elif qid == "00001":
        if variant_analysis["variant"] == "shared_newline":
            takeaways.append("这里确实存在两类清晰曲线家族：一类是 4 到 8 个段、低曲折度、直接用模长性质到 `16`；另一类是 9 到 12 个段、更多折返、把定义和性质分开讲。")
        else:
            takeaways.append("虽然全部答对，但 shared mean pool 仍把“直接模长路线”和“更长、更教学化的路线”分成两簇。")
    elif qid == "00002":
        takeaways.append("这一题缺少实质性的替代解法簇，主要变化是啰嗦程度和列因子的展开方式，因此不适合把 novelty 本身奖励得太高。")
    elif qid == "00003":
        takeaways.append("shared 图把“直接比比例”和“先转 300 人再比较”拆开了，同时还能把 `12th grade / 12th` 这类文本格式错误从正确答案附近单独拎出来。")
    elif qid == "00007":
        takeaways.append("这一题的 shared 图既有正确簇，也有多个错误子类：错分组三元块、最终读序错、以及最后一组三位换算滑点，这些都能落到不同轨迹区域。")
    elif qid == "00012":
        takeaways.append("这里最重要的分界不是对错本身，而是是否真正建立了“每餐喂 1.5 人 / 先缩放到 2/3”这个中间变量。")

    if supported_correct > 0:
        takeaways.append(f"这一组里有 {supported_correct} 条正确的 supported explorer，可以作为最直接的正向 intrinsic reward 候选。")
    if by_type["unstable_outlier"] > 0:
        takeaways.append(f"这一组里有 {by_type['unstable_outlier']} 条 unstable outlier，更像噪声分叉，不应该与真正探索同奖。")
    return takeaways


def build_question_report(qdata: dict[str, Any], variant_analysis: dict[str, Any]) -> str:
    lines: list[str] = []
    qid = qdata["question_id"]
    lines.append(f"# Q{qid} {variant_analysis['display_name']} 分析")
    lines.append("")
    lines.append("## 题目")
    lines.append("")
    lines.append(qdata["question"])
    lines.append("")
    lines.append(f"- 参考答案: `{qdata['reference_answer']}`")
    lines.append(f"- 共享降维图: 只比较同一题同一图里的相对关系，不跨题比较坐标方向。")
    lines.append(f"- 图上每个点代表: {variant_analysis['point_unit']}")
    lines.append("")
    lines.append("## 先给结论")
    lines.append("")
    for takeaway in question_specific_takeaways(qid, variant_analysis):
        lines.append(f"- {takeaway}")
    lines.append("")
    lines.append("## 线条怎么读")
    lines.append("")
    lines.append("- 线条总长度: 表示整段回答过程中 hidden state 在共享 PCA 空间里累计走了多远。长度越大，说明表示状态改动越多，不一定更好，但通常更像在展开、修正或切换子步骤。")
    lines.append("- 相邻两点距离: 表示相邻两个段落块之间的表征跳变。大跳步常对应引入新子问题、换公式、换计数方式，或者在错误答案里发生逻辑滑点。")
    lines.append("- 整体方向: 只在当前 shared 图里有意义。多条线若朝同一区域收敛，往往代表它们在收束到同一种解题模板或同一种结论。")
    lines.append("- 分叉时刻: 如果一条轨迹很晚才稳定到自己的最终家族，说明它前面与别的思路共享了较长前缀，这类轨迹更像“先沿公共模板走，再探索不同分支”。")
    lines.append("")
    lines.append("## 家族划分")
    lines.append("")
    lines.append(
        f"- 自动聚类数: `{variant_analysis['cluster_k']}`，silhouette = `{variant_analysis['cluster_silhouette']:.3f}`。"
    )
    lines.append(
        f"- 主簇是 family `{variant_analysis['majority_family']}`，后面的 family role 用 `majority / supported_alternative / singleton_outlier` 标记。"
    )
    lines.append("")
    for family in variant_analysis["families"]:
        lines.append(
            f"### Family {family['family']} ({family['role']})"
        )
        lines.append("")
        lines.append(f"- 成员: {', '.join(family['members'])}")
        lines.append(f"- 对错分布: 正确 {family['correct_count']}，错误 {family['incorrect_count']}")
        lines.append(f"- 文本语义主标签: {family['semantics']}")
        lines.append(
            f"- 平均 novelty_norm = `{family['mean_novelty_norm']:.2f}`，平均 commitment_step = `{family['mean_commitment_step']:.2f}`，平均 switch_count = `{family['mean_switch_count']:.2f}`"
        )
        lines.append(
            f"- 平均 intrinsic reward 候选值 = `{family['mean_intrinsic_reward_candidate']:.2f}`"
        )
        dominant_tags = ", ".join(f"{tag} x{count}" for tag, count in family["dominant_tags"][:4]) or "无"
        lines.append(f"- 标签计数: {dominant_tags}")
        lines.append("")
    lines.append("## 文本和几何怎样对应")
    lines.append("")
    for note in MANUAL_VARIANT_NOTES.get(qid, {}).get(variant_analysis["variant"], []):
        lines.append(f"- {note}")
    lines.append("")
    lines.append("## 正确和错误在这题里怎么分")
    lines.append("")
    correct_rows = [row for row in variant_analysis["answers"] if row["correct"]]
    wrong_rows = [row for row in variant_analysis["answers"] if not row["correct"]]
    if correct_rows and wrong_rows:
        pure_correct = [
            family for family in variant_analysis["families"] if family["incorrect_count"] == 0 and family["correct_count"] > 0
        ]
        pure_wrong = [
            family for family in variant_analysis["families"] if family["correct_count"] == 0 and family["incorrect_count"] > 0
        ]
        mixed = [
            family for family in variant_analysis["families"] if family["correct_count"] > 0 and family["incorrect_count"] > 0
        ]
        if pure_correct:
            lines.append(
                "- 纯正确家族: " + ", ".join(
                    f"family {family['family']} ({', '.join(family['members'])})" for family in pure_correct
                )
            )
        if pure_wrong:
            lines.append(
                "- 纯错误家族: " + ", ".join(
                    f"family {family['family']} ({', '.join(family['members'])})" for family in pure_wrong
                )
            )
        if mixed:
            lines.append(
                "- 混合家族: " + ", ".join(
                    f"family {family['family']} ({', '.join(family['members'])})" for family in mixed
                )
            )
            lines.append("- 这说明这张 shared 图更多先按“推理模板”分，再在后段才由局部步骤决定对错。")
    elif correct_rows:
        lines.append("- 这一题在当前样本里全部答对，所以这里要分的是“正确答案内部的不同轨迹类型”，而不是对错。")
    else:
        lines.append("- 这一题在当前样本里全部答错，所以这里要分的是“错误内部的不同失败模板”，而不是正确/错误。")
    lines.append("")
    lines.append("## 按回答逐条看")
    lines.append("")
    lines.append("| Answer | 对错 | 预测 | family | 轨迹类型 | novelty_norm | commitment | switches | reward候选 | 文本规律 |")
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in sorted(variant_analysis["answers"], key=lambda item: item["answer_index"]):
        tag_text = " / ".join(row["tags"]) if row["tags"] else "-"
        lines.append(
            f"| {row['answer_label']} | {'T' if row['correct'] else 'F'} | `{row['predicted_answer']}` | {row['family']} ({row['family_role']}) | {row['trajectory_type']} | {row['curve_novelty_norm']:.2f} | {row['stable_commitment_step']:.2f} | {row['switch_count']} | {row['intrinsic_reward_candidate']:.2f} | {tag_text} |"
        )
    lines.append("")
    lines.append("## 这一题里什么算探索")
    lines.append("")
    lines.append("- 真探索: 与主簇共享一段公共前缀，但后面稳定分到另一个被至少两条轨迹支持的家族。量化上看，就是 `family_role = supported_alternative`，`curve_novelty_norm > 1`，`switch_count` 不高。")
    lines.append("- 回来型探索: 最终仍回主簇，但中途明显偏离、后面又收束。量化上看 `reconvergence_ratio` 高，且不是单点噪声。")
    lines.append("- 伪探索: 只有一条线乱飞，`switch_count` 高、family 只有 1 条，文本上也没有形成稳定的新解法模式。这类更像不稳定采样，不建议奖励。")
    lines.append("")
    lines.append("## 这一题可直接落地的 reward 建议")
    lines.append("")
    lines.append("- 正向 `branch_reward = novelty_norm * support_bonus * max(0.25, commitment_step) * stability_bonus`")
    lines.append("- 正向 `return_reward = novelty_norm * reconvergence_ratio * stability_bonus`")
    lines.append("- 负向 `noise_penalty = singleton_outlier * (0.5 + 0.25 * switch_count)`")
    lines.append("- 总分候选 `R = branch_reward + 0.7 * return_reward - 0.5 * noise_penalty`")
    lines.append("- 这题里高分轨迹应优先满足: 有成簇支持、分叉不是一开始就完全分开、后段稳定，不是靠频繁切换拿高 novelty。")
    lines.append("- 注意: 这只是探索 reward，不是任务 reward。像某些错误但新颖的轨迹也可能得分不低，所以训练时应与外部正确性 reward 叠加，而不是单独使用。")
    return "\n".join(lines) + "\n"


def build_cross_report(full_analysis: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Shared 轨迹跨题共性报告")
    lines.append("")
    lines.append("## 核心结论")
    lines.append("")
    lines.append("- 只看 shared 图时，最稳的结构信号不是绝对坐标，而是同一题内部的三件事: 有没有支持性的分叉家族、轨迹何时稳定到最终家族、以及分叉后是否保持稳定。")
    lines.append("- 正确与错误并不总是先被分开。很多题先按“共同解题模板”成簇，再在末段分出正确终点和错误终点。00000 和 00012 都很明显。")
    lines.append("- 真正有价值的探索通常不是孤立离群线，而是 `supported alternative family`。也就是至少两条线共享一段不同于主簇的中后段路径，并对应到一致的文本策略。")
    lines.append("- `shared_newline` 更适合看段落级策略切换和大分叉时刻。`shared_mean_pool` 更适合看连续推理过程中的细粒度偏航、回归和局部滑点。")
    lines.append("")
    lines.append("## 从这 6 题里抽出的规律")
    lines.append("")
    lines.append("- 规律 1: 全部答对也会有多家族。00001 里两类都是正确，但一类是压缩直达模长路线，另一类是展开讲解路线。这说明 reward 不能把“离主簇近”误当成唯一好行为。")
    lines.append("- 规律 2: 文本格式错误会形成独立小族，但几何上靠近正确簇。00003 的 `12th grade / 12th` 就是这种情况。说明 shared 轨迹能分出“推理对、输出头尾错”的亚型。")
    lines.append("- 规律 3: 错误答案经常不是随机，而是稳定错误模板。00007 的错分组、读序错、末组三位换算错都能对应到不同轨迹区域，因此可以单独惩罚这些错误簇。")
    lines.append("- 规律 4: 只有 novelty 没有 support 的轨迹，大多是噪声。00007 的某些 singleton outlier 和 00000 的极端离群线都提示，高 novelty 必须和 family support 一起用。")
    lines.append("- 规律 5: 先共享前缀、后段分叉，是最像“探索”的模式。因为它表示模型先进入公共问题表征，再决定走向不同解法或不同错误。")
    lines.append("")
    lines.append("## 推荐指标")
    lines.append("")
    lines.append("- `curve_novelty`: 到最近两条轨迹的平均曲线距离。衡量这条线是否真的偏离模板。")
    lines.append("- `family_size`: 最终所属家族的大小。用来区分支持性探索和单条噪声。")
    lines.append("- `stable_commitment_step`: 从哪个归一化时间点开始，轨迹后面一直属于最终家族。越晚说明越晚才承诺到最终分支。")
    lines.append("- `switch_count`: 轨迹沿时间最近原型标签的切换次数。高到一定程度通常表示不稳定，而不是有效探索。")
    lines.append("- `reconvergence_ratio`: 相对主簇的最大偏离，最后又收回多少。适合奖励“出去看看再回来”的探索。")
    lines.append("- `unique_cell_ratio`: 轨迹访问到的网格里，有多少是别的线没走过的。适合补充空间覆盖度，但不能单独使用。")
    lines.append("")
    lines.append("## 建议的 intrinsic reward")
    lines.append("")
    lines.append("设")
    lines.append("")
    lines.append("```text")
    lines.append("novelty_norm = curve_novelty / median(curve_novelty in group)")
    lines.append("support_bonus = clip((family_size - 1) / 2, 0, 1)")
    lines.append("stability_bonus = clip(1 - switch_count / 4, 0, 1)")
    lines.append("branch_reward = novelty_norm * support_bonus * max(0.25, stable_commitment_step) * max(0.25, stability_bonus)")
    lines.append("return_reward = novelty_norm * reconvergence_ratio * max(0.25, stability_bonus)")
    lines.append("noise_penalty = 1[singleton_outlier] * (0.5 + 0.25 * switch_count)")
    lines.append("R_intrinsic = branch_reward + 0.7 * return_reward - 0.5 * noise_penalty")
    lines.append("```")
    lines.append("")
    lines.append("解释:")
    lines.append("")
    lines.append("- `branch_reward` 奖励的是“有支持的分叉探索”。")
    lines.append("- `return_reward` 奖励的是“偏离后又收束”的可控探索。")
    lines.append("- `noise_penalty` 防止模型为了拿 novelty 到处乱跳。")
    lines.append("")
    lines.append("## 怎么判定有没有探索")
    lines.append("")
    lines.append("- 有探索: `family_role = supported_alternative`，`curve_novelty_norm >= 1.05`，`switch_count <= 2`，并且文本上能看到稳定的新解法或新表述模式。")
    lines.append("- 弱探索: `family_role = majority`，但 `reconvergence_ratio >= 0.35`，说明中途明显偏航后又回到主簇。")
    lines.append("- 无探索: `curve_novelty_norm <= 0.95` 且 `stable_commitment_step <= 0.35`。这种通常是很早就锁死模板。")
    lines.append("- 噪声型伪探索: `family_role = singleton_outlier` 且 `switch_count >= 2`。这类不要鼓励。")
    lines.append("")
    lines.append("## 用在 GRPO 时的建议")
    lines.append("")
    lines.append("- reward 只在同题同组内归一化，不跨题共享绝对阈值。因为 PCA 尺度和坐标方向只在当前 shared 图里有意义。")
    lines.append("- 先把 `novelty` 和 `support` 绑定，再考虑正确性，否则模型会学会制造离群噪声。")
    lines.append("- 可以先做两阶段: 第一阶段只奖励 `supported exploration`；第二阶段再和外部任务 reward 叠加，优先保留既新又对的家族。")
    lines.append("- 如果后面只能拿到坐标、拿不到文本，也仍然能实现上面的 reward。文本在当前阶段主要用于解释哪些几何家族真对应到了新解法。")
    return "\n".join(lines) + "\n"


def load_question_data(qid: str) -> dict[str, Any]:
    base = SOURCE_ROOTS[qid] / "questions" / f"question_{qid}"
    question_record = json.loads((base / "question_record.json").read_text())
    answer_index = json.loads((base / "answer_text_index.json").read_text())
    answers = []
    for item in answer_index["answers"]:
        text_path = Path(item["trimmed_response_text_file"])
        answers.append(
            {
                "answer_index": int(item["answer_index"]),
                "correct": bool(item["correct"]),
                "predicted_answer": item["predicted_answer"],
                "trimmed_response_text": text_path.read_text(),
            }
        )
    variants = {}
    for variant_key, cfg in VARIANTS.items():
        variants[variant_key] = json.loads((base / cfg["json_rel"]).read_text())
    return {
        "question_id": qid,
        "source_root": str(base),
        "question": question_record["question"],
        "reference_answer": question_record["reference_answer"],
        "answers": answers,
        "variants": variants,
    }


def main() -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "shared_mean_pool").mkdir(exist_ok=True)
    (REPORT_ROOT / "shared_newline").mkdir(exist_ok=True)
    full_analysis: dict[str, Any] = {"questions": {}}
    for qid in QUESTION_IDS:
        qdata = load_question_data(qid)
        full_analysis["questions"][qid] = {
            "question": qdata["question"],
            "reference_answer": qdata["reference_answer"],
            "variants": {},
        }
        for variant_key, payload in qdata["variants"].items():
            variant_analysis = compute_variant_analysis(qid, qdata, variant_key, payload)
            full_analysis["questions"][qid]["variants"][variant_key] = variant_analysis
            report = build_question_report(qdata, variant_analysis)
            out_path = REPORT_ROOT / variant_key / f"question_{qid}_analysis.md"
            out_path.write_text(report)
    cross_report = build_cross_report(full_analysis)
    (REPORT_ROOT / "cross_question_summary.md").write_text(cross_report)
    (SELECTED_ROOT / "shared_analysis_v2.json").write_text(
        json.dumps(full_analysis, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
