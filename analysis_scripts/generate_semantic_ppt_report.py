from __future__ import annotations

import html
import math
import os
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from gsm8k_analysis.analysis import (
    build_newline_spans,
    hidden_state_anisotropy,
    hidden_state_effective_rank,
    hidden_state_entropy,
    hidden_state_intrinsic_dimension,
    mean_pool_sequence,
    mean_pool_sequence_by_spans,
)


BASE = REPO_ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260403_085837"
QUESTIONS_DIR = BASE / "questions"
REPORT_DIR = BASE / "semantic_ppt_report"
PLOTS_DIR = REPORT_DIR / "plots"
PAGES_DIR = REPORT_DIR / "questions"


SEMANTIC_LABELS = {
    "question_00000": [
        "direct_combination_formula",
        "direct_combination_formula",
        "symmetry_to_choose_3",
        "direct_combination_formula",
        "direct_combination_formula",
        "symmetry_to_choose_3",
        "symmetry_to_choose_3",
        "symmetry_to_choose_3",
    ],
    "question_00001": ["polar_axis_formula"] * 8,
    "question_00002": ["quadratic_discriminant_route"] * 8,
    "question_00003": [
        "wrong_grouping_with_trailing_zero",
        "correct_left_padding",
        "wrong_grouping_with_trailing_zero",
        "correct_left_padding",
        "group_from_left_without_padding",
        "correct_left_padding",
        "correct_left_padding",
        "group_from_left_without_padding",
    ],
    "question_00004": ["inclusion_exclusion_boxes"] * 8,
    "question_00005": [
        "compare_percent_or_ratio_directly",
        "convert_percent_to_counts",
        "convert_percent_to_counts",
        "compare_percent_or_ratio_directly",
        "convert_percent_to_counts",
        "compare_percent_or_ratio_directly",
        "compare_percent_or_ratio_directly",
        "compare_percent_or_ratio_directly",
    ],
    "question_00006": ["sum_proper_divisors_twice"] * 8,
    "question_00007": [
        "express_as_n_minus_1_n_n_plus_1_then_check_palindrome",
        "express_as_n_minus_1_n_n_plus_1_then_check_palindrome",
        "express_as_n_minus_1_n_n_plus_1_then_check_palindrome",
        "express_as_n_n_plus_1_n_plus_2_then_check_palindrome",
        "list_palindromes_then_fit_three_consecutive",
        "express_as_n_n_plus_1_n_plus_2_then_check_palindrome",
        "list_palindromes_then_fit_three_consecutive",
        "express_as_n_minus_1_n_n_plus_1_then_check_palindrome",
    ],
    "question_00008": [
        "symbolic_setup_but_unit_confusion",
        "invert_meal_rate_relation",
        "unit_rate_people_per_meal",
        "scale_12_meals_by_12_over_18",
        "starts_scaling_but_stops_at_12",
        "scale_12_meals_by_12_over_18",
        "starts_scaling_but_stops_at_12",
        "unit_rate_people_per_meal",
    ],
    "question_00009": [
        "merge_to_2_6_7",
        "keep_1_3_4_7",
        "keep_2_3_4_7",
        "merge_to_2_6_7",
        "keep_2_3_4_7",
        "keep_1_3_4_7",
        "double_count_factor_groups",
        "collapse_to_6_and_7_only",
    ],
    "question_00010": [
        "three_party_blocks_then_permute_inside",
        "wrong_internal_permutation_as_5_fact_cubed",
        "three_party_blocks_then_permute_inside",
        "three_party_blocks_then_permute_inside",
        "three_party_blocks_then_permute_inside",
        "three_party_blocks_then_permute_inside",
        "three_party_blocks_then_permute_inside",
        "three_party_blocks_then_permute_inside",
    ],
    "question_00011": ["magnitude_then_power_rule"] * 8,
}


FAMILY_INFO = {
    "direct_combination_formula": {
        "name": "直接套组合公式并约分",
        "difference": "先写 C(n,k)=n!/[k!(n-k)!]，再直接约掉 28!，一路化到 31×30×29/6。",
    },
    "symmetry_to_choose_3": {
        "name": "先用对称性改写成 C(31,3)",
        "difference": "先说 C(31,28)=C(31,3)，再算较小的组合数；语义上是先降阶再计算。",
    },
    "polar_axis_formula": {
        "name": "极坐标公式 + 位于 y 轴",
        "difference": "都先算 r，再根据点在正 y 轴上给出 theta=pi/2；差异主要是公式展开多少。",
    },
    "quadratic_discriminant_route": {
        "name": "化二次方程后看判别式",
        "difference": "都把对数条件化成 x+2 与 k 的关系，再用“重根/唯一解”去讨论；差异主要在域条件写得多不多。",
    },
    "wrong_grouping_with_trailing_zero": {
        "name": "按右起三位分组，但写成尾部零组",
        "difference": "表面上提到左补零和三位分组，但最终把 010 100 1110 之类的结构写错，尾部多出 0。",
    },
    "correct_left_padding": {
        "name": "正确左补零后按三位转八进制",
        "difference": "从右往左三位一组，左边补零，再逐组转八进制，是文本上最标准的过程。",
    },
    "group_from_left_without_padding": {
        "name": "从左往右直接分组",
        "difference": "没有严格按八进制转换规则左补零，而是从左边直接切三位，得到 5236 一类答案。",
    },
    "inclusion_exclusion_boxes": {
        "name": "容斥原理：总数减并集",
        "difference": "都先算有笔或有钢笔的盒子数 5+4-2，再从 10 里扣掉；差异只在集合记号和解释长度。",
    },
    "compare_percent_or_ratio_directly": {
        "name": "直接比较比例/135%",
        "difference": "围绕男生百分比是否接近女生的 135% 直接比较，可能不先换算为具体人数。",
    },
    "convert_percent_to_counts": {
        "name": "先把百分比换成 300 人中的人数",
        "difference": "先求男女各有多少 bus riders，再比较 male 是否接近 1.35×female。",
    },
    "sum_proper_divisors_twice": {
        "name": "连续两次求真因子和",
        "difference": "先列 284 的真因子得到 220，再列 220 的真因子；差异主要是列因子的细致程度。",
    },
    "express_as_n_minus_1_n_n_plus_1_then_check_palindrome": {
        "name": "设成 n-1,n,n+1，再找 3n 为回文",
        "difference": "先把三数和化成 3n，再找小于 220 的三位回文且能被 3 整除。",
    },
    "express_as_n_n_plus_1_n_plus_2_then_check_palindrome": {
        "name": "设成 n,n+1,n+2 的同构写法",
        "difference": "和上一 family 数学上等价，但文本上先设 n,n+1,n+2，再由和为 3n+3 反推。",
    },
    "list_palindromes_then_fit_three_consecutive": {
        "name": "先列回文，再检查能否拆成三连数",
        "difference": "枚举回文候选在前，代入三连数结构在后，搜索顺序和前两类不同。",
    },
    "symbolic_setup_but_unit_confusion": {
        "name": "设变量关系，但单位/量纲混乱",
        "difference": "有公式、有设元，但把“餐数”“能供人数”“总食物量”混在一起，最后落到 6。",
    },
    "invert_meal_rate_relation": {
        "name": "把餐数和供餐率反着用",
        "difference": "意识到 12 餐对应 18 人，但把每餐供多少人和需要多少餐之间的比例反向使用，最后得 18。",
    },
    "unit_rate_people_per_meal": {
        "name": "先求每餐能供多少人",
        "difference": "先算 18/12=1.5 人/餐，再算 12 人需要 12/1.5=8 餐，是最直接的单位率过程。",
    },
    "scale_12_meals_by_12_over_18": {
        "name": "按 12/18 比例缩放 12 餐",
        "difference": "不先算单位率，而是直接把 12 餐按需求缩成 12×12/18=8。",
    },
    "starts_scaling_but_stops_at_12": {
        "name": "知道要缩放，但在 12 停住",
        "difference": "写出了按 12/18 缩放的思路，但没有真正算到 8，文本上是“半探索半停住”的 family。",
    },
    "merge_to_2_6_7": {
        "name": "把 84 合成 2,6,7",
        "difference": "通过 84=2×6×7 去压低和，强调把因子合并成较少块。",
    },
    "keep_1_3_4_7": {
        "name": "保留 1,3,4,7",
        "difference": "保留 1，并把因子整理成 1,3,4,7 这种 distinct set。",
    },
    "keep_2_3_4_7": {
        "name": "保留 2,3,4,7",
        "difference": "不把 2 和 3 合并成 6，而是保留 2,3,4,7 四个数单独出现。",
    },
    "double_count_factor_groups": {
        "name": "因子组合重复计数",
        "difference": "文本上在“如何分配素因子”阶段出现重叠或重复，最后和偏大到 18。",
    },
    "collapse_to_6_and_7_only": {
        "name": "过度塌缩成 6 和 7",
        "difference": "想压缩因子数，但把 84 过度简化成 6 和 7 一类，不满足题目 distinct set 的完整性。",
    },
    "three_party_blocks_then_permute_inside": {
        "name": "三党看成 3 个块，再乘块内排列",
        "difference": "先排 3 个党派块的圆排列，再乘 5! 和 5!；这是正确的主体 family。",
    },
    "wrong_internal_permutation_as_5_fact_cubed": {
        "name": "块思路正确，但块内多乘一个 5!",
        "difference": "也先分块，但把内部排列误写成 (5!)^3，导致放大一个 5!。",
    },
    "magnitude_then_power_rule": {
        "name": "先取模长，再用 |z^n|=|z|^n",
        "difference": "都先求 |1-i|=sqrt(2)，再用幂次模长规则得到 16；差别只是中间公式写得多不多。",
    },
}


QUESTION_SHORT_NOTES = {
    "question_00000": "这题核心是“直接公式”与“先对称性降到 C(31,3)”两类文本过程；终值相同，但解释路径不同。",
    "question_00001": "只有一个语义 family，真正的变化主要是公式解释多少、r 与 theta 先后顺序如何。",
    "question_00002": "也是单 family；差异不在思路骨架，而在域条件、判别式和 case 说明是否充分。",
    "question_00003": "这题 family 区分最清楚，因为“补零位置 / 分组方向”本身就是不同推理动作。",
    "question_00004": "容斥结构很稳定，文本变化主要是定义集合更细还是直接写算式。",
    "question_00005": "这题的 family 主要是“直接比比例”和“先换成人数再比”；同一答案内也有展开程度差异。",
    "question_00006": "基本只有一个骨架：列真因子再求和；区别是列因子和中间式的细碎程度。",
    "question_00007": "宏观上都利用“和是三位回文且应是 3 的倍数”，但枚举顺序和设元方式不同。",
    "question_00008": "这是 family 最丰富的一题，既有正确路线分叉，也有单位率/比例缩放/反比误用等明显语义差异。",
    "question_00009": "这题主要看 84 的因子怎么分组：是合成 6、保留 1、还是把 2,3,4,7 都留开。",
    "question_00010": "几乎都用“党派块”方法，只有一条 rollout 在块内排列时多乘一个 5!。",
    "question_00011": "单 family，差异主要是模长公式展开得更长还是更短。",
}


QUESTION_IDEA = {
    "question_00000": "组合数",
    "question_00001": "极坐标",
    "question_00002": "对数方程/判别式",
    "question_00003": "二进制转八进制",
    "question_00004": "容斥",
    "question_00005": "表格比例",
    "question_00006": "amicable numbers",
    "question_00007": "三连数+回文",
    "question_00008": "单位率/比例缩放",
    "question_00009": "因子分组",
    "question_00010": "圆排列+分块",
    "question_00011": "复数模长",
}


ANSWER_COLORS = {
    0: "#1f77b4",
    1: "#ff7f0e",
    2: "#2ca02c",
    3: "#d62728",
    4: "#9467bd",
    5: "#8c564b",
    6: "#bcbd22",
    7: "#17becf",
}


FAMILY_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
]


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((1.0 - F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=-1)).item())


def load_tensor(path: str | Path) -> torch.Tensor:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def clean_reasoning_text(text: str) -> str:
    return text.replace("\\n\\n", "\n\n").replace("\\n", "\n").strip()


def split_reasoning_steps(text: str) -> list[str]:
    clean = clean_reasoning_text(text)
    return [step.strip() for step in clean.split("\n\n") if step.strip()]


def html_escape(text: str) -> str:
    return html.escape(text, quote=True)


def mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def pick_progress_vec(seq: torch.Tensor, frac: float) -> torch.Tensor:
    if seq.size(0) == 1:
        return seq[0].float()
    pos = frac * float(seq.size(0) - 1)
    i0 = int(math.floor(pos))
    i1 = int(math.ceil(pos))
    if i0 == i1:
        return seq[i0].float()
    weight = pos - i0
    return ((1.0 - weight) * seq[i0] + weight * seq[i1]).float()


def ensure_dirs() -> None:
    for path in [REPORT_DIR, PLOTS_DIR, PAGES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def short_family_name(family_id: str) -> str:
    return FAMILY_INFO[family_id]["name"]


def family_color_map(family_ids: list[str]) -> dict[str, str]:
    unique = []
    for family_id in family_ids:
        if family_id not in unique:
            unique.append(family_id)
    return {family_id: FAMILY_COLORS[idx % len(FAMILY_COLORS)] for idx, family_id in enumerate(unique)}


def family_code_map(family_ids: list[str]) -> dict[str, str]:
    unique = []
    for family_id in family_ids:
        if family_id not in unique:
            unique.append(family_id)
    return {family_id: f"F{idx + 1}" for idx, family_id in enumerate(unique)}


def representative_text_preview(steps: list[str]) -> str:
    preview = " / ".join(step.replace("\n", " ") for step in steps[:2])
    return preview if len(preview) <= 220 else preview[:217] + "..."


def compute_answer_step_metrics(
    seq: torch.Tensor,
    steps: list[str],
    peer_seqs: list[torch.Tensor],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    path_sum = 0.0
    step_count = max(1, int(seq.size(0)))
    for step_idx in range(step_count):
        prefix = seq[: step_idx + 1]
        progress = 1.0 if step_count == 1 else float(step_idx) / float(step_count - 1)
        if step_idx > 0:
            path_sum += cosine_distance(seq[step_idx].float(), seq[step_idx - 1].float())

        other_distances = []
        for other_seq in peer_seqs:
            matched = pick_progress_vec(other_seq, progress)
            other_distances.append(cosine_distance(seq[step_idx].float(), matched))

        rows.append(
            {
                "step": step_idx + 1,
                "progress": progress,
                "step_text": steps[step_idx] if step_idx < len(steps) else "",
                "prefix_entropy": hidden_state_entropy(prefix),
                "prefix_erank": hidden_state_effective_rank(prefix),
                "prefix_anisotropy": hidden_state_anisotropy(prefix),
                "prefix_id": hidden_state_intrinsic_dimension(prefix),
                "prefix_cosdissum": path_sum,
                "progress_endpointcos": mean_or_zero(other_distances),
            }
        )
    return rows


def compute_pairwise_newline_matrices(answers: list[dict]) -> tuple[list[list[float]], list[list[float]]]:
    progress_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    n = len(answers)
    traj_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    endpoint_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        seq_i = answers[i]["newline_seq"]
        for j in range(n):
            if i == j:
                continue
            seq_j = answers[j]["newline_seq"]
            dvals = []
            for frac in progress_fracs:
                dvals.append(cosine_distance(pick_progress_vec(seq_i, frac), pick_progress_vec(seq_j, frac)))
            traj_matrix[i][j] = mean_or_zero(dvals)
            endpoint_matrix[i][j] = cosine_distance(seq_i[-1].float(), seq_j[-1].float())
    return traj_matrix, endpoint_matrix


def gap_by_family(matrix: list[list[float]], family_ids: list[str]) -> tuple[float, float, float]:
    within = []
    between = []
    for i, j in combinations(range(len(family_ids)), 2):
        if family_ids[i] == family_ids[j]:
            within.append(matrix[i][j])
        else:
            between.append(matrix[i][j])
    within_mean = mean_or_zero(within)
    between_mean = mean_or_zero(between)
    gap = between_mean - within_mean if within and between else 0.0
    return within_mean, between_mean, gap


def original_trajectory_plot_path(qid: str, dataset_index: int) -> Path:
    return BASE / "trajectory_plots" / f"{qid}_dataset_{dataset_index:05d}_question_shared_newline_mean_pool_before_pca_traj_08.png"


def compute_question_payload(qid: str) -> dict:
    record = json.loads((QUESTIONS_DIR / qid / "question_record.json").read_text())
    answers = []

    for answer in sorted(record["answers"], key=lambda item: int(item["answer_index"])):
        answer_index = int(answer["answer_index"])
        family_id = SEMANTIC_LABELS[qid][answer_index]
        text = clean_reasoning_text(answer["trimmed_response_text"])
        steps = split_reasoning_steps(text)
        hidden_states = load_tensor(answer["hidden_state_artifacts"]["response_hidden_state_file"]).to(torch.float32)
        newline_spans = build_newline_spans(answer["response_token_text_pieces"])
        newline_seq, _ = mean_pool_sequence_by_spans(hidden_states, newline_spans)

        mean_pool_size = int(answer["hidden_state_metrics"]["mean_pool"]["segment_size"])
        fixed_mean_pool_seq, _ = mean_pool_sequence(hidden_states, mean_pool_size)
        official_endpoint = fixed_mean_pool_seq[-1].float() if fixed_mean_pool_seq.size(0) > 0 else None

        formula_step_count = sum(
            1
            for step in steps
            if ("=" in step) or ("\\[" in step) or ("\\begin" in step) or ("\\frac" in step)
        )

        answers.append(
            {
                "answer_index": answer_index,
                "family_id": family_id,
                "family_name": short_family_name(family_id),
                "family_difference": FAMILY_INFO[family_id]["difference"],
                "predicted_answer": str(answer["predicted_answer"]),
                "correct": bool(answer["correct"]),
                "response_text": text,
                "steps": steps,
                "response_tokens": int(answer["sequence_lengths"]["response_tokens"]),
                "formula_step_count": formula_step_count,
                "formula_step_ratio": (formula_step_count / len(steps)) if steps else 0.0,
                "newline_seq": newline_seq,
                "newline_step_count": int(newline_seq.size(0)),
                "official_raw_entropy": float(answer["hidden_state_metrics"]["raw"]["entropy"]),
                "official_raw_erank": float(answer["hidden_state_metrics"]["raw"]["effective_rank"]),
                "official_raw_anisotropy": float(answer["hidden_state_metrics"]["raw"]["anisotropy"]),
                "official_raw_id": float(answer["hidden_state_metrics"]["raw"]["intrinsic_dimension"]),
                "official_mean_entropy": float(answer["hidden_state_metrics"]["mean_pool"]["entropy"]),
                "official_mean_erank": float(answer["hidden_state_metrics"]["mean_pool"]["effective_rank"]),
                "official_mean_anisotropy": float(answer["hidden_state_metrics"]["mean_pool"]["anisotropy"]),
                "official_mean_id": float(answer["hidden_state_metrics"]["mean_pool"]["intrinsic_dimension"]),
                "official_mean_cosdissum": float(answer["hidden_state_metrics"]["mean_pool"]["consecutive_cosine_distance_sum"]),
                "official_endpointcos": float(answer["hidden_state_metrics"]["mean_pool"]["endpoint_mean_cosine_distance_to_other_answers"]),
                "official_mean_pool_points": int(answer["hidden_state_metrics"]["mean_pool"]["point_count"]),
                "official_endpoint_vector": official_endpoint,
            }
        )

    family_ids = [answer["family_id"] for answer in answers]
    traj_matrix, newline_endpoint_matrix = compute_pairwise_newline_matrices(answers)
    newline_traj_within, newline_traj_between, newline_traj_gap = gap_by_family(traj_matrix, family_ids)
    newline_endpoint_within, newline_endpoint_between, newline_endpoint_gap = gap_by_family(newline_endpoint_matrix, family_ids)

    official_endpoint_matrix = [[0.0 for _ in answers] for _ in answers]
    for i, answer_i in enumerate(answers):
        endpoint_i = answer_i["official_endpoint_vector"]
        for j, answer_j in enumerate(answers):
            if i == j:
                continue
            endpoint_j = answer_j["official_endpoint_vector"]
            if endpoint_i is not None and endpoint_j is not None:
                official_endpoint_matrix[i][j] = cosine_distance(endpoint_i, endpoint_j)

    official_endpoint_within, official_endpoint_between, official_endpoint_gap = gap_by_family(official_endpoint_matrix, family_ids)

    for idx, answer in enumerate(answers):
        peer_seqs = [other["newline_seq"] for j, other in enumerate(answers) if j != idx]
        step_rows = compute_answer_step_metrics(answer["newline_seq"], answer["steps"], peer_seqs)
        answer["step_rows"] = step_rows
        answer["newline_final_entropy"] = float(step_rows[-1]["prefix_entropy"]) if step_rows else 0.0
        answer["newline_final_erank"] = float(step_rows[-1]["prefix_erank"]) if step_rows else 0.0
        answer["newline_final_anisotropy"] = float(step_rows[-1]["prefix_anisotropy"]) if step_rows else 0.0
        answer["newline_final_id"] = float(step_rows[-1]["prefix_id"]) if step_rows else 0.0
        answer["newline_path_sum"] = float(step_rows[-1]["prefix_cosdissum"]) if step_rows else 0.0
        answer["newline_endpointcos"] = float(step_rows[-1]["progress_endpointcos"]) if step_rows else 0.0
        answer["prefix_erank_range"] = (
            max(float(row["prefix_erank"]) for row in step_rows) - min(float(row["prefix_erank"]) for row in step_rows)
            if step_rows
            else 0.0
        )
        answer["prefix_entropy_range"] = (
            max(float(row["prefix_entropy"]) for row in step_rows) - min(float(row["prefix_entropy"]) for row in step_rows)
            if step_rows
            else 0.0
        )
        answer["prefix_anisotropy_range"] = (
            max(float(row["prefix_anisotropy"]) for row in step_rows) - min(float(row["prefix_anisotropy"]) for row in step_rows)
            if step_rows
            else 0.0
        )
        answer["prefix_id_range"] = (
            max(float(row["prefix_id"]) for row in step_rows) - min(float(row["prefix_id"]) for row in step_rows)
            if step_rows
            else 0.0
        )

    family_members: dict[str, list[int]] = defaultdict(list)
    family_rows = []
    for answer in answers:
        family_members[answer["family_id"]].append(answer["answer_index"])
    for family_id, members in family_members.items():
        rep_answer = answers[members[0]]
        family_rows.append(
            {
                "family_id": family_id,
                "family_code": "",
                "family_name": short_family_name(family_id),
                "members": members,
                "difference": FAMILY_INFO[family_id]["difference"],
                "rep_answer": members[0],
                "rep_text": representative_text_preview(rep_answer["steps"]),
            }
        )

    family_stats = []
    for family_id, members in family_members.items():
        subset = [answers[idx] for idx in members]
        family_stats.append(
            {
                "family_id": family_id,
                "family_code": "",
                "family_name": short_family_name(family_id),
                "members": members,
                "correct_count": sum(1 for answer in subset if answer["correct"]),
                "mean_step_count": mean_or_zero([float(answer["newline_step_count"]) for answer in subset]),
                "mean_formula_steps": mean_or_zero([float(answer["formula_step_count"]) for answer in subset]),
                "mean_formula_ratio": mean_or_zero([float(answer["formula_step_ratio"]) for answer in subset]),
                "mean_official_erank": mean_or_zero([float(answer["official_mean_erank"]) for answer in subset]),
                "mean_official_entropy": mean_or_zero([float(answer["official_mean_entropy"]) for answer in subset]),
                "mean_official_anisotropy": mean_or_zero([float(answer["official_mean_anisotropy"]) for answer in subset]),
                "mean_official_id": mean_or_zero([float(answer["official_mean_id"]) for answer in subset]),
                "mean_official_cosdissum": mean_or_zero([float(answer["official_mean_cosdissum"]) for answer in subset]),
                "mean_official_endpointcos": mean_or_zero([float(answer["official_endpointcos"]) for answer in subset]),
                "mean_newline_erank": mean_or_zero([float(answer["newline_final_erank"]) for answer in subset]),
                "mean_newline_entropy": mean_or_zero([float(answer["newline_final_entropy"]) for answer in subset]),
                "mean_newline_anisotropy": mean_or_zero([float(answer["newline_final_anisotropy"]) for answer in subset]),
                "mean_newline_id": mean_or_zero([float(answer["newline_final_id"]) for answer in subset]),
                "mean_newline_path_sum": mean_or_zero([float(answer["newline_path_sum"]) for answer in subset]),
                "mean_newline_endpointcos": mean_or_zero([float(answer["newline_endpointcos"]) for answer in subset]),
                "mean_prefix_erank_range": mean_or_zero([float(answer["prefix_erank_range"]) for answer in subset]),
                "mean_prefix_entropy_range": mean_or_zero([float(answer["prefix_entropy_range"]) for answer in subset]),
                "mean_prefix_anisotropy_range": mean_or_zero([float(answer["prefix_anisotropy_range"]) for answer in subset]),
                "mean_prefix_id_range": mean_or_zero([float(answer["prefix_id_range"]) for answer in subset]),
            }
        )

    return {
        "qid": qid,
        "question_index": int(record["question_index"]),
        "dataset_index": int(record["dataset_index"]),
        "question": record["question"],
        "reference_answer": str(record["reference_answer"]),
        "answers": answers,
        "family_rows": family_rows,
        "family_stats": family_stats,
        "newline_traj_matrix": traj_matrix,
        "newline_endpoint_matrix": newline_endpoint_matrix,
        "official_endpoint_matrix": official_endpoint_matrix,
        "newline_traj_within": newline_traj_within,
        "newline_traj_between": newline_traj_between,
        "newline_traj_gap": newline_traj_gap,
        "newline_endpoint_within": newline_endpoint_within,
        "newline_endpoint_between": newline_endpoint_between,
        "newline_endpoint_gap": newline_endpoint_gap,
        "official_endpoint_within": official_endpoint_within,
        "official_endpoint_between": official_endpoint_between,
        "official_endpoint_gap": official_endpoint_gap,
        "original_trajectory_plot": original_trajectory_plot_path(qid, int(record["dataset_index"])),
        "note": QUESTION_SHORT_NOTES[qid],
    }


def save_metric_progress_grid(payload: dict) -> Path:
    family_codes = family_code_map([answer["family_id"] for answer in payload["answers"]])
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)
    metric_keys = [
        ("prefix_erank", "ER(prefix,newline)"),
        ("prefix_entropy", "Entropy(prefix,newline)"),
        ("prefix_anisotropy", "Anisotropy(prefix,newline)"),
        ("prefix_id", "ID(prefix,newline)"),
        ("prefix_cosdissum", "CosDistSum(prefix,newline)"),
        ("progress_endpointcos", "EndpointCos(progress,newline)"),
    ]

    for ax, (metric_key, title) in zip(axes.flat, metric_keys):
        for answer in payload["answers"]:
            xs = [float(row["progress"]) for row in answer["step_rows"]]
            ys = [float(row[metric_key]) for row in answer["step_rows"]]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=1.8,
                markersize=3,
                color=ANSWER_COLORS[answer["answer_index"]],
                label=f"A{answer['answer_index']} [{family_codes[answer['family_id']]}]",
            )
        ax.set_title(title)
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_metric_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_official_metric_bar_grid(payload: dict) -> Path:
    families = [answer["family_id"] for answer in payload["answers"]]
    color_map = family_color_map(families)
    family_codes = family_code_map(families)
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
    metric_keys = [
        ("official_mean_erank", "MeanPoolERank"),
        ("official_mean_entropy", "MeanPoolEntropy"),
        ("official_mean_anisotropy", "MeanPoolAnisotropy"),
        ("official_mean_id", "MeanPoolID"),
        ("official_mean_cosdissum", "MeanPoolCosDistSum"),
        ("official_endpointcos", "EndpointMeanCosDist"),
    ]
    labels = [f"A{answer['answer_index']}" for answer in payload["answers"]]
    xs = np.arange(len(labels))
    for ax, (metric_key, title) in zip(axes.flat, metric_keys):
        ys = [float(answer[metric_key]) for answer in payload["answers"]]
        colors = [color_map[answer["family_id"]] for answer in payload["answers"]]
        ax.bar(xs, ys, color=colors)
        ax.set_xticks(xs, labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for idx, y in enumerate(ys):
            ax.text(idx, y, f"{y:.2f}", ha="center", va="bottom", fontsize=8)

    unique_families = []
    for family_id in families:
        if family_id not in unique_families:
            unique_families.append(family_id)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color_map[family_id]) for family_id in unique_families]
    legend_labels = [family_codes[family_id] for family_id in unique_families]
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_official_metric_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_heatmap(matrix: list[list[float]], payload: dict, suffix: str, title: str, family_names: bool = True) -> Path:
    arr = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(arr, cmap="viridis")
    family_codes = family_code_map([answer["family_id"] for answer in payload["answers"]])
    if family_names:
        labels = [f"A{answer['answer_index']}\n{family_codes[answer['family_id']]}" for answer in payload["answers"]]
    else:
        labels = [f"A{answer['answer_index']}" for answer in payload["answers"]]
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_title(title)
    vmax = float(arr.max()) if arr.size else 1.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > vmax * 0.55 else "black"
            ax.text(j, i, f"{arr[i, j]:.3f}", ha="center", va="center", color=color, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    out = PLOTS_DIR / f"{payload['qid']}_{suffix}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_question_gap_bars(question_payloads: list[dict]) -> tuple[Path, Path]:
    labels = [payload["qid"] for payload in question_payloads]
    traj_values = [payload["newline_traj_gap"] for payload in question_payloads]
    endpoint_values = [payload["official_endpoint_gap"] for payload in question_payloads]
    xs = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(xs, traj_values, color="#2f6db3")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Semantic Family Gap By Question (newline trajectory)")
    ax.set_ylabel("between-family minus within-family")
    ax.set_xticks(xs, labels, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.25)
    traj_out = PLOTS_DIR / "question_semantic_traj_gap_bar.png"
    fig.savefig(traj_out, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(xs, endpoint_values, color="#E45756")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Semantic Family Gap By Question (official EndpointMeanCosDist)")
    ax.set_ylabel("between-family minus within-family")
    ax.set_xticks(xs, labels, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.25)
    endpoint_out = PLOTS_DIR / "question_semantic_endpoint_gap_bar.png"
    fig.savefig(endpoint_out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return traj_out, endpoint_out


def save_global_correlation_heatmap(question_payloads: list[dict]) -> tuple[Path, list[list[str]]]:
    all_answers = [answer for payload in question_payloads for answer in payload["answers"]]
    metrics = {
        "newline_final_erank": [float(answer["newline_final_erank"]) for answer in all_answers],
        "prefix_erank_range": [float(answer["prefix_erank_range"]) for answer in all_answers],
        "newline_final_entropy": [float(answer["newline_final_entropy"]) for answer in all_answers],
        "prefix_entropy_range": [float(answer["prefix_entropy_range"]) for answer in all_answers],
        "newline_final_anisotropy": [float(answer["newline_final_anisotropy"]) for answer in all_answers],
        "official_mean_erank": [float(answer["official_mean_erank"]) for answer in all_answers],
        "official_mean_entropy": [float(answer["official_mean_entropy"]) for answer in all_answers],
        "official_mean_anisotropy": [float(answer["official_mean_anisotropy"]) for answer in all_answers],
        "official_mean_cosdissum": [float(answer["official_mean_cosdissum"]) for answer in all_answers],
        "official_endpointcos": [float(answer["official_endpointcos"]) for answer in all_answers],
        "newline_path_sum": [float(answer["newline_path_sum"]) for answer in all_answers],
    }
    targets = {
        "step_count": [float(answer["newline_step_count"]) for answer in all_answers],
        "formula_step_count": [float(answer["formula_step_count"]) for answer in all_answers],
        "formula_step_ratio": [float(answer["formula_step_ratio"]) for answer in all_answers],
    }

    rows = []
    heatmap = []
    metric_order = list(metrics.keys())
    target_order = list(targets.keys())
    for target_name in target_order:
        row_values = []
        row_text = [target_name]
        for metric_name in metric_order:
            corr = pearson_corr(targets[target_name], metrics[metric_name])
            row_values.append(corr)
            row_text.append(f"{corr:.3f}")
        rows.append(row_text)
        heatmap.append(row_values)

    arr = np.asarray(heatmap, dtype=float)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    im = ax.imshow(arr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(metric_order)), metric_order, rotation=35, ha="right")
    ax.set_yticks(range(len(target_order)), target_order)
    ax.set_title("Global Correlation With Text-Expansion Proxies")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:.3f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    out = PLOTS_DIR / "global_correlation_heatmap.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)

    table_rows = []
    for row in rows:
        table_rows.append(row)
    return out, [["Target", *metric_order], *table_rows]


def render_html_table(headers: list[str], rows: list[list[str]], table_class: str = "data-table") -> str:
    thead = "".join(f"<th>{html_escape(header)}</th>" for header in headers)
    body_rows = []
    for row in rows:
        tds = "".join(f"<td>{cell}</td>" for cell in row)
        body_rows.append(f"<tr>{tds}</tr>")
    return f'<table class="{table_class}"><thead><tr>{thead}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>'


def relpath(target: Path, start: Path) -> str:
    return os.path.relpath(str(target), str(start.parent))


def question_strength_text(value: float) -> str:
    if value >= 0.02:
        return "强"
    if value >= 0.008:
        return "中"
    return "弱"


def question_conclusions(payload: dict) -> list[str]:
    conclusions = []
    family_count = len(payload["family_rows"])
    conclusions.append(
        f"这题按文本语义可分成 {family_count} 个 family；newline semantic traj_gap={payload['newline_traj_gap']:.4f}，属于{question_strength_text(payload['newline_traj_gap'])} family 分离。"
    )
    strongest_path = max(payload["family_stats"], key=lambda item: item["mean_newline_path_sum"])
    lowest_aniso = min(payload["family_stats"], key=lambda item: item["mean_newline_anisotropy"])
    conclusions.append(
        f"局部 movement 最强的 family 是“{strongest_path['family_name']}”，其 family 平均 newline_path_sum={strongest_path['mean_newline_path_sum']:.3f}。"
    )
    conclusions.append(
        f"最不模板化的 family 是“{lowest_aniso['family_name']}”，其 family 平均 newline_final_anisotropy={lowest_aniso['mean_newline_anisotropy']:.3f}。"
    )
    if family_count == 1:
        conclusions.append("由于只有一个语义骨架，这题更适合用 ER/Entropy/Anisotropy 的轨迹内部变化来衡量微观探索，而不是用 family gap 衡量宏观分叉。")
    else:
        conclusions.append(
            f"官方 EndpointMeanCosDist 的 semantic gap={payload['official_endpoint_gap']:.4f}；如果它明显为正，说明文本 family 在终点 hidden 上也能分开，否则更多是过程内部差异而非终点分叉。"
        )
    return conclusions


def build_question_page(
    payload: dict,
    metric_plot: Path,
    official_bar_plot: Path,
    newline_traj_heatmap: Path,
    newline_endpoint_heatmap: Path,
    official_endpoint_heatmap: Path,
) -> Path:
    page_path = PAGES_DIR / f"{payload['qid']}.html"
    family_codes = family_code_map([answer["family_id"] for answer in payload["answers"]])
    family_table_rows = []
    for row in payload["family_rows"]:
        family_table_rows.append(
            [
                html_escape(family_codes[row["family_id"]]),
                html_escape(row["family_name"]),
                html_escape(", ".join(f"A{member}" for member in row["members"])),
                html_escape(row["difference"]),
                html_escape(f"A{row['rep_answer']}: {row['rep_text']}"),
            ]
        )

    text_overview_rows = []
    for answer in payload["answers"]:
        text_overview_rows.append(
            [
                html_escape(f"A{answer['answer_index']}"),
                html_escape(family_codes[answer["family_id"]]),
                html_escape(answer["family_name"]),
                html_escape(answer["predicted_answer"]),
                "T" if answer["correct"] else "F",
                f"{answer['newline_step_count']}",
                f"{answer['formula_step_count']}",
                f"{answer['formula_step_ratio']:.3f}",
                f"{answer['response_tokens']}",
            ]
        )

    official_table_rows = []
    for answer in payload["answers"]:
        official_table_rows.append(
            [
                html_escape(f"A{answer['answer_index']}"),
                html_escape(family_codes[answer["family_id"]]),
                html_escape(answer["family_name"]),
                f"{answer['official_raw_entropy']:.3f}",
                f"{answer['official_raw_erank']:.3f}",
                f"{answer['official_raw_anisotropy']:.3f}",
                f"{answer['official_raw_id']:.3f}",
                f"{answer['official_mean_entropy']:.3f}",
                f"{answer['official_mean_erank']:.3f}",
                f"{answer['official_mean_anisotropy']:.3f}",
                f"{answer['official_mean_id']:.3f}",
                f"{answer['official_mean_cosdissum']:.3f}",
                f"{answer['official_endpointcos']:.3f}",
            ]
        )

    newline_table_rows = []
    for answer in payload["answers"]:
        newline_table_rows.append(
            [
                html_escape(f"A{answer['answer_index']}"),
                html_escape(family_codes[answer["family_id"]]),
                html_escape(answer["family_name"]),
                f"{answer['newline_final_entropy']:.3f}",
                f"{answer['newline_final_erank']:.3f}",
                f"{answer['newline_final_anisotropy']:.3f}",
                f"{answer['newline_final_id']:.3f}",
                f"{answer['newline_path_sum']:.3f}",
                f"{answer['newline_endpointcos']:.3f}",
                f"{answer['prefix_erank_range']:.3f}",
                f"{answer['prefix_entropy_range']:.3f}",
                f"{answer['prefix_anisotropy_range']:.3f}",
                f"{answer['prefix_id_range']:.3f}",
            ]
        )

    family_stat_rows = []
    for row in payload["family_stats"]:
        family_stat_rows.append(
            [
                html_escape(family_codes[row["family_id"]]),
                html_escape(row["family_name"]),
                html_escape(", ".join(f"A{member}" for member in row["members"])),
                f"{row['correct_count']}/{len(row['members'])}",
                f"{row['mean_step_count']:.2f}",
                f"{row['mean_formula_steps']:.2f}",
                f"{row['mean_formula_ratio']:.3f}",
                f"{row['mean_official_erank']:.3f}",
                f"{row['mean_official_anisotropy']:.3f}",
                f"{row['mean_official_cosdissum']:.3f}",
                f"{row['mean_official_endpointcos']:.3f}",
                f"{row['mean_newline_erank']:.3f}",
                f"{row['mean_newline_anisotropy']:.3f}",
                f"{row['mean_newline_path_sum']:.3f}",
                f"{row['mean_newline_endpointcos']:.3f}",
            ]
        )

    answer_sections = []
    for answer in payload["answers"]:
        step_rows = []
        for row in answer["step_rows"]:
            step_rows.append(
                [
                    f"{row['step']}",
                    f"{row['progress']:.3f}",
                    f"<div class='step-text'>{html_escape(str(row['step_text']))}</div>",
                    f"{float(row['prefix_erank']):.3f}",
                    f"{float(row['prefix_entropy']):.3f}",
                    f"{float(row['prefix_anisotropy']):.3f}",
                    f"{float(row['prefix_id']):.3f}",
                    f"{float(row['prefix_cosdissum']):.3f}",
                    f"{float(row['progress_endpointcos']):.3f}",
                ]
            )
        summary_rows = [
            ["FamilyCode", html_escape(family_codes[answer["family_id"]])],
            ["Family", html_escape(answer["family_name"])],
            ["Pred", html_escape(answer["predicted_answer"])],
            ["Correct", "T" if answer["correct"] else "F"],
            ["ResponseTokens", f"{answer['response_tokens']}"],
            ["ReasoningSteps", f"{answer['newline_step_count']}"],
            ["FormulaSteps", f"{answer['formula_step_count']} ({answer['formula_step_ratio']:.3f})"],
            ["MeanPoolERank", f"{answer['official_mean_erank']:.3f}"],
            ["MeanPoolAnisotropy", f"{answer['official_mean_anisotropy']:.3f}"],
            ["MeanPoolCosDistSum", f"{answer['official_mean_cosdissum']:.3f}"],
            ["EndpointMeanCosDist", f"{answer['official_endpointcos']:.3f}"],
            ["NewlineFinalERank", f"{answer['newline_final_erank']:.3f}"],
            ["NewlineFinalAnisotropy", f"{answer['newline_final_anisotropy']:.3f}"],
            ["NewlinePathSum", f"{answer['newline_path_sum']:.3f}"],
            ["NewlineEndpointCos", f"{answer['newline_endpointcos']:.3f}"],
        ]
        answer_sections.append(
            "\n".join(
                [
                    f"<section class='answer-block' id='a{answer['answer_index']}'>",
                    f"<h3>A{answer['answer_index']} | {html_escape(family_codes[answer['family_id']])} | {html_escape(answer['family_name'])}</h3>",
                    render_html_table(["Field", "Value"], summary_rows, table_class="mini-table"),
                    "<p class='note'>下面的 step 表按 reasoning 的 <code>\\n\\n</code> 分段 mean-pool 计算。<code>EndpointCos(progress,newline)</code> 是该步向量到其他 rollout 同 progress 向量的平均 cosine distance。</p>",
                    render_html_table(
                        [
                            "Step",
                            "Progress",
                            "Reasoning Step Text",
                            "ER(prefix,newline)",
                            "Entropy(prefix,newline)",
                            "Anisotropy(prefix,newline)",
                            "ID(prefix,newline)",
                            "CosDistSum(prefix,newline)",
                            "EndpointCos(progress,newline)",
                        ],
                        step_rows,
                    ),
                    "</section>",
                ]
            )
        )

    conclusions_html = "".join(f"<li>{html_escape(line)}</li>" for line in question_conclusions(payload))

    html_text = f"""<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="utf-8">
  <title>{payload['qid']} Semantic Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 24px;
      color: #1f2937;
      line-height: 1.5;
      background: #faf9f4;
    }}
    h1, h2, h3 {{
      color: #102542;
      margin-top: 28px;
    }}
    a {{ color: #0b5fff; }}
    .top-note {{
      background: #eef4ff;
      border-left: 4px solid #0b5fff;
      padding: 12px 16px;
      margin: 12px 0 20px 0;
    }}
    .figure-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 24px;
    }}
    .figure-grid img {{
      max-width: 100%;
      border: 1px solid #d0d7de;
      background: white;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      margin: 12px 0 20px 0;
      background: white;
      table-layout: fixed;
    }}
    th, td {{
      border: 1px solid #d0d7de;
      padding: 8px;
      vertical-align: top;
      word-break: break-word;
      font-size: 13px;
    }}
    th {{
      background: #e9eef6;
      position: sticky;
      top: 0;
      z-index: 1;
    }}
    .mini-table {{
      width: 520px;
      table-layout: auto;
    }}
    .answer-block {{
      margin-top: 34px;
      padding-top: 8px;
      border-top: 2px solid #d8dee9;
    }}
    .step-text {{
      white-space: pre-wrap;
    }}
    .metric-box {{
      display: grid;
      grid-template-columns: repeat(3, minmax(220px, 1fr));
      gap: 12px;
      margin: 12px 0;
    }}
    .metric-card {{
      background: white;
      border: 1px solid #d0d7de;
      padding: 10px 12px;
    }}
    .note {{
      color: #4b5563;
      font-size: 13px;
    }}
    ul {{
      margin-top: 8px;
    }}
  </style>
</head>
<body>
  <p><a href="../index.html">返回总览页</a></p>
  <h1>{payload['qid']} | {html_escape(QUESTION_IDEA[payload['qid']])}</h1>
  <div class="top-note">
    <div><strong>dataset_index</strong>: {payload['dataset_index']}</div>
    <div><strong>reference_answer</strong>: {html_escape(payload['reference_answer'])}</div>
    <div><strong>question</strong>: {html_escape(payload['question'])}</div>
    <div><strong>interpretation</strong>: {html_escape(payload['note'])}</div>
  </div>

  <h2>1. 文本 Semantic Family 定义</h2>
  {render_html_table(["Code", "Family", "Members", "Difference", "Representative Text Cue"], family_table_rows)}

  <h2>2. 题内核心图</h2>
  <div class="figure-grid">
    <div>
      <h3>2.1 原始 shared_newline_mean_pool_before_pca 轨迹图</h3>
      <img src="{html_escape(relpath(payload['original_trajectory_plot'], page_path))}" alt="trajectory plot">
    </div>
    <div>
      <h3>2.2 newline-prefix 指标 progress 曲线</h3>
      <img src="{html_escape(relpath(metric_plot, page_path))}" alt="metric progress">
    </div>
    <div>
      <h3>2.3 官方 rollout metric 最终值条形图</h3>
      <img src="{html_escape(relpath(official_bar_plot, page_path))}" alt="official metric bars">
    </div>
    <div>
      <h3>2.4 newline trajectory distance heatmap</h3>
      <img src="{html_escape(relpath(newline_traj_heatmap, page_path))}" alt="newline traj heatmap">
    </div>
    <div>
      <h3>2.5 newline endpoint distance heatmap</h3>
      <img src="{html_escape(relpath(newline_endpoint_heatmap, page_path))}" alt="newline endpoint heatmap">
    </div>
    <div>
      <h3>2.6 官方 fixed mean_pool endpoint distance heatmap</h3>
      <img src="{html_escape(relpath(official_endpoint_heatmap, page_path))}" alt="official endpoint heatmap">
    </div>
  </div>

  <h2>3. 题内总表</h2>
  <h3>3.1 文本与正确性概览</h3>
  {render_html_table(["Answer", "Code", "Family", "Pred", "Correct", "ReasoningSteps", "FormulaSteps", "FormulaRatio", "RespTokens"], text_overview_rows)}

  <h3>3.2 官方 rollout_metric_tables 指标</h3>
  <p class="note">这一表对应原始 <code>rollout_metric_tables.md</code> 的 raw / fixed mean_pool 指标，方便和历史表对照。</p>
  {render_html_table(["Answer", "Code", "Family", "RawEntropy", "RawERank", "RawAnisotropy", "RawID", "MeanPoolEntropy", "MeanPoolERank", "MeanPoolAnisotropy", "MeanPoolID", "MeanPoolCosDistSum", "EndpointMeanCosDist"], official_table_rows)}

  <h3>3.3 newline reasoning-step 终值与范围</h3>
  <p class="note">这一表按 <code>\\n\\n</code> reasoning step 做 mean-pool，用来和 shared_newline 轨迹图一一对应。</p>
  {render_html_table(["Answer", "Code", "Family", "NewlineFinalEntropy", "NewlineFinalERank", "NewlineFinalAnisotropy", "NewlineFinalID", "NewlinePathSum", "NewlineEndpointCos", "ERankRange", "EntropyRange", "AnisotropyRange", "IDRange"], newline_table_rows)}

  <h2>4. Family 对比</h2>
  {render_html_table(["Code", "Family", "Members", "Correct", "MeanSteps", "MeanFormulaSteps", "MeanFormulaRatio", "MeanPoolERank", "MeanPoolAnisotropy", "MeanPoolCosDistSum", "EndpointMeanCosDist", "NewlineERank", "NewlineAnisotropy", "NewlinePathSum", "NewlineEndpointCos"], family_stat_rows)}

  <h2>5. Semantic Family 与 Hidden 分离证据</h2>
  <div class="metric-box">
    <div class="metric-card"><strong>newline_traj_within</strong><br>{payload['newline_traj_within']:.4f}</div>
    <div class="metric-card"><strong>newline_traj_between</strong><br>{payload['newline_traj_between']:.4f}</div>
    <div class="metric-card"><strong>newline_traj_gap</strong><br>{payload['newline_traj_gap']:.4f}</div>
    <div class="metric-card"><strong>newline_endpoint_within</strong><br>{payload['newline_endpoint_within']:.4f}</div>
    <div class="metric-card"><strong>newline_endpoint_between</strong><br>{payload['newline_endpoint_between']:.4f}</div>
    <div class="metric-card"><strong>newline_endpoint_gap</strong><br>{payload['newline_endpoint_gap']:.4f}</div>
    <div class="metric-card"><strong>official_endpoint_within</strong><br>{payload['official_endpoint_within']:.4f}</div>
    <div class="metric-card"><strong>official_endpoint_between</strong><br>{payload['official_endpoint_between']:.4f}</div>
    <div class="metric-card"><strong>official_endpoint_gap</strong><br>{payload['official_endpoint_gap']:.4f}</div>
  </div>

  <h2>6. 每条 Rollout 的逐步指标表</h2>
  <p class="note">这里是报告的主体。每个 A0-A7 都直接给出 step text + progress + ER/Entropy/Anisotropy/ID/CosDistSum/EndpointCos，不需要再去翻 json/csv。</p>
  {"".join(answer_sections)}

  <h2>7. 这题的分析结论</h2>
  <ul>{conclusions_html}</ul>
</body>
</html>
"""
    page_path.write_text(html_text)
    return page_path


def build_overview_page(
    question_payloads: list[dict],
    question_pages: dict[str, Path],
    traj_gap_bar: Path,
    endpoint_gap_bar: Path,
    correlation_heatmap: Path,
    correlation_table: list[list[str]],
) -> Path:
    overview_path = REPORT_DIR / "index.html"
    question_rows = []
    for payload in question_payloads:
        family_members = " / ".join(
            f"{row['family_name']}: {', '.join(f'A{member}' for member in row['members'])}"
            for row in payload["family_rows"]
        )
        question_rows.append(
            [
                html_escape(payload["qid"]),
                html_escape(QUESTION_IDEA[payload["qid"]]),
                f"{len(payload['family_rows'])}",
                html_escape(family_members),
                f"{payload['newline_traj_gap']:.4f}",
                f"{payload['official_endpoint_gap']:.4f}",
                html_escape(question_strength_text(payload["newline_traj_gap"])),
                f'<a href="{html_escape(relpath(question_pages[payload["qid"]], overview_path))}">打开题目页</a>',
            ]
        )

    corr_headers = correlation_table[0]
    corr_rows = correlation_table[1:]

    top_traj = sorted(question_payloads, key=lambda item: item["newline_traj_gap"], reverse=True)[:3]
    low_traj = sorted(question_payloads, key=lambda item: item["newline_traj_gap"])[:3]

    strongest_metric_lines = []
    all_answers = [answer for payload in question_payloads for answer in payload["answers"]]
    metric_corrs = [
        ("step_count -> newline_final_erank", pearson_corr([float(answer["newline_step_count"]) for answer in all_answers], [float(answer["newline_final_erank"]) for answer in all_answers])),
        ("step_count -> prefix_erank_range", pearson_corr([float(answer["newline_step_count"]) for answer in all_answers], [float(answer["prefix_erank_range"]) for answer in all_answers])),
        ("formula_step_count -> newline_final_erank", pearson_corr([float(answer["formula_step_count"]) for answer in all_answers], [float(answer["newline_final_erank"]) for answer in all_answers])),
        ("formula_step_count -> prefix_erank_range", pearson_corr([float(answer["formula_step_count"]) for answer in all_answers], [float(answer["prefix_erank_range"]) for answer in all_answers])),
        ("step_count -> newline_final_anisotropy", pearson_corr([float(answer["newline_step_count"]) for answer in all_answers], [float(answer["newline_final_anisotropy"]) for answer in all_answers])),
        ("step_count -> official_mean_cosdissum", pearson_corr([float(answer["newline_step_count"]) for answer in all_answers], [float(answer["official_mean_cosdissum"]) for answer in all_answers])),
        ("step_count -> official_endpointcos", pearson_corr([float(answer["newline_step_count"]) for answer in all_answers], [float(answer["official_endpointcos"]) for answer in all_answers])),
    ]
    metric_corrs = sorted(metric_corrs, key=lambda item: abs(item[1]), reverse=True)
    for label, value in metric_corrs:
        strongest_metric_lines.append(f"<li>{html_escape(label)} = {value:.3f}</li>")

    overview_html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="utf-8">
  <title>Semantic PPT Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 28px;
      background: #faf9f4;
      color: #1f2937;
      line-height: 1.55;
    }}
    h1, h2, h3 {{
      color: #102542;
      margin-top: 28px;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      background: white;
      margin: 12px 0 20px 0;
      table-layout: fixed;
    }}
    th, td {{
      border: 1px solid #d0d7de;
      padding: 8px;
      vertical-align: top;
      word-break: break-word;
      font-size: 13px;
    }}
    th {{
      background: #e9eef6;
    }}
    .callout {{
      background: #eef4ff;
      border-left: 4px solid #0b5fff;
      padding: 14px 18px;
      margin: 16px 0 22px 0;
    }}
    .figure-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 24px;
    }}
    .figure-grid img {{
      max-width: 100%;
      border: 1px solid #d0d7de;
      background: white;
    }}
    code {{
      background: #eef2f7;
      padding: 1px 4px;
      border-radius: 4px;
    }}
  </style>
</head>
<body>
  <h1>math_qwen25_7b_multi_answer_traj_extra_20260403_085837 语义 Family 总报告</h1>
  <div class="callout">
    <div>数据源：<code>a.md</code> 的探索定义、<code>rollout_metric_tables.md</code> 的官方指标、12 题 question_record 文本与 hidden、以及 <code>shared_newline_mean_pool_before_pca</code> 原始图。</div>
    <div>报告目标：把“文本 family / rollout 指标 / 图 / 逐步数值”集中到同一个地方，做到可以直接截图进 PPT。</div>
  </div>

  <h2>Todo 完成情况</h2>
  <ul>
    <li>已逐题重新定义 semantic family，按文本 reasoning 语义分组，不按距离定义 family。</li>
    <li>已为每题生成独立 HTML 报告页，内嵌原始 shared_newline 图、progress 曲线、heatmap 和最终指标条形图。</li>
    <li>已为每个 A0-A7 生成逐步 step 表：progress / ER / entropy / anisotropy / ID / cosdissum / endpointcos。</li>
    <li>已把官方 fixed mean_pool 指标和 newline-prefix 指标同时放在同一页，方便直接对照。</li>
    <li>已在本总览页给出 12 题横向规律总结，便于后续验证指标是否符合直觉。</li>
  </ul>

  <h2>指标口径</h2>
  <ul>
    <li><strong>官方表指标</strong>：直接来自 <code>rollout_metric_tables.md</code> 同源数据，包括 <code>RawEntropy/ERank/Anisotropy/ID</code>、<code>MeanPoolEntropy/ERank/Anisotropy/ID</code>、<code>MeanPoolCosDistSum</code>、<code>EndpointMeanCosDist</code>。</li>
    <li><strong>newline-prefix 指标</strong>：按 response 中 <code>\\n\\n</code> 分段后做 mean-pool，和 <code>shared_newline_mean_pool_before_pca</code> 图对齐；每一步都算 prefix ER/Entropy/Anisotropy/ID。</li>
    <li><strong>CosDistSum(prefix,newline)</strong>：newline 轨迹相邻 step cosine distance 的累计和，反映 reasoning 过程中是否持续移动。</li>
    <li><strong>EndpointCos(progress,newline)</strong>：当前 step 向量到其他 rollout 同 progress 向量的平均 cosine distance，是官方 final <code>EndpointMeanCosDist</code> 的逐步版类比。</li>
  </ul>

  <h2>12 题总览</h2>
  {render_html_table(["Question", "Topic", "FamilyCount", "SemanticFamilies", "newline_traj_gap", "official_endpoint_gap", "FamilySeparation", "Report"], question_rows)}

  <h2>横向图</h2>
  <div class="figure-grid">
    <div>
      <h3>Semantic Family Gap: newline trajectory</h3>
      <img src="{html_escape(relpath(traj_gap_bar, overview_path))}" alt="traj gap bar">
    </div>
    <div>
      <h3>Semantic Family Gap: official endpoint</h3>
      <img src="{html_escape(relpath(endpoint_gap_bar, overview_path))}" alt="endpoint gap bar">
    </div>
    <div>
      <h3>Text-Expansion Proxy Correlations</h3>
      <img src="{html_escape(relpath(correlation_heatmap, overview_path))}" alt="correlation heatmap">
    </div>
  </div>

  <h2>相关系数总表</h2>
  {render_html_table(corr_headers, corr_rows)}

  <h2>跨题规律总结</h2>
  <ul>
    <li>宏观 semantic family 分叉最明显的题主要集中在 {", ".join(payload['qid'] for payload in top_traj)}，这些题的 <code>newline_traj_gap</code> 最大，说明不同文本 family 在整条 reasoning 轨迹上确实能分开。</li>
    <li>macro family 最弱的题主要是 {", ".join(payload['qid'] for payload in low_traj)}，这些题更像“同一路线的展开长短不同”，此时不应该把答案差异误判成探索。</li>
    <li>跨全部 96 条 rollout，和文本展开程度最一致的指标仍是 ER 系列，尤其是 <code>newline_final_erank</code> 与 <code>prefix_erank_range</code>；它们和 step_count / formula_step_count 的相关性最高。</li>
    <li><code>Anisotropy</code> 的作用更像“反模板化指标”：文本越展开、轨迹越不止沿单一主方向前进，它通常越低；所以它更适合作为负向惩罚项，而不是单独的探索主指标。</li>
    <li><code>MeanPoolCosDistSum</code> 和 newline <code>PathSum</code> 可以反映局部 movement，但它们对“文本写长了”也敏感，因此更适合和 ER/Entropy 联合使用，而不是单独代表探索。</li>
    <li><code>EndpointMeanCosDist</code> 对真正的语义分叉更敏感，在 Q00008 / Q00009 / Q00003 这类多 family 题上更有解释力；但在单 family 题上，它容易把“终点表述差异”误当成探索。</li>
  </ul>

  <h2>最强信号列表</h2>
  <ul>
    {"".join(strongest_metric_lines)}
  </ul>
</body>
</html>
"""
    overview_path.write_text(overview_html)
    return overview_path


def build_readme(index_path: Path) -> Path:
    readme = REPORT_DIR / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Semantic PPT Report",
                "",
                "主入口：",
                "",
                f"- [index.html]({index_path})",
                "",
                "内容结构：",
                "",
                "- `index.html`: 12 题总览、横向规律总结、family 分离条形图、相关系数热图。",
                "- `questions/question_00000.html` ~ `questions/question_00011.html`: 每题独立页，内含语义 family、原始轨迹图、官方指标表、newline-prefix 曲线、逐步 step 表。",
                "- `plots/`: 报告里嵌入的全部图片。",
                "",
                "说明：",
                "",
                "- family 按文本 reasoning 语义手工归类，不按距离定义。",
                "- 图只以 `shared_newline_mean_pool_before_pca` 对应的 reasoning-step 视角做 trajectory 分析。",
                "- 官方 final 指标与 `rollout_metric_tables.md` 同源；逐步表是为和 reasoning step 对齐而补算的新表。",
            ]
        )
    )
    return readme


def main() -> None:
    ensure_dirs()
    question_payloads = []
    question_pages: dict[str, Path] = {}
    for qid in sorted(SEMANTIC_LABELS):
        payload = compute_question_payload(qid)
        question_payloads.append(payload)
        metric_plot = save_metric_progress_grid(payload)
        official_bar_plot = save_official_metric_bar_grid(payload)
        newline_traj_heatmap = save_heatmap(payload["newline_traj_matrix"], payload, "newline_traj_heatmap", "newline trajectory distance", family_names=True)
        newline_endpoint_heatmap = save_heatmap(payload["newline_endpoint_matrix"], payload, "newline_endpoint_heatmap", "newline endpoint distance", family_names=True)
        official_endpoint_heatmap = save_heatmap(payload["official_endpoint_matrix"], payload, "official_endpoint_heatmap", "official fixed mean_pool endpoint distance", family_names=True)
        question_pages[qid] = build_question_page(
            payload,
            metric_plot,
            official_bar_plot,
            newline_traj_heatmap,
            newline_endpoint_heatmap,
            official_endpoint_heatmap,
        )

    traj_gap_bar, endpoint_gap_bar = save_question_gap_bars(question_payloads)
    correlation_heatmap, correlation_table = save_global_correlation_heatmap(question_payloads)
    index_path = build_overview_page(
        question_payloads,
        question_pages,
        traj_gap_bar,
        endpoint_gap_bar,
        correlation_heatmap,
        correlation_table,
    )
    readme = build_readme(index_path)
    print(f"Wrote overview to {index_path}")
    print(f"Wrote README to {readme}")
    print(f"Wrote question pages to {PAGES_DIR}")


if __name__ == "__main__":
    main()
