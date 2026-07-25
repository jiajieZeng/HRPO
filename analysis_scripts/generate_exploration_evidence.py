from __future__ import annotations

import json
import math
import os
import sys
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    mean_pool_sequence_by_spans,
)

BASE = REPO_ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260403_085837"
QUESTIONS_DIR = BASE / "questions"
EVIDENCE_DIR = BASE / "exploration_evidence"
PLOTS_DIR = EVIDENCE_DIR / "plots"
TABLES_DIR = EVIDENCE_DIR / "tables"
QUESTION_PAGES_DIR = EVIDENCE_DIR / "question_pages"


MACRO_LABELS = {
    "question_00000": [
        "direct_factorial",
        "direct_factorial",
        "symmetry_choose3",
        "direct_factorial",
        "direct_factorial",
        "symmetry_choose3",
        "symmetry_choose3",
        "symmetry_choose3",
    ],
    "question_00001": ["polar_formula_axis"] * 8,
    "question_00002": ["discriminant_only"] * 8,
    "question_00003": [
        "wrong_padding_trailing_zero",
        "correct_pad_left",
        "wrong_padding_trailing_zero",
        "correct_pad_left",
        "group_from_left_no_pad",
        "correct_pad_left",
        "correct_pad_left",
        "group_from_left_no_pad",
    ],
    "question_00004": ["inclusion_exclusion"] * 8,
    "question_00005": [
        "compare_percent_ratio",
        "convert_counts",
        "convert_counts",
        "compare_percent_ratio",
        "convert_counts",
        "compare_percent_ratio",
        "compare_percent_ratio",
        "compare_percent_ratio",
    ],
    "question_00006": ["sum_divisors_twice"] * 8,
    "question_00007": [
        "palindrome_list_div3",
        "palindrome_list_div3",
        "palindrome_list_div3",
        "reparameterize_same_div3",
        "reparameterize_same_div3",
        "reparameterize_same_div3",
        "multiples_of_3_then_palindrome",
        "palindrome_list_div3",
    ],
    "question_00008": [
        "symbolic_wrong_6",
        "invert_rate_wrong_18",
        "correct_unit_rate",
        "correct_ratio_scale",
        "wrong_scale_to_12",
        "correct_ratio_scale",
        "wrong_scale_to_12",
        "correct_unit_rate",
    ],
    "question_00009": [
        "merge_to_2_6_7",
        "include_1_3_4_7",
        "keep_2_3_4_7",
        "merge_to_2_6_7",
        "keep_2_3_4_7",
        "include_1_3_4_7",
        "double_count_to_18",
        "collapse_to_6_and_7",
    ],
    "question_00010": [
        "three_blocks",
        "wrong_5fact_cube",
        "three_blocks",
        "three_blocks",
        "three_blocks",
        "three_blocks",
        "three_blocks",
        "three_blocks",
    ],
    "question_00011": ["magnitude_power"] * 8,
}


FAMILY_DESC = {
    "direct_factorial": "直接按组合数定义展开，顺着 31! / (28! 3!) 化简。",
    "symmetry_choose3": "先用 C(31,28)=C(31,3) 转成更小的组合数，再计算。",
    "polar_formula_axis": "先写极坐标公式，再用点在正 y 轴上判断 theta=pi/2。",
    "discriminant_only": "把式子化为二次方程后只靠判别式/重根条件判断，漏掉 k<0 结构。",
    "wrong_padding_trailing_zero": "二进制分组时把补零位置放错，产生尾部零组。",
    "correct_pad_left": "从右往左每三位分组，左侧补零，得到正确八进制结构。",
    "group_from_left_no_pad": "从左往右直接分组，没有按八进制转换要求补零。",
    "inclusion_exclusion": "用容斥原理：总数减去铅笔、钢笔并补回交集。",
    "compare_percent_ratio": "直接比较男女比例或 135% 条件，不一定先换成具体人数。",
    "convert_counts": "先把百分比换成 300 人中的实际人数，再比较。",
    "sum_divisors_twice": "先求 284 的真因子和，再对结果继续求真因子和。",
    "palindrome_list_div3": "先枚举小于 220 的三位回文数，再检查能否被 3 整除。",
    "reparameterize_same_div3": "把连续整数换一种设元方式，但仍是回文数 + 被 3 整除框架。",
    "multiples_of_3_then_palindrome": "先枚举 3 的倍数再检查是否回文，顺序与主流写法不同。",
    "symbolic_wrong_6": "符号化建立量关系，但单位/变量解释失真，最后落到 6。",
    "invert_rate_wrong_18": "把每餐可供人数和所需餐数关系反过来用，得到 18。",
    "correct_unit_rate": "先求每餐可供 1.5 人，再除出需要 8 餐。",
    "correct_ratio_scale": "先按 12/18 的比例缩放原来 12 餐，得到 8。",
    "wrong_scale_to_12": "知道需要按 12/18 缩放，但把结果错误停在 12。",
    "merge_to_2_6_7": "把 84 的因子合并为 2,6,7 一类。",
    "include_1_3_4_7": "保留 1，并用 1,3,4,7 这一组因子解释。",
    "keep_2_3_4_7": "尽量保留 2,3,4,7 分开，不做进一步合并。",
    "double_count_to_18": "分解时因子组合重复或计数不干净，得到更大的和。",
    "collapse_to_6_and_7": "把因子过度塌缩成 6 和 7，忽略 distinct/product 约束。",
    "three_blocks": "把三党视为 3 个块，先排块再乘块内排列。",
    "wrong_5fact_cube": "仍用块方法，但把块内排列错乘成 5!^3。",
    "magnitude_power": "先求 |1-i|，再用 |z^n|=|z|^n，最后算 16。",
}


QUESTION_INTERP = {
    "question_00000": "两类 family 分别是直接按组合定义算，和先用对称性转成 C(31,3)。",
    "question_00001": "只有一个 family，区别主要在公式写得多不多、先写公式还是先定位坐标轴。",
    "question_00002": "只有一个 family，差异主要是展开判别式和域条件时写得长短不同。",
    "question_00003": "三类 family 分别对应正确补零、从左分组、以及补零位置放错。",
    "question_00004": "只有一个容斥 family，差异主要是集合定义写法和中间等式展开程度。",
    "question_00005": "两类 family 分别是直接比较比例，或先把百分比换成人数再比较。",
    "question_00006": "只有一个 family，差异主要是列因子细节和中间和式展开程度。",
    "question_00007": "几类 family 都围绕回文数和 3 的倍数，但枚举顺序与设元方式不同。",
    "question_00008": "这题 family 最多，差异集中在 unit-rate、ratio-scale、错误缩放和反比误用。",
    "question_00009": "family 区别是 84 的因子如何分组、是否保留 1、是否过度合并。",
    "question_00010": "宏观上几乎都是块方法，唯一偏离是最后把块内排列错乘成 5!^3。",
    "question_00011": "只有一个 family，差异在模长公式、幂次性质和中间等式展开得多不多。",
}


COLORS = {
    0: "#1f77b4",
    1: "#ff7f0e",
    2: "#2ca02c",
    3: "#d62728",
    4: "#9467bd",
    5: "#8c564b",
    6: "#bcbd22",
    7: "#17becf",
}


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((1.0 - F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=-1)).item())


def pick_progress_vec(seq: torch.Tensor, frac: float) -> torch.Tensor:
    if seq.size(0) == 1:
        return seq[0].float()
    pos = frac * (seq.size(0) - 1)
    i0 = int(math.floor(pos))
    i1 = int(math.ceil(pos))
    if i0 == i1:
        return seq[i0].float()
    w = pos - i0
    return ((1.0 - w) * seq[i0] + w * seq[i1]).float()


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def fmt_seq(vals: list[float]) -> str:
    return "[" + ", ".join(f"{v:.3f}" for v in vals) + "]"


def ensure_dirs() -> None:
    for path in [EVIDENCE_DIR, PLOTS_DIR, TABLES_DIR, QUESTION_PAGES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def compute_question_payload(qid: str) -> dict:
    path = QUESTIONS_DIR / qid / "question_record.json"
    with path.open() as f:
        record = json.load(f)

    answers = []
    seqs = []
    progress_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    progress_names = ["0%", "25%", "50%", "75%", "100%"]

    for answer in record["answers"]:
        text = answer["trimmed_response_text"].strip()
        steps = [s.strip() for s in text.split("\n\n") if s.strip()]
        hs = torch.load(answer["hidden_state_artifacts"]["response_hidden_state_file"], map_location="cpu").to(torch.float32)
        spans = build_newline_spans(answer["response_token_text_pieces"])
        pooled, _ = mean_pool_sequence_by_spans(hs, spans)
        seqs.append(pooled)

        prefix_entropy = []
        prefix_erank = []
        prefix_aniso = []
        prefix_id = []
        prefix_progress = []
        for k in range(2, int(pooled.size(0)) + 1):
            pref = pooled[:k]
            prefix_progress.append(k / float(max(2, pooled.size(0))))
            prefix_entropy.append(hidden_state_entropy(pref))
            prefix_erank.append(hidden_state_effective_rank(pref))
            prefix_aniso.append(hidden_state_anisotropy(pref))
            prefix_id.append(hidden_state_intrinsic_dimension(pref))

        progress_vectors = [pick_progress_vec(pooled, frac) for frac in progress_fracs]
        answers.append(
            {
                "answer_index": int(answer["answer_index"]),
                "family": MACRO_LABELS[qid][int(answer["answer_index"])],
                "family_desc": FAMILY_DESC[MACRO_LABELS[qid][int(answer["answer_index"])]],
                "predicted_answer": str(answer["predicted_answer"]),
                "correct": bool(answer["correct"]),
                "step_count": len(steps),
                "formula_step_count": sum(1 for s in steps if ("=" in s) or ("\\[" in s) or ("\\begin" in s) or ("\\frac" in s)),
                "formula_step_ratio": (sum(1 for s in steps if ("=" in s) or ("\\[" in s) or ("\\begin" in s) or ("\\frac" in s)) / len(steps)) if steps else 0.0,
                "newline_point_count": int(pooled.size(0)),
                "final_entropy": hidden_state_entropy(pooled),
                "final_erank": hidden_state_effective_rank(pooled),
                "final_anisotropy": hidden_state_anisotropy(pooled),
                "final_id": hidden_state_intrinsic_dimension(pooled),
                "prefix_progress": prefix_progress,
                "prefix_entropy": prefix_entropy,
                "prefix_erank": prefix_erank,
                "prefix_anisotropy": prefix_aniso,
                "prefix_id": prefix_id,
                "progress_vectors": progress_vectors,
            }
        )

    # Pairwise matrices.
    n = len(answers)
    traj_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    endpoint_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dvals = [cosine_distance(answers[i]["progress_vectors"][k], answers[j]["progress_vectors"][k]) for k in range(len(progress_fracs))]
            traj_matrix[i][j] = float(sum(dvals) / len(dvals))
            endpoint_matrix[i][j] = cosine_distance(seqs[i][-1].float(), seqs[j][-1].float())

    traj_within = []
    traj_between = []
    for i, j in combinations(range(n), 2):
        if answers[i]["family"] == answers[j]["family"]:
            traj_within.append(traj_matrix[i][j])
        else:
            traj_between.append(traj_matrix[i][j])

    progress_spread = {}
    for frac, name in zip(progress_fracs, progress_names):
        vals = []
        vectors = [a["progress_vectors"][progress_fracs.index(frac)] for a in answers]
        for i, j in combinations(range(n), 2):
            vals.append(cosine_distance(vectors[i], vectors[j]))
        progress_spread[name] = float(sum(vals) / len(vals)) if vals else 0.0

    family_members = {}
    for a in answers:
        family_members.setdefault(a["family"], []).append(a["answer_index"])

    return {
        "qid": qid,
        "question": record["question"],
        "dataset_index": int(record["dataset_index"]),
        "answers": answers,
        "traj_matrix": traj_matrix,
        "endpoint_matrix": endpoint_matrix,
        "traj_within_mean": float(sum(traj_within) / len(traj_within)) if traj_within else 0.0,
        "traj_between_mean": float(sum(traj_between) / len(traj_between)) if traj_between else 0.0,
        "traj_gap": (float(sum(traj_between) / len(traj_between)) - float(sum(traj_within) / len(traj_within))) if (traj_within and traj_between) else 0.0,
        "progress_spread": progress_spread,
        "family_members": family_members,
    }


def save_progress_plot(payload: dict) -> str:
    qid = payload["qid"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    metric_keys = [
        ("prefix_erank", "Effective Rank"),
        ("prefix_entropy", "Entropy"),
        ("prefix_anisotropy", "Anisotropy"),
        ("prefix_id", "Intrinsic Dimension"),
    ]
    for ax, (metric_key, title) in zip(axes.flat, metric_keys):
        for answer in payload["answers"]:
            x = answer["prefix_progress"]
            y = answer[metric_key]
            if not x or not y:
                continue
            label = f"A{answer['answer_index']} {answer['family']}"
            ax.plot(x, y, marker="o", linewidth=1.8, markersize=3, color=COLORS[answer["answer_index"]], label=label)
        ax.set_title(title)
        ax.set_xlabel("Prefix Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{qid}_metric_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def save_heatmap(matrix: list[list[float]], payload: dict, suffix: str, title: str) -> str:
    qid = payload["qid"]
    n = len(matrix)
    arr = np.array(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(arr, cmap="viridis")
    labels = [f"A{i}\n{payload['answers'][i]['family']}" for i in range(n)]
    ax.set_xticks(range(n), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels=labels)
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{arr[i, j]:.3f}", ha="center", va="center", color="white" if arr[i, j] > arr.max() * 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    out = PLOTS_DIR / f"{qid}_{suffix}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def save_traj_gap_bar(question_payloads: list[dict]) -> str:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    xs = [p["qid"] for p in question_payloads]
    ys = [p["traj_gap"] for p in question_payloads]
    ax.bar(xs, ys, color="#2f6db3")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Trajectory Gap By Question")
    ax.set_ylabel("traj_gap")
    ax.set_xticklabels(xs, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.25)
    out = PLOTS_DIR / "trajectory_gap_bar.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def question_page(payload: dict, progress_plot: str, traj_heatmap: str, endpoint_heatmap: str) -> str:
    qid = payload["qid"]
    table_rows = []
    for a in payload["answers"]:
        table_rows.append(
            [
                f"A{a['answer_index']}",
                a["family"],
                a["predicted_answer"].replace("|", "\\|"),
                "T" if a["correct"] else "F",
                str(a["step_count"]),
                str(a["formula_step_count"]),
                f"{a['formula_step_ratio']:.3f}",
                str(a["newline_point_count"]),
                f"{a['final_entropy']:.3f}",
                f"{a['final_erank']:.3f}",
                f"{a['final_anisotropy']:.3f}",
                f"{a['final_id']:.3f}",
            ]
        )

    family_rows = []
    for family, members in payload["family_members"].items():
        family_rows.append(
            [
                family,
                ", ".join(f"A{i}" for i in members),
                str(len(members)),
                FAMILY_DESC[family],
            ]
        )

    traj_headers = ["A"] + [f"A{i}" for i in range(len(payload["answers"]))]
    traj_rows = []
    for i, row in enumerate(payload["traj_matrix"]):
        traj_rows.append([f"A{i}"] + [f"{v:.3f}" for v in row])

    metric_sections = []
    for metric_key, metric_name in [
        ("prefix_erank", "Effective Rank"),
        ("prefix_entropy", "Entropy"),
        ("prefix_anisotropy", "Anisotropy"),
        ("prefix_id", "Intrinsic Dimension"),
    ]:
        rows = []
        for a in payload["answers"]:
            rows.append(
                [
                    f"A{a['answer_index']}",
                    a["family"],
                    fmt_seq(a["prefix_progress"]),
                    fmt_seq(a[metric_key]),
                ]
            )
        metric_sections.append(
            f"### {metric_name} Prefix Table\n"
            + md_table(["Answer", "Family", "Progress", metric_name], rows)
        )

    page = "\n".join(
        [
            f"# {qid} Evidence",
            "",
            f"Question: {payload['question']}",
            "",
            f"dataset_index: `{payload['dataset_index']}`",
            "",
            QUESTION_INTERP[qid],
            "",
            "## Family Membership",
            md_table(["Family", "Members", "Count", "Difference"], family_rows),
            "",
            "## Answer Summary",
            md_table(
                [
                    "Answer",
                    "Family",
                    "Pred",
                    "Correct",
                    "Steps",
                    "FormulaSteps",
                    "FormulaRatio",
                    "NewlinePts",
                    "Entropy",
                    "ERank",
                    "Anisotropy",
                    "ID",
                ],
                table_rows,
            ),
            "",
            "## Trajectory Gap Evidence",
            f"- `traj_within_mean = {payload['traj_within_mean']:.4f}`",
            f"- `traj_between_mean = {payload['traj_between_mean']:.4f}`",
            f"- `traj_gap = {payload['traj_gap']:.4f}`",
            "",
            "### Progress Spread",
            md_table(
                ["0%", "25%", "50%", "75%", "100%"],
                [[f"{payload['progress_spread'][k]:.4f}" for k in ["0%", "25%", "50%", "75%", "100%"]]],
            ),
            "",
            "### Trajectory Distance Matrix",
            md_table(traj_headers, traj_rows),
            "",
            "### Trajectory Distance Heatmap",
            f"![Trajectory Heatmap]({traj_heatmap})",
            "",
            "### Endpoint Distance Heatmap",
            f"![Endpoint Heatmap]({endpoint_heatmap})",
            "",
            "## Metric Progress Plots",
            f"![Metric Progress Grid]({progress_plot})",
            "",
            "## Prefix Metric Tables",
            "",
            *metric_sections,
            "",
        ]
    )
    page_path = QUESTION_PAGES_DIR / f"{qid}_evidence.md"
    page_path.write_text(page)
    return str(page_path)


def build_overview(question_payloads: list[dict], traj_gap_bar: str, question_pages: dict[str, str]) -> str:
    summary_rows = []
    for payload in question_payloads:
        summary_rows.append(
            [
                payload["qid"],
                str(len(payload["family_members"])),
                ", ".join(f"{fam}: {', '.join(f'A{i}' for i in members)}" for fam, members in payload["family_members"].items()),
                f"{payload['traj_within_mean']:.4f}",
                f"{payload['traj_between_mean']:.4f}",
                f"{payload['traj_gap']:.4f}",
                f"[Evidence Page]({question_pages[payload['qid']]})",
            ]
        )
    report = "\n".join(
        [
            "# 探索证据总报告",
            "",
            "这份报告只做导航和总表。每道题的完整证据页里都包含：",
            "",
            "- family 成员表",
            "- family 差异描述",
            "- `traj_gap` 数值",
            "- pairwise trajectory distance 矩阵",
            "- endpoint distance 热图",
            "- `ER / Entropy / Anisotropy / ID` 的 prefix 折线图",
            "- 所有 prefix 数值表",
            "",
            "## Question-Level Summary",
            md_table(
                [
                    "Question",
                    "FamilyCount",
                    "FamilyMembers",
                    "traj_within",
                    "traj_between",
                    "traj_gap",
                    "Evidence",
                ],
                summary_rows,
            ),
            "",
            "## Trajectory Gap Overview",
            f"![Trajectory Gap Bar]({traj_gap_bar})",
            "",
        ]
    )
    overview_path = BASE / "exploration_evidence_report.md"
    overview_path.write_text(report)
    return str(overview_path)


def main() -> None:
    ensure_dirs()
    question_payloads = []
    question_pages = {}
    for qid in sorted(MACRO_LABELS):
        payload = compute_question_payload(qid)
        question_payloads.append(payload)
        progress_plot = save_progress_plot(payload)
        traj_heatmap = save_heatmap(payload["traj_matrix"], payload, "trajectory_heatmap", "Trajectory Distance Matrix")
        endpoint_heatmap = save_heatmap(payload["endpoint_matrix"], payload, "endpoint_heatmap", "Endpoint Distance Matrix")
        question_pages[qid] = question_page(payload, progress_plot, traj_heatmap, endpoint_heatmap)

    traj_gap_bar = save_traj_gap_bar(question_payloads)
    overview = build_overview(question_payloads, traj_gap_bar, question_pages)
    print(f"Wrote {overview}")
    print(f"Wrote evidence pages to {QUESTION_PAGES_DIR}")


if __name__ == "__main__":
    main()
