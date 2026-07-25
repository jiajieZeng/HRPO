from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_15_add_semantic_pair_counterexample_text_report as add1
import analysis_scripts.generate_semantic_pair_report_500q_paragraph_pool_10bin as report15


RUN_DIR = add1.RUN_DIR
REPORT_DIR = add1.REPORT_DIR
DOC_PATH = REPORT_DIR / "15_add2_semantic_pair_success_cases_with_rollout_text.md"
SCRIPT_COPY_PATH = REPORT_DIR / "scripts" / "generate_15_add2_semantic_pair_success_text_report.py"
PLOTS_SUBDIR = "plots_15_add2_success_cases"
PLOTS_DIR = REPORT_DIR / PLOTS_SUBDIR

CASE_IDS = [
    "question_00424",
    "question_00457",
    "question_00061",
    "question_00487",
    "question_00273",
    "question_00389",
    "question_00259",
    "question_00221",
]


def plot_success_pair_type_curves(question_curve_rows: list[dict], out_path: Path) -> None:
    report15.base.plot_question_level_pair_type_curves(
        question_curve_rows,
        report15.ALIGN_BIN_CENTERS,
        out_path,
        "15_add2 success questions: question-first pair-type curves",
    )


def plot_success_ordering_fraction(question_curve_rows: list[dict], out_path: Path) -> None:
    ordering_fraction_rows = report15.base.compute_progress_ordering_fraction_rows(question_curve_rows)
    report15.base.plot_progress_ordering_fraction_curves(
        ordering_fraction_rows,
        report15.ALIGN_BIN_CENTERS,
        out_path,
        "15_add2 success questions: within-question ordering fraction by progress",
    )


def plot_success_gap_curves(question_curve_rows: list[dict], out_path: Path) -> None:
    report15.base.plot_question_gap_curves(
        question_curve_rows,
        report15.ALIGN_BIN_CENTERS,
        out_path,
        "15_add2 success questions: within-question gap curves",
    )


def plot_success_scatter(pass_rows: list[dict], out_path: Path) -> None:
    x = np.asarray([row["gap_vs_same_family_diff_route"] for row in pass_rows], dtype=np.float64)
    y1 = np.asarray([row["diff_same_cluster_fraction"] or 0.0 for row in pass_rows], dtype=np.float64)
    y2 = np.asarray(
        [max(row["cluster_counts"].values()) / row["correct_count"] if row["correct_count"] else 0.0 for row in pass_rows],
        dtype=np.float64,
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))
    axes[0].scatter(x, y1, s=28, alpha=0.78, color="#287271", edgecolors="none")
    axes[0].set_xlabel("gap = diff-family - same-family-diff-route")
    axes[0].set_ylabel("fraction of diff-family pairs in same cluster")
    axes[0].set_title("Success questions usually keep diff-family pairs less collapsed")
    axes[0].grid(alpha=0.22)

    axes[1].scatter(x, y2, s=28, alpha=0.78, color="#ee964b", edgecolors="none")
    axes[1].set_xlabel("gap = diff-family - same-family-diff-route")
    axes[1].set_ylabel("dominant cluster fraction")
    axes[1].set_title("Even when one cluster dominates, true method split can still surface")
    axes[1].grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_selected_question_curves(question_ids: list[str], answer_rows: list[dict[str, str]], usable_label_blocks: list[dict]) -> None:
    block_lookup = {block["question_id"]: block for block in usable_label_blocks}
    for question_id in question_ids:
        block = block_lookup.get(question_id)
        if block is None:
            continue
        row = report15.base.build_single_question_pair_type_curve_row(
            question_id,
            answer_rows,
            block,
            report15.load_paragraph_aligned_sequence,
            report15.cosine_curve_from_sequences,
        )
        report15.base.plot_single_question_pair_type_curve(
            row,
            report15.ALIGN_BIN_CENTERS,
            PLOTS_DIR / f"{question_id}_tri_type_curve.png",
            f"{question_id}: paragraph pooled, within-question pair-type mean curves",
        )


def build_case_section(question_id: str, qrow: dict, by_question_answer, labels_by_question) -> str:
    question_record = add1.load_question_record(question_id)
    stats = add1.question_stats(question_id, by_question_answer, labels_by_question)
    pair_rows = add1.compute_question_pair_rows(question_id, by_question_answer, labels_by_question)
    diff_rows = [row for row in pair_rows if row["pair_type"] == "diff_family"]
    same_diff_rows = [row for row in pair_rows if row["pair_type"] == "same_family_diff_route"]
    min_diff = min(diff_rows, key=lambda row: row["midlate"]) if diff_rows else None
    max_diff = max(diff_rows, key=lambda row: row["midlate"]) if diff_rows else None
    max_same_diff = max(same_diff_rows, key=lambda row: row["midlate"]) if same_diff_rows else None

    lines = [
        f"## {question_id}",
        "",
        f"> {question_record['question']}",
        "",
        "### 题级结论",
        "",
        add1.md_table(
            ["指标", "数值"],
            [
                ["正确 rollout 数", str(stats["correct_count"])],
                ["方法 family 分布", add1.format_counter(stats["family_counts"])],
                ["Hidden cluster 分布", add1.format_counter(stats["cluster_counts"])],
                ["不同方法中后段均值", add1.fmt(qrow.get("diff_family"))],
                ["同方法均值", add1.fmt(qrow.get("same_family_mean"))],
                ["同方法不同走法均值", add1.fmt(qrow.get("same_family_diff_route"))],
                ["gap = 不同方法 - 同方法均值", add1.fmt(qrow.get("gap_vs_same_family_mean"))],
                ["gap = 不同方法 - 同方法不同走法", add1.fmt(qrow.get("gap_vs_same_family_diff_route"))],
                ["不同方法 pair 同 cluster 占比", add1.fmt(stats["diff_same_cluster_fraction"])],
            ],
        ),
        "",
        f"![{question_id} tri-type curve]({PLOTS_SUBDIR}/{question_id}_tri_type_curve.png)",
        "",
        "### 这题为什么会成立",
        "",
    ]
    if min_diff is not None:
        lines.append(
            f"- 最小的 `不同方法` pair 也有 `{add1.fmt(min_diff['midlate'])}`，说明不同方法之间已经有稳定的段落级分离。"
        )
    if max_diff is not None and max_same_diff is not None:
        lines.append(
            f"- 最远的 `不同方法` pair 是 `A{max_diff['left']}-A{max_diff['right']}`，距离 `{add1.fmt(max_diff['midlate'])}`；"
            f"而最远的 `同方法不同走法` pair 是 `{add1.fmt(max_same_diff['midlate'])}`。两者的差额直接体现在正 gap 上。"
        )
    lines.extend(
        [
            f"- `不同方法 pair 同 cluster 占比 = {add1.fmt(stats['diff_same_cluster_fraction'])}`。这个值偏低时，通常意味着不同方法真的走到了不同 route；"
            "即使不低，只要中后段持续拉开，方法级探索依然可以成立。",
            "",
            "### 正确 rollout 标签表",
            "",
            add1.build_rollout_table(question_id, by_question_answer, labels_by_question),
            "",
            "### 代表 pair 距离",
            "",
            add1.build_pair_table(pair_rows),
            "",
            "### Rollout 文本",
            "",
        ]
    )
    labels = labels_by_question[question_id]
    for idx in add1.correct_labeled_indexes(question_id, by_question_answer, labels_by_question):
        label = labels[idx]
        answer_row = by_question_answer[question_id][idx]
        lines.extend(
            [
                f"#### A{idx} | cluster={answer_row['cluster_label']} | family={label['method_family']} | style={label.get('style_label')} | detail={label.get('detail_score')}",
                "",
                f"LLM 摘要：{label.get('method_summary_zh', '')}",
                "",
                "```text",
                add1.wrap_rollout_text(add1.answer_text(question_record, idx)),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def build_markdown() -> str:
    answer_rows, summary, label_blocks, by_question_answer, labels_by_question, _block_by_question = add1.build_maps()
    rows = add1.build_question_value_rows(summary, by_question_answer, labels_by_question)
    agg = add1.aggregate_rows(rows)
    usable_label_blocks, _skipped_blocks = report15.filter_complete_label_blocks(answer_rows, label_blocks)

    pass_diff_rows = sorted(agg["pass_diff"], key=lambda row: row["gap_vs_same_family_diff_route"], reverse=True)
    selected_rows = []
    lookup = {row["question_id"]: row for row in pass_diff_rows}
    for question_id in CASE_IDS:
        row = lookup.get(question_id)
        if row is None:
            row = next(item for item in pass_diff_rows if item["question_id"] == question_id)
        selected_rows.append(row)

    pass_diff_ids = {row["question_id"] for row in agg["pass_diff"]}
    pass_question_curve_rows = add1.question_curve_rows_for_ids(answer_rows, usable_label_blocks, pass_diff_ids)
    plot_success_pair_type_curves(pass_question_curve_rows, PLOTS_DIR / "success_pair_type_curves.png")
    plot_success_ordering_fraction(pass_question_curve_rows, PLOTS_DIR / "success_ordering_fraction.png")
    plot_success_gap_curves(pass_question_curve_rows, PLOTS_DIR / "success_gap_curves.png")
    plot_success_scatter(pass_diff_rows, PLOTS_DIR / "success_scatter.png")
    plot_selected_question_curves([row["question_id"] for row in selected_rows], answer_rows, usable_label_blocks)

    selected_table = add1.md_table(
        [
            "题目",
            "不同方法",
            "同方法均值",
            "同方法不同走法",
            "gap vs 同方法均值",
            "gap vs 同方法不同走法",
            "方法分布",
            "cluster 分布",
        ],
        [
            [
                row["question_id"],
                add1.fmt(row.get("diff_family")),
                add1.fmt(row.get("same_family_mean")),
                add1.fmt(row.get("same_family_diff_route")),
                add1.fmt(row.get("gap_vs_same_family_mean")),
                add1.fmt(row.get("gap_vs_same_family_diff_route")),
                add1.format_counter(row["family_counts"]),
                add1.format_counter(row["cluster_counts"]),
            ]
            for row in selected_rows
        ],
    )

    lines = [
        "# 15_add2：不同方法确实更远的 rollout 规律与文本细读",
        "",
        "这份报告和 `15_add` 对称，只看一类题：`不同方法 > 同方法不同走法` 明确成立。",
        "问题变成：这些题为什么能把语义方法差异稳定地翻译成新的 hidden route？",
        "",
        "## 1. 总体定位",
        "",
        add1.md_table(
            ["集合", "题数", "不同方法均值", "同方法均值", "同方法不同走法均值", "不同方法同 cluster 均值", "主 cluster 占比均值"],
            [
                [
                    "严格成立题",
                    str(agg["pass_diff_stats"]["count"]),
                    add1.fmt(agg["pass_diff_stats"]["diff_family_mean"]),
                    add1.fmt(agg["pass_diff_stats"]["same_family_mean"]),
                    add1.fmt(agg["pass_diff_stats"]["same_family_diff_route_mean"]),
                    add1.fmt(agg["pass_diff_stats"]["diff_same_cluster_fraction_mean"]),
                    add1.fmt(agg["pass_diff_stats"]["dominant_cluster_fraction_mean"]),
                ],
                [
                    "严格反例题",
                    str(agg["fail_diff_stats"]["count"]),
                    add1.fmt(agg["fail_diff_stats"]["diff_family_mean"]),
                    add1.fmt(agg["fail_diff_stats"]["same_family_mean"]),
                    add1.fmt(agg["fail_diff_stats"]["same_family_diff_route_mean"]),
                    add1.fmt(agg["fail_diff_stats"]["diff_same_cluster_fraction_mean"]),
                    add1.fmt(agg["fail_diff_stats"]["dominant_cluster_fraction_mean"]),
                ],
            ],
        ),
        "",
        "## 1.1 成立题的题内三类曲线",
        "",
        f"![success pair type curves]({PLOTS_SUBDIR}/success_pair_type_curves.png)",
        "",
        "这张图只看严格成立题。`diff-family` 在中后段明显高于 `same-family-diff-route`，说明方法级分叉不只是文字标签，而是可见的轨迹分离。",
        "",
        "## 1.2 成立题的 progress ordering fraction",
        "",
        f"![success ordering fraction]({PLOTS_SUBDIR}/success_ordering_fraction.png)",
        "",
        "这张图逐 progress 统计有多少题满足题内不等式。若绿色线持续较高，说明方法差异并非只在终点才出现，而是在中段就开始稳定拉开。",
        "",
        "## 1.3 成立题的 gap 曲线",
        "",
        f"![success gap curves]({PLOTS_SUBDIR}/success_gap_curves.png)",
        "",
        "这里直接画题内 gap。`gap2 = diff-family - same-family` 和 `extra gap = diff-family - same-family-diff-route` 为正，才是 `15_add2` 关注的核心。",
        "",
        "## 1.4 成立题和 cluster 结构",
        "",
        f"![success scatter]({PLOTS_SUBDIR}/success_scatter.png)",
        "",
        "成功题并不要求所有 `diff-family` pair 都分到完全不同 cluster；更关键的是，中后段的段落级轨迹能否稳定抬起来。",
        "",
        "## 2. 本报告选的案例",
        "",
        selected_table,
        "",
    ]

    for row in selected_rows:
        lines.append(build_case_section(row["question_id"], row, by_question_answer, labels_by_question))
        lines.append("")

    lines.extend(
        [
            "## 3. 合并观察",
            "",
            "这些成立题通常有三种共同点：",
            "",
            "1. 不同方法在中段就开始执行不同的动作模板，而不是只在最终解释名字上不同。",
            "2. 不同方法的段落组织差异能持续保留到中后段，而不是很快收敛回同一条计算链。",
            "3. 即使存在一个 dominant cluster，只要另一种方法能稳定形成独立的段落动作序列，`diff-family` 仍然能压过 `same-family-diff-route`。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    markdown = build_markdown()
    DOC_PATH.write_text(markdown, encoding="utf-8")
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    print(DOC_PATH)


if __name__ == "__main__":
    main()
