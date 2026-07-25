from __future__ import annotations

import json
import shutil
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as base  # noqa: E402


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
REPORT_DIR = Path(os.environ.get("HRPO_REPORT_DIR", str(RUN_DIR / "hidden_state_action_composition_report_20260407")))
PLOTS_DIR = REPORT_DIR / "plots_progress01"
REPORT_DATA_DIR = REPORT_DIR / "report_data"
SCRIPTS_DIR = REPORT_DIR / "scripts"

FULL_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
DOC_PATH = REPORT_DIR / "16_semantic_pair_report_500q_progress01.md"
SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_progress01_summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_semantic_pair_report_500q_progress01.py"
REPRESENTATIVE_TRI_TYPE_QUESTIONS = ["question_00442", "question_00487", "question_00161"]

PROGRESS_SEGMENTS = 10
PROGRESS_POINTS = [idx / float(PROGRESS_SEGMENTS) for idx in range(PROGRESS_SEGMENTS + 1)]
EARLY_INDICES = [idx for idx, value in enumerate(PROGRESS_POINTS) if value <= 0.30]
MIDLATE_INDICES = [idx for idx, value in enumerate(PROGRESS_POINTS) if value >= 0.40]
LATE_INDICES = [idx for idx, value in enumerate(PROGRESS_POINTS) if value >= 0.70]

base.DENSE_PROGRESS = PROGRESS_POINTS


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def scalar_summary(curve: list[float]) -> dict[str, float]:
    return {
        "early": mean([curve[idx] for idx in EARLY_INDICES]) if curve else 0.0,
        "midlate": mean([curve[idx] for idx in MIDLATE_INDICES]) if curve else 0.0,
        "late": mean([curve[idx] for idx in LATE_INDICES]) if curve else 0.0,
        "endpoint": curve[-1] if curve else 0.0,
    }


def recompute_question_rows(answer_rows: list[dict[str, str]]) -> list[dict]:
    by_question: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in answer_rows:
        by_question[row["question_id"]].append(row)

    rows = []
    for question_id, question_answer_rows in sorted(by_question.items()):
        record = base.load_question_record(question_id)
        answer_meta = {int(answer["answer_index"]): answer for answer in record["answers"]}
        hydrated_rows = []
        sequences = []
        for row in question_answer_rows:
            answer_index = int(row["answer_index"])
            hydrated = dict(row)
            hydrated["correct"] = str(row["correct"]) == "1"
            hydrated["hidden_state_file"] = answer_meta[answer_index]["hidden_state_artifacts"]["response_hidden_state_file"]
            hydrated_rows.append(hydrated)
            sequence = base.load_tensor(hydrated["hidden_state_file"])
            sequences.append([base.pick_progress_vec(sequence, frac) for frac in PROGRESS_POINTS])

        correct_indices = [idx for idx, row in enumerate(hydrated_rows) if row["correct"]]
        cluster_count = max([1 + ord(str(row["cluster_label"])[0]) - ord("A") for row in hydrated_rows if row["correct"]], default=0)
        within_curve = []
        between_curve = []
        ratio_curve = []
        for p_idx, _frac in enumerate(PROGRESS_POINTS):
            within = []
            between = []
            if cluster_count > 1:
                for left_pos, left in enumerate(correct_indices):
                    for right in correct_indices[left_pos + 1 :]:
                        value = base.cosine_distance(sequences[left][p_idx], sequences[right][p_idx])
                        if hydrated_rows[left]["cluster_label"] == hydrated_rows[right]["cluster_label"]:
                            within.append(value)
                        else:
                            between.append(value)
            within_mean = mean(within)
            between_mean = mean(between)
            within_curve.append(within_mean)
            between_curve.append(between_mean)
            ratio_curve.append((between_mean / within_mean) if within_mean > 1e-12 and between else 0.0)

        rows.append(
            {
                "question_id": question_id,
                "cluster_count": cluster_count,
                "correct_count": sum(1 for row in hydrated_rows if row["correct"]),
                "within_curve": [float(x) for x in within_curve],
                "between_curve": [float(x) for x in between_curve],
                "ratio_curve": [float(x) for x in ratio_curve],
                "ratio_midlate": mean([ratio_curve[idx] for idx in MIDLATE_INDICES]) if ratio_curve else 0.0,
            }
        )
    return rows


def compute_pair_type_stats_progress01(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_scalars: dict[str, list[dict[str, float]]] = defaultdict(list)
    for block in label_blocks:
        question_id = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = [
            idx
            for idx, row in sorted(by_question_answer[question_id].items())
            if row["correct"] == "1" and idx in labels
        ]
        if len(correct_indexes) < 2:
            continue
        seqs = {answer_index: base.answer_hidden_curve(question_id, answer_index) for answer_index in correct_indexes}
        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                row_left = by_question_answer[question_id][left]
                row_right = by_question_answer[question_id][right]
                label_left = labels[left]
                label_right = labels[right]
                same_family = label_left["method_family"] == label_right["method_family"]
                same_route = row_left["cluster_label"] == row_right["cluster_label"]
                if same_family and same_route:
                    pair_type = "same_family_same_route"
                elif same_family and not same_route:
                    pair_type = "same_family_diff_route"
                else:
                    pair_type = "diff_family"
                curve = base.pair_curve(seqs[left], seqs[right])
                pair_type_curves[pair_type].append([float(x) for x in curve])
                pair_type_scalars[pair_type].append({"question_id": question_id, **scalar_summary(curve)})

    return {
        "pair_type_curves": pair_type_curves,
        "pair_type_scalars": pair_type_scalars,
    }


def plot_global_within_between_gap_progress01(question_rows: list[dict], out_path: Path) -> dict[str, float]:
    multi_rows = [row for row in question_rows if int(row["cluster_count"]) >= 2 and int(row["correct_count"]) >= 2]
    within_curves = np.asarray([row["within_curve"] for row in multi_rows], dtype=np.float64)
    between_curves = np.asarray([row["between_curve"] for row in multi_rows], dtype=np.float64)
    gap_curves = between_curves - within_curves

    within_mean = within_curves.mean(axis=0)
    between_mean = between_curves.mean(axis=0)
    gap_mean = gap_curves.mean(axis=0)
    gap_std = gap_curves.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax = axes[0]
    ax.plot(PROGRESS_POINTS, within_mean, color="#287271", linewidth=2.4, label="same-route mean")
    ax.plot(PROGRESS_POINTS, between_mean, color="#c5283d", linewidth=2.4, label="different-route mean")
    ax.set_xlabel("progress")
    ax.set_ylabel("cosine distance")
    ax.set_title("Multi-cluster correct questions: same-route vs different-route")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(PROGRESS_POINTS, gap_mean, color="#ee964b", linewidth=2.4, label="gap = different-route - same-route")
    ax.fill_between(PROGRESS_POINTS, gap_mean - gap_std, gap_mean + gap_std, color="#ee964b", alpha=0.18)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xlabel("progress")
    ax.set_ylabel("distance gap")
    ax.set_title("0.1 progress split: separation margin")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    gap_midlate = [mean([float(gap_curves[idx_row][idx]) for idx in MIDLATE_INDICES]) for idx_row in range(len(multi_rows))]
    gap_late = [mean([float(gap_curves[idx_row][idx]) for idx in LATE_INDICES]) for idx_row in range(len(multi_rows))]
    return {
        "multi_question_count": len(multi_rows),
        "gap_midlate_mean": mean(gap_midlate),
        "gap_midlate_median": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.5)) if gap_midlate else 0.0,
        "gap_midlate_q25": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.25)) if gap_midlate else 0.0,
        "gap_midlate_q75": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.75)) if gap_midlate else 0.0,
        "gap_midlate_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_midlate]),
        "gap_late_mean": mean(gap_late),
        "gap_late_median": float(np.quantile(np.asarray(gap_late, dtype=np.float64), 0.5)) if gap_late else 0.0,
        "gap_late_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_late]),
    }


def plot_gap_histogram_progress01(question_rows: list[dict], out_path: Path) -> None:
    multi_rows = [row for row in question_rows if int(row["cluster_count"]) >= 2 and int(row["correct_count"]) >= 2]
    gap_midlate = []
    for row in multi_rows:
        gap_curve = [float(b) - float(w) for b, w in zip(row["between_curve"], row["within_curve"])]
        gap_midlate.append(mean([gap_curve[idx] for idx in MIDLATE_INDICES]))

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.hist(gap_midlate, bins=24, color="#ee964b", alpha=0.85, edgecolor="white")
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xlabel("mid-late separation margin")
    ax.set_ylabel("question count")
    ax.set_title("0.1 progress split: mid-late separation margin")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compute_ordering_stats(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    question_values = []
    for block in label_blocks:
        question_id = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = [
            idx
            for idx, row in by_question_answer[question_id].items()
            if row["correct"] == "1" and idx in labels
        ]
        if len(correct_indexes) < 2:
            continue

        seq_cache = {idx: base.answer_hidden_curve(question_id, idx) for idx in correct_indexes}

        type_to_values: dict[str, list[float]] = defaultdict(list)
        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                label_left = labels[left]
                label_right = labels[right]
                row_left = by_question_answer[question_id][left]
                row_right = by_question_answer[question_id][right]
                same_family = label_left["method_family"] == label_right["method_family"]
                same_route = row_left["cluster_label"] == row_right["cluster_label"]
                if same_family and same_route:
                    pair_type = "same_family_same_route"
                elif same_family and not same_route:
                    pair_type = "same_family_diff_route"
                else:
                    pair_type = "diff_family"
                curve = base.pair_curve(seq_cache[left], seq_cache[right])
                type_to_values[pair_type].append(mean([curve[idx] for idx in MIDLATE_INDICES]))

        question_values.append(
            {
                "question_id": question_id,
                "same_family_same_route": mean(type_to_values["same_family_same_route"]) if type_to_values["same_family_same_route"] else None,
                "same_family_diff_route": mean(type_to_values["same_family_diff_route"]) if type_to_values["same_family_diff_route"] else None,
                "diff_family": mean(type_to_values["diff_family"]) if type_to_values["diff_family"] else None,
            }
        )

    comparable_same = [row for row in question_values if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None]
    comparable_method = [
        row
        for row in question_values
        if row["diff_family"] is not None and any(row[key] is not None for key in ["same_family_same_route", "same_family_diff_route"])
    ]

    same_up = mean([1.0 if row["same_family_diff_route"] > row["same_family_same_route"] else 0.0 for row in comparable_same])
    method_up = mean(
        [
            1.0
            if row["diff_family"] > mean([row[key] for key in ["same_family_same_route", "same_family_diff_route"] if row[key] is not None])
            else 0.0
            for row in comparable_method
        ]
    )
    return {
        "question_values": question_values,
        "comparable_same_count": len(comparable_same),
        "comparable_method_count": len(comparable_method),
        "same_diff_gt_same_same_fraction": same_up,
        "diff_family_gt_same_family_fraction": method_up,
        "diff_family_gt_same_diff_fraction": mean(
            [1.0 if row["diff_family"] > row["same_family_diff_route"] else 0.0 for row in question_values if row["diff_family"] is not None and row["same_family_diff_route"] is not None]
        ),
    }


def filter_complete_label_blocks(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
) -> tuple[list[dict], list[dict]]:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    kept = []
    skipped = []
    for block in label_blocks:
        question_id = block["question_id"]
        label_indexes = {int(item["answer_index"]) for item in block.get("labels", [])}
        correct_indexes = {
            idx
            for idx, row in by_question_answer[question_id].items()
            if row["correct"] == "1"
        }
        missing = sorted(correct_indexes - label_indexes)
        if missing:
            skipped.append(
                {
                    "question_id": question_id,
                    "missing_correct_answer_indexes": missing,
                    "label_count": len(label_indexes),
                    "correct_count": len(correct_indexes),
                }
            )
            continue
        kept.append(block)
    return kept, skipped


def plot_ordering_stats(ordering_stats: dict, out_path: Path) -> None:
    labels = [
        "same-diff > same-same",
        "diff-family > same-family",
        "extra: diff-family > same-diff",
    ]
    values = [
        ordering_stats["same_diff_gt_same_same_fraction"],
        ordering_stats["diff_family_gt_same_family_fraction"],
        ordering_stats["diff_family_gt_same_diff_fraction"],
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    colors = ["#ee964b", "#c5283d", "#287271"]
    ax.bar(range(len(values)), values, color=colors, width=0.68)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0.0, 1.0)
    for idx, value in enumerate(values):
        ax.text(idx, min(0.98, value + 0.03), f"{value * 100:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("question fraction")
    ax.set_title("500 labeled questions: per-question ordering rate")
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pair_type_curves_500(pair_type_curves: dict[str, list[list[float]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        ax.plot(
            base.DENSE_PROGRESS,
            curve_mean,
            linewidth=2.4,
            color=base.PAIR_TYPE_COLORS[pair_type],
            label={
                "same_family_same_route": f"same family + same route (n={len(curves)})",
                "same_family_diff_route": f"same family + different route (n={len(curves)})",
                "diff_family": f"different family (n={len(curves)})",
            }[pair_type],
        )
        ax.fill_between(
            base.DENSE_PROGRESS,
            curve_mean - curve_std,
            curve_mean + curve_std,
            color=base.PAIR_TYPE_COLORS[pair_type],
            alpha=0.16,
        )
    ax.set_xlabel("progress")
    ax.set_ylabel("pair cosine distance")
    ax.set_title("500 labeled questions: pair distance curves by semantic relation")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pair_type_summary_500(pair_type_scalars: dict[str, list[dict[str, float]]], out_path: Path) -> dict[str, dict[str, float]]:
    metrics = ["early", "midlate", "late", "endpoint"]
    summary = {}
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2))
    for metric_idx, metric in enumerate(metrics):
        ax = axes[metric_idx]
        heights = []
        colors = []
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            rows = pair_type_scalars[pair_type]
            values = [float(row[metric]) for row in rows]
            summary.setdefault(pair_type, {})[metric] = mean(values)
            heights.append(mean(values))
            colors.append(base.PAIR_TYPE_COLORS[pair_type])
        ax.bar(range(len(heights)), heights, color=colors, width=0.72)
        ax.set_xticks(range(len(heights)))
        ax.set_xticklabels(["same/same", "same/diff", "diff"], rotation=0)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("500 labeled questions: average pair distance summaries", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def build_markdown(
    global_stats: dict[str, float],
    pair_stats: dict,
    pair_type_summary: dict[str, dict[str, float]],
    ordering_stats: dict,
    question_curve_rows: list[dict],
    case_bundle: list[dict],
    label_question_count: int,
    skipped_blocks: list[dict],
) -> str:
    rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows.append(
            [
                base.PAIR_TYPE_LABELS_ZH[pair_type],
                str(len(pair_stats["pair_type_scalars"][pair_type])),
                fmt(pair_type_summary[pair_type]["early"]),
                fmt(pair_type_summary[pair_type]["midlate"]),
                fmt(pair_type_summary[pair_type]["late"]),
                fmt(pair_type_summary[pair_type]["endpoint"], 4),
            ]
        )

    lines: list[str] = []
    lines.append("# 500 题语义版 Pair 曲线报告（0.1 长度分段版）")
    lines.append("")
    lines.append("这份文档只做一件事：把 `09_semantic_pair_report_500q.md` 的语义三分类改成 `0.1` 长度分段口径，再扩成真正的 `500` 题版本。")
    lines.append("")
    lines.append("这里的口径是：")
    lines.append("")
    lines.append("- 每道题把 `8` 个 rollout 一起送进 LLM，统一标注 `method_family`。")
    lines.append("- 只在正确 rollout 之间做 pair。")
    lines.append("- pair 类型分三类：")
    lines.append("  - `同方法同走法`：`method_family` 相同，hidden cluster 也相同。")
    lines.append("  - `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。")
    lines.append("  - `不同方法`：`method_family` 不同。")
    lines.append("")
    lines.append("## 1. 这次的语义分析已经是 500 题口径")
    lines.append("")
    lines.append(md_table(
        ["量", "数值"],
        [
            ["LLM 标注题数", str(label_question_count)],
            ["用于语义 pair 统计的题数", str(label_question_count - len(skipped_blocks))],
            ["因缺失标签而跳过的题数", str(len(skipped_blocks))],
            ["全量题数", "500"],
            ["全量 rollout 数", "4000"],
            ["正确 rollout 数", "2806"],
            ["自动成多簇的正确题数", str(int(global_stats["multi_question_count"]))],
        ],
    ))
    lines.append("")
    lines.append("所以这次不再是 `24` 道题语义样本的趋势图，而是把 method family 的语义层直接扩到了整批 500 题。")
    if skipped_blocks:
        lines.append("")
        lines.append("这批里有极少数题因为 LLM 返回缺标签而被自动跳过，不进入三类 pair 统计。当前实际跳过的是：")
        lines.append("")
        for item in skipped_blocks:
            miss = ", ".join(f"A{idx}" for idx in item["missing_correct_answer_indexes"])
            lines.append(f"- `{item['question_id']}`：缺失 `{miss}` 的语义标签")
    lines.append("")
    lines.append("## 2. 500 题语义 pair 的 progress 曲线")
    lines.append("")
    lines.append("![](plots_progress01/labeled500_pair_type_curves_progress01.png)")
    lines.append("")
    lines.append("图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append("这张图现在对应的是全量 `500` 题标注后的正确 pair。它回答的是：在真正扩到 500 题后，hidden distance 的三层结构还成不成立。")
    lines.append("")
    lines.append("- `同方法同走法` 最低，说明同一路线内主要是小扰动。")
    lines.append("- `同方法不同走法` 更高，说明组织方式 / 动作组合的变化已经能稳定拉开 hidden route。")
    lines.append("- `不同方法` 最高，说明高层程序变化通常会带来更大的整体分离。")
    lines.append("")
    lines.append("但这张图仍然是把所有 pair 直接混在一起平均，所以会受不同题目尺度不同的影响。下面几张新图专门改成“先题内比较，再跨题汇总”的口径。")
    lines.append("")
    lines.append("## 2.1 先看题内均值曲线，再跨题平均")
    lines.append("")
    lines.append("![](plots_progress01/labeled500_pair_type_curves_question_avg_progress01.png)")
    lines.append("")
    lines.append("这张图不是直接把所有 pair 混起来平均，而是：")
    lines.append("")
    lines.append("- 先在每道题内部，分别求三类 pair 的题内均值曲线。")
    lines.append("- 再把“题”作为单位做跨题平均。")
    lines.append("")
    lines.append("这样就避免了某些 pair 数量特别多的题把总体趋势压歪，也更符合“先题内比较，再全部加起来”的口径。")
    lines.append("")
    lines.append("## 2.2 逐 progress 看：有多少题满足题内不等式")
    lines.append("")
    lines.append("![](plots_progress01/labeled500_ordering_fraction_curve_progress01.png)")
    lines.append("")
    lines.append("这张图最重要。它在每个 progress 点上都先做题内比较，再统计成立比例：")
    lines.append("")
    lines.append("- 橙线：有多少题满足 `同方法不同走法 > 同方法同走法`")
    lines.append("- 红线：有多少题满足 `不同方法 > 同方法`")
    lines.append("- 绿线：额外展示，有多少题满足 `不同方法 > 同方法不同走法`")
    lines.append("")
    lines.append("如果你要展示“这种规律不是平均出来的幻觉，而是逐题里经常成立”，这张图比原始均值曲线更硬。")
    lines.append("")
    lines.append("## 2.3 直接看题内 gap，而不是看原始距离")
    lines.append("")
    lines.append("![](plots_progress01/labeled500_question_internal_gap_curve_progress01.png)")
    lines.append("")
    lines.append("这里把题内差值直接画出来：")
    lines.append("")
    lines.append("- `gap1 = 同方法不同走法 - 同方法同走法`")
    lines.append("- `gap2 = 不同方法 - 同方法`")
    lines.append("")
    lines.append("这样每道题都会先减掉自己的基线距离，弱化“不同题本身距离尺度不同”这个问题。")
    lines.append("")
    lines.append("## 3. 500 题语义 pair 的标量摘要")
    lines.append("")
    lines.append("![](plots_progress01/labeled500_pair_type_summary_progress01.png)")
    lines.append("")
    lines.append(md_table(
        ["Pair 类型", "Pair 数", "前段均值", "中后段均值", "后段均值", "终点均值"],
        rows,
    ))
    lines.append("")
    lines.append("这张表最值得看的还是中后段：")
    lines.append("")
    lines.append(f"- `同方法同走法`：`{fmt(pair_type_summary['same_family_same_route']['midlate'])}`")
    lines.append(f"- `同方法不同走法`：`{fmt(pair_type_summary['same_family_diff_route']['midlate'])}`")
    lines.append(f"- `不同方法`：`{fmt(pair_type_summary['diff_family']['midlate'])}`")
    lines.append("")
    lines.append("如果第二类已经明显高于第一类，就说明“组织方式差异本身就是探索”这个观点在 500 题上成立，而不只是个别例子。")
    lines.append("")
    lines.append("更关键的是，这里 `同方法不同走法` 的中后段均值 `" + fmt(pair_type_summary['same_family_diff_route']['midlate']) + "` 甚至略高于 `不同方法` 的 `" + fmt(pair_type_summary['diff_family']['midlate']) + "`。这说明在 500 题总体上，最稳定的分叉并不是“换方法一定最远”，而是“同方法下的新动作组合已经足够把 hidden route 稳定拉开”。")
    lines.append("")
    lines.append("## 4. 不只看均值：逐题排序在多少题里成立")
    lines.append("")
    lines.append("![](plots_progress01/labeled500_pair_type_ordering_progress01.png)")
    lines.append("")
    lines.append(md_table(
        ["检验", "可比较题数", "成立占比"],
        [
            ["同方法不同走法 > 同方法同走法", str(ordering_stats["comparable_same_count"]), fmt(ordering_stats["same_diff_gt_same_same_fraction"] * 100, 1) + "%"],
            ["不同方法 > 同方法", str(ordering_stats["comparable_method_count"]), fmt(ordering_stats["diff_family_gt_same_family_fraction"] * 100, 1) + "%"],
            ["额外：不同方法 > 同方法不同走法", str(len([row for row in ordering_stats["question_values"] if row["diff_family"] is not None and row["same_family_diff_route"] is not None])), fmt(ordering_stats["diff_family_gt_same_diff_fraction"] * 100, 1) + "%"],
        ],
    ))
    lines.append("")
    lines.append("这一步比只看均值更硬。因为它直接问：")
    lines.append("")
    lines.append("- 逐题来看，动作组合差异是不是经常真的比同路扰动更远？")
    lines.append("- 逐题来看，不同方法是不是经常又比动作组合差异更远？")
    lines.append("")
    lines.append("从这组数里可以直接读出两个结论：")
    lines.append("")
    lines.append("- 第一条几乎总成立：`" + fmt(ordering_stats["same_diff_gt_same_same_fraction"] * 100, 1) + "%`。这说明“同方法不同走法”几乎总比“同方法同走法”更远。")
    lines.append("- 第二条只成立 `"+ fmt(ordering_stats["diff_family_gt_same_diff_fraction"] * 100, 1) + "%`。这说明在数学题里，“不同方法”并不稳定地比“同方法不同走法”更远。")
    lines.append("")
    lines.append("所以更准确的说法不是“方法探索最强，组织探索次之”，而是：")
    lines.append("")
    lines.append("> **在 500 题上，最稳定、最普遍的探索形态其实是同方法下的新动作组合。**")
    lines.append("")
    lines.append("这和上面的逐 progress 成立率曲线是统一的：橙线如果长期高于 `0.5` 甚至接近 `1.0`，说明“同方法不同走法 > 同方法同走法”不是局部现象，而是大量题目都成立。")
    lines.append("")
    lines.append("## 5. 这和 500 题几何规律怎么对上")
    lines.append("")
    lines.append("![](plots_progress01/global_within_between_gap_curve_progress01.png)")
    lines.append("")
    lines.append("图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append("几何层面，500 题里 `223` 道多簇正确题的中后段分离余量均值是 `" + fmt(global_stats["gap_midlate_mean"]) + "`，正值占比是 `" + fmt(global_stats["gap_midlate_positive_fraction"] * 100, 1) + "%`。")
    lines.append("")
    lines.append("语义层面，这次的 500 题标注又告诉我们：这种分离并不只对应“完全不同的方法”，还大量对应“同方法下的不同动作组合”。而且从逐题排序看，后者比前者更稳定。")
    lines.append("")
    lines.append("所以更准确的表述应该是：")
    lines.append("")
    lines.append("> hidden exploration 在数学题里，经常不是‘换一套大方法’，而是‘沿同一高层方法走出新的动作组合路线’；而且后者在 500 题上更稳定。")
    lines.append("")
    lines.append("## 6. 先看几道题内三类均值曲线")
    lines.append("")
    lines.append("下面这几张图都只做一件事：在**单题内部**把三类 pair 的题内均值曲线画出来。这样可以直观看到“单题内到底有没有分层”，而不是只看全局平均。")
    lines.append("")
    for qid in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        lines.append(f"### `{qid}` 题内三类均值曲线")
        lines.append("")
        lines.append(f"![](plots_progress01/{qid}_tri_type_question_curve_progress01.png)")
        lines.append("")
        lines.append("如果一题内部就能看到 `同方法同走法` 最低、`同方法不同走法` 更高、`不同方法` 再更高，那么这题就是很强的“题内先成立”的证据。")
        lines.append("")
    lines.append("## 7. 三道经典题仍然只作为例子，不再承担全局结论")
    lines.append("")
    lines.append("下面三道题现在只负责帮助直观理解，不再承担“全局趋势证明”的责任。全局趋势已经由前面的 `500` 题图和表给出。")
    lines.append("")
    for idx, case in enumerate(case_bundle, start=1):
        qid = case["question_id"]
        title = next(item["title_zh"] for item in base.CASE_CONFIG if item["question_id"] == qid)
        lines.append(f"### 7.{idx} `{qid}`：{title}")
        lines.append("")
        lines.append("> " + case["question_text"])
        lines.append("")
        for pair in case["pairs"]:
            lines.append(f"#### {base.CASE_PAIR_NAME_ZH.get(pair['name'], pair['name'])}：A{pair['answers'][0]} vs A{pair['answers'][1]}")
            lines.append("")
            lines.append(f"![](plots_progress01/{pair['trajectory_plot']})")
            lines.append("")
        lines.append(f"![](plots_progress01/{qid}_pair_intuitive.png)")
        lines.append("")
    lines.append("## 8. 这对 intrinsic reward 的意义")
    lines.append("")
    lines.append("这次扩到 500 题以后，reward 的解释更清楚了：")
    lines.append("")
    lines.append("- `Whole NN` 奖励的是组内不要塌成复制品。")
    lines.append("- `Local MidLate 2NN` 奖励的是中后段走出替代路线。")
    lines.append("- 这条替代路线既可能是不同方法，也可能只是同方法下的新动作组合。")
    lines.append("- `classifier(prefix)` 负责判断这条探索到当前为止是否仍有效，而不是负责定义探索本身。")
    lines.append("")
    lines.append("因此，如果你后面做 GRPO，这里最值得奖励的不是“最长”或者“最远终点”，而是：")
    lines.append("")
    lines.append("> 在同一道题的一组 rollout 里，某条正确轨迹是否在中后段持续走出一条新的有效动作组合路线。")
    lines.append("")
    return "\n".join(lines) + "\n"


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    addition = "- [16_semantic_pair_report_500q_progress01.md](16_semantic_pair_report_500q_progress01.md)\n"
    if addition in text:
        return
    text += addition
    base.write_text(readme_path, text)


def main() -> None:
    if not FULL_LABELS_PATH.exists():
        raise FileNotFoundError(f"Missing full label file: {FULL_LABELS_PATH}")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    answer_rows = base.read_csv(base.ANSWER_METRICS_PATH)
    label_blocks = base.read_json(FULL_LABELS_PATH)
    usable_label_blocks, skipped_blocks = filter_complete_label_blocks(answer_rows, label_blocks)
    question_rows = recompute_question_rows(answer_rows)

    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    global_stats = plot_global_within_between_gap_progress01(question_rows, PLOTS_DIR / "global_within_between_gap_curve_progress01.png")
    plot_gap_histogram_progress01(question_rows, PLOTS_DIR / "global_gap_midlate_histogram_progress01.png")

    pair_stats = compute_pair_type_stats_progress01(answer_rows, usable_label_blocks)
    question_curve_rows = base.compute_question_pair_type_curve_rows(answer_rows, usable_label_blocks, base.answer_hidden_curve)
    plot_pair_type_curves_500(pair_stats["pair_type_curves"], PLOTS_DIR / "labeled500_pair_type_curves_progress01.png")
    base.plot_question_level_pair_type_curves(
        question_curve_rows,
        base.DENSE_PROGRESS,
        PLOTS_DIR / "labeled500_pair_type_curves_question_avg_progress01.png",
        "500 labeled questions: 0.1 progress split, question-first average",
    )
    ordering_fraction_rows = base.compute_progress_ordering_fraction_rows(question_curve_rows)
    base.plot_progress_ordering_fraction_curves(
        ordering_fraction_rows,
        base.DENSE_PROGRESS,
        PLOTS_DIR / "labeled500_ordering_fraction_curve_progress01.png",
        "500 labeled questions: 0.1 progress split, within-question ordering fraction",
    )
    base.plot_question_gap_curves(
        question_curve_rows,
        base.DENSE_PROGRESS,
        PLOTS_DIR / "labeled500_question_internal_gap_curve_progress01.png",
        "500 labeled questions: 0.1 progress split, within-question gap curves",
    )
    pair_type_summary = plot_pair_type_summary_500(pair_stats["pair_type_scalars"], PLOTS_DIR / "labeled500_pair_type_summary_progress01.png")
    ordering_stats = compute_ordering_stats(answer_rows, usable_label_blocks)
    plot_ordering_stats(ordering_stats, PLOTS_DIR / "labeled500_pair_type_ordering_progress01.png")

    label_lookup = {row["question_id"]: row for row in usable_label_blocks}
    case_bundle = []
    for question_id in base.ALL_CASE_TRAJECTORY_IDS:
        base.redraw_case_trajectory(question_id, by_question_answer, PLOTS_DIR / f"{question_id}_trajectory.png")
    for case_cfg in base.CASE_CONFIG:
        case_data = base.build_case_data(case_cfg["question_id"], label_lookup[case_cfg["question_id"]], by_question_answer)
        for pair in case_data["pairs"]:
            base.plot_case_pair_trajectory(case_data, pair, PLOTS_DIR / pair["trajectory_plot"])
        base.plot_case_pair_curves(case_data, PLOTS_DIR / f"{case_cfg['question_id']}_pair_intuitive.png")
        case_bundle.append(case_data)
    for question_id in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        if question_id not in label_lookup:
            continue
        tri_row = base.build_single_question_pair_type_curve_row(question_id, answer_rows, label_lookup[question_id], base.answer_hidden_curve)
        base.plot_single_question_pair_type_curve(
            tri_row,
            base.DENSE_PROGRESS,
            PLOTS_DIR / f"{question_id}_tri_type_question_curve_progress01.png",
            f"{question_id}: 0.1 progress split, within-question pair-type mean curves",
        )

    markdown = build_markdown(global_stats, pair_stats, pair_type_summary, ordering_stats, question_curve_rows, case_bundle, len(label_blocks), skipped_blocks)
    base.write_text(DOC_PATH, markdown)

    summary = {
        "global_stats": global_stats,
        "pair_type_summary": pair_type_summary,
        "ordering_stats": ordering_stats,
        "label_question_count": len(label_blocks),
        "usable_label_question_count": len(usable_label_blocks),
        "skipped_blocks": skipped_blocks,
    }
    base.write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2))
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    update_readme()


if __name__ == "__main__":
    main()
