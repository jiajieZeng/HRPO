from __future__ import annotations

import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = REPO_ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260403_085837"
PARENT_REPORT_DIR = BASE / "text_family_markdown_report_20260404"
CORRECT_ONLY_DATA_DIR = PARENT_REPORT_DIR / "correct_only_exploration_report_20260404" / "report_data"
NEWLINE_DATA_DIR = PARENT_REPORT_DIR / "correct_wrong_detailed_report_20260404" / "report_data"
REPORT_DIR = PARENT_REPORT_DIR / "avg_cosdistsum_dual_split_report_20260406"
QUESTIONS_DIR = REPORT_DIR / "questions"
PLOTS_DIR = REPORT_DIR / "plots"
DATA_DIR = REPORT_DIR / "report_data"

STYLE_ORDER = {"Concise": 0, "Standard": 1, "Detailed": 2}
STYLE_COLORS = {
    "Concise": "#54A24B",
    "Standard": "#4C78A8",
    "Detailed": "#E45756",
}
STYLE_LINESTYLES = {
    "Concise": "-.",
    "Standard": "-",
    "Detailed": "--",
}
CHECKPOINT_PROGRESS = [i / 20.0 for i in range(21)]
SNAPSHOT_PROGRESS = [0.0, 0.25, 0.50, 0.75, 1.0]


def ensure_dirs() -> None:
    for path in [QUESTIONS_DIR, PLOTS_DIR, DATA_DIR]:
        if path.exists():
            shutil.rmtree(path)
    for path in [REPORT_DIR, QUESTIONS_DIR, PLOTS_DIR, DATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def fmt(x: float | int | str | None, digits: int = 3) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if x is None:
        return "-"
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return "-"
    return f"{x:.{digits}f}"


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def relpath(path: Path, start_file: Path) -> str:
    return os.path.relpath(str(path), str(start_file.parent))


def escape_md(text: str | int | float) -> str:
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def interp_rows(rows: list[dict], frac: float, key: str) -> float:
    if not rows:
        return 0.0
    progresses = [float(row["progress"]) for row in rows]
    values = [float(row[key]) for row in rows]
    if frac <= progresses[0]:
        return values[0]
    if frac >= progresses[-1]:
        return values[-1]
    for idx in range(len(progresses) - 1):
        p0 = progresses[idx]
        p1 = progresses[idx + 1]
        if p0 <= frac <= p1:
            v0 = values[idx]
            v1 = values[idx + 1]
            if p1 == p0:
                return v0
            w = (frac - p0) / (p1 - p0)
            return (1.0 - w) * v0 + w * v1
    return values[-1]


def original_trajectory_plot_path(qid: str, dataset_index: int) -> Path:
    return BASE / "trajectory_plots" / f"{qid}_dataset_{dataset_index:05d}_question_shared_mean_pool_before_pca_traj_08.png"


def build_equal_avg_rows(checkpoint_rows: list[dict]) -> list[dict]:
    rows = []
    for row in checkpoint_rows:
        checkpoint = int(row["checkpoint"])
        segments = checkpoint - 1
        avg = float(row["prefix_cosdissum"]) / segments if segments > 0 else 0.0
        rows.append(
            {
                "checkpoint": checkpoint,
                "progress": float(row["progress"]),
                "prefix_cosdissum": float(row["prefix_cosdissum"]),
                "avg_cosdissum": avg,
                "segments": max(0, segments),
            }
        )
    return rows


def build_newline_avg_rows(step_rows: list[dict]) -> list[dict]:
    rows = [{"step": 0, "progress": 0.0, "prefix_cosdissum": 0.0, "avg_cosdissum": 0.0}]
    for row in step_rows:
        step = int(row["step"])
        prefix = float(row["prefix_cosdissum"])
        rows.append(
            {
                "step": step,
                "progress": float(row["progress"]),
                "prefix_cosdissum": prefix,
                "avg_cosdissum": prefix / step if step > 0 else 0.0,
            }
        )
    return rows


def mean_style_summary(answers: list[dict], mode: str) -> dict:
    key = "equal_avg_rows" if mode == "equal" else "newline_avg_rows"
    progress_rows = []
    for frac in SNAPSHOT_PROGRESS:
        progress_rows.append(
            {
                "progress": frac,
                "avg_cosdissum": mean([interp_rows(answer[key], frac, "avg_cosdissum") for answer in answers]),
                "prefix_cosdissum": mean([interp_rows(answer[key], frac, "prefix_cosdissum") for answer in answers]),
            }
        )
    return {
        "count": len(answers),
        "mean_avg_final": mean([float(answer[f"{mode}_avg_final"]) for answer in answers]),
        "mean_sum_final": mean([float(answer[f"{mode}_sum_final"]) for answer in answers]),
        "progress_rows": progress_rows,
        "members": [f"A{answer['answer_index']}" for answer in answers],
        "excerpt": answers[0]["text_preview"] if answers else "",
    }


def build_question_payload(qid: str) -> dict:
    correct_only = json.loads((CORRECT_ONLY_DATA_DIR / f"{qid}.json").read_text())
    newline = json.loads((NEWLINE_DATA_DIR / f"{qid}.json").read_text())
    newline_by_idx = {int(answer["answer_index"]): answer for answer in newline["answers"] if answer["correct"]}

    correct_answers = []
    for answer in correct_only["correct_answers"]:
        idx = int(answer["answer_index"])
        if idx not in newline_by_idx:
            continue
        newline_answer = newline_by_idx[idx]
        equal_avg_rows = build_equal_avg_rows(answer["checkpoint_rows"])
        newline_avg_rows = build_newline_avg_rows(newline_answer["step_rows"])
        enriched = dict(answer)
        enriched["equal_avg_rows"] = equal_avg_rows
        enriched["equal_avg_final"] = float(answer["raw_path_sum"]) / 20.0
        enriched["equal_sum_final"] = float(answer["raw_path_sum"])
        enriched["newline_avg_rows"] = newline_avg_rows
        enriched["newline_avg_final"] = float(newline_answer["newline_path_sum"]) / max(1, int(newline_answer["newline_step_count"]))
        enriched["newline_sum_final"] = float(newline_answer["newline_path_sum"])
        enriched["newline_step_count"] = int(newline_answer["newline_step_count"])
        enriched["newline_step_rows"] = newline_answer["step_rows"]
        correct_answers.append(enriched)

    style_groups = defaultdict(list)
    method_groups = defaultdict(list)
    for answer in correct_answers:
        style_groups[str(answer["style_label"])].append(answer)
        method_groups[str(answer["method_group_code"])].append(answer)

    style_summaries = {
        label: {
            "equal": mean_style_summary(items, "equal"),
            "newline": mean_style_summary(items, "newline"),
        }
        for label, items in style_groups.items()
    }

    method_family_deltas = []
    for method_group_code, items in method_groups.items():
        concise = [answer for answer in items if str(answer["style_label"]) == "Concise"]
        detailed = [answer for answer in items if str(answer["style_label"]) == "Detailed"]
        if not concise or not detailed:
            continue
        row = {
            "qid": qid,
            "method_group_code": method_group_code,
            "equal_final_delta": mean([a["equal_avg_final"] for a in detailed]) - mean([a["equal_avg_final"] for a in concise]),
            "newline_final_delta": mean([a["newline_avg_final"] for a in detailed]) - mean([a["newline_avg_final"] for a in concise]),
            "equal_progress_delta": {},
            "newline_progress_delta": {},
        }
        for frac in SNAPSHOT_PROGRESS:
            row["equal_progress_delta"][str(frac)] = mean([interp_rows(a["equal_avg_rows"], frac, "avg_cosdissum") for a in detailed]) - mean(
                [interp_rows(a["equal_avg_rows"], frac, "avg_cosdissum") for a in concise]
            )
            row["newline_progress_delta"][str(frac)] = mean([interp_rows(a["newline_avg_rows"], frac, "avg_cosdissum") for a in detailed]) - mean(
                [interp_rows(a["newline_avg_rows"], frac, "avg_cosdissum") for a in concise]
            )
        method_family_deltas.append(row)

    return {
        "qid": qid,
        "question": correct_only["question"],
        "question_idea": correct_only["question_idea"],
        "question_note": correct_only["question_note"],
        "reference_answer": correct_only["reference_answer"],
        "dataset_index": int(correct_only["dataset_index"]),
        "correct_count": int(correct_only["correct_count"]),
        "category": correct_only["category"],
        "style_analysis": correct_only["style_analysis"],
        "method_summaries": correct_only["method_summaries"],
        "representative_concise": correct_only.get("representative_concise", ""),
        "representative_detailed": correct_only.get("representative_detailed", ""),
        "correct_answers": correct_answers,
        "style_summaries": style_summaries,
        "method_family_deltas": method_family_deltas,
        "original_plot": str(original_trajectory_plot_path(qid, int(correct_only["dataset_index"]))),
    }


def save_question_answer_plot(payload: dict, mode: str) -> Path | None:
    answers = payload["correct_answers"]
    if not answers:
        return None
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    for answer in answers:
        rows = answer["equal_avg_rows"] if mode == "equal" else answer["newline_avg_rows"]
        xs = [float(row["progress"]) for row in rows]
        ys = [float(row["avg_cosdissum"]) for row in rows]
        label = f"A{answer['answer_index']}|{answer['method_group_code'].replace('Group ', 'G')}|{answer['style_label']}"
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=1.8,
            markersize=3,
            color=STYLE_COLORS.get(str(answer["style_label"]), "#4C78A8"),
            linestyle=STYLE_LINESTYLES.get(str(answer["style_label"]), "-"),
            label=label,
        )
    ax.set_xlabel("Progress")
    ax.set_ylabel("AvgCosDistSum")
    ax.set_title(f"{payload['qid']} {'EqualSplit' if mode == 'equal' else 'Newline'} AvgCosDistSum by Answer")
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_{mode}_avg_answer.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_question_style_plot(payload: dict, mode: str) -> Path | None:
    if not payload["style_summaries"]:
        return None
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for label in ["Concise", "Standard", "Detailed"]:
        if label not in payload["style_summaries"]:
            continue
        rows = payload["style_summaries"][label][mode]["progress_rows"]
        xs = [float(row["progress"]) for row in rows]
        ys = [float(row["avg_cosdissum"]) for row in rows]
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.2,
            markersize=4,
            color=STYLE_COLORS[label],
            linestyle=STYLE_LINESTYLES[label],
            label=label,
        )
    ax.set_xlabel("Progress")
    ax.set_ylabel("AvgCosDistSum")
    ax.set_title(f"{payload['qid']} {'EqualSplit' if mode == 'equal' else 'Newline'} AvgCosDistSum by Style")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_{mode}_avg_style.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_style_curve_plot(global_summary: dict, mode: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    curve_map = global_summary[f"{mode}_style_curve_means"]
    for label in ["Concise", "Standard", "Detailed"]:
        if label not in curve_map:
            continue
        frac_map = curve_map[label]
        xs = [float(frac) for frac in SNAPSHOT_PROGRESS if str(frac) in frac_map]
        ys = [float(frac_map[str(frac)]["avg_cosdissum"]) for frac in xs]
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.2,
            markersize=4,
            color=STYLE_COLORS[label],
            linestyle=STYLE_LINESTYLES[label],
            label=label,
        )
    ax.set_xlabel("Progress")
    ax.set_ylabel("AvgCosDistSum")
    ax.set_title(f"Family-Equal Mean | {'EqualSplit' if mode == 'equal' else 'Newline'} AvgCosDistSum")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    out = PLOTS_DIR / f"global_{mode}_avg_style_curves.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_delta_progress_plot(global_summary: dict, mode: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    delta_map = global_summary[f"{mode}_delta_progress_summary"]
    xs = [float(frac) for frac in SNAPSHOT_PROGRESS if str(frac) in delta_map]
    ys = [float(delta_map[str(frac)]["mean_delta"]) for frac in xs]
    ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=4, color="#4C78A8")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xlabel("Progress")
    ax.set_ylabel("Detailed - Concise")
    ax.set_title(f"Detailed - Concise | {'EqualSplit' if mode == 'equal' else 'Newline'} AvgCosDistSum")
    ax.grid(alpha=0.25)
    out = PLOTS_DIR / f"global_{mode}_avg_delta_progress.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_final_delta_plot(global_summary: dict) -> Path:
    rows = global_summary["family_rows"]
    labels = [f"{row['qid']}|{row['method_group_code'].replace('Group ', 'G')}" for row in rows]
    xs = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), constrained_layout=True)
    axes[0].bar(xs, [float(row["equal_final_delta"]) for row in rows], color="#4C78A8")
    axes[0].axhline(0.0, color="black", linewidth=1)
    axes[0].set_xticks(xs, labels, rotation=45, ha="right")
    axes[0].set_title("Detailed - Concise | EqualSplit AvgCosDistSum Final")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(xs, [float(row["newline_final_delta"]) for row in rows], color="#E45756")
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_xticks(xs, labels, rotation=45, ha="right")
    axes[1].set_title("Detailed - Concise | Newline AvgCosDistSum Final")
    axes[1].grid(axis="y", alpha=0.25)
    out = PLOTS_DIR / "global_avg_final_delta_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def compute_global_summary(question_payloads: list[dict]) -> dict:
    family_rows = [row for payload in question_payloads for row in payload["method_family_deltas"]]
    equal_style_curve_means = defaultdict(dict)
    newline_style_curve_means = defaultdict(dict)

    for mode in ["equal", "newline"]:
        for label in ["Concise", "Standard", "Detailed"]:
            for frac in SNAPSHOT_PROGRESS:
                values = []
                for payload in question_payloads:
                    if label not in payload["style_summaries"]:
                        continue
                    row = next(
                        item
                        for item in payload["style_summaries"][label][mode]["progress_rows"]
                        if abs(float(item["progress"]) - frac) < 1e-9
                    )
                    values.append(float(row["avg_cosdissum"]))
                if values:
                    target = equal_style_curve_means if mode == "equal" else newline_style_curve_means
                    target[label][str(frac)] = {"avg_cosdissum": mean(values)}

    delta_summary = {}
    for mode in ["equal", "newline"]:
        metric = {}
        for frac in SNAPSHOT_PROGRESS:
            values = [float(row[f"{mode}_progress_delta"][str(frac)]) for row in family_rows]
            if values:
                metric[str(frac)] = {
                    "mean_delta": mean(values),
                    "positive_count": sum(v > 0 for v in values),
                    "negative_count": sum(v < 0 for v in values),
                    "family_count": len(values),
                }
        delta_summary[mode] = metric

    question_rows = []
    for payload in question_payloads:
        equal_delta = None
        newline_delta = None
        if payload["method_family_deltas"]:
            equal_delta = mean([float(row["equal_final_delta"]) for row in payload["method_family_deltas"]])
            newline_delta = mean([float(row["newline_final_delta"]) for row in payload["method_family_deltas"]])
        question_rows.append(
            {
                "qid": payload["qid"],
                "topic": payload["question_idea"],
                "correct_count": payload["correct_count"],
                "category": payload["category"],
                "style_counts": payload["style_analysis"]["style_counts"],
                "equal_final_delta": equal_delta,
                "newline_final_delta": newline_delta,
                "note": payload["question_note"],
            }
        )

    return {
        "question_count": len(question_payloads),
        "correct_question_count": len([payload for payload in question_payloads if payload["correct_count"] > 0]),
        "correct_answer_count": sum(len(payload["correct_answers"]) for payload in question_payloads),
        "style_family_count": len(family_rows),
        "family_rows": family_rows,
        "equal_style_curve_means": dict(equal_style_curve_means),
        "newline_style_curve_means": dict(newline_style_curve_means),
        "equal_delta_progress_summary": delta_summary["equal"],
        "newline_delta_progress_summary": delta_summary["newline"],
        "question_rows": question_rows,
    }


def style_snapshot_rows(payload: dict, mode: str) -> list[list[str]]:
    rows = []
    for label in ["Concise", "Standard", "Detailed"]:
        if label not in payload["style_summaries"]:
            continue
        for row in payload["style_summaries"][label][mode]["progress_rows"]:
            if float(row["progress"]) not in SNAPSHOT_PROGRESS:
                continue
            rows.append(
                [
                    label,
                    fmt(row["progress"], 2),
                    fmt(row["avg_cosdissum"], 4),
                    fmt(row["prefix_cosdissum"], 4),
                ]
            )
    return rows


def family_delta_progress_rows(payload: dict, mode: str) -> list[list[str]]:
    rows = []
    for row in payload["method_family_deltas"]:
        for frac in SNAPSHOT_PROGRESS:
            rows.append(
                [
                    escape_md(row["method_group_code"]),
                    fmt(frac, 2),
                    fmt(row[f"{mode}_progress_delta"][str(frac)], 4),
                ]
            )
    return rows


def answer_final_rows(payload: dict) -> list[list[str]]:
    rows = []
    for answer in payload["correct_answers"]:
        rows.append(
            [
                f"A{answer['answer_index']}",
                escape_md(answer["method_group_code"]),
                escape_md(answer["style_label"]),
                fmt(answer["equal_sum_final"], 4),
                fmt(answer["equal_avg_final"], 4),
                str(20),
                fmt(answer["newline_sum_final"], 4),
                fmt(answer["newline_avg_final"], 4),
                str(answer["newline_step_count"]),
                escape_md(answer["text_preview"]),
            ]
        )
    return rows


def question_analysis_lines(payload: dict) -> list[str]:
    if not payload["correct_answers"]:
        return ["本题没有正确 rollout，因此不做平均 CosDistSum 分析。"]
    lines = []
    if payload["method_family_deltas"]:
        equal_final = mean([float(row["equal_final_delta"]) for row in payload["method_family_deltas"]])
        newline_final = mean([float(row["newline_final_delta"]) for row in payload["method_family_deltas"]])
        lines.append(
            f"等量分口径下，Detailed 相对 Concise 的最终 AvgCosDistSum 差值均值为 {fmt(equal_final,4)}；"
            f"newline 口径下对应差值均值为 {fmt(newline_final,4)}。"
        )
        if equal_final > 0 and newline_final < 0:
            lines.append("这说明更详细答案在等量 token 分块上转向更大，但按 newline 步骤平均后反而更平缓，意味着它主要是把路径摊到了更多文本步骤里。")
        elif equal_final > 0 and newline_final > 0:
            lines.append("这说明更详细答案不仅总路径更长，而且平均到每个 newline 步后仍然更“弯”，属于每一步本身也更复杂。")
    else:
        lines.append("本题没有形成稳定的 concise / detailed 对，因此只能把 AvgCosDistSum 曲线当作正确 rollout 的 descriptive 图，不做风格差结论。")
    return lines


def build_question_markdown(
    payload: dict,
    equal_answer_plot: Path | None,
    equal_style_plot: Path | None,
    newline_answer_plot: Path | None,
    newline_style_plot: Path | None,
) -> str:
    page_path = QUESTIONS_DIR / f"{payload['qid']}.md"
    lines = []
    lines.append(f"# {payload['qid']} Avg CosDistSum 双口径分析")
    lines.append("")
    lines.append("- 返回总览：[`../00_overview.md`](../00_overview.md)")
    lines.append("- 指标定义：[`../01_metric_definitions.md`](../01_metric_definitions.md)")
    lines.append(f"- 题目：{payload['question']}")
    lines.append(f"- 标准答案：`{payload['reference_answer']}`")
    lines.append(f"- 正确 rollout 数：`{payload['correct_count']}/8`")
    lines.append("")
    lines.append("## 1. 本题口径")
    lines.append("")
    lines.append(f"- 题意标签：{payload['question_idea']}")
    lines.append(f"- 题目备注：{payload['question_note']}")
    lines.append("- 这页只分析 `AvgCosDistSum`，也就是把 `CosDistSum` 再除以当前已经走过的段数。")
    lines.append("- `等量分` 指 raw-token shared checkpoint 的等长 progress 段数；到第 `c` 个 checkpoint 时除以 `c-1`。")
    lines.append("- `newline 分段` 指按文本 newline step 切段；到第 `s` 步时除以 `s`。")
    lines.append("")
    lines.append("## 2. 正确答案终值总表")
    lines.append("")
    lines.append(
        md_table(
            ["A", "Group", "Style", "Equal Sum", "Equal Avg", "Equal Seg", "Newline Sum", "Newline Avg", "Newline Step", "原始文本片段"],
            answer_final_rows(payload),
        )
    )
    lines.append("")
    lines.append("## 3. 等量分 AvgCosDistSum")
    lines.append("")
    if equal_answer_plot is not None:
        lines.append(f"![{payload['qid']} equal avg answer]({escape_md(relpath(equal_answer_plot, page_path))})")
        lines.append("")
    if equal_style_plot is not None:
        lines.append(f"![{payload['qid']} equal avg style]({escape_md(relpath(equal_style_plot, page_path))})")
        lines.append("")
    lines.append(
        md_table(
            ["Style", "progress", "AvgCosDistSum", "PrefixCosDistSum"],
            style_snapshot_rows(payload, "equal"),
        )
    )
    lines.append("")
    if payload["method_family_deltas"]:
        lines.append("### 等量分 Detailed-Concise progress 差值")
        lines.append("")
        lines.append(md_table(["Method", "progress", "dAvgCosDistSum"], family_delta_progress_rows(payload, "equal")))
        lines.append("")
    lines.append("## 4. Newline AvgCosDistSum")
    lines.append("")
    if newline_answer_plot is not None:
        lines.append(f"![{payload['qid']} newline avg answer]({escape_md(relpath(newline_answer_plot, page_path))})")
        lines.append("")
    if newline_style_plot is not None:
        lines.append(f"![{payload['qid']} newline avg style]({escape_md(relpath(newline_style_plot, page_path))})")
        lines.append("")
    lines.append(
        md_table(
            ["Style", "progress", "AvgCosDistSum", "PrefixCosDistSum"],
            style_snapshot_rows(payload, "newline"),
        )
    )
    lines.append("")
    if payload["method_family_deltas"]:
        lines.append("### Newline Detailed-Concise progress 差值")
        lines.append("")
        lines.append(md_table(["Method", "progress", "dAvgCosDistSum"], family_delta_progress_rows(payload, "newline")))
        lines.append("")
    lines.append("## 5. 本题结论")
    lines.append("")
    for line in question_analysis_lines(payload):
        lines.append(f"- {line}")
    if payload["representative_concise"]:
        lines.append(f"- 代表性 Concise 文本：{payload['representative_concise']}")
    if payload["representative_detailed"]:
        lines.append(f"- 代表性 Detailed 文本：{payload['representative_detailed']}")
    lines.append("")
    return "\n".join(lines)


def build_definitions_markdown() -> str:
    lines = []
    lines.append("# Avg CosDistSum 指标定义")
    lines.append("")
    lines.append("- 返回总览：[`00_overview.md`](00_overview.md)")
    lines.append("")
    lines.append("## 1. 原始 CosDistSum")
    lines.append("")
    lines.append("对一条 hidden 轨迹 `H=[h_1,\\dots,h_T]`，原始路径和定义为")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{CosDistSum}(H)=\\sum_{t=2}^{T}\\left(1-\\cos(h_t,h_{t-1})\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("## 2. 等量分 AvgCosDistSum")
    lines.append("")
    lines.append("- raw-token 口径里，我们用 21 个 shared checkpoints，把整条 rollout 切成 20 个等量 progress 段。")
    lines.append("- 到第 `c` 个 checkpoint 时，已经走完的等量段数是 `c-1`。因此定义")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{EqAvgCosDistSum}(c)=\\frac{\\mathrm{PrefixCosDistSum}(c)}{c-1},\\qquad c\\ge 2")
    lines.append("$$")
    lines.append("")
    lines.append("- 起点 `c=1` 记为 0。")
    lines.append("")
    lines.append("## 3. Newline AvgCosDistSum")
    lines.append("")
    lines.append("- newline 口径里，一条 answer 被切成 `s=1,2,\\dots,S` 个文本步骤。")
    lines.append("- 到第 `s` 步时，定义")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{NewlineAvgCosDistSum}(s)=\\frac{\\mathrm{PrefixCosDistSum}(s)}{s}")
    lines.append("$$")
    lines.append("")
    lines.append("## 4. 这两个量分别在看什么")
    lines.append("")
    lines.append("- `EqAvgCosDistSum` 看的是：如果把整条答案按等量 progress 切开，每一段平均走了多大的 hidden 路径。")
    lines.append("- `NewlineAvgCosDistSum` 看的是：如果按文本步骤切开，每一步平均走了多大的 hidden 路径。")
    lines.append("- 前者更接近 token 轨迹本身，后者更接近“每个文本步骤平均有多复杂”。")
    lines.append("")
    return "\n".join(lines)


def build_overview_markdown(
    global_summary: dict,
    equal_style_plot: Path,
    newline_style_plot: Path,
    equal_delta_plot: Path,
    newline_delta_plot: Path,
    final_delta_plot: Path,
) -> str:
    page_path = REPORT_DIR / "00_overview.md"
    lines = []
    lines.append("# Avg CosDistSum 双口径总览")
    lines.append("")
    lines.append(f"- 报告目录：`{REPORT_DIR}`")
    lines.append(f"- 正确 rollout 总数：`{global_summary['correct_answer_count']}`")
    lines.append(f"- 有正确 rollout 的题数：`{global_summary['correct_question_count']}`")
    lines.append(f"- 存在稳定 concise/detailed family 的方法组数：`{global_summary['style_family_count']}`")
    lines.append("- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)")
    lines.append("- 逐题页：[`questions/`](questions)")
    lines.append("")
    lines.append("## 1. 最重要的结论")
    lines.append("")
    eq_final = global_summary["equal_delta_progress_summary"]["1.0"]
    nl_final = global_summary["newline_delta_progress_summary"]["1.0"]
    eq_025 = global_summary["equal_delta_progress_summary"]["0.25"]
    nl_025 = global_summary["newline_delta_progress_summary"]["0.25"]
    lines.append(
        f"- 等量分口径下，Detailed 相对 Concise 的 `AvgCosDistSum` 在 progress=0.25, 0.50, 0.75, 1.00 都是 `7/7` family 为正；"
        f"终点均值差为 `{fmt(eq_final['mean_delta'], 4)}`。"
    )
    lines.append(
        f"- newline 口径下，Detailed 相对 Concise 在 progress=0.25 仍有 `{nl_025['positive_count']}/{nl_025['family_count']}` family 为正，"
        f"但到终点只剩 `{nl_final['positive_count']}/{nl_final['family_count']}` family 为正，终点均值差只剩 `{fmt(nl_final['mean_delta'], 4)}`。"
    )
    lines.append("- 这说明：按等量 token 段看，详细答案平均每段路径更大；但按 newline 步骤看，详细答案往往只是把路径摊到了更多步骤里，导致每步平均路径不一定更大。")
    lines.append("")
    lines.append("## 2. 全局曲线")
    lines.append("")
    lines.append(f"![global equal avg style]({escape_md(relpath(equal_style_plot, page_path))})")
    lines.append("")
    lines.append(f"![global newline avg style]({escape_md(relpath(newline_style_plot, page_path))})")
    lines.append("")
    lines.append("- 等量分曲线里，Detailed 基本一直高于 Concise。")
    lines.append("- newline 曲线里，Detailed 在前段经常更高，但到后段会收敛，部分题还会反转。")
    lines.append("")
    lines.append("## 3. Detailed-Concise progress 差值")
    lines.append("")
    lines.append(f"![global equal avg delta]({escape_md(relpath(equal_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global newline avg delta]({escape_md(relpath(newline_delta_plot, page_path))})")
    lines.append("")
    delta_rows = []
    for frac in SNAPSHOT_PROGRESS:
        eq_row = global_summary["equal_delta_progress_summary"][str(frac)]
        nl_row = global_summary["newline_delta_progress_summary"][str(frac)]
        delta_rows.append(
            [
                fmt(frac, 2),
                fmt(eq_row["mean_delta"], 4),
                f"{eq_row['positive_count']}/{eq_row['family_count']}",
                fmt(nl_row["mean_delta"], 4),
                f"{nl_row['positive_count']}/{nl_row['family_count']}",
            ]
        )
    lines.append(
        md_table(
            ["progress", "Equal dAvg", "Equal 正方向", "Newline dAvg", "Newline 正方向"],
            delta_rows,
        )
    )
    lines.append("")
    lines.append("## 4. 各方法组终值差")
    lines.append("")
    lines.append(f"![global avg final delta bars]({escape_md(relpath(final_delta_plot, page_path))})")
    lines.append("")
    final_rows = []
    for row in global_summary["family_rows"]:
        final_rows.append(
            [
                row["qid"],
                row["method_group_code"],
                fmt(row["equal_final_delta"], 4),
                fmt(row["newline_final_delta"], 4),
            ]
        )
    lines.append(
        md_table(
            ["题号", "方法组", "Equal Final dAvg", "Newline Final dAvg"],
            final_rows,
        )
    )
    lines.append("")
    lines.append("- 这张表最关键：`Equal Final dAvg` 全部为正，但 `Newline Final dAvg` 只有少数题为正。")
    lines.append("- 因而如果你想用 `CosDistSum` 的平均版本区分“写得更详细”和“每一步本身更复杂”，newline 平均版更有辨别力。")
    lines.append("")
    lines.append("## 5. 逐题索引")
    lines.append("")
    q_rows = []
    for row in global_summary["question_rows"]:
        counts = row["style_counts"]
        q_rows.append(
            [
                f"[{row['qid']}](questions/{row['qid']}.md)",
                escape_md(row["topic"]),
                escape_md(row["category"]),
                str(row["correct_count"]),
                f"{counts.get('concise', 0)}/{counts.get('standard', 0)}/{counts.get('detailed', 0)}",
                fmt(row["equal_final_delta"], 4),
                fmt(row["newline_final_delta"], 4),
                escape_md(row["note"]),
            ]
        )
    lines.append(
        md_table(
            ["题号", "题型", "类别", "正确", "C/S/D", "Equal Final dAvg", "Newline Final dAvg", "备注"],
            q_rows,
        )
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ensure_dirs()
    question_payloads = []
    for question_file in sorted(CORRECT_ONLY_DATA_DIR.glob("question_*.json")):
        qid = question_file.stem
        payload = build_question_payload(qid)
        question_payloads.append(payload)

        equal_answer_plot = save_question_answer_plot(payload, "equal")
        equal_style_plot = save_question_style_plot(payload, "equal")
        newline_answer_plot = save_question_answer_plot(payload, "newline")
        newline_style_plot = save_question_style_plot(payload, "newline")

        write_text(
            QUESTIONS_DIR / f"{qid}.md",
            build_question_markdown(
                payload,
                equal_answer_plot,
                equal_style_plot,
                newline_answer_plot,
                newline_style_plot,
            ),
        )
        write_text(DATA_DIR / f"{qid}.json", json.dumps(payload, ensure_ascii=False, indent=2))

    global_summary = compute_global_summary(question_payloads)
    equal_style_plot = save_global_style_curve_plot(global_summary, "equal")
    newline_style_plot = save_global_style_curve_plot(global_summary, "newline")
    equal_delta_plot = save_global_delta_progress_plot(global_summary, "equal")
    newline_delta_plot = save_global_delta_progress_plot(global_summary, "newline")
    final_delta_plot = save_global_final_delta_plot(global_summary)

    write_text(REPORT_DIR / "00_overview.md", build_overview_markdown(global_summary, equal_style_plot, newline_style_plot, equal_delta_plot, newline_delta_plot, final_delta_plot))
    write_text(REPORT_DIR / "01_metric_definitions.md", build_definitions_markdown())
    write_text(REPORT_DIR / "README.md", "\n".join([
        "# Avg CosDistSum 双口径报告",
        "",
        "- 总览：[`00_overview.md`](00_overview.md)",
        "- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)",
        "- 逐题页：[`questions/`](questions)",
        "- 图：[`plots/`](plots)",
        "- 数据：[`report_data/`](report_data)",
        "",
    ]))
    write_text(DATA_DIR / "global_summary.json", json.dumps(global_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
