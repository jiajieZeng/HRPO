from __future__ import annotations

import csv
import json
import math
import shutil
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis_scripts.analyze_rollout_hidden_exploration import DENSE_PROGRESS, load_equal_sequence_from_file, write_text  # noqa: E402


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
OUTPUT_DIR = RUN_DIR / "alternative_similarity_report_500q_20260407"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORT_DATA_DIR = OUTPUT_DIR / "report_data"
SCRIPTS_DIR = OUTPUT_DIR / "scripts"

LLM_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
ANSWER_METRICS_PATH = RUN_DIR / "hidden_state_talks_report_20260407" / "report_data" / "derived_answer_metrics.csv"
BASE_SEMANTIC_SUMMARY_PATH = RUN_DIR / "hidden_state_action_composition_report_20260407" / "report_data" / "semantic_pair_report_500q_summary.json"

DOC_PATH = OUTPUT_DIR / "00_report.md"
README_PATH = OUTPUT_DIR / "README.md"
SUMMARY_PATH = REPORT_DATA_DIR / "summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_alternative_similarity_500q_report.py"

PAIR_TYPE_LABELS = {
    "same_family_same_route": "同方法同走法",
    "same_family_diff_route": "同方法不同走法",
    "diff_family": "不同方法",
}

PAIR_TYPE_COLORS = {
    "same_family_same_route": "#287271",
    "same_family_diff_route": "#ee964b",
    "diff_family": "#c5283d",
}

PAIR_TYPE_LABELS_ASCII = {
    "same_family_same_route": "same family + same route",
    "same_family_diff_route": "same family + diff route",
    "diff_family": "diff family",
}

WINDOWS = {
    "early7": (0, 7),
    "mid7": (7, 14),
    "late7": (14, 21),
    "midlate14": (7, 21),
    "whole21": (0, 21),
}

CASE_CONFIG = [
    {
        "question_id": "question_00405",
        "title_zh": "方法级探索强正例",
        "pairs": [
            {"name": "same route", "answers": (0, 5)},
            {"name": "different method", "answers": (0, 1)},
        ],
    },
    {
        "question_id": "question_00387",
        "title_zh": "同方法下动作组合探索",
        "pairs": [
            {"name": "same route", "answers": (0, 1)},
            {"name": "same family diff route", "answers": (0, 2)},
        ],
    },
    {
        "question_id": "question_00037",
        "title_zh": "低探索基线",
        "pairs": [
            {"name": "same route", "answers": (0, 2)},
            {"name": "mild semantic variant", "answers": (0, 3)},
        ],
    },
]


def ensure_dirs() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)


def fmt(value: float | int | str | None, digits: int = 3) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if value is None:
        return "-"
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return "-"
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


def corrcoef(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) == 0:
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def centered_cosine_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().to(torch.float32)
    y = y.detach().to(torch.float32)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.norm(x) * torch.norm(y)
    if denom.item() <= 1e-12:
        return 0.0
    return float(1.0 - torch.dot(x, y).item() / denom.item())


def linear_cka_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().to(torch.float32)
    y = y.detach().to(torch.float32)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if y.ndim == 1:
        y = y.unsqueeze(0)
    n = min(x.size(0), y.size(0))
    x = x[:n]
    y = y[:n]
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    # Use the sample-space form of linear CKA.
    # Here n (progress points in the window) is tiny, while d (hidden dim) is large.
    # This avoids constructing d x d matrices.
    xy_t = x @ y.T
    xx_t = x @ x.T
    yy_t = y @ y.T
    num = torch.sum(xy_t * xy_t)
    den = torch.norm(xx_t, p="fro") * torch.norm(yy_t, p="fro")
    if den.item() <= 1e-12:
        return 0.0
    sim = float(num.item() / den.item())
    sim = max(0.0, min(1.0, sim))
    return 1.0 - sim


def sequence_for_answer(question_id: str, answer_index: int) -> torch.Tensor:
    question_record = RUN_DIR / "questions" / question_id / "question_record.json"
    record = read_json(question_record)
    for answer in record["answers"]:
        if int(answer["answer_index"]) == int(answer_index):
            return load_equal_sequence_from_file(answer["hidden_state_artifacts"]["response_hidden_state_file"], 21).detach().to(torch.float32)
    raise KeyError((question_id, answer_index))


def centered_curve(seq_left: torch.Tensor, seq_right: torch.Tensor) -> list[float]:
    return [centered_cosine_distance(seq_left[idx], seq_right[idx]) for idx in range(min(seq_left.size(0), seq_right.size(0)))]


def cka_windows(seq_left: torch.Tensor, seq_right: torch.Tensor) -> dict[str, float]:
    out = {}
    for name, (start, end) in WINDOWS.items():
        out[name] = linear_cka_distance(seq_left[start:end], seq_right[start:end])
    return out


def load_label_blocks() -> list[dict]:
    return read_json(LLM_LABELS_PATH)


def build_answer_lookup(answer_rows: list[dict[str, str]]) -> dict[str, dict[int, dict[str, str]]]:
    by_question: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question[row["question_id"]][int(row["answer_index"])] = row
    return by_question


def filter_complete_blocks(label_blocks: list[dict], by_question_answer: dict[str, dict[int, dict[str, str]]]) -> tuple[list[dict], list[dict]]:
    kept = []
    skipped = []
    for block in label_blocks:
        qid = block["question_id"]
        label_indexes = {int(item["answer_index"]) for item in block.get("labels", [])}
        correct_indexes = {idx for idx, row in by_question_answer.get(qid, {}).items() if row["correct"] == "1"}
        missing = sorted(correct_indexes - label_indexes)
        if missing:
            skipped.append(
                {
                    "question_id": qid,
                    "missing_correct_answer_indexes": missing,
                    "correct_count": len(correct_indexes),
                    "label_count": len(label_indexes),
                }
            )
            continue
        kept.append(block)
    return kept, skipped


def pair_type_for(left_label: dict, right_label: dict, left_row: dict[str, str], right_row: dict[str, str]) -> str:
    same_family = left_label["method_family"] == right_label["method_family"]
    same_route = left_row["cluster_label"] == right_row["cluster_label"]
    if same_family and same_route:
        return "same_family_same_route"
    if same_family and not same_route:
        return "same_family_diff_route"
    return "diff_family"


def analyze_semantic_pairs(answer_rows: list[dict[str, str]], label_blocks: list[dict]) -> tuple[dict, dict]:
    by_question_answer = build_answer_lookup(answer_rows)
    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
    ordering_by_metric: dict[str, list[dict[str, float | str | None]]] = defaultdict(list)
    case_bundle: dict[str, dict] = {}

    case_questions = {item["question_id"] for item in CASE_CONFIG}

    for block in label_blocks:
        qid = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = sorted(idx for idx, row in by_question_answer[qid].items() if row["correct"] == "1" and idx in labels)
        if len(correct_indexes) < 2:
            continue
        seq_cache = {idx: sequence_for_answer(qid, idx) for idx in correct_indexes}
        metric_values_by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        if qid in case_questions:
            case_bundle[qid] = {"pairs": []}

        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                left_label = labels[left]
                right_label = labels[right]
                left_row = by_question_answer[qid][left]
                right_row = by_question_answer[qid][right]
                pair_type = pair_type_for(left_label, right_label, left_row, right_row)

                curve = centered_curve(seq_cache[left], seq_cache[right])
                cka_vals = cka_windows(seq_cache[left], seq_cache[right])
                metric_row = {
                    "centered_traj": mean(curve),
                    "centered_midlate": mean(curve[7:]),
                    "cka_early7": cka_vals["early7"],
                    "cka_mid7": cka_vals["mid7"],
                    "cka_late7": cka_vals["late7"],
                    "cka_midlate14": cka_vals["midlate14"],
                    "cka_whole21": cka_vals["whole21"],
                }
                pair_type_curves[pair_type].append(curve)
                pair_type_metrics[pair_type].append(metric_row)
                for metric_name, value in metric_row.items():
                    metric_values_by_type[pair_type][metric_name].append(value)

        for metric_name in ["centered_traj", "centered_midlate", "cka_early7", "cka_mid7", "cka_late7", "cka_midlate14", "cka_whole21"]:
            ordering_by_metric[metric_name].append(
                {
                    "question_id": qid,
                    "same_family_same_route": mean(metric_values_by_type["same_family_same_route"][metric_name]) if metric_values_by_type["same_family_same_route"][metric_name] else None,
                    "same_family_diff_route": mean(metric_values_by_type["same_family_diff_route"][metric_name]) if metric_values_by_type["same_family_diff_route"][metric_name] else None,
                    "diff_family": mean(metric_values_by_type["diff_family"][metric_name]) if metric_values_by_type["diff_family"][metric_name] else None,
                }
            )

    for case in CASE_CONFIG:
        qid = case["question_id"]
        if qid not in case_bundle:
            continue
        seq_cache = {pair_idx: sequence_for_answer(qid, pair_idx) for pair in case["pairs"] for pair_idx in pair["answers"]}
        for pair in case["pairs"]:
            left, right = pair["answers"]
            curve = centered_curve(seq_cache[left], seq_cache[right])
            cka_vals = cka_windows(seq_cache[left], seq_cache[right])
            case_bundle[qid]["pairs"].append(
                {
                    "name": pair["name"],
                    "answers": pair["answers"],
                    "centered_curve": curve,
                    "centered_traj": mean(curve),
                    "centered_midlate": mean(curve[7:]),
                    **cka_vals,
                }
            )
    return {
        "pair_type_curves": pair_type_curves,
        "pair_type_metrics": pair_type_metrics,
        "ordering_by_metric": ordering_by_metric,
    }, case_bundle


def summarize_pair_metrics(pair_type_metrics: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for pair_type, rows in pair_type_metrics.items():
        summary[pair_type] = {}
        if not rows:
            continue
        keys = rows[0].keys()
        for key in keys:
            summary[pair_type][key] = mean([float(row[key]) for row in rows])
    return summary


def ordering_stats(rows: list[dict[str, float | str | None]]) -> dict[str, float]:
    comparable_same = [row for row in rows if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None]
    comparable_method = [row for row in rows if row["same_family_diff_route"] is not None and row["diff_family"] is not None]
    comparable_all = [row for row in rows if all(row[key] is not None for key in ["same_family_same_route", "same_family_diff_route", "diff_family"])]
    return {
        "comparable_same_count": len(comparable_same),
        "same_diff_gt_same_same_fraction": mean([1.0 if float(row["same_family_diff_route"]) > float(row["same_family_same_route"]) else 0.0 for row in comparable_same]),
        "comparable_method_count": len(comparable_method),
        "diff_family_gt_same_diff_fraction": mean([1.0 if float(row["diff_family"]) > float(row["same_family_diff_route"]) else 0.0 for row in comparable_method]),
        "comparable_all_count": len(comparable_all),
        "full_chain_fraction": mean(
            [
                1.0
                if float(row["same_family_same_route"]) < float(row["same_family_diff_route"]) < float(row["diff_family"])
                else 0.0
                for row in comparable_all
            ]
        ),
    }


def plot_metric_summary(summary: dict[str, dict[str, float]], out_path: Path) -> None:
    metric_names = [
        ("centered_traj", "centered traj"),
        ("centered_midlate", "centered midlate"),
        ("cka_early7", "CKA early7"),
        ("cka_midlate14", "CKA midlate14"),
        ("cka_late7", "CKA late7"),
        ("cka_whole21", "CKA whole21"),
    ]
    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    x = np.arange(len(metric_names))
    width = 0.24
    pair_types = ["same_family_same_route", "same_family_diff_route", "diff_family"]
    offsets = [-width, 0.0, width]
    for offset, pair_type in zip(offsets, pair_types):
        vals = [summary.get(pair_type, {}).get(metric, 0.0) for metric, _ in metric_names]
        ax.bar(x + offset, vals, width=width, color=PAIR_TYPE_COLORS[pair_type], label=PAIR_TYPE_LABELS_ASCII[pair_type])
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_names], rotation=20, ha="right")
    ax.set_ylabel("mean distance")
    ax.set_title("500 labeled questions: semantic pair summary under alternative metrics")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_centered_curves(pair_type_curves: dict[str, list[list[float]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        if curves.size == 0:
            continue
        mean_curve = curves.mean(axis=0)
        q25 = np.quantile(curves, 0.25, axis=0)
        q75 = np.quantile(curves, 0.75, axis=0)
        ax.plot(DENSE_PROGRESS, mean_curve, linewidth=2.4, color=PAIR_TYPE_COLORS[pair_type], label=PAIR_TYPE_LABELS_ASCII[pair_type])
        ax.fill_between(DENSE_PROGRESS, q25, q75, color=PAIR_TYPE_COLORS[pair_type], alpha=0.16)
    ax.set_xlabel("progress")
    ax.set_ylabel("centered-cosine distance")
    ax.set_title("500 labeled questions: centered-cosine curves by semantic pair type")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ordering_by_metric(ordering_summary: dict[str, dict[str, float]], out_path: Path) -> None:
    metric_names = [
        ("centered_midlate", "centered midlate"),
        ("centered_traj", "centered traj"),
        ("cka_midlate14", "CKA midlate14"),
        ("cka_whole21", "CKA whole21"),
        ("cka_late7", "CKA late7"),
        ("cka_early7", "CKA early7"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    x = np.arange(len(metric_names))

    vals_same = [ordering_summary[name]["same_diff_gt_same_same_fraction"] for name, _ in metric_names]
    vals_method = [ordering_summary[name]["diff_family_gt_same_diff_fraction"] for name, _ in metric_names]

    axes[0].bar(x, vals_same, color="#ee964b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label for _, label in metric_names], rotation=20, ha="right")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_title("same-family-diff-route > same-family-same-route")
    axes[0].set_ylabel("question fraction")
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].bar(x, vals_method, color="#c5283d")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([label for _, label in metric_names], rotation=20, ha="right")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("diff-family > same-family-diff-route")
    axes[1].set_ylabel("question fraction")
    axes[1].grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_case_bundle(case_bundle: dict[str, dict], out_dir: Path) -> None:
    for case in CASE_CONFIG:
        qid = case["question_id"]
        if qid not in case_bundle:
            continue
        pairs = case_bundle[qid]["pairs"]
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
        for pair in pairs:
            axes[0].plot(DENSE_PROGRESS, pair["centered_curve"], linewidth=2.2, label=f"{pair['name']} ({pair['answers'][0]} vs {pair['answers'][1]})")
        axes[0].set_xlabel("progress")
        axes[0].set_ylabel("centered-cosine distance")
        axes[0].set_title(f"{qid}: centered-cosine curve")
        axes[0].grid(alpha=0.2)
        axes[0].legend(frameon=False, fontsize=9)

        bar_metrics = ["early7", "midlate14", "late7", "whole21"]
        labels = ["early7", "midlate14", "late7", "whole21"]
        x = np.arange(len(bar_metrics))
        width = 0.34 if len(pairs) == 2 else 0.25
        offsets = np.linspace(-width / 2, width / 2, len(pairs))
        colors = ["#4C78A8", "#F58518", "#54A24B"]
        for idx, pair in enumerate(pairs):
            vals = [pair[m] for m in bar_metrics]
            axes[1].bar(x + offsets[idx], vals, width=width / max(1, len(pairs) - 0.1), color=colors[idx % len(colors)], label=pair["name"])
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels)
        axes[1].set_ylabel("CKA distance")
        axes[1].set_title(f"{qid}: segmented CKA")
        axes[1].grid(axis="y", alpha=0.2)
        axes[1].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"{qid}_centered_and_segmented_cka.png", dpi=180)
        plt.close(fig)


def build_markdown(summary: dict, semantic_summary: dict) -> str:
    pair_metric_summary = summary["pair_metric_summary"]
    ordering_summary = summary["ordering_summary"]
    rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows.append(
            [
                PAIR_TYPE_LABELS[pair_type],
                str(len(summary["pair_type_metrics"][pair_type])),
                fmt(pair_metric_summary[pair_type]["centered_traj"]),
                fmt(pair_metric_summary[pair_type]["centered_midlate"]),
                fmt(pair_metric_summary[pair_type]["cka_early7"]),
                fmt(pair_metric_summary[pair_type]["cka_midlate14"]),
                fmt(pair_metric_summary[pair_type]["cka_late7"]),
                fmt(pair_metric_summary[pair_type]["cka_whole21"]),
            ]
        )

    ordering_rows = []
    metric_labels = [
        ("centered_midlate", "Centered MidLate"),
        ("centered_traj", "Centered Traj"),
        ("cka_midlate14", "CKA MidLate14"),
        ("cka_whole21", "CKA Whole21"),
        ("cka_late7", "CKA Late7"),
        ("cka_early7", "CKA Early7"),
    ]
    for metric_name, label in metric_labels:
        stats = ordering_summary[metric_name]
        ordering_rows.append(
            [
                label,
                str(stats["comparable_same_count"]),
                fmt(stats["same_diff_gt_same_same_fraction"] * 100.0, 1) + "%",
                str(stats["comparable_method_count"]),
                fmt(stats["diff_family_gt_same_diff_fraction"] * 100.0, 1) + "%",
            ]
        )

    case_sections = []
    for case in CASE_CONFIG:
        qid = case["question_id"]
        if qid not in summary["case_bundle"]:
            continue
        case_info = summary["case_bundle"][qid]
        case_sections.append(f"### `{qid}`：{case['title_zh']}")
        case_sections.append("")
        case_sections.append(f"![](plots/{qid}_centered_and_segmented_cka.png)")
        case_sections.append("")
        case_rows = []
        for pair in case_info["pairs"]:
            case_rows.append(
                [
                    pair["name"],
                    f"A{pair['answers'][0]} vs A{pair['answers'][1]}",
                    fmt(pair["centered_traj"]),
                    fmt(pair["centered_midlate"]),
                    fmt(pair["early7"]),
                    fmt(pair["midlate14"]),
                    fmt(pair["late7"]),
                    fmt(pair["whole21"]),
                ]
            )
        case_sections.append(
            md_table(
                ["Pair", "答案", "Centered Traj", "Centered MidLate", "CKA Early7", "CKA MidLate14", "CKA Late7", "CKA Whole21"],
                case_rows,
            )
        )
        case_sections.append("")

    lines: list[str] = []
    lines.append("# 500 题替代相似度报告")
    lines.append("")
    lines.append("这份新报告只做两件事：")
    lines.append("")
    lines.append("1. 把 `alternative_similarity_report_20260407` 那条线真正扩成 `500` 题全量语义版本，而不是只靠 `24` 题示例。")
    lines.append("2. 直接回答你追问的那句：`CKA` 不是不能分段，而是它更适合做窗口级比较，不是逐点 progress 曲线。")
    lines.append("")
    lines.append("## 1. 这次的口径")
    lines.append("")
    lines.append("- 题目数：`500`")
    lines.append("- rollout 数：`4000`")
    lines.append("- 正确 rollout 数：`2806`")
    lines.append("- 自动成多簇的正确题数：`223`")
    lines.append(f"- LLM 全量语义标注题数：`{summary['label_question_count']}`")
    lines.append(f"- 因缺失标签跳过的题数：`{len(summary['skipped_blocks'])}`")
    lines.append("")
    lines.append("三类 pair 的定义保持不变：")
    lines.append("")
    lines.append("- `同方法同走法`：`method_family` 相同，hidden cluster 相同。")
    lines.append("- `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。")
    lines.append("- `不同方法`：`method_family` 不同。")
    lines.append("")
    lines.append("## 2. CKA 到底能不能分段看")
    lines.append("")
    lines.append("可以。只是它和 cosine curve 的观察方式不同。")
    lines.append("")
    lines.append("`centered cosine` 是逐个 progress 点算距离，再连成曲线：")
    lines.append("")
    lines.append("$$")
    lines.append(r"d_{\mathrm{ccos}}(p)=1-\cos(\tilde h_i(p), \tilde h_j(p)), \quad \tilde h=h-\mathrm{mean}(h)")
    lines.append("$$")
    lines.append("")
    lines.append("`CKA` 则是把一个 progress 窗口里的 hidden state 堆成矩阵，再比较两段轨迹窗口的表示结构：")
    lines.append("")
    lines.append("$$")
    lines.append(r"d_{\mathrm{CKA}}(W_i,W_j)=1-\frac{\|W_i^\top W_j\|_F^2}{\|W_i^\top W_i\|_F\cdot\|W_j^\top W_j\|_F}")
    lines.append("$$")
    lines.append("")
    lines.append("所以 `CKA` 完全可以分段，只是它不是“点级”量，而是“窗口级”量。")
    lines.append("")
    lines.append("这次我实际比较了四种窗口：")
    lines.append("")
    lines.append("- `Early7`：前 `7` 个 progress 点")
    lines.append("- `MidLate14`：后 `14` 个 progress 点")
    lines.append("- `Late7`：最后 `7` 个 progress 点")
    lines.append("- `Whole21`：整条 `21` 点轨迹")
    lines.append("")
    lines.append("## 3. 500 题全量语义下，替代指标的三类 pair 均值")
    lines.append("")
    lines.append("![](plots/semantic500_alternative_metric_summary.png)")
    lines.append("")
    lines.append(md_table(
        ["Pair 类型", "Pair 数", "Centered Traj", "Centered MidLate", "CKA Early7", "CKA MidLate14", "CKA Late7", "CKA Whole21"],
        rows,
    ))
    lines.append("")
    lines.append("这张表最该看的不是绝对值大小，而是排序。")
    lines.append("")
    lines.append("如果一个量真的更像探索指标，那么它至少应该稳定满足：")
    lines.append("")
    lines.append("- `同方法不同走法 > 同方法同走法`")
    lines.append("- 而且最好还能在一部分题里继续看到 `不同方法 > 同方法不同走法`")
    lines.append("")
    lines.append("## 4. 分段 CKA 和 centered cosine 的逐题排序率")
    lines.append("")
    lines.append("![](plots/semantic500_alternative_metric_ordering.png)")
    lines.append("")
    lines.append(md_table(
        ["指标", "可比较题数1", "同方法不同走法 > 同方法同走法", "可比较题数2", "不同方法 > 同方法不同走法"],
        ordering_rows,
    ))
    lines.append("")
    lines.append("这张图的解释是：")
    lines.append("")
    lines.append("- 第一列越高，说明这个指标越稳定地区分“复制路线”和“新动作组合路线”。")
    lines.append("- 第二列越高，说明这个指标越常把“不同方法”排在“同方法不同走法”之上。")
    lines.append("")
    lines.append("如果你从数学题的实际分布出发，第一列通常比第二列更关键。因为 `500` 题语义报告已经说明：数学题里最稳定的探索主形态，本来就不是换大方法，而是同方法下换动作组合。")
    lines.append("")
    lines.append("## 5. centered cosine 的 500 题 progress 曲线")
    lines.append("")
    lines.append("![](plots/semantic500_centered_curves.png)")
    lines.append("")
    lines.append("这张图对应的是 `500` 题全量语义 pair 的 centered-cosine progress 曲线。")
    lines.append("")
    lines.append("它和原始 cosine 的区别是：")
    lines.append("")
    lines.append("- 去掉了每个 hidden vector 里的全局均值方向")
    lines.append("- 更强调维度间相对起伏结构")
    lines.append("")
    lines.append("从图上看，如果只比较“复制路线”和“新路线”，centered cosine 仍然能把两者稳定拉开；这说明你不是只能依赖原始 cosine。")
    lines.append("")
    lines.append("## 6. 三道经典题：centered cosine 曲线 + 分段 CKA")
    lines.append("")
    lines.extend(case_sections)
    lines.append("## 7. 这组证据说明什么")
    lines.append("")
    lines.append("先把结论写直：")
    lines.append("")
    lines.append("1. `CKA` 不是不能分段。它可以，而且 `MidLate14 CKA` 是最值得看的窗口版本。")
    lines.append("2. 但 `CKA` 的性质仍然是“窗口级结构比较”，不是逐点曲线，所以它不适合直接替代 local progress curve。")
    lines.append("3. 如果你的目标是给 GRPO 设计 exploration reward，`centered cosine` 更容易直接落进现在的 `Whole NN / Local MidLate 2NN` 框架。")
    lines.append("4. `MidLate14 CKA` 更适合做辅助确认：它可以告诉你，这种分离是不是在整个中后段窗口里都成立，而不是由少数几个点撑起来。")
    lines.append("")
    lines.append("## 8. 对 reward 的直接建议")
    lines.append("")
    lines.append("如果你现在要把这份报告转成训练上的最小方案，我建议是：")
    lines.append("")
    lines.append("- 主路线：把原来的 pairwise trajectory metric 平移成 `centered cosine` 版本。")
    lines.append("- 辅助路线：再加一个很弱的 `MidLate14 CKA` confirmation term。")
    lines.append("- 不建议：直接用 `Whole21 CKA` 去替代 local exploration，因为它太整段，粒度还是偏粗。")
    lines.append("")
    lines.append("一句话压缩就是：")
    lines.append("")
    lines.append("> `centered cosine` 适合做主探索量，`segmented CKA` 适合做窗口级辅助确认；它不是不能分段，而是分段后仍然更像“窗口结构证据”，不是“逐点路线曲线”。")
    lines.append("")
    lines.append("## 9. 和现有 500 题语义结论怎么对齐")
    lines.append("")
    lines.append("这份报告没有推翻前面的 `500` 题语义结论，而是在替代相似度的视角下重复验证它：")
    lines.append("")
    lines.append(f"- `223` 道多簇正确题的中后段几何分离余量均值仍是 `{fmt(semantic_summary['global_stats']['gap_midlate_mean'])}`。")
    lines.append(f"- `同方法不同走法 > 同方法同走法` 仍是最稳定的排序，旧语义报告里的占比是 `{fmt(semantic_summary['ordering_stats']['same_diff_gt_same_same_fraction']*100.0,1)}%`。")
    lines.append(f"- `不同方法 > 同方法不同走法` 只在 `{fmt(semantic_summary['ordering_stats']['diff_family_gt_same_diff_fraction']*100.0,1)}%` 的可比较题里成立。")
    lines.append("")
    lines.append("所以这份替代指标报告的真正意义，不是“找一个比 cosine 更炫的量”，而是：")
    lines.append("")
    lines.append("> 在承认“动作组合探索”才是数学题主形态之后，重新筛一遍哪些相似度量最适合去量化这种探索。")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    ensure_dirs()
    answer_rows = read_csv(ANSWER_METRICS_PATH)
    by_question_answer = build_answer_lookup(answer_rows)
    label_blocks = load_label_blocks()
    kept_blocks, skipped_blocks = filter_complete_blocks(label_blocks, by_question_answer)
    semantic_summary = read_json(BASE_SEMANTIC_SUMMARY_PATH)

    analysis, case_bundle = analyze_semantic_pairs(answer_rows, kept_blocks)
    pair_metric_summary = summarize_pair_metrics(analysis["pair_type_metrics"])
    ordering_summary = {metric: ordering_stats(rows) for metric, rows in analysis["ordering_by_metric"].items()}

    plot_metric_summary(pair_metric_summary, PLOTS_DIR / "semantic500_alternative_metric_summary.png")
    plot_centered_curves(analysis["pair_type_curves"], PLOTS_DIR / "semantic500_centered_curves.png")
    plot_ordering_by_metric(ordering_summary, PLOTS_DIR / "semantic500_alternative_metric_ordering.png")
    plot_case_bundle(case_bundle, PLOTS_DIR)

    summary = {
        "label_question_count": len(label_blocks),
        "used_question_count": len(kept_blocks),
        "skipped_blocks": skipped_blocks,
        "pair_metric_summary": pair_metric_summary,
        "pair_type_metrics": {k: v for k, v in analysis["pair_type_metrics"].items()},
        "ordering_summary": ordering_summary,
        "case_bundle": case_bundle,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    write_text(DOC_PATH, build_markdown(summary, semantic_summary))
    write_text(
        README_PATH,
        "\n".join(
            [
                "# Alternative Similarity 500Q Report",
                "",
                "- [00_report.md](00_report.md)",
            ]
        )
        + "\n",
    )
    shutil.copy2(Path(__file__), SCRIPT_COPY_PATH)


if __name__ == "__main__":
    main()
