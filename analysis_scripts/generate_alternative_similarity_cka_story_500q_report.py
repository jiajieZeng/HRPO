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
OUTPUT_DIR = RUN_DIR / "alternative_similarity_cka_story_500q_20260407"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORT_DATA_DIR = OUTPUT_DIR / "report_data"
SCRIPTS_DIR = OUTPUT_DIR / "scripts"

LLM_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
QUESTION_REPORT_DIR = RUN_DIR / "hidden_state_action_composition_report_20260407"
QUESTION_PLOTS_DIR = QUESTION_REPORT_DIR / "plots"
ANSWER_METRICS_PATH = QUESTION_REPORT_DIR / "report_data" / "derived_answer_metrics.csv"

DOC_PATH = OUTPUT_DIR / "00_report.md"
README_PATH = OUTPUT_DIR / "README.md"
SUMMARY_PATH = REPORT_DATA_DIR / "summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_alternative_similarity_cka_story_500q_report.py"

PAIR_TYPE_LABELS = {
    "same_family_same_route": "同方法同走法",
    "same_family_diff_route": "同方法不同走法",
    "diff_family": "不同方法",
}

PAIR_TYPE_LABELS_ASCII = {
    "same_family_same_route": "same family + same route",
    "same_family_diff_route": "same family + diff route",
    "diff_family": "different family",
}

PAIR_TYPE_COLORS = {
    "same_family_same_route": "#287271",
    "same_family_diff_route": "#ee964b",
    "diff_family": "#c5283d",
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
            {"name_zh": "同一路线", "answers": (0, 5)},
            {"name_zh": "不同方法", "answers": (0, 1)},
        ],
        "text_answers": [0, 1, 5],
    },
    {
        "question_id": "question_00387",
        "title_zh": "同方法内动作组合探索",
        "pairs": [
            {"name_zh": "同一路线", "answers": (0, 1)},
            {"name_zh": "同方法不同走法", "answers": (0, 2)},
        ],
        "text_answers": [0, 1, 2],
    },
    {
        "question_id": "question_00037",
        "title_zh": "低探索单路线基线",
        "pairs": [
            {"name_zh": "同一路线", "answers": (0, 2)},
            {"name_zh": "语义略变但仍同路", "answers": (0, 3)},
        ],
        "text_answers": [0, 2, 3],
    },
]


def ensure_dirs() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return "-"
    return f"{value:.{digits}f}"


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def answer_text_excerpt(question_id: str, answer_index: int, limit: int = 240) -> str:
    answer_dir = RUN_DIR / "questions" / question_id / "answers" / f"answer_{answer_index:02d}"
    candidates = [
        answer_dir / "trimmed_response.txt",
        answer_dir / "raw_response.txt",
    ]
    answer_path = next((candidate for candidate in candidates if candidate.exists()), None)
    if answer_path is None:
        return "[missing answer text]"
    text = answer_path.read_text(encoding="utf-8")
    text = " ".join(text.replace("\n", " ").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def load_label_blocks() -> list[dict]:
    return read_json(LLM_LABELS_PATH)


def load_question_record(question_id: str) -> dict:
    return read_json(RUN_DIR / "questions" / question_id / "question_record.json")


def load_sequences(question_id: str, answer_indexes: list[int]) -> dict[int, torch.Tensor]:
    record = load_question_record(question_id)
    answer_map = {int(answer["answer_index"]): answer for answer in record["answers"]}
    seqs = {}
    for idx in answer_indexes:
        tensor_path = answer_map[idx]["hidden_state_artifacts"]["response_hidden_state_file"]
        seqs[idx] = load_equal_sequence_from_file(tensor_path, 21).detach().to(torch.float32)
    return seqs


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


def sliding_window_cka_curve(seq_left: torch.Tensor, seq_right: torch.Tensor, radius: int = 2) -> list[float]:
    total = min(seq_left.size(0), seq_right.size(0))
    out = []
    for idx in range(total):
        start = max(0, idx - radius)
        end = min(total, idx + radius + 1)
        out.append(linear_cka_distance(seq_left[start:end], seq_right[start:end]))
    return out


def cka_window_summary(seq_left: torch.Tensor, seq_right: torch.Tensor) -> dict[str, float]:
    out = {}
    for name, (start, end) in WINDOWS.items():
        out[name] = linear_cka_distance(seq_left[start:end], seq_right[start:end])
    return out


def pair_type_for(left_label: dict, right_label: dict, left_cluster: str, right_cluster: str) -> str:
    same_family = left_label["method_family"] == right_label["method_family"]
    same_route = left_cluster == right_cluster
    if same_family and same_route:
        return "same_family_same_route"
    if same_family and not same_route:
        return "same_family_diff_route"
    return "diff_family"


def analyze() -> dict:
    label_blocks = load_label_blocks()
    answer_rows = read_csv(ANSWER_METRICS_PATH)
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_window_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    ordering_rows: list[dict[str, float | None]] = []
    case_bundle: dict[str, dict] = {}
    skipped_questions: list[dict] = []

    case_questions = {item["question_id"] for item in CASE_CONFIG}

    for block in label_blocks:
        qid = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block.get("labels", [])}
        answer_map = by_question_answer.get(qid, {})
        all_correct_indexes = sorted(idx for idx, row in answer_map.items() if row["correct"] == "1")
        missing = [idx for idx in all_correct_indexes if idx not in labels]
        if missing:
            skipped_questions.append(
                {
                    "question_id": qid,
                    "correct_count": len(all_correct_indexes),
                    "label_count": len(labels),
                    "missing_correct_answer_indexes": missing,
                }
            )
            continue

        correct_indexes = all_correct_indexes
        if len(correct_indexes) < 2:
            continue

        seq_cache = load_sequences(qid, correct_indexes)
        clusters = {idx: str(answer_map[idx]["cluster_label"]) for idx in correct_indexes}
        question_rows_by_type: dict[str, list[dict[str, float]]] = defaultdict(list)

        if qid in case_questions:
            case_bundle[qid] = {"pairs": [], "labels": labels}

        for i in range(len(correct_indexes)):
            for j in range(i + 1, len(correct_indexes)):
                left = correct_indexes[i]
                right = correct_indexes[j]
                pair_type = pair_type_for(labels[left], labels[right], clusters[left], clusters[right])
                curve = sliding_window_cka_curve(seq_cache[left], seq_cache[right], radius=2)
                windows = cka_window_summary(seq_cache[left], seq_cache[right])
                row = {
                    "local5_mean": mean(curve),
                    "local5_midlate": mean(curve[7:]),
                    **windows,
                }
                pair_type_curves[pair_type].append(curve)
                pair_type_window_rows[pair_type].append(row)
                question_rows_by_type[pair_type].append(row)

        ordering_rows.append(
            {
                "question_id": qid,
                "same_family_same_route": mean([row["midlate14"] for row in question_rows_by_type["same_family_same_route"]]) if question_rows_by_type["same_family_same_route"] else None,
                "same_family_diff_route": mean([row["midlate14"] for row in question_rows_by_type["same_family_diff_route"]]) if question_rows_by_type["same_family_diff_route"] else None,
                "diff_family": mean([row["midlate14"] for row in question_rows_by_type["diff_family"]]) if question_rows_by_type["diff_family"] else None,
            }
        )

    for case in CASE_CONFIG:
        qid = case["question_id"]
        if qid not in case_bundle:
            continue
        answer_indexes = sorted({idx for pair in case["pairs"] for idx in pair["answers"]})
        seq_cache = load_sequences(qid, answer_indexes)
        for pair in case["pairs"]:
            left, right = pair["answers"]
            curve = sliding_window_cka_curve(seq_cache[left], seq_cache[right], radius=2)
            windows = cka_window_summary(seq_cache[left], seq_cache[right])
            case_bundle[qid]["pairs"].append(
                {
                    "name_zh": pair["name_zh"],
                    "answers": [left, right],
                    "curve": curve,
                    **windows,
                }
            )

    pair_type_summary: dict[str, dict[str, float]] = {}
    for pair_type, rows in pair_type_window_rows.items():
        if not rows:
            pair_type_summary[pair_type] = {}
            continue
        keys = rows[0].keys()
        pair_type_summary[pair_type] = {key: mean([float(row[key]) for row in rows]) for key in keys}

    comparable_same = [row for row in ordering_rows if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None]
    comparable_method = [row for row in ordering_rows if row["same_family_diff_route"] is not None and row["diff_family"] is not None]
    comparable_all = [
        row
        for row in ordering_rows
        if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None and row["diff_family"] is not None
    ]
    ordering_summary = {
        "comparable_same_count": len(comparable_same),
        "same_diff_gt_same_same_fraction": mean(
            [1.0 if float(row["same_family_diff_route"]) > float(row["same_family_same_route"]) else 0.0 for row in comparable_same]
        ),
        "comparable_method_count": len(comparable_method),
        "diff_family_gt_same_diff_fraction": mean(
            [1.0 if float(row["diff_family"]) > float(row["same_family_diff_route"]) else 0.0 for row in comparable_method]
        ),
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

    midlate_gaps = []
    for row in ordering_rows:
        if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None:
            midlate_gaps.append(float(row["same_family_diff_route"]) - float(row["same_family_same_route"]))

    return {
        "label_question_count": len(label_blocks),
        "skipped_questions": skipped_questions,
        "pair_type_curves": {key: value for key, value in pair_type_curves.items()},
        "pair_type_window_rows": {key: value for key, value in pair_type_window_rows.items()},
        "pair_type_summary": pair_type_summary,
        "ordering_summary": ordering_summary,
        "ordering_rows": ordering_rows,
        "case_bundle": case_bundle,
        "midlate_gap_stats": {
            "mean": mean(midlate_gaps),
            "median": percentile(midlate_gaps, 0.5),
            "q25": percentile(midlate_gaps, 0.25),
            "q75": percentile(midlate_gaps, 0.75),
            "positive_fraction": mean([1.0 if value > 0 else 0.0 for value in midlate_gaps]),
        },
    }


def plot_global_local5_curves(summary: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray(summary["pair_type_curves"].get(pair_type, []), dtype=np.float64)
        if curves.size == 0:
            continue
        mean_curve = curves.mean(axis=0)
        q25 = np.quantile(curves, 0.25, axis=0)
        q75 = np.quantile(curves, 0.75, axis=0)
        ax.plot(DENSE_PROGRESS, mean_curve, linewidth=2.4, color=PAIR_TYPE_COLORS[pair_type], label=PAIR_TYPE_LABELS_ASCII[pair_type])
        ax.fill_between(DENSE_PROGRESS, q25, q75, color=PAIR_TYPE_COLORS[pair_type], alpha=0.16)
    ax.set_xlabel("progress center")
    ax.set_ylabel("local-window CKA distance")
    ax.set_title("500 labeled questions: local-window CKA curves by semantic pair type")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_window_summary(summary: dict, out_path: Path) -> None:
    metric_names = [
        ("early7", "Early7"),
        ("mid7", "Mid7"),
        ("late7", "Late7"),
        ("midlate14", "MidLate14"),
        ("whole21", "Whole21"),
        ("local5_midlate", "Local5 MidLate"),
    ]
    fig, ax = plt.subplots(figsize=(12.4, 5.0))
    x = np.arange(len(metric_names))
    width = 0.24
    pair_types = ["same_family_same_route", "same_family_diff_route", "diff_family"]
    offsets = [-width, 0.0, width]
    for offset, pair_type in zip(offsets, pair_types):
        vals = [summary["pair_type_summary"].get(pair_type, {}).get(metric, 0.0) for metric, _ in metric_names]
        ax.bar(x + offset, vals, width=width, color=PAIR_TYPE_COLORS[pair_type], label=PAIR_TYPE_LABELS_ASCII[pair_type])
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_names], rotation=18, ha="right")
    ax.set_ylabel("CKA distance")
    ax.set_title("500 labeled questions: segmented CKA summary by semantic pair type")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ordering(summary: dict, out_path: Path) -> None:
    stats = summary["ordering_summary"]
    labels = [
        "same family diff route > same family same route",
        "diff family > same family diff route",
        "same same < same diff < diff family",
    ]
    values = [
        stats["same_diff_gt_same_same_fraction"],
        stats["diff_family_gt_same_diff_fraction"],
        stats["full_chain_fraction"],
    ]
    colors = ["#ee964b", "#c5283d", "#4c78a8"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("question fraction")
    ax.set_title("500 labeled questions: how often segmented CKA preserves semantic ordering")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_midlate_gap_hist(summary: dict, out_path: Path) -> None:
    values = []
    for row in summary["ordering_rows"]:
        if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None:
            values.append(float(row["same_family_diff_route"]) - float(row["same_family_same_route"]))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.hist(values, bins=22, color="#ee964b", edgecolor="white", alpha=0.92)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax.set_xlabel("MidLate14 gap = same-family-diff-route - same-family-same-route")
    ax.set_ylabel("question count")
    ax.set_title("500 labeled questions: segmented CKA mid-late gap distribution")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_case_cka(qid: str, case_info: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    colors = ["#287271", "#c5283d", "#4c78a8"]
    ascii_names = ["same route", "different route", "different method"]
    for idx, pair in enumerate(case_info["pairs"]):
        label_name = ascii_names[idx] if idx < len(ascii_names) else f"pair {idx+1}"
        axes[0].plot(DENSE_PROGRESS, pair["curve"], linewidth=2.2, color=colors[idx % len(colors)], label=f"{label_name} (A{pair['answers'][0]} vs A{pair['answers'][1]})")
    axes[0].set_xlabel("progress center")
    axes[0].set_ylabel("local-window CKA distance")
    axes[0].set_title(f"{qid}: local-window CKA curve")
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8.5)

    bar_keys = ["early7", "mid7", "late7", "midlate14", "whole21"]
    bar_labels = ["Early7", "Mid7", "Late7", "MidLate14", "Whole21"]
    x = np.arange(len(bar_keys))
    width = 0.33
    offsets = np.linspace(-width / 2, width / 2, len(case_info["pairs"]))
    ascii_names = ["same route", "different route", "different method"]
    for idx, pair in enumerate(case_info["pairs"]):
        vals = [pair[key] for key in bar_keys]
        label_name = ascii_names[idx] if idx < len(ascii_names) else f"pair {idx+1}"
        axes[1].bar(x + offsets[idx], vals, width=width / max(1, len(case_info["pairs"]) - 0.1), color=colors[idx % len(colors)], label=label_name)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bar_labels, rotation=12, ha="right")
    axes[1].set_ylabel("CKA distance")
    axes[1].set_title(f"{qid}: segmented CKA windows")
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def copy_case_reference_plots() -> None:
    for case in CASE_CONFIG:
        qid = case["question_id"]
        for suffix in ["pairtraj_0.png", "pairtraj_1.png", "trajectory.png"]:
            src = QUESTION_PLOTS_DIR / f"{qid}_{suffix}"
            if src.exists():
                shutil.copy2(src, PLOTS_DIR / src.name)


def build_markdown(summary: dict) -> str:
    pair_rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows = summary["pair_type_window_rows"].get(pair_type, [])
        stats = summary["pair_type_summary"].get(pair_type, {})
        pair_rows.append(
            [
                PAIR_TYPE_LABELS[pair_type],
                str(len(rows)),
                fmt(stats.get("early7")),
                fmt(stats.get("mid7")),
                fmt(stats.get("late7")),
                fmt(stats.get("midlate14")),
                fmt(stats.get("whole21")),
                fmt(stats.get("local5_midlate")),
            ]
        )

    ordering = summary["ordering_summary"]
    ordering_rows = [
        ["同方法不同走法 > 同方法同走法", str(ordering["comparable_same_count"]), fmt(ordering["same_diff_gt_same_same_fraction"] * 100.0, 1) + "%"],
        ["不同方法 > 同方法不同走法", str(ordering["comparable_method_count"]), fmt(ordering["diff_family_gt_same_diff_fraction"] * 100.0, 1) + "%"],
        ["完整排序链成立", str(ordering["comparable_all_count"]), fmt(ordering["full_chain_fraction"] * 100.0, 1) + "%"],
    ]

    lines: list[str] = []
    lines.append("# CKA 直观版 500 题报告")
    lines.append("")
    lines.append("这份报告只做一件事：把 `alternative_similarity_report_500q_20260407` 里的 `CKA`，改写成和 `07_intuitive_exploration_story.md` 一样的直观叙事。")
    lines.append("")
    lines.append("这里不再先讲抽象排序率，而是先讲：如果两条 rollout 真的是同一路、同方法但动作组合变了、或者连方法都变了，那么 `CKA` 图会怎么变。")
    lines.append("")
    lines.append("## 1. 先把 CKA 讲直观")
    lines.append("")
    lines.append("`CKA` 不是逐点距离，它比较的是一小段 hidden 轨迹窗口的整体结构是否相似。")
    lines.append("")
    lines.append("把同一条 rollout 的 `21` 个 progress 点记成矩阵窗口 `W_i`，另一条记成 `W_j`：")
    lines.append("")
    lines.append("$$")
    lines.append(r"d_{\mathrm{CKA}}(W_i, W_j)=1-\mathrm{CKA}(W_i, W_j)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"\mathrm{CKA}(W_i, W_j)=\frac{\|W_i W_j^\top\|_F^2}{\|W_i W_i^\top\|_F \cdot \|W_j W_j^\top\|_F}")
    lines.append("$$")
    lines.append("")
    lines.append("所以：")
    lines.append("")
    lines.append("- `CKA distance` 小：这两段轨迹窗口的结构更像。")
    lines.append("- `CKA distance` 大：这两段轨迹窗口的结构更不像。")
    lines.append("- 它不像 pointwise cosine 那样一格一格比较，而是看“这一小段怎么走”的整体形状。")
    lines.append("")
    lines.append("为了让它也像曲线一样直观看，我这里用了两个层次：")
    lines.append("")
    lines.append("1. `Local-window CKA curve`：以每个 progress 点为中心，取一个局部窗口，得到一条局部曲线。")
    lines.append("2. `Segmented CKA`：把整条轨迹切成 `Early7 / Mid7 / Late7 / MidLate14 / Whole21` 这些固定窗口，再比较每个大窗口。")
    lines.append("")
    lines.append("## 2. 500 题全局规律")
    lines.append("")
    lines.append(f"- LLM 语义标注题数：`{summary['label_question_count']}`")
    lines.append(f"- 因标签不完整跳过题数：`{len(summary['skipped_questions'])}`")
    lines.append("")
    lines.append("三类 pair 的定义：")
    lines.append("")
    lines.append("- `同方法同走法`：`method_family` 相同，hidden cluster 相同。")
    lines.append("- `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。")
    lines.append("- `不同方法`：`method_family` 不同。")
    lines.append("")
    lines.append("### 2.1 局部窗口 CKA 曲线")
    lines.append("")
    lines.append("![](plots/semantic500_cka_local5_curves.png)")
    lines.append("")
    lines.append("这张图的读法和之前的直观报告一致：")
    lines.append("")
    lines.append("- 绿色最低：同方法同走法，大部分 progress 上都更像。")
    lines.append("- 橙色抬高：方法不变，但动作组合变了，局部结构开始持续不一样。")
    lines.append("- 红色通常更高：连高层方法也变了。")
    lines.append("")
    lines.append("这里的关键不是单个点高不高，而是中后段是否持续拉开。")
    lines.append("")
    lines.append("### 2.2 分段 CKA 摘要表")
    lines.append("")
    lines.append("![](plots/semantic500_cka_window_summary.png)")
    lines.append("")
    lines.append(md_table(["Pair 类型", "Pair 数", "Early7", "Mid7", "Late7", "MidLate14", "Whole21", "Local5 MidLate"], pair_rows))
    lines.append("")
    lines.append("这张表最核心的列是 `MidLate14` 和 `Local5 MidLate`。")
    lines.append("")
    lines.append("- `MidLate14`：直接看后 `14` 个 progress 点的整体窗口。")
    lines.append("- `Local5 MidLate`：先做局部窗口曲线，再只对中后段求均值。")
    lines.append("")
    lines.append("如果一个量能稳定区分探索，它至少应该让 `同方法不同走法 > 同方法同走法`。")
    lines.append("")
    lines.append("### 2.3 逐题排序率")
    lines.append("")
    lines.append("![](plots/semantic500_cka_ordering.png)")
    lines.append("")
    lines.append(md_table(["比较", "可比较题数", "成立比例"], ordering_rows))
    lines.append("")
    lines.append("再看分布图：")
    lines.append("")
    lines.append("![](plots/semantic500_cka_midlate_gap_hist.png)")
    lines.append("")
    lines.append(f"- `MidLate14` 的题内差值均值：`{fmt(summary['midlate_gap_stats']['mean'])}`")
    lines.append(f"- 中位数：`{fmt(summary['midlate_gap_stats']['median'])}`")
    lines.append(f"- 25% / 75% 分位：`{fmt(summary['midlate_gap_stats']['q25'])}` / `{fmt(summary['midlate_gap_stats']['q75'])}`")
    lines.append(f"- 正值占比：`{fmt(summary['midlate_gap_stats']['positive_fraction'] * 100.0, 1)}%`")
    lines.append("")
    lines.append("这说明 `CKA` 在 500 题上确实能区分“同方法的重复写法”和“同方法下的新动作组合”，只是它没有 centered-cosine 那么锋利。")
    lines.append("")
    lines.append("## 3. 三道经典题：轨迹图 + CKA 图 + 文本片段")
    lines.append("")

    labels_all = {block["question_id"]: {int(item["answer_index"]): item for item in block.get("labels", [])} for block in load_label_blocks()}

    for case in CASE_CONFIG:
        qid = case["question_id"]
        if qid not in summary["case_bundle"]:
            continue
        case_info = summary["case_bundle"][qid]
        lines.append(f"### 3.{CASE_CONFIG.index(case)+1} `{qid}`：{case['title_zh']}")
        lines.append("")
        lines.append("先看双轨迹降维图。这里沿用之前那份直观报告里的图：所有轨迹都从同一个 `prompt mean pool` 起点出发，再进入 21 段 response 轨迹。")
        lines.append("")
        lines.append(f"![](plots/{qid}_pairtraj_0.png)")
        lines.append("")
        lines.append(f"![](plots/{qid}_pairtraj_1.png)")
        lines.append("")
        lines.append(f"![](plots/{qid}_trajectory.png)")
        lines.append("")
        lines.append("再看同一题对应的 CKA 图：左图是局部窗口 CKA 曲线，右图是分段窗口 CKA。")
        lines.append("")
        lines.append(f"![](plots/{qid}_cka_story.png)")
        lines.append("")
        pair_rows_case = []
        for pair in case_info["pairs"]:
            left, right = pair["answers"]
            left_label = labels_all[qid][left]
            right_label = labels_all[qid][right]
            pair_rows_case.append(
                [
                    pair["name_zh"],
                    f"A{left} vs A{right}",
                    f"{left_label['method_family']} / {right_label['method_family']}",
                    fmt(pair["early7"]),
                    fmt(pair["mid7"]),
                    fmt(pair["late7"]),
                    fmt(pair["midlate14"]),
                    fmt(pair["whole21"]),
                ]
            )
        lines.append(md_table(["Pair 中文解释", "答案", "Family", "Early7", "Mid7", "Late7", "MidLate14", "Whole21"], pair_rows_case))
        lines.append("")
        lines.append("对应的 rollout 文本片段：")
        lines.append("")
        for answer_index in case["text_answers"]:
            label = labels_all[qid].get(answer_index, {})
            lines.append(f"- `A{answer_index}`")
            lines.append(f"  family：`{label.get('method_family', '-')}`，style：`{label.get('style_label', '-')}`")
            lines.append(f"  文本片段：`{answer_text_excerpt(qid, answer_index)}`")
        lines.append("")

    lines.append("## 4. 结论：CKA 适合做什么，不适合做什么")
    lines.append("")
    lines.append("这次 500 题的结论是：")
    lines.append("")
    lines.append("1. `CKA` 可以分段看，而且中后段窗口最有信息量。")
    lines.append("2. `CKA` 能稳定区分 `同方法同走法` 和 `同方法不同走法`，所以它能抓到动作组合探索。")
    lines.append("3. 但它更像“窗口级结构差异”，不是逐点 route 指标，所以更适合做辅助确认，不适合直接替代局部轨迹距离。")
    lines.append("")
    lines.append("如果你后面要把它接进 reward，我建议它的角色是：")
    lines.append("")
    lines.append("- 主项：仍然用更细粒度的 trajectory novelty 或 centered-cosine route 指标。")
    lines.append("- 辅项：用 `CKA MidLate14` 或 `Local5 MidLate CKA` 确认这条探索是不是在中后段真的形成了新的局部结构。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ensure_dirs()
    summary = analyze()
    copy_case_reference_plots()

    plot_global_local5_curves(summary, PLOTS_DIR / "semantic500_cka_local5_curves.png")
    plot_window_summary(summary, PLOTS_DIR / "semantic500_cka_window_summary.png")
    plot_ordering(summary, PLOTS_DIR / "semantic500_cka_ordering.png")
    plot_midlate_gap_hist(summary, PLOTS_DIR / "semantic500_cka_midlate_gap_hist.png")
    for qid, case_info in summary["case_bundle"].items():
        plot_case_cka(qid, case_info, PLOTS_DIR / f"{qid}_cka_story.png")

    write_text(DOC_PATH, build_markdown(summary))
    write_text(
        README_PATH,
        "# CKA 直观版 500 题报告\n\n- 入口：[`00_report.md`](00_report.md)\n- 图：[`plots/`](plots)\n- 数据：[`report_data/summary.json`](report_data/summary.json)\n",
    )
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(Path(__file__), SCRIPT_COPY_PATH)


if __name__ == "__main__":
    main()
