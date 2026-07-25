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
OUTPUT_DIR = RUN_DIR / "alternative_shared_residual_report_500q_20260407"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORT_DATA_DIR = OUTPUT_DIR / "report_data"
SCRIPTS_DIR = OUTPUT_DIR / "scripts"

LLM_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
ANSWER_METRICS_PATH = RUN_DIR / "hidden_state_talks_report_20260407" / "report_data" / "derived_answer_metrics.csv"
SEMANTIC_SUMMARY_PATH = RUN_DIR / "hidden_state_action_composition_report_20260407" / "report_data" / "semantic_pair_report_500q_summary.json"

DOC_PATH = OUTPUT_DIR / "00_report.md"
README_PATH = OUTPUT_DIR / "README.md"
SUMMARY_PATH = REPORT_DATA_DIR / "summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_shared_residual_similarity_500q_report.py"

PAIR_TYPE_LABELS = {
    "same_family_same_route": "同方法同走法",
    "same_family_diff_route": "同方法不同走法",
    "diff_family": "不同方法",
}

PAIR_TYPE_LABELS_ASCII = {
    "same_family_same_route": "same family + same route",
    "same_family_diff_route": "same family + diff route",
    "diff_family": "diff family",
}

PAIR_TYPE_COLORS = {
    "same_family_same_route": "#287271",
    "same_family_diff_route": "#ee964b",
    "diff_family": "#c5283d",
}

METRIC_SPECS = [
    ("raw_traj", "raw traj"),
    ("raw_midlate", "raw midlate"),
    ("self_centered_traj", "self-centered traj"),
    ("self_centered_midlate", "self-centered midlate"),
    ("shared_residual_traj", "shared-residual traj"),
    ("shared_residual_midlate", "shared-residual midlate"),
]

ORDERING_METRICS = [
    ("shared_residual_midlate", "Shared Residual MidLate"),
    ("shared_residual_traj", "Shared Residual Traj"),
    ("raw_midlate", "Raw MidLate"),
    ("raw_traj", "Raw Traj"),
    ("self_centered_midlate", "Self-Centered MidLate"),
    ("self_centered_traj", "Self-Centered Traj"),
]

CASE_CONFIG = [
    {
        "question_id": "question_00405",
        "title_zh": "方法级分叉正例",
        "pairs": [
            {"name": "same route", "answers": (0, 5)},
            {"name": "different method", "answers": (0, 1)},
        ],
    },
    {
        "question_id": "question_00387",
        "title_zh": "同方法下动作组合分叉",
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


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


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


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().to(torch.float32)
    y = y.detach().to(torch.float32)
    denom = torch.norm(x) * torch.norm(y)
    if denom.item() <= 1e-12:
        return 0.0
    return float(1.0 - torch.dot(x, y).item() / denom.item())


def self_centered_cosine_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    return cosine_distance(x - x.mean(), y - y.mean())


def load_label_blocks() -> list[dict]:
    return read_json(LLM_LABELS_PATH)


def build_answer_lookup(rows: list[dict[str, str]]) -> dict[str, dict[int, dict[str, str]]]:
    out: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        out[row["question_id"]][int(row["answer_index"])] = row
    return out


def filter_complete_blocks(
    label_blocks: list[dict], by_question_answer: dict[str, dict[int, dict[str, str]]]
) -> tuple[list[dict], list[dict]]:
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


def sequence_for_all_answers(question_id: str) -> dict[int, torch.Tensor]:
    record = read_json(RUN_DIR / "questions" / question_id / "question_record.json")
    out = {}
    for answer in record["answers"]:
        idx = int(answer["answer_index"])
        out[idx] = load_equal_sequence_from_file(
            answer["hidden_state_artifacts"]["response_hidden_state_file"], 21
        ).detach().to(torch.float32)
    return out


def progress_curves(
    seq_left: torch.Tensor,
    seq_right: torch.Tensor,
    residual_left: torch.Tensor,
    residual_right: torch.Tensor,
) -> dict[str, list[float]]:
    n = min(seq_left.size(0), seq_right.size(0), residual_left.size(0), residual_right.size(0))
    raw = []
    self_centered = []
    shared_residual = []
    for idx in range(n):
        raw.append(cosine_distance(seq_left[idx], seq_right[idx]))
        self_centered.append(self_centered_cosine_distance(seq_left[idx], seq_right[idx]))
        shared_residual.append(cosine_distance(residual_left[idx], residual_right[idx]))
    return {
        "raw": raw,
        "self_centered": self_centered,
        "shared_residual": shared_residual,
    }


def summarize_curve_set(curves: list[list[float]]) -> dict[str, list[float]]:
    arr = np.asarray(curves, dtype=np.float64)
    return {
        "mean": arr.mean(axis=0).tolist(),
        "q25": np.quantile(arr, 0.25, axis=0).tolist(),
        "q75": np.quantile(arr, 0.75, axis=0).tolist(),
    }


def analyze(answer_rows: list[dict[str, str]], label_blocks: list[dict]) -> tuple[dict, dict]:
    by_question_answer = build_answer_lookup(answer_rows)
    pair_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
    pair_curves_by_metric_type: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    ordering_by_metric: dict[str, list[dict[str, float | str | None]]] = defaultdict(list)
    case_bundle: dict[str, dict] = {}
    case_questions = {item["question_id"] for item in CASE_CONFIG}

    for block in label_blocks:
        qid = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        answer_lookup = by_question_answer[qid]
        correct_indexes = sorted(idx for idx, row in answer_lookup.items() if row["correct"] == "1" and idx in labels)
        if len(correct_indexes) < 2:
            continue

        all_seq = sequence_for_all_answers(qid)
        shared_mean = torch.stack([all_seq[idx] for idx in sorted(all_seq.keys())], dim=0).mean(dim=0)
        residual_seq = {idx: all_seq[idx] - shared_mean for idx in all_seq}

        metric_values_by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        if qid in case_questions:
            case_bundle[qid] = {"pairs": []}

        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                pair_type = pair_type_for(labels[left], labels[right], answer_lookup[left], answer_lookup[right])

                curves = progress_curves(all_seq[left], all_seq[right], residual_seq[left], residual_seq[right])
                metric_row = {
                    "raw_traj": mean(curves["raw"]),
                    "raw_midlate": mean(curves["raw"][7:]),
                    "self_centered_traj": mean(curves["self_centered"]),
                    "self_centered_midlate": mean(curves["self_centered"][7:]),
                    "shared_residual_traj": mean(curves["shared_residual"]),
                    "shared_residual_midlate": mean(curves["shared_residual"][7:]),
                }
                pair_metrics[pair_type].append(metric_row)
                for metric_name, value in metric_row.items():
                    metric_values_by_type[pair_type][metric_name].append(value)
                for curve_name, curve in curves.items():
                    pair_curves_by_metric_type[curve_name][pair_type].append(curve)

        for metric_name, _ in METRIC_SPECS:
            ordering_by_metric[metric_name].append(
                {
                    "question_id": qid,
                    "same_family_same_route": mean(metric_values_by_type["same_family_same_route"][metric_name])
                    if metric_values_by_type["same_family_same_route"][metric_name]
                    else None,
                    "same_family_diff_route": mean(metric_values_by_type["same_family_diff_route"][metric_name])
                    if metric_values_by_type["same_family_diff_route"][metric_name]
                    else None,
                    "diff_family": mean(metric_values_by_type["diff_family"][metric_name])
                    if metric_values_by_type["diff_family"][metric_name]
                    else None,
                }
            )

        if qid in case_questions:
            for case in CASE_CONFIG:
                if case["question_id"] != qid:
                    continue
                for pair in case["pairs"]:
                    left, right = pair["answers"]
                    curves = progress_curves(all_seq[left], all_seq[right], residual_seq[left], residual_seq[right])
                    case_bundle[qid]["pairs"].append(
                        {
                            "name": pair["name"],
                            "answers": pair["answers"],
                            "raw_curve": curves["raw"],
                            "self_centered_curve": curves["self_centered"],
                            "shared_residual_curve": curves["shared_residual"],
                            "raw_traj": mean(curves["raw"]),
                            "raw_midlate": mean(curves["raw"][7:]),
                            "self_centered_traj": mean(curves["self_centered"]),
                            "self_centered_midlate": mean(curves["self_centered"][7:]),
                            "shared_residual_traj": mean(curves["shared_residual"]),
                            "shared_residual_midlate": mean(curves["shared_residual"][7:]),
                        }
                    )

    curve_summary = {
        metric_name: {pair_type: summarize_curve_set(curves) for pair_type, curves in by_type.items() if curves}
        for metric_name, by_type in pair_curves_by_metric_type.items()
    }
    return {
        "pair_metrics": pair_metrics,
        "curve_summary": curve_summary,
        "ordering_by_metric": ordering_by_metric,
    }, case_bundle


def summarize_pair_metrics(pair_metrics: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for pair_type, rows in pair_metrics.items():
        out[pair_type] = {}
        if not rows:
            continue
        for metric_name, _ in METRIC_SPECS:
            out[pair_type][metric_name] = mean([float(row[metric_name]) for row in rows])
    return out


def ordering_stats(rows: list[dict[str, float | str | None]]) -> dict[str, float]:
    comparable_same = [row for row in rows if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None]
    comparable_method = [row for row in rows if row["same_family_diff_route"] is not None and row["diff_family"] is not None]
    comparable_all = [row for row in rows if all(row[key] is not None for key in ["same_family_same_route", "same_family_diff_route", "diff_family"])]
    return {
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


def plot_metric_summary(summary: dict[str, dict[str, float]], out_path: Path) -> None:
    metric_names = [
        ("raw_midlate", "raw midlate"),
        ("self_centered_midlate", "self-centered midlate"),
        ("shared_residual_midlate", "shared-residual midlate"),
        ("raw_traj", "raw traj"),
        ("self_centered_traj", "self-centered traj"),
        ("shared_residual_traj", "shared-residual traj"),
    ]
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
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
    ax.set_title("500 labeled questions: raw vs self-centered vs shared-residual cosine")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ordering(ordering_summary: dict[str, dict[str, float]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))
    x = np.arange(len(ORDERING_METRICS))
    same_vals = [ordering_summary[name]["same_diff_gt_same_same_fraction"] for name, _ in ORDERING_METRICS]
    method_vals = [ordering_summary[name]["diff_family_gt_same_diff_fraction"] for name, _ in ORDERING_METRICS]

    axes[0].bar(x, same_vals, color="#ee964b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label for _, label in ORDERING_METRICS], rotation=20, ha="right")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("question fraction")
    axes[0].set_title("same-family-diff-route > same-family-same-route")
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].bar(x, method_vals, color="#c5283d")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([label for _, label in ORDERING_METRICS], rotation=20, ha="right")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("question fraction")
    axes[1].set_title("diff-family > same-family-diff-route")
    axes[1].grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_progress_curves(curve_summary: dict[str, dict[str, dict[str, list[float]]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.8), sharey=True)
    configs = [
        ("raw", "raw cosine"),
        ("self_centered", "self-centered cosine"),
        ("shared_residual", "shared-residual cosine"),
    ]
    for ax, (metric_name, title) in zip(axes, configs):
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            stats = curve_summary[metric_name][pair_type]
            mean_curve = np.asarray(stats["mean"], dtype=np.float64)
            q25 = np.asarray(stats["q25"], dtype=np.float64)
            q75 = np.asarray(stats["q75"], dtype=np.float64)
            ax.plot(DENSE_PROGRESS, mean_curve, linewidth=2.4, color=PAIR_TYPE_COLORS[pair_type], label=PAIR_TYPE_LABELS_ASCII[pair_type])
            ax.fill_between(DENSE_PROGRESS, q25, q75, color=PAIR_TYPE_COLORS[pair_type], alpha=0.16)
        ax.set_title(title)
        ax.set_xlabel("progress")
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("distance")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_case_bundle(case_bundle: dict[str, dict], out_dir: Path) -> None:
    colors = {
        "raw": "#4C78A8",
        "self": "#F58518",
        "shared": "#54A24B",
    }
    for case in CASE_CONFIG:
        qid = case["question_id"]
        if qid not in case_bundle:
            continue
        pairs = case_bundle[qid]["pairs"]
        fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs), 4.6), sharey=True)
        if len(pairs) == 1:
            axes = [axes]
        for ax, pair in zip(axes, pairs):
            ax.plot(DENSE_PROGRESS, pair["raw_curve"], linewidth=2.2, color=colors["raw"], label="raw cosine")
            ax.plot(DENSE_PROGRESS, pair["self_centered_curve"], linewidth=2.2, color=colors["self"], label="self-centered")
            ax.plot(DENSE_PROGRESS, pair["shared_residual_curve"], linewidth=2.2, color=colors["shared"], label="shared-residual")
            ax.set_title(f"{pair['name']} (A{pair['answers'][0]} vs A{pair['answers'][1]})")
            ax.set_xlabel("progress")
            ax.grid(alpha=0.22)
        axes[0].set_ylabel("distance")
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"{qid}_curve_compare.png", dpi=180)
        plt.close(fig)


def build_markdown(summary: dict, semantic_summary: dict) -> str:
    pair_metric_summary = summary["pair_metric_summary"]
    ordering_summary = summary["ordering_summary"]
    rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows.append(
            [
                PAIR_TYPE_LABELS[pair_type],
                str(len(summary["pair_metrics"][pair_type])),
                fmt(pair_metric_summary[pair_type]["raw_traj"]),
                fmt(pair_metric_summary[pair_type]["self_centered_traj"]),
                fmt(pair_metric_summary[pair_type]["shared_residual_traj"]),
                fmt(pair_metric_summary[pair_type]["raw_midlate"]),
                fmt(pair_metric_summary[pair_type]["self_centered_midlate"]),
                fmt(pair_metric_summary[pair_type]["shared_residual_midlate"]),
            ]
        )

    ordering_rows = []
    for metric_name, label in ORDERING_METRICS:
        stats = ordering_summary[metric_name]
        ordering_rows.append(
            [
                label,
                str(stats["comparable_same_count"]),
                fmt(stats["same_diff_gt_same_same_fraction"] * 100.0, 1) + "%",
                str(stats["comparable_method_count"]),
                fmt(stats["diff_family_gt_same_diff_fraction"] * 100.0, 1) + "%",
                str(stats["comparable_all_count"]),
                fmt(stats["full_chain_fraction"] * 100.0, 1) + "%",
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
        case_sections.append(f"![](plots/{qid}_curve_compare.png)")
        case_sections.append("")
        case_rows = []
        for pair in case_info["pairs"]:
            case_rows.append(
                [
                    pair["name"],
                    f"A{pair['answers'][0]} vs A{pair['answers'][1]}",
                    fmt(pair["raw_traj"]),
                    fmt(pair["self_centered_traj"]),
                    fmt(pair["shared_residual_traj"]),
                    fmt(pair["raw_midlate"]),
                    fmt(pair["self_centered_midlate"]),
                    fmt(pair["shared_residual_midlate"]),
                ]
            )
        case_sections.append(
            md_table(
                [
                    "Pair",
                    "答案",
                    "Raw Traj",
                    "Self-Centered Traj",
                    "Shared-Residual Traj",
                    "Raw MidLate",
                    "Self-Centered MidLate",
                    "Shared-Residual MidLate",
                ],
                case_rows,
            )
        )
        case_sections.append("")

    lines: list[str] = []
    lines.append("# 500 题共享 backbone 残差相似度报告")
    lines.append("")
    lines.append("这份报告只做一件事：把你说的“去掉同题同 progress 的共享向量”真正落成一个新指标，然后用 `500` 题全量语义标签重算一次。")
    lines.append("")
    lines.append("旧的两份 `alternative_similarity` 里，所谓 `centered cosine` 实际上是对每个向量各自减去自己的维度均值：")
    lines.append("")
    lines.append("$$")
    lines.append(r"\tilde h = h-\mathrm{mean}(h)")
    lines.append("$$")
    lines.append("")
    lines.append("这个量不等于“去掉共享 backbone”。所以这次我单独重做，不覆盖旧报告。")
    lines.append("")
    lines.append("## 1. 这次真正改了什么")
    lines.append("")
    lines.append("对同一道题 `q`、同一个 progress 点 `p`，先用这道题的 `8` 条 rollout 算共享均值：")
    lines.append("")
    lines.append("$$")
    lines.append(r"\mu_q(p)=\frac{1}{8}\sum_{a=0}^{7} h_{q,a}(p)")
    lines.append("$$")
    lines.append("")
    lines.append("再把每条 rollout 的残差取出来：")
    lines.append("")
    lines.append("$$")
    lines.append(r"r_{q,a}(p)=h_{q,a}(p)-\mu_q(p)")
    lines.append("$$")
    lines.append("")
    lines.append("最后比较两条 rollout 的残差方向：")
    lines.append("")
    lines.append("$$")
    lines.append(r"d_{\mathrm{shared\_res}}(p)=1-\cos(r_{q,i}(p), r_{q,j}(p))")
    lines.append("$$")
    lines.append("")
    lines.append("为了对照，我把三种量并排放在一起：")
    lines.append("")
    lines.append("- `raw cosine`：直接比较原向量。")
    lines.append("- `self-centered cosine`：每个向量各自减自己的维度均值。")
    lines.append("- `shared-residual cosine`：先减掉同题同 progress 的共享 backbone。")
    lines.append("")
    lines.append("## 2. 统计口径")
    lines.append("")
    lines.append(f"- `500` 题，`4000` 条 rollout。")
    lines.append(f"- 使用了 `500` 题 LLM 语义标签。")
    lines.append(f"- `used_question_count={summary['used_question_count']}`，跳过缺标签题 `={len(summary['skipped_blocks'])}`。")
    lines.append(f"- 旧语义全局里，多簇正确题数是 `223`，中后段几何分离余量均值是 `{fmt(semantic_summary['global_stats']['gap_midlate_mean'])}`。")
    lines.append("")
    lines.append("三类 pair 定义不变：")
    lines.append("")
    lines.append("- `同方法同走法`：`method_family` 相同，hidden cluster 相同。")
    lines.append("- `同方法不同走法`：`method_family` 相同，hidden cluster 不同。")
    lines.append("- `不同方法`：`method_family` 不同。")
    lines.append("")
    lines.append("## 3. 三种 cosine 口径的 pair 均值")
    lines.append("")
    lines.append("![](plots/semantic500_metric_summary.png)")
    lines.append("")
    lines.append(
        md_table(
            ["Pair 类型", "Pair 数", "Raw Traj", "Self-Centered Traj", "Shared-Residual Traj", "Raw MidLate", "Self-Centered MidLate", "Shared-Residual MidLate"],
            rows,
        )
    )
    lines.append("")
    lines.append("看这张图时，最重要的不是绝对数值，而是排序是否更符合“新动作组合 > 复制路线”。")
    lines.append("")
    lines.append("如果 `shared-residual` 真把共享骨架减掉了，那么它应该更集中地保留“剩下来的分叉部分”，而不是把公共推理骨架也一起算进距离。")
    lines.append("")
    lines.append("## 4. 哪种量更稳定地区分复制路线和新路线")
    lines.append("")
    lines.append("![](plots/semantic500_ordering.png)")
    lines.append("")
    lines.append(
        md_table(
            ["指标", "可比较题数1", "同方法不同走法 > 同方法同走法", "可比较题数2", "不同方法 > 同方法不同走法", "全链可比较题数", "同走法 < 不同走法 < 不同方法"],
            ordering_rows,
        )
    )
    lines.append("")
    lines.append("这张图的读法是：")
    lines.append("")
    lines.append("- 第一列越高，越说明它能把“复制路线”和“新动作组合路线”分开。")
    lines.append("- 第二列越高，越说明它能继续把“不同方法”排得更远。")
    lines.append("- 第三列更苛刻，要求三类 pair 全排序。")
    lines.append("")
    lines.append("## 5. 三种量的 500 题 progress 曲线")
    lines.append("")
    lines.append("![](plots/semantic500_progress_compare.png)")
    lines.append("")
    lines.append("这张图最值得看的是第三栏。")
    lines.append("")
    lines.append("如果 `shared-residual cosine` 仍然能让三类 pair 拉开，说明减掉共享 backbone 之后，组内真正的分叉结构还在。")
    lines.append("")
    lines.append("如果它明显塌掉，说明原来的分离主要来自公共骨架强弱差异，而不是探索残差。")
    lines.append("")
    lines.append("## 6. 三道经典题")
    lines.append("")
    lines.extend(case_sections)
    lines.append("## 7. 结论")
    lines.append("")
    lines.append("这次最关键的问题不是“旧报告是不是完全错了”，而是“旧 centered cosine 其实回答了另一个问题”。")
    lines.append("")
    lines.append("旧 `self-centered cosine` 更像：")
    lines.append("")
    lines.append("- 去掉每个向量自己的整体偏移")
    lines.append("- 看向量内部维度起伏结构还像不像")
    lines.append("")
    lines.append("新的 `shared-residual cosine` 才是在回答：")
    lines.append("")
    lines.append("- 去掉同题同 progress 的公共 backbone 之后")
    lines.append("- 剩下来的分叉残差，还能不能稳定地区分复制路线和新路线")
    lines.append("")
    lines.append("所以这次你应该重点看两件事：")
    lines.append("")
    lines.append("1. `shared_residual_midlate` 的排序率是不是优于或接近 `raw_midlate`。")
    lines.append("2. 典型题里，`shared-residual` 会不会让“真正的分叉”更清楚，同时把公共骨架造成的假差异压下去。")
    lines.append("")
    lines.append("如果这两个方向都成立，那么后面做 intrinsic reward 时，`shared-residual cosine` 会比旧的 `self-centered cosine` 更符合你现在的理论目标。")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    ensure_dirs()
    answer_rows = read_csv(ANSWER_METRICS_PATH)
    label_blocks = load_label_blocks()
    by_question_answer = build_answer_lookup(answer_rows)
    kept_blocks, skipped_blocks = filter_complete_blocks(label_blocks, by_question_answer)
    semantic_summary = read_json(SEMANTIC_SUMMARY_PATH)

    analysis, case_bundle = analyze(answer_rows, kept_blocks)
    pair_metric_summary = summarize_pair_metrics(analysis["pair_metrics"])
    ordering_summary = {metric_name: ordering_stats(rows) for metric_name, rows in analysis["ordering_by_metric"].items()}

    plot_metric_summary(pair_metric_summary, PLOTS_DIR / "semantic500_metric_summary.png")
    plot_ordering(ordering_summary, PLOTS_DIR / "semantic500_ordering.png")
    plot_progress_curves(analysis["curve_summary"], PLOTS_DIR / "semantic500_progress_compare.png")
    plot_case_bundle(case_bundle, PLOTS_DIR)

    summary = {
        "label_question_count": len(label_blocks),
        "used_question_count": len(kept_blocks),
        "skipped_blocks": skipped_blocks,
        "pair_metrics": {k: v for k, v in analysis["pair_metrics"].items()},
        "pair_metric_summary": pair_metric_summary,
        "ordering_summary": ordering_summary,
        "curve_summary": analysis["curve_summary"],
        "case_bundle": case_bundle,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    write_text(DOC_PATH, build_markdown(summary, semantic_summary))
    write_text(README_PATH, "# Shared Residual Similarity Report 500Q\n\n- [00_report.md](00_report.md)\n")
    shutil.copy2(Path(__file__), SCRIPT_COPY_PATH)


if __name__ == "__main__":
    main()
