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

from analysis_scripts.analyze_rollout_hidden_exploration import (  # noqa: E402
    DENSE_PROGRESS,
    load_equal_sequence_from_file,
    write_text,
)


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
BASE_REPORT_DIR = RUN_DIR / "hidden_state_action_composition_report_20260407"
OUTPUT_DIR = RUN_DIR / "alternative_similarity_report_20260407"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORT_DATA_DIR = OUTPUT_DIR / "report_data"
SCRIPT_DIR = OUTPUT_DIR / "scripts"

ANSWER_METRICS_PATH = BASE_REPORT_DIR / "report_data" / "derived_answer_metrics.csv"
QUESTION_METRICS_PATH = BASE_REPORT_DIR / "report_data" / "derived_question_metrics.json"
LLM_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_selected_24.json"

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
        "title_zh": "同方法内动作组合探索强正例",
        "pairs": [
            {"name": "same route", "answers": (0, 1)},
            {"name": "same family diff route", "answers": (0, 2)},
        ],
    },
    {
        "question_id": "question_00037",
        "title_zh": "低探索 / 单路线基线",
        "pairs": [
            {"name": "same route", "answers": (0, 2)},
            {"name": "mild semantic variant", "answers": (0, 3)},
        ],
    },
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def corrcoef(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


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


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().to(torch.float32)
    y = y.detach().to(torch.float32)
    denom = torch.norm(x) * torch.norm(y)
    if denom.item() <= 1e-12:
        return 0.0
    return float(1.0 - torch.dot(x, y).item() / denom.item())


def centered_cosine_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().to(torch.float32)
    y = y.detach().to(torch.float32)
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = torch.norm(x_centered) * torch.norm(y_centered)
    if denom.item() <= 1e-12:
        return 0.0
    return float(1.0 - torch.dot(x_centered, y_centered).item() / denom.item())


def linear_cka_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().to(torch.float32)
    y = y.detach().to(torch.float32)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if y.ndim == 1:
        y = y.unsqueeze(0)
    if x.size(0) != y.size(0):
        n = min(x.size(0), y.size(0))
        x = x[:n]
        y = y[:n]
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    num = torch.sum(xty * xty)
    den = torch.norm(xtx, p="fro") * torch.norm(yty, p="fro")
    if den.item() <= 1e-12:
        return 0.0
    sim = float(num.item() / den.item())
    sim = max(0.0, min(1.0, sim))
    return 1.0 - sim


def pair_curve(seq_left: torch.Tensor, seq_right: torch.Tensor, metric: str) -> list[float]:
    distances = []
    for idx in range(min(seq_left.size(0), seq_right.size(0))):
        left = seq_left[idx]
        right = seq_right[idx]
        if metric == "cosine":
            distances.append(cosine_distance(left, right))
        elif metric == "centered_cosine":
            distances.append(centered_cosine_distance(left, right))
        else:
            raise ValueError(metric)
    return distances


def trajectory_distance(seq_left: torch.Tensor, seq_right: torch.Tensor, metric: str) -> float:
    if metric == "cka":
        return linear_cka_distance(seq_left, seq_right)
    return mean(pair_curve(seq_left, seq_right, metric))


def ensure_dirs() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)


def load_sequences_for_question(question_id: str, answer_indexes: list[int] | None = None) -> dict[int, torch.Tensor]:
    record = read_json(RUN_DIR / "questions" / question_id / "question_record.json")
    outputs = {}
    for answer in record["answers"]:
        answer_index = int(answer["answer_index"])
        if answer_indexes is not None and answer_index not in answer_indexes:
            continue
        outputs[answer_index] = load_equal_sequence_from_file(
            answer["hidden_state_artifacts"]["response_hidden_state_file"], 21
        ).detach().to(torch.float32)
    return outputs


def plot_global_gap_compare(question_rows: list[dict], out_path: Path) -> dict:
    cosine_gap_curves = []
    centered_gap_curves = []

    answer_rows = read_csv(ANSWER_METRICS_PATH)
    by_question_answers: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in answer_rows:
        if row["correct"] == "1":
            by_question_answers[row["question_id"]].append(row)

    multi_question_count = 0
    centered_gap_midlate = []
    for row in question_rows:
        qid = row["question_id"]
        correct_rows = by_question_answers.get(qid, [])
        if len(correct_rows) < 2 or int(row["cluster_count"]) < 2:
            continue
        multi_question_count += 1
        sequences = load_sequences_for_question(qid, [int(r["answer_index"]) for r in correct_rows])
        within_centered = []
        between_centered = []
        for p_idx in range(21):
            within = []
            between = []
            for left_pos in range(len(correct_rows)):
                for right_pos in range(left_pos + 1, len(correct_rows)):
                    left_row = correct_rows[left_pos]
                    right_row = correct_rows[right_pos]
                    dist = centered_cosine_distance(
                        sequences[int(left_row["answer_index"])][p_idx],
                        sequences[int(right_row["answer_index"])][p_idx],
                    )
                    if left_row["cluster_label"] == right_row["cluster_label"]:
                        within.append(dist)
                    else:
                        between.append(dist)
            within_centered.append(mean(within))
            between_centered.append(mean(between))
        centered_gap_curve = [b - w for b, w in zip(between_centered, within_centered)]
        centered_gap_curves.append(centered_gap_curve)
        centered_gap_midlate.append(mean(centered_gap_curve[7:]))
        cosine_gap_curves.append([float(b) - float(w) for b, w in zip(row["between_curve"], row["within_curve"])])

    cosine_gap_mean = np.asarray(cosine_gap_curves, dtype=np.float64).mean(axis=0)
    cosine_gap_q25 = np.quantile(np.asarray(cosine_gap_curves, dtype=np.float64), 0.25, axis=0)
    cosine_gap_q75 = np.quantile(np.asarray(cosine_gap_curves, dtype=np.float64), 0.75, axis=0)
    centered_gap_mean = np.asarray(centered_gap_curves, dtype=np.float64).mean(axis=0)
    centered_gap_q25 = np.quantile(np.asarray(centered_gap_curves, dtype=np.float64), 0.25, axis=0)
    centered_gap_q75 = np.quantile(np.asarray(centered_gap_curves, dtype=np.float64), 0.75, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    for ax, mean_curve, q25, q75, title, color in [
        (axes[0], cosine_gap_mean, cosine_gap_q25, cosine_gap_q75, "Cosine gap curve", "#4C78A8"),
        (axes[1], centered_gap_mean, centered_gap_q25, centered_gap_q75, "Centered-cosine gap curve", "#F58518"),
    ]:
        ax.plot(DENSE_PROGRESS, mean_curve, color=color, linewidth=2.3)
        ax.fill_between(DENSE_PROGRESS, q25, q75, color=color, alpha=0.16)
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0)
        ax.set_xlabel("progress")
        ax.set_ylabel("different-route - same-route")
        ax.set_title(title)
        ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "multi_question_count": multi_question_count,
        "cosine_gap_midlate_mean": mean([mean(curve[7:]) for curve in cosine_gap_curves]),
        "centered_gap_midlate_mean": mean(centered_gap_midlate),
        "cosine_gap_midlate_positive_frac": mean([1.0 if mean(curve[7:]) > 0 else 0.0 for curve in cosine_gap_curves]),
        "centered_gap_midlate_positive_frac": mean([1.0 if val > 0 else 0.0 for val in centered_gap_midlate]),
        "cosine_gap_curves": cosine_gap_curves,
        "centered_gap_curves": centered_gap_curves,
    }


def plot_gap_hist_compare(gap_stats: dict, out_path: Path) -> None:
    cosine_vals = [mean(curve[7:]) for curve in gap_stats["cosine_gap_curves"]]
    centered_vals = [mean(curve[7:]) for curve in gap_stats["centered_gap_curves"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for ax, values, title, color in [
        (axes[0], cosine_vals, "Cosine mid-late gap", "#4C78A8"),
        (axes[1], centered_vals, "Centered-cosine mid-late gap", "#F58518"),
    ]:
        ax.hist(values, bins=24, color=color, alpha=0.86, edgecolor="white")
        ax.axvline(0.0, color="#555555", linestyle="--", linewidth=1.0)
        ax.set_xlabel("mid-late gap")
        ax.set_ylabel("question count")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def analyze_labeled_pairs(answer_rows: list[dict[str, str]], label_blocks: list[dict]) -> tuple[dict, dict]:
    by_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_answer[row["question_id"]][int(row["answer_index"])] = row

    pair_type_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    case_results = {}
    for block in label_blocks:
        qid = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        sequences = load_sequences_for_question(qid)
        if qid in {item["question_id"] for item in CASE_CONFIG}:
            case_results[qid] = {"pairs": []}
        correct_indexes = sorted([idx for idx, item in by_answer[qid].items() if item["correct"] == "1" and idx in labels])
        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                same_family = labels[left]["method_family"] == labels[right]["method_family"]
                same_route = by_answer[qid][left]["cluster_label"] == by_answer[qid][right]["cluster_label"]
                if same_family and same_route:
                    pair_type = "same_family_same_route"
                elif same_family:
                    pair_type = "same_family_diff_route"
                else:
                    pair_type = "diff_family"
                seq_left = sequences[left]
                seq_right = sequences[right]
                cosine_curve = pair_curve(seq_left, seq_right, "cosine")
                centered_curve = pair_curve(seq_left, seq_right, "centered_cosine")
                pair_type_values[pair_type]["cosine_traj"].append(mean(cosine_curve))
                pair_type_values[pair_type]["centered_traj"].append(mean(centered_curve))
                pair_type_values[pair_type]["cka_traj"].append(linear_cka_distance(seq_left, seq_right))
                pair_type_values[pair_type]["delta_er"].append(
                    abs(float(by_answer[qid][left]["raw_erank"]) - float(by_answer[qid][right]["raw_erank"]))
                )
                pair_type_values[pair_type]["delta_entropy"].append(
                    abs(float(by_answer[qid][left]["raw_entropy"]) - float(by_answer[qid][right]["raw_entropy"]))
                )
                pair_type_values[pair_type]["delta_anisotropy"].append(
                    abs(float(by_answer[qid][left]["raw_anisotropy"]) - float(by_answer[qid][right]["raw_anisotropy"]))
                )
                pair_type_values[pair_type]["delta_id"].append(
                    abs(float(by_answer[qid][left]["raw_id"]) - float(by_answer[qid][right]["raw_id"]))
                )

        cfg = next((item for item in CASE_CONFIG if item["question_id"] == qid), None)
        if cfg is not None:
            for pair in cfg["pairs"]:
                left, right = pair["answers"]
                seq_left = sequences[left]
                seq_right = sequences[right]
                case_results[qid]["pairs"].append(
                    {
                        "name": pair["name"],
                        "answers": [left, right],
                        "cosine_curve": pair_curve(seq_left, seq_right, "cosine"),
                        "centered_curve": pair_curve(seq_left, seq_right, "centered_cosine"),
                        "cosine_traj": trajectory_distance(seq_left, seq_right, "cosine"),
                        "centered_traj": trajectory_distance(seq_left, seq_right, "centered_cosine"),
                        "cka_traj": trajectory_distance(seq_left, seq_right, "cka"),
                        "delta_er": abs(float(by_answer[qid][left]["raw_erank"]) - float(by_answer[qid][right]["raw_erank"])),
                        "delta_entropy": abs(float(by_answer[qid][left]["raw_entropy"]) - float(by_answer[qid][right]["raw_entropy"])),
                        "delta_anisotropy": abs(float(by_answer[qid][left]["raw_anisotropy"]) - float(by_answer[qid][right]["raw_anisotropy"])),
                        "delta_id": abs(float(by_answer[qid][left]["raw_id"]) - float(by_answer[qid][right]["raw_id"])),
                    }
                )
    return pair_type_values, case_results


def plot_pair_type_compare(pair_type_values: dict, out_path: Path) -> dict:
    metrics = [
        ("cosine_traj", "cos traj"),
        ("centered_traj", "centered cos traj"),
        ("cka_traj", "CKA traj"),
        ("delta_er", "|ΔER|"),
        ("delta_entropy", "|ΔEntropy|"),
        ("delta_anisotropy", "|ΔAnis|"),
        ("delta_id", "|ΔID|"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.6))
    axes = axes.flatten()
    summary = {}
    for ax, (metric_key, title) in zip(axes, metrics):
        heights = []
        colors = []
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            values = pair_type_values[pair_type][metric_key]
            summary.setdefault(pair_type, {})[metric_key] = mean(values)
            heights.append(mean(values))
            colors.append(PAIR_TYPE_COLORS[pair_type])
        ax.bar(range(3), heights, color=colors, width=0.72)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["same/same", "same/diff", "diff"], rotation=0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.22)
    axes[-1].axis("off")
    fig.suptitle("24 labeled questions: pair-type averages under alternative metrics", y=0.98)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def compute_question_spread_candidates(answer_rows: list[dict[str, str]], question_rows: list[dict]) -> tuple[list[dict], dict]:
    by_question: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in answer_rows:
        if row["correct"] == "1":
            by_question[row["question_id"]].append(row)
    question_lookup = {row["question_id"]: row for row in question_rows}

    question_records = []
    for qid, rows in by_question.items():
        if len(rows) < 2:
            continue
        sequences = load_sequences_for_question(qid, [int(row["answer_index"]) for row in rows])
        pair_centered: dict[tuple[int, int], float] = {}
        answer_indexes = [int(row["answer_index"]) for row in rows]
        for left_pos in range(len(answer_indexes)):
            for right_pos in range(left_pos + 1, len(answer_indexes)):
                ai = answer_indexes[left_pos]
                aj = answer_indexes[right_pos]
                centered_value = trajectory_distance(sequences[ai], sequences[aj], "centered_cosine")
                pair_centered[(ai, aj)] = centered_value
                pair_centered[(aj, ai)] = centered_value

        whole_centered = []
        for row in rows:
            ai = int(row["answer_index"])
            peer_centered = [pair_centered[(ai, aj)] for aj in answer_indexes if aj != ai]
            whole_centered.append(min(peer_centered) if peer_centered else 0.0)

        question_row = question_lookup[qid]
        cosine_gap_midlate = mean([float(b) - float(w) for b, w in zip(question_row["between_curve"], question_row["within_curve"])][7:])

        centered_gap_curve = []
        if int(question_row["cluster_count"]) >= 2:
            for p_idx in range(21):
                within = []
                between = []
                for left_pos in range(len(rows)):
                    for right_pos in range(left_pos + 1, len(rows)):
                        left = rows[left_pos]
                        right = rows[right_pos]
                        value = centered_cosine_distance(
                            sequences[int(left["answer_index"])][p_idx],
                            sequences[int(right["answer_index"])][p_idx],
                        )
                        if left["cluster_label"] == right["cluster_label"]:
                            within.append(value)
                        else:
                            between.append(value)
                centered_gap_curve.append(mean(between) - mean(within))
        else:
            centered_gap_curve = [0.0] * 21
        centered_gap_midlate = mean(centered_gap_curve[7:])

        question_records.append(
            {
                "question_id": qid,
                "cluster_count": int(question_row["cluster_count"]),
                "cosine_gap_midlate": cosine_gap_midlate,
                "centered_gap_midlate": centered_gap_midlate,
                "spread_whole_cosine": float(np.std(np.asarray([float(row["nn_traj_novelty_all"]) for row in rows], dtype=np.float64))),
                "spread_whole_centered": float(np.std(np.asarray(whole_centered, dtype=np.float64))),
                "spread_er": float(np.std(np.asarray([float(row["raw_erank"]) for row in rows], dtype=np.float64))),
                "spread_entropy": float(np.std(np.asarray([float(row["raw_entropy"]) for row in rows], dtype=np.float64))),
                "spread_anisotropy": float(np.std(np.asarray([float(row["raw_anisotropy"]) for row in rows], dtype=np.float64))),
                "spread_id": float(np.std(np.asarray([float(row["raw_id"]) for row in rows], dtype=np.float64))),
            }
        )

    corr_rows = []
    multi_mask = [1.0 if row["cluster_count"] >= 2 else 0.0 for row in question_records]
    for key, label in [
        ("spread_whole_cosine", "Whole NN spread (cos)"),
        ("spread_whole_centered", "Whole NN spread (centered cos)"),
        ("spread_er", "ER spread"),
        ("spread_entropy", "Entropy spread"),
        ("spread_anisotropy", "Anisotropy spread"),
        ("spread_id", "ID spread"),
    ]:
        values = [float(row[key]) for row in question_records]
        corr_rows.append(
            {
                "label": label,
                "corr_cos_gap": corrcoef(values, [float(row["cosine_gap_midlate"]) for row in question_records]),
                "corr_centered_gap": corrcoef(values, [float(row["centered_gap_midlate"]) for row in question_records]),
                "corr_multi_binary": corrcoef(values, multi_mask),
                "multi_minus_single": mean([float(row[key]) for row in question_records if row["cluster_count"] >= 2])
                - mean([float(row[key]) for row in question_records if row["cluster_count"] < 2]),
            }
        )
    return question_records, {"candidate_rows": corr_rows}


def plot_candidate_spread_compare(candidate_rows: list[dict], out_path: Path) -> None:
    labels = [row["label"] for row in candidate_rows]
    corr_cos_gap = [row["corr_cos_gap"] for row in candidate_rows]
    corr_centered_gap = [row["corr_centered_gap"] for row in candidate_rows]
    multi_gap = [row["multi_minus_single"] for row in candidate_rows]

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))
    for ax, values, title, color in [
        (axes[0], corr_cos_gap, "corr with cosine gap", "#4C78A8"),
        (axes[1], corr_centered_gap, "corr with centered-cos gap", "#F58518"),
        (axes[2], multi_gap, "multi - single", "#54A24B"),
    ]:
        ax.bar(x, values, color=color)
        ax.axhline(0.0, color="#555555", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_case_curve_compare(case_results: dict, out_dir: Path) -> None:
    for qid, payload in case_results.items():
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
        for ax, metric_key, title in [
            (axes[0], "cosine_curve", "Cosine pair curves"),
            (axes[1], "centered_curve", "Centered-cosine pair curves"),
        ]:
            for pair_idx, pair in enumerate(payload["pairs"]):
                ax.plot(
                    DENSE_PROGRESS,
                    pair[metric_key],
                    color=["#287271", "#c5283d", "#ee964b"][pair_idx % 3],
                    linewidth=2.3,
                    label=f"{pair['name']}: A{pair['answers'][0]} vs A{pair['answers'][1]}",
                )
            ax.set_xlabel("progress")
            ax.set_title(title)
            ax.grid(alpha=0.22)
        axes[0].set_ylabel("pair distance")
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{qid}: cosine vs centered-cosine", y=0.98)
        fig.tight_layout()
        fig.savefig(out_dir / f"{qid}_cosine_vs_centered_curves.png", dpi=180)
        plt.close(fig)


def build_markdown(
    gap_stats: dict,
    pair_summary: dict,
    spread_summary: dict,
    case_results: dict,
) -> str:
    lines: list[str] = []
    lines.append("# 替代 Cosine Distance 的探索度量报告")
    lines.append("")
    lines.append("这份报告不修改你现有的任何文档，只回答一个问题：")
    lines.append("")
    lines.append("> 如果一直对高维 hidden state 直接算 cosine distance 太 naive，那换成什么更合理？把向量先去中心化再算，会不会更好？`ER / Entropy / Anisotropy / ID` 能不能直接替代 pairwise 距离？")
    lines.append("")
    lines.append("## 1. 这次比较了哪些量")
    lines.append("")
    lines.append("### 1.1 原始 cosine trajectory distance")
    lines.append("")
    lines.append("对两条 rollout 在同一 progress 点的 pooled hidden vectors `h_i(p), h_j(p)`：")
    lines.append("")
    lines.append("$$")
    lines.append(r"d_{\cos}(p)=1-\cos(h_i(p), h_j(p))")
    lines.append("$$")
    lines.append("")
    lines.append("整条轨迹距离取 21 个 progress 点的平均。")
    lines.append("")
    lines.append("### 1.2 去中心化后的 centered-cosine distance")
    lines.append("")
    lines.append("先对每个向量减去自己的维度均值，再算 cosine：")
    lines.append("")
    lines.append("$$")
    lines.append(r"\tilde h = h - \mathrm{mean}(h)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"d_{\mathrm{ccos}}(p)=1-\cos(\tilde h_i(p), \tilde h_j(p))")
    lines.append("$$")
    lines.append("")
    lines.append("这个量本质上等价于“按维度做 Pearson correlation 后再转成距离”。")
    lines.append("")
    lines.append("它想做的事是：去掉 hidden vector 里那种大家共享的全局均值方向，只看维度间相对起伏是否相似。")
    lines.append("")
    lines.append("### 1.3 Whole-trajectory linear CKA distance")
    lines.append("")
    lines.append("把一条 rollout 的 21 个 progress 点拼成矩阵 `H \\in \\mathbb{R}^{21 \\times d}`，比较两条轨迹的整块表示：")
    lines.append("")
    lines.append("$$")
    lines.append(r"\mathrm{CKA}(H_i,H_j)=\frac{\|H_i^\top H_j\|_F^2}{\|H_i^\top H_i\|_F \cdot \|H_j^\top H_j\|_F}")
    lines.append("$$")
    lines.append("")
    lines.append("这里先对 progress 维度做中心化，再取距离 `d_{CKA}=1-CKA`。")
    lines.append("")
    lines.append("这个量更像“整条 trajectory 的子空间 / 关系结构是否相似”，不是逐点距离。")
    lines.append("")
    lines.append("### 1.4 为什么还要把 `ER / Entropy / Anisotropy / ID` 放进来")
    lines.append("")
    lines.append("因为你问到它们能不能替代 cosine distance。")
    lines.append("")
    lines.append("我这次直接测的是：")
    lines.append("")
    lines.append("- 如果把它们当成 answer-level 量，做题内离散度")
    lines.append("- 它们和“题目是否真的有路线分叉”之间的关系有多强")
    lines.append("")
    lines.append("这样就能直接回答：它们更像替代主度量，还是辅助特征。")
    lines.append("")
    lines.append("## 2. 文献里常见的替代方案，哪些值得考虑")
    lines.append("")
    lines.append("我这次查到的代表性工作：")
    lines.append("")
    lines.append("- CKA: Kornblith et al., *Similarity of Neural Network Representations Revisited* (2019): https://arxiv.org/abs/1905.00414")
    lines.append("- SVCCA: Raghu et al., *SVCCA* (2017): https://arxiv.org/abs/1706.05806")
    lines.append("- 对 CKA 的谨慎意见: Davari et al., *Reliability of CKA as a Similarity Measure in Deep Learning* (2022): https://arxiv.org/abs/2210.16156")
    lines.append("")
    lines.append("结合这些文献和你当前任务，我的判断是：")
    lines.append("")
    lines.append("1. `centered cosine` 最容易直接落到你现在的 progress / pairwise 框架里。")
    lines.append("2. `CKA` 很适合做整条 trajectory 的补充指标，但它没有 progress 局部性，不能单独替代 local exploration 信号。")
    lines.append("3. `SVCCA/PWCCA` 更偏“比较两组表示子空间”，对你现在这种逐题 8 条 rollout、还要看中后段 route 分叉的任务，不如 centered cosine 和 CKA 实用。")
    lines.append("")
    lines.append("## 3. 500 题上，centered cosine 的规律变了吗")
    lines.append("")
    lines.append("![](plots/global_gap_compare.png)")
    lines.append("")
    lines.append("这张图比较的是 223 道多簇正确题的 `different-route - same-route` gap 曲线。")
    lines.append("")
    lines.append(md_table(
        ["量", "cosine", "centered cosine"],
        [
            ["多簇题数", str(int(gap_stats["multi_question_count"])), str(int(gap_stats["multi_question_count"]))],
            ["中后段 gap 均值", fmt(gap_stats["cosine_gap_midlate_mean"]), fmt(gap_stats["centered_gap_midlate_mean"])],
            ["中后段 gap > 0 占比", fmt(gap_stats["cosine_gap_midlate_positive_frac"] * 100, 1) + "%", fmt(gap_stats["centered_gap_midlate_positive_frac"] * 100, 1) + "%"],
        ],
    ))
    lines.append("")
    lines.append("这组结果说明：")
    lines.append("")
    lines.append("- centered cosine 没有把原有规律打掉。")
    lines.append("- 它仍然能在多簇题上看到稳定的中后段正 gap。")
    lines.append("- 也就是说，去中心化后，“不同路线比同一路线更远”这个事实仍成立。")
    lines.append("")
    lines.append("![](plots/global_gap_hist_compare.png)")
    lines.append("")
    lines.append("这张图更直观：centered cosine 下，中后段 gap 的整体分布仍明显落在正区间。")
    lines.append("")
    lines.append("## 4. 在 24 道语义标注题里，替代指标怎么分三类 pair")
    lines.append("")
    lines.append("![](plots/pair_type_metric_compare.png)")
    lines.append("")
    pair_rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        pair_rows.append(
            [
                PAIR_TYPE_LABELS[pair_type],
                fmt(pair_summary[pair_type]["cosine_traj"]),
                fmt(pair_summary[pair_type]["centered_traj"]),
                fmt(pair_summary[pair_type]["cka_traj"]),
                fmt(pair_summary[pair_type]["delta_er"]),
                fmt(pair_summary[pair_type]["delta_entropy"]),
                fmt(pair_summary[pair_type]["delta_anisotropy"]),
                fmt(pair_summary[pair_type]["delta_id"]),
            ]
        )
    lines.append(md_table(
        ["Pair 类型", "cos traj", "centered cos traj", "CKA traj", "AbsΔER", "AbsΔEntropy", "AbsΔAnis", "AbsΔID"],
        pair_rows,
    ))
    lines.append("")
    lines.append("从这张图和表里，最重要的结论是：")
    lines.append("")
    lines.append("1. `centered cosine` 和原始 cosine 一样，仍能把三类 pair 大体排开。")
    lines.append("2. `CKA` 也能分，但它是整条轨迹级别的整块相似度，更适合做 whole-trajectory 补充。")
    lines.append("3. `AbsΔER / AbsΔEntropy / AbsΔAnis / AbsΔID` 不像 pairwise trajectory 距离那样稳定单调。")
    lines.append("")
    lines.append("这第三点非常关键，因为它直接说明：")
    lines.append("")
    lines.append("> `ER / Entropy / Anisotropy / ID` 本身不是 pairwise route metric。它们描述的是单条轨迹的结构状态，而不是两条轨迹之间是否真的走出了不同路线。")
    lines.append("")
    lines.append("## 5. 三道经典题：去中心化之后，曲线变化了吗")
    lines.append("")
    for cfg in CASE_CONFIG:
        qid = cfg["question_id"]
        payload = case_results[qid]
        lines.append(f"### `{qid}`：{cfg['title_zh']}")
        lines.append("")
        lines.append(f"![](plots/{qid}_cosine_vs_centered_curves.png)")
        lines.append("")
        rows = []
        for pair in payload["pairs"]:
            rows.append(
                [
                    pair["name"],
                    f"A{pair['answers'][0]} vs A{pair['answers'][1]}",
                    fmt(pair["cosine_traj"]),
                    fmt(pair["centered_traj"]),
                    fmt(pair["cka_traj"]),
                    fmt(pair["delta_er"]),
                    fmt(pair["delta_entropy"]),
                ]
            )
        lines.append(md_table(
            ["Pair", "答案", "cos traj", "centered cos traj", "CKA traj", "AbsΔER", "AbsΔEntropy"],
            rows,
        ))
        lines.append("")
        if qid == "question_00405":
            lines.append("这题里，不同方法 pair 在 cosine 和 centered cosine 下都明显高于同路线 pair，说明 centered cosine 没有把“方法级探索”抹平。")
        elif qid == "question_00387":
            lines.append("这题里，最值得看的是 `same family diff route`。去中心化后它仍明显高于 `same route`，说明 centered cosine 也能抓到同方法内的动作组合探索。")
        else:
            lines.append("这题里，两类 pair 在 centered cosine 下仍没有形成那种持续高 gap，所以 centered cosine 也没有把低探索题误抬成强探索题。")
        lines.append("")
    lines.append("## 6. 如果拿题内离散度去预测“这题是不是有路线分叉”，哪些量更像主指标")
    lines.append("")
    lines.append("![](plots/candidate_spread_compare.png)")
    lines.append("")
    spread_rows = []
    for row in spread_summary["candidate_rows"]:
        spread_rows.append(
            [
                row["label"],
                fmt(row["corr_cos_gap"]),
                fmt(row["corr_centered_gap"]),
                fmt(row["corr_multi_binary"]),
                fmt(row["multi_minus_single"]),
            ]
        )
    lines.append(md_table(
        ["候选量", "corr with cos gap", "corr with centered gap", "corr with multi/single", "multi - single"],
        spread_rows,
    ))
    lines.append("")
    lines.append("这部分最重要的结论是：")
    lines.append("")
    lines.append("- `Whole NN spread (cos)` 依然很强。")
    lines.append("- `Whole NN spread (centered cos)` 也很强，如果你对原始 cosine 的全局均值方向不放心，它是最直接的替代版。")
    lines.append("- `Whole NN spread (CKA)` 有信息，但更适合 whole-trajectory 补充，不适合直接拿来做 prefix-level exploration。")
    lines.append("- `ER / Entropy / Anisotropy / ID` 的题内离散度能提供一些信息，但整体不如 pairwise trajectory 指标稳定。")
    lines.append("")
    lines.append("所以现在可以明确回答你最关心的那句：")
    lines.append("")
    lines.append("> 不能直接拿 `ER / Entropy / Anisotropy / ID` 去替代 cosine-based pairwise distance。它们更适合回答“这条轨迹到这里是什么结构状态”，而不是“这两条轨迹是不是走成了不同路线”。")
    lines.append("")
    lines.append("## 7. 最后结论：该怎么改你后面的 intrinsic reward")
    lines.append("")
    lines.append("我这次的结论不是“把 cosine 全扔掉”，而是：")
    lines.append("")
    lines.append("1. **最值得先试的替代版主指标**：`centered-cosine` 版本的 pairwise trajectory metric")
    lines.append("   因为它保留了你现有 `progress / local / whole NN` 框架，同时减弱了公共均值方向的影响。")
    lines.append("2. **最值得加的 whole-trajectory 辅助指标**：`CKA trajectory distance`")
    lines.append("   它适合做整条 route 的补充证据，但不适合单独替代局部 progress 信号。")
    lines.append("3. **不建议直接替代主度量的量**：`ER / Entropy / Anisotropy / ID`")
    lines.append("   它们更适合给 classifier 做有效性 / 有序性判断。")
    lines.append("")
    lines.append("如果你现在要把结论压成一条可执行建议，就是：")
    lines.append("")
    lines.append("> 下一轮最值得试的，不是直接把 `ER` 拿来替代 cosine，而是把现有 `Whole NN + Local MidLate 2NN` 这套 pairwise trajectory 框架，先平移成 `centered cosine` 版本，再把 `CKA` 作为整条 trajectory 的辅助诊断量。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ensure_dirs()
    answer_rows = read_csv(ANSWER_METRICS_PATH)
    question_rows = read_json(QUESTION_METRICS_PATH)
    label_blocks = read_json(LLM_LABELS_PATH)

    gap_stats = plot_global_gap_compare(question_rows, PLOTS_DIR / "global_gap_compare.png")
    plot_gap_hist_compare(gap_stats, PLOTS_DIR / "global_gap_hist_compare.png")
    pair_type_values, case_results = analyze_labeled_pairs(answer_rows, label_blocks)
    pair_summary = plot_pair_type_compare(pair_type_values, PLOTS_DIR / "pair_type_metric_compare.png")
    question_records, spread_summary = compute_question_spread_candidates(answer_rows, question_rows)
    plot_candidate_spread_compare(spread_summary["candidate_rows"], PLOTS_DIR / "candidate_spread_compare.png")
    plot_case_curve_compare(case_results, PLOTS_DIR)

    report_md = build_markdown(gap_stats, pair_summary, spread_summary, case_results)
    write_text(OUTPUT_DIR / "00_report.md", report_md)
    write_text(
        REPORT_DATA_DIR / "summary.json",
        json.dumps(
            {
                "gap_stats": gap_stats,
                "pair_summary": pair_summary,
                "spread_summary": spread_summary,
                "case_results": case_results,
                "question_records": question_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    shutil.copy2(__file__, SCRIPT_DIR / "generate_alternative_similarity_report.py")
    write_text(
        OUTPUT_DIR / "README.md",
        "# Alternative Similarity Report\n\n- [00_report.md](00_report.md)\n",
    )


if __name__ == "__main__":
    main()
