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
    CLUSTER_COLORS,
    DENSE_PROGRESS,
    STATUS_COLORS,
    cosine_distance,
    load_equal_sequence_from_file,
    load_tensor,
    pick_progress_vec,
    project_hidden_states_pca,
    write_text,
)


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
REPORT_DIR = Path(os.environ.get("HRPO_REPORT_DIR", str(RUN_DIR / "hidden_state_action_composition_report_20260407")))
PLOTS_DIR = REPORT_DIR / "plots"
REPORT_DATA_DIR = REPORT_DIR / "report_data"
SCRIPTS_DIR = REPORT_DIR / "scripts"

SELECTED_LLM_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_selected_24.json"
FULL_LLM_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
LLM_LABELS_PATH = SELECTED_LLM_LABELS_PATH if SELECTED_LLM_LABELS_PATH.exists() else FULL_LLM_LABELS_PATH
ANSWER_METRICS_PATH = REPORT_DATA_DIR / "derived_answer_metrics.csv"
QUESTION_METRICS_PATH = REPORT_DATA_DIR / "derived_question_metrics.json"

NEW_DOC_PATH = REPORT_DIR / "07_intuitive_exploration_story.md"
SUMMARY_JSON_PATH = REPORT_DATA_DIR / "intuitive_exploration_summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_intuitive_action_report.py"


CASE_CONFIG = [
    {
        "question_id": "question_00405",
        "title_zh": "方法级探索强正例",
        "pairs": [
            {"name": "same route", "answers": (0, 5)},
            {"name": "different method", "answers": (0, 1)},
        ],
        "text_answers": [0, 1, 5],
    },
    {
        "question_id": "question_00387",
        "title_zh": "同方法内的动作组合探索强正例",
        "pairs": [
            {"name": "same route", "answers": (0, 1)},
            {"name": "same family diff route", "answers": (0, 2)},
        ],
        "text_answers": [0, 1, 2],
    },
    {
        "question_id": "question_00037",
        "title_zh": "低探索 / 单路线基线",
        "pairs": [
            {"name": "same route", "answers": (0, 2)},
            {"name": "mild semantic variant", "answers": (0, 3)},
        ],
        "text_answers": [0, 2, 3],
    },
]

ALL_CASE_TRAJECTORY_IDS = [
    "question_00405",
    "question_00384",
    "question_00161",
    "question_00442",
    "question_00387",
    "question_00488",
    "question_00037",
    "question_00087",
]


PAIR_TYPE_COLORS = {
    "same_family_same_route": "#287271",
    "same_family_diff_route": "#ee964b",
    "diff_family": "#c5283d",
}

PAIR_TYPE_LABELS_ZH = {
    "same_family_same_route": "同方法同走法",
    "same_family_diff_route": "同方法不同走法",
    "diff_family": "不同方法",
}
PAIR_TYPE_LABELS_EN = {
    "same_family_same_route": "same family + same route",
    "same_family_diff_route": "same family + different route",
    "diff_family": "different family",
}

PAIR_PANEL_COLORS = ["#287271", "#ee964b", "#c5283d"]

CASE_PAIR_NAME_ZH = {
    "same route": "同一路线",
    "different method": "不同方法",
    "same family diff route": "同方法不同走法",
    "mild semantic variant": "语义略变但仍同路",
}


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


def clean_text_excerpt(path: Path, limit: int = 260) -> str:
    text = path.read_text(encoding="utf-8")
    text = text.replace("\\n", " ").replace("\n", " ")
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def load_question_record(question_id: str) -> dict:
    path = RUN_DIR / "questions" / question_id / "question_record.json"
    return read_json(path)


def load_prompt_start_state(question_id: str) -> torch.Tensor:
    prompt_path = RUN_DIR / "questions" / question_id / "prompt_hidden_states.pt"
    prompt_seq = load_tensor(prompt_path)
    prompt_seq = prompt_seq.detach().to(torch.float32)
    if prompt_seq.ndim == 1:
        prompt_seq = prompt_seq.unsqueeze(0)
    return prompt_seq.mean(dim=0, keepdim=True)


def answer_hidden_curve(question_id: str, answer_index: int) -> list[np.ndarray]:
    record = load_question_record(question_id)
    answer = record["answers"][answer_index]
    tensor_path = answer["hidden_state_artifacts"]["response_hidden_state_file"]
    sequence = load_tensor(tensor_path)
    return [pick_progress_vec(sequence, frac) for frac in DENSE_PROGRESS]


def pair_curve(seq_left: list[np.ndarray], seq_right: list[np.ndarray]) -> list[float]:
    return [cosine_distance(seq_left[idx], seq_right[idx]) for idx in range(len(DENSE_PROGRESS))]


def corrcoef(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def project_sequences_shared_pca(sequences: dict[int, torch.Tensor]) -> dict[int, np.ndarray]:
    valid_items = [(key, value.detach().to(torch.float32)) for key, value in sequences.items() if value.size(0) > 0]
    if not valid_items:
        return {}
    fit_source = torch.cat([value for _key, value in valid_items], dim=0)
    if fit_source.size(0) <= 1:
        return {key: np.zeros((value.size(0), 2), dtype=np.float32) for key, value in valid_items}

    fit_mean = fit_source.mean(dim=0, keepdim=True)
    centered_fit = fit_source - fit_mean
    q = min(2, centered_fit.size(0), centered_fit.size(1))
    _u, _s, right_vectors = torch.pca_lowrank(centered_fit, q=q, center=False)
    basis = right_vectors[:, : min(2, right_vectors.size(1))]

    outputs: dict[int, np.ndarray] = {}
    for key, value in valid_items:
        coords = (value - fit_mean) @ basis
        if coords.size(1) == 1:
            coords = torch.cat([coords, torch.zeros_like(coords)], dim=1)
        outputs[key] = coords.cpu().numpy()
    return outputs


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_global_within_between_gap(question_rows: list[dict], out_path: Path) -> dict[str, float]:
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
    ax.plot(DENSE_PROGRESS, within_mean, color="#287271", linewidth=2.4, label="same-route mean")
    ax.plot(DENSE_PROGRESS, between_mean, color="#c5283d", linewidth=2.4, label="different-route mean")
    ax.set_xlabel("progress")
    ax.set_ylabel("cosine distance")
    ax.set_title("Multi-cluster correct questions: same-route vs different-route")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(DENSE_PROGRESS, gap_mean, color="#ee964b", linewidth=2.4, label="gap = different-route - same-route")
    ax.fill_between(DENSE_PROGRESS, gap_mean - gap_std, gap_mean + gap_std, color="#ee964b", alpha=0.18)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xlabel("progress")
    ax.set_ylabel("distance gap")
    ax.set_title("Separation margin stays positive into mid-late progress")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    gap_midlate = [mean(list((between_curves[idx] - within_curves[idx])[7:])) for idx in range(len(multi_rows))]
    gap_late = [mean(list((between_curves[idx] - within_curves[idx])[14:])) for idx in range(len(multi_rows))]
    return {
        "multi_question_count": len(multi_rows),
        "gap_midlate_mean": mean(gap_midlate),
        "gap_midlate_median": percentile(gap_midlate, 0.5),
        "gap_midlate_q25": percentile(gap_midlate, 0.25),
        "gap_midlate_q75": percentile(gap_midlate, 0.75),
        "gap_midlate_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_midlate]),
        "gap_late_mean": mean(gap_late),
        "gap_late_median": percentile(gap_late, 0.5),
        "gap_late_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_late]),
    }


def plot_gap_histogram(question_rows: list[dict], out_path: Path) -> None:
    multi_rows = [row for row in question_rows if int(row["cluster_count"]) >= 2 and int(row["correct_count"]) >= 2]
    gap_midlate = []
    for row in multi_rows:
        gap_curve = [float(b) - float(w) for b, w in zip(row["between_curve"], row["within_curve"])]
        gap_midlate.append(mean(gap_curve[7:]))

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.hist(gap_midlate, bins=24, color="#ee964b", alpha=0.85, edgecolor="white")
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xlabel("mid-late separation margin")
    ax.set_ylabel("question count")
    ax.set_title("223 multi-cluster questions: mid-late separation margin")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compute_pair_type_stats(
    answer_rows: list[dict[str, str]],
    question_rows: list[dict],
    label_blocks: list[dict],
) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row
    question_lookup = {row["question_id"]: row for row in question_rows}

    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_scalars: dict[str, list[dict[str, float]]] = defaultdict(list)

    for block in label_blocks:
        question_id = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        record = load_question_record(question_id)
        seqs = {}
        for answer in record["answers"]:
            answer_index = int(answer["answer_index"])
            answer_row = by_question_answer[question_id][answer_index]
            if answer_row["correct"] != "1":
                continue
            tensor_path = answer["hidden_state_artifacts"]["response_hidden_state_file"]
            sequence = load_tensor(tensor_path)
            seqs[answer_index] = [pick_progress_vec(sequence, frac) for frac in DENSE_PROGRESS]

        indexes = sorted(seqs)
        for left_pos in range(len(indexes)):
            for right_pos in range(left_pos + 1, len(indexes)):
                left = indexes[left_pos]
                right = indexes[right_pos]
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

                curve = pair_curve(seqs[left], seqs[right])
                pair_type_curves[pair_type].append(curve)
                pair_type_scalars[pair_type].append(
                    {
                        "question_id": question_id,
                        "early": mean(curve[:7]),
                        "midlate": mean(curve[7:]),
                        "late": mean(curve[14:]),
                        "endpoint": curve[-1],
                    }
                )

    for pair_type in pair_type_curves:
        pair_type_curves[pair_type] = [list(map(float, curve)) for curve in pair_type_curves[pair_type]]

    # question-level spread against gap
    question_correct_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in answer_rows:
        if row["correct"] == "1":
            question_correct_rows[row["question_id"]].append(row)

    spread_whole = []
    spread_k2 = []
    gap_midlate_all = []
    gap_midlate_multi = []
    spread_whole_multi = []
    spread_k2_multi = []
    for question_id, rows in question_correct_rows.items():
        if len(rows) < 2:
            continue
        question_row = question_lookup[question_id]
        gap_curve = [float(b) - float(w) for b, w in zip(question_row["between_curve"], question_row["within_curve"])]
        gap_midlate = mean(gap_curve[7:])

        whole_values = [float(row["nn_traj_novelty_all"]) for row in rows]
        k2_values = [float(row["local_k2_midlate"]) for row in rows]
        whole_spread = float(np.std(np.asarray(whole_values, dtype=np.float64)))
        k2_spread = float(np.std(np.asarray(k2_values, dtype=np.float64)))

        spread_whole.append(whole_spread)
        spread_k2.append(k2_spread)
        gap_midlate_all.append(gap_midlate)
        if int(question_row["cluster_count"]) >= 2:
            gap_midlate_multi.append(gap_midlate)
            spread_whole_multi.append(whole_spread)
            spread_k2_multi.append(k2_spread)

    return {
        "pair_type_curves": pair_type_curves,
        "pair_type_scalars": pair_type_scalars,
        "gap_vs_signal": {
            "corr_all_whole": corrcoef(spread_whole, gap_midlate_all),
            "corr_all_k2": corrcoef(spread_k2, gap_midlate_all),
            "corr_multi_whole": corrcoef(spread_whole_multi, gap_midlate_multi),
            "corr_multi_k2": corrcoef(spread_k2_multi, gap_midlate_multi),
            "points_all": [
                {"gap_midlate": g, "whole_spread": s1, "k2_spread": s2}
                for g, s1, s2 in zip(gap_midlate_all, spread_whole, spread_k2)
            ],
        },
    }


def compute_question_pair_type_curve_rows(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
    sequence_loader,
    pair_curve_loader=None,
) -> list[dict]:
    if pair_curve_loader is None:
        pair_curve_loader = pair_curve
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    rows = []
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
        seq_cache = {idx: sequence_loader(question_id, idx) for idx in correct_indexes}
        type_to_curves: dict[str, list[list[float]]] = defaultdict(list)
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
                curve = pair_curve_loader(seq_cache[left], seq_cache[right])
                type_to_curves[pair_type].append([float(x) for x in curve])

        row = {"question_id": question_id}
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            curves = type_to_curves[pair_type]
            row[f"{pair_type}_pair_count"] = len(curves)
            row[pair_type] = list(np.mean(np.asarray(curves, dtype=np.float64), axis=0)) if curves else None
        rows.append(row)
    return rows


def plot_question_level_pair_type_curves(
    question_curve_rows: list[dict],
    progress_points: list[float] | np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray([row[pair_type] for row in question_curve_rows if row[pair_type] is not None], dtype=np.float64)
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        ax.plot(
            progress_points,
            curve_mean,
            linewidth=2.4,
            color=PAIR_TYPE_COLORS[pair_type],
            label=f"{PAIR_TYPE_LABELS_EN[pair_type]} (question-avg, n={len(curves)})",
        )
        ax.fill_between(progress_points, curve_mean - curve_std, curve_mean + curve_std, color=PAIR_TYPE_COLORS[pair_type], alpha=0.16)
    ax.set_xlabel("progress")
    ax.set_ylabel("pair cosine distance")
    ax.set_title(title)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compute_progress_ordering_fraction_rows(question_curve_rows: list[dict]) -> dict[str, list[float]]:
    progress_count = None
    for row in question_curve_rows:
        for key in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            if row[key] is not None:
                progress_count = len(row[key])
                break
        if progress_count is not None:
            break
    if progress_count is None:
        return {
            "same_diff_gt_same_same_fraction_curve": [],
            "diff_family_gt_same_family_fraction_curve": [],
            "diff_family_gt_same_diff_fraction_curve": [],
        }

    comparable_same = [
        row for row in question_curve_rows
        if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None
    ]
    comparable_method = []
    for row in question_curve_rows:
        same_family_curves = [row[key] for key in ["same_family_same_route", "same_family_diff_route"] if row[key] is not None]
        if row["diff_family"] is not None and same_family_curves:
            comparable_method.append(row)

    same_curve = []
    method_curve = []
    method_vs_same_diff_curve = []
    for idx in range(progress_count):
        same_curve.append(mean([
            1.0 if row["same_family_diff_route"][idx] > row["same_family_same_route"][idx] else 0.0
            for row in comparable_same
        ]))
        method_curve.append(mean([
            1.0
            if row["diff_family"][idx] > mean([curve[idx] for curve in [row["same_family_same_route"], row["same_family_diff_route"]] if curve is not None])
            else 0.0
            for row in comparable_method
        ]))
        method_vs_same_diff_curve.append(mean([
            1.0 if row["diff_family"][idx] > row["same_family_diff_route"][idx] else 0.0
            for row in question_curve_rows
            if row["diff_family"] is not None and row["same_family_diff_route"] is not None
        ]))
    return {
        "same_diff_gt_same_same_fraction_curve": same_curve,
        "diff_family_gt_same_family_fraction_curve": method_curve,
        "diff_family_gt_same_diff_fraction_curve": method_vs_same_diff_curve,
    }


def plot_progress_ordering_fraction_curves(
    ordering_fraction_rows: dict[str, list[float]],
    progress_points: list[float] | np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for key, color, label in [
        ("same_diff_gt_same_same_fraction_curve", "#ee964b", "within-question: same-family diff-route > same-family same-route"),
        ("diff_family_gt_same_family_fraction_curve", "#c5283d", "within-question: diff-family > same-family"),
        ("diff_family_gt_same_diff_fraction_curve", "#287271", "extra: diff-family > same-family diff-route"),
    ]:
        values = ordering_fraction_rows.get(key, [])
        if not values:
            continue
        ax.plot(progress_points, values, linewidth=2.4, color=color, label=label)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("progress")
    ax.set_ylabel("question fraction")
    ax.set_title(title)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compute_stage_ordering_fraction_rows(
    question_curve_rows: list[dict],
    progress_points: list[float] | np.ndarray,
) -> list[dict[str, float | str]]:
    progress_points = list(progress_points)
    if not progress_points:
        return []

    whole_indices = list(range(len(progress_points)))
    early_indices = [idx for idx, p in enumerate(progress_points) if float(p) < 0.35]
    mid_indices = [idx for idx, p in enumerate(progress_points) if 0.35 <= float(p) < 0.70]
    late_indices = [idx for idx, p in enumerate(progress_points) if float(p) >= 0.70]
    stage_defs = [
        ("整条", whole_indices),
        ("前段", early_indices),
        ("中段", mid_indices),
        ("后段", late_indices),
    ]

    rows: list[dict[str, float | str]] = []
    for stage_name, indices in stage_defs:
        if not indices:
            continue
        comparable_same = [
            row for row in question_curve_rows
            if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None
        ]
        comparable_method = []
        comparable_extra = []
        for row in question_curve_rows:
            same_family_curves = [row[key] for key in ["same_family_same_route", "same_family_diff_route"] if row[key] is not None]
            if row["diff_family"] is not None and same_family_curves:
                comparable_method.append(row)
            if row["diff_family"] is not None and row["same_family_diff_route"] is not None:
                comparable_extra.append(row)

        same_fraction = mean([
            1.0
            if mean([row["same_family_diff_route"][idx] for idx in indices]) > mean([row["same_family_same_route"][idx] for idx in indices])
            else 0.0
            for row in comparable_same
        ])
        method_fraction = mean([
            1.0
            if mean([row["diff_family"][idx] for idx in indices]) > mean([
                mean([curve[idx] for idx in indices]) for curve in [row["same_family_same_route"], row["same_family_diff_route"]] if curve is not None
            ])
            else 0.0
            for row in comparable_method
        ])
        extra_fraction = mean([
            1.0
            if mean([row["diff_family"][idx] for idx in indices]) > mean([row["same_family_diff_route"][idx] for idx in indices])
            else 0.0
            for row in comparable_extra
        ])
        rows.append(
            {
                "stage": stage_name,
                "same_diff_gt_same_same_fraction": same_fraction,
                "diff_family_gt_same_family_fraction": method_fraction,
                "diff_family_gt_same_diff_fraction": extra_fraction,
                "same_comparable_count": float(len(comparable_same)),
                "method_comparable_count": float(len(comparable_method)),
                "extra_comparable_count": float(len(comparable_extra)),
            }
        )
    return rows


def plot_stage_ordering_fraction_bars(
    stage_rows: list[dict[str, float | str]],
    out_path: Path,
    title: str,
) -> None:
    if not stage_rows:
        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        ax.set_title(title)
        ax.text(0.5, 0.5, "No comparable questions", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return

    x = np.arange(len(stage_rows))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    series = [
        ("same_diff_gt_same_same_fraction", "#ee964b", "same-diff > same-same"),
        ("diff_family_gt_same_family_fraction", "#c5283d", "diff-family > same-family"),
        ("diff_family_gt_same_diff_fraction", "#287271", "extra: diff-family > same-diff"),
    ]
    for offset, (key, color, label) in zip([-width, 0.0, width], series):
        values = [float(row[key]) for row in stage_rows]
        bars = ax.bar(x + offset, values, width=width, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(0.98, value + 0.025),
                f"{value * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                rotation=0,
            )
    stage_label_map = {"整条": "whole", "前段": "early", "中段": "mid", "后段": "late"}
    ax.set_xticks(x)
    ax.set_xticklabels([stage_label_map.get(str(row["stage"]), str(row["stage"])) for row in stage_rows])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("question fraction")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_question_gap_curves(
    question_curve_rows: list[dict],
    progress_points: list[float] | np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    gap1_rows = [
        np.asarray(row["same_family_diff_route"], dtype=np.float64) - np.asarray(row["same_family_same_route"], dtype=np.float64)
        for row in question_curve_rows
        if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None
    ]
    gap2_rows = [
        np.asarray(row["diff_family"], dtype=np.float64) - (
            np.mean(
                np.asarray(
                    [curve for curve in [row["same_family_same_route"], row["same_family_diff_route"]] if curve is not None],
                    dtype=np.float64,
                ),
                axis=0,
            )
        )
        for row in question_curve_rows
        if row["diff_family"] is not None and any(row[key] is not None for key in ["same_family_same_route", "same_family_diff_route"])
    ]
    gap3_rows = [
        np.asarray(row["diff_family"], dtype=np.float64) - np.asarray(row["same_family_diff_route"], dtype=np.float64)
        for row in question_curve_rows
        if row["diff_family"] is not None and row["same_family_diff_route"] is not None
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    if gap1_rows:
        gap1_arr = np.asarray(gap1_rows, dtype=np.float64)
        gap1_mean = gap1_arr.mean(axis=0)
        gap1_std = gap1_arr.std(axis=0)
        ax.plot(progress_points, gap1_mean, linewidth=2.4, color="#ee964b", label="gap1 = same-family diff-route - same-family same-route")
        ax.fill_between(progress_points, gap1_mean - gap1_std, gap1_mean + gap1_std, color="#ee964b", alpha=0.16)
    if gap2_rows:
        gap2_arr = np.asarray(gap2_rows, dtype=np.float64)
        gap2_mean = gap2_arr.mean(axis=0)
        gap2_std = gap2_arr.std(axis=0)
        ax.plot(progress_points, gap2_mean, linewidth=2.4, color="#c5283d", label="gap2 = diff-family - same-family")
        ax.fill_between(progress_points, gap2_mean - gap2_std, gap2_mean + gap2_std, color="#c5283d", alpha=0.16)
    if gap3_rows:
        gap3_arr = np.asarray(gap3_rows, dtype=np.float64)
        gap3_mean = gap3_arr.mean(axis=0)
        gap3_std = gap3_arr.std(axis=0)
        ax.plot(progress_points, gap3_mean, linewidth=2.2, color="#287271", linestyle="--", label="extra gap = diff-family - same-family diff-route")
        ax.fill_between(progress_points, gap3_mean - gap3_std, gap3_mean + gap3_std, color="#287271", alpha=0.12)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xlabel("progress")
    ax.set_ylabel("question-internal gap")
    ax.set_title(title)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_single_question_pair_type_curve_row(
    question_id: str,
    answer_rows: list[dict[str, str]],
    label_block: dict,
    sequence_loader,
    pair_curve_loader=None,
) -> dict:
    _ = question_id
    rows = compute_question_pair_type_curve_rows(answer_rows, [label_block], sequence_loader, pair_curve_loader)
    return rows[0] if rows else {"question_id": question_id}


def plot_single_question_pair_type_curve(
    question_curve_row: dict,
    progress_points: list[float] | np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        values = question_curve_row.get(pair_type)
        if values is None:
            continue
        pair_count = int(question_curve_row.get(f"{pair_type}_pair_count", 0))
        ax.plot(
            progress_points,
            values,
            linewidth=2.5,
            color=PAIR_TYPE_COLORS[pair_type],
            label=f"{PAIR_TYPE_LABELS_EN[pair_type]} (pair={pair_count})",
        )
    ax.set_xlabel("progress")
    ax.set_ylabel("pair cosine distance")
    ax.set_title(title)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pair_type_curves(pair_type_curves: dict[str, list[list[float]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        ax.plot(
            DENSE_PROGRESS,
            curve_mean,
            linewidth=2.4,
            color=PAIR_TYPE_COLORS[pair_type],
            label={
                "same_family_same_route": f"same family + same route (n={len(curves)})",
                "same_family_diff_route": f"same family + different route (n={len(curves)})",
                "diff_family": f"different family (n={len(curves)})",
            }[pair_type],
        )
        ax.fill_between(DENSE_PROGRESS, curve_mean - curve_std, curve_mean + curve_std, color=PAIR_TYPE_COLORS[pair_type], alpha=0.16)
    ax.set_xlabel("progress")
    ax.set_ylabel("pair cosine distance")
    ax.set_title("24 labeled questions: pair distance curves by semantic relation")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pair_type_summary(pair_type_scalars: dict[str, list[dict[str, float]]], out_path: Path) -> dict[str, dict[str, float]]:
    metrics = ["early", "midlate", "late", "endpoint"]
    summary = {}
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2))
    for metric_idx, metric in enumerate(metrics):
        ax = axes[metric_idx]
        heights = []
        labels = []
        colors = []
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            rows = pair_type_scalars[pair_type]
            values = [float(row[metric]) for row in rows]
            summary.setdefault(pair_type, {})[metric] = mean(values)
            heights.append(mean(values))
            labels.append(pair_type)
            colors.append(PAIR_TYPE_COLORS[pair_type])
        ax.bar(range(len(heights)), heights, color=colors, width=0.72)
        ax.set_xticks(range(len(heights)))
        ax.set_xticklabels(["same/same", "same/diff", "diff"], rotation=0)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("24 labeled questions: average pair distance summaries", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def plot_gap_vs_signal(points: list[dict[str, float]], out_path: Path) -> None:
    xs = [float(item["gap_midlate"]) for item in points]
    ys1 = [float(item["whole_spread"]) for item in points]
    ys2 = [float(item["k2_spread"]) for item in points]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, ys, title, color in [
        (axes[0], ys1, "Question spread of Whole NN vs mid-late separation margin", "#287271"),
        (axes[1], ys2, "Question spread of Local MidLate 2NN vs mid-late separation margin", "#ee964b"),
    ]:
        ax.scatter(xs, ys, s=18, alpha=0.65, color=color, edgecolors="none")
        if len(xs) >= 2:
            slope, intercept = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
            x_line = np.linspace(min(xs), max(xs), 100)
            y_line = slope * x_line + intercept
            ax.plot(x_line, y_line, color="#222222", linewidth=1.4)
        ax.set_xlabel("mid-late separation margin")
        ax.set_ylabel("question-level spread")
        ax.set_title(title)
        ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def pair_scalar_summary(curve: list[float]) -> dict[str, float]:
    return {
        "early": mean(curve[:7]),
        "midlate": mean(curve[7:]),
        "late": mean(curve[14:]),
        "endpoint": curve[-1],
    }


def add_direction_arrows(ax, xs: np.ndarray, ys: np.ndarray, color: str) -> None:
    if len(xs) < 4:
        return
    arrow_positions = sorted({max(1, len(xs) // 3), max(2, (2 * len(xs)) // 3)})
    for idx in arrow_positions:
        if idx >= len(xs):
            continue
        start = idx - 1
        end = idx
        ax.annotate(
            "",
            xy=(xs[end], ys[end]),
            xytext=(xs[start], ys[start]),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.8, shrinkA=0, shrinkB=0, alpha=0.9),
        )


def plot_case_pair_curves(case_data: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for idx, pair in enumerate(case_data["pairs"]):
        ax.plot(
            DENSE_PROGRESS,
            pair["curve"],
            linewidth=2.5,
            color=PAIR_PANEL_COLORS[idx % len(PAIR_PANEL_COLORS)],
            label=f"{pair['name']}: A{pair['answers'][0]} vs A{pair['answers'][1]}",
        )
    ax.set_xlabel("progress")
    ax.set_ylabel("pair cosine distance")
    ax.set_title(f"{case_data['question_id']}: pair distance curves")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_case_pair_trajectory(case_data: dict, pair: dict, out_path: Path) -> None:
    question_id = case_data["question_id"]
    record = load_question_record(question_id)
    prompt_start = load_prompt_start_state(question_id)
    seq_map = {}
    for answer in record["answers"]:
        answer_index = int(answer["answer_index"])
        if answer_index not in pair["answers"]:
            continue
        pooled = load_equal_sequence_from_file(answer["hidden_state_artifacts"]["response_hidden_state_file"], 21)
        seq_map[answer_index] = torch.cat([prompt_start, pooled], dim=0)

    ordered = [int(pair["answers"][0]), int(pair["answers"][1])]
    if sum(1 for idx in ordered if idx in seq_map and seq_map[idx].size(0) > 0) < 2:
        return
    projections = project_sequences_shared_pca({idx: seq_map[idx] for idx in ordered})

    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    pair_colors = [PAIR_PANEL_COLORS[0], PAIR_PANEL_COLORS[1]]
    for color, answer_index in zip(pair_colors, ordered):
        coords = projections[answer_index]
        ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=2.4, alpha=0.95, label=f"A{answer_index}")
        add_direction_arrows(ax, coords[:, 0], coords[:, 1], color)
        ax.scatter(coords[0, 0], coords[0, 1], s=34, color=color, marker="o", edgecolors="black", linewidths=0.35)
        ax.scatter(coords[-1, 0], coords[-1, 1], s=46, color=color, marker="X", edgecolors="black", linewidths=0.35)
        ax.text(coords[-1, 0], coords[-1, 1], f"A{answer_index}", fontsize=9)

    ax.set_title(f"{question_id}: {pair['name']}")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.24)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def redraw_case_trajectory(question_id: str, by_question_answer: dict[str, dict[int, dict[str, str]]], out_path: Path) -> None:
    record = load_question_record(question_id)
    prompt_start = load_prompt_start_state(question_id)
    hydrated = []
    for answer in record["answers"]:
        answer_index = int(answer["answer_index"])
        pooled = load_equal_sequence_from_file(answer["hidden_state_artifacts"]["response_hidden_state_file"], 21)
        hydrated.append(
            {
                "answer_index": answer_index,
                "coords_source": torch.cat([prompt_start, pooled], dim=0),
                "cluster_label": by_question_answer[question_id][answer_index]["cluster_label"],
                "correct": by_question_answer[question_id][answer_index]["correct"] == "1",
            }
        )
    sequences = {row["answer_index"]: row["coords_source"] for row in hydrated if row["coords_source"].size(0) > 0}
    if not sequences:
        return
    projections = project_sequences_shared_pca(sequences)
    fig, ax = plt.subplots(figsize=(7, 7))
    for row in hydrated:
        coords = projections[row["answer_index"]]
        cluster_offset = max(0, ord(str(row["cluster_label"])[0]) - ord("A"))
        color = CLUSTER_COLORS[cluster_offset % len(CLUSTER_COLORS)] if row["correct"] else STATUS_COLORS["wrong"]
        linestyle = "-" if row["correct"] else "--"
        ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=2.0, linestyle=linestyle, alpha=0.92)
        ax.scatter(coords[0, 0], coords[0, 1], s=26, color=color, marker="o", edgecolors="black", linewidths=0.3)
        ax.scatter(coords[-1, 0], coords[-1, 1], s=40, color=color, marker="X", edgecolors="black", linewidths=0.3)
        ax.text(coords[-1, 0], coords[-1, 1], f"A{row['answer_index']}", fontsize=8)
    ax.set_title(f"{question_id}: prompt-start + 21-segment PCA trajectory")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_case_data(question_id: str, label_block: dict, by_question_answer: dict[str, dict[int, dict[str, str]]]) -> dict:
    record = load_question_record(question_id)
    labels = {int(item["answer_index"]): item for item in label_block["labels"]}
    question_answer_rows = by_question_answer[question_id]
    seq_cache = {}
    for answer in record["answers"]:
        answer_index = int(answer["answer_index"])
        tensor_path = answer["hidden_state_artifacts"]["response_hidden_state_file"]
        sequence = load_tensor(tensor_path)
        seq_cache[answer_index] = [pick_progress_vec(sequence, frac) for frac in DENSE_PROGRESS]

    case_cfg = next(item for item in CASE_CONFIG if item["question_id"] == question_id)
    pair_rows = []
    for pair in case_cfg["pairs"]:
        left, right = pair["answers"]
        curve = pair_curve(seq_cache[left], seq_cache[right])
        pair_rows.append(
            {
                "name": pair["name"],
                "answers": (left, right),
                "curve": curve,
                "summary": pair_scalar_summary(curve),
                "left_family": labels[left]["method_family"],
                "right_family": labels[right]["method_family"],
                "left_style": labels[left]["style_label"],
                "right_style": labels[right]["style_label"],
                "left_cluster": question_answer_rows[left]["cluster_label"],
                "right_cluster": question_answer_rows[right]["cluster_label"],
                "trajectory_plot": f"{question_id}_pairtraj_{len(pair_rows)}.png",
            }
        )

    text_rows = []
    for answer_index in case_cfg["text_answers"]:
        answer = record["answers"][answer_index]
        text_path = Path(answer["text_artifacts"]["trimmed_response_text_file"])
        text_rows.append(
            {
                "answer_index": answer_index,
                "cluster": question_answer_rows[answer_index]["cluster_label"],
                "family": labels[answer_index]["method_family"],
                "style": labels[answer_index]["style_label"],
                "summary_zh": labels[answer_index]["method_summary_zh"],
                "excerpt": clean_text_excerpt(text_path),
            }
        )

    return {
        "question_id": question_id,
        "question_text": record["question"],
        "pairs": pair_rows,
        "texts": text_rows,
    }


def build_markdown(
    global_stats: dict[str, float],
    pair_type_summary: dict[str, dict[str, float]],
    pair_stats: dict,
    case_bundle: list[dict],
) -> str:
    pair_type_table_rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows = pair_stats["pair_type_scalars"][pair_type]
        pair_type_table_rows.append(
            [
                PAIR_TYPE_LABELS_ZH[pair_type],
                str(len(rows)),
                fmt(pair_type_summary[pair_type]["early"]),
                fmt(pair_type_summary[pair_type]["midlate"]),
                fmt(pair_type_summary[pair_type]["late"]),
                fmt(pair_type_summary[pair_type]["endpoint"], 4),
            ]
        )

    lines: list[str] = []
    lines.append("# 更直观地看 Hidden Exploration：距离曲线、文本片段与 500 题规律")
    lines.append("")
    lines.append("这份补充报告不再把 `ratio` 放在第一眼位置。")
    lines.append("")
    lines.append("这里我换成三个更直观的量：")
    lines.append("")
    lines.append("1. `同路距离`：同一个 hidden 路线簇内部，两条 rollout 在某个 progress 上有多远。")
    lines.append("2. `异路距离`：不同 hidden 路线簇之间，两条 rollout 在某个 progress 上有多远。")
    lines.append("3. `分离余量`：`异路距离 - 同路距离`。只要它大于 `0`，就说明“不同路线”确实比“同一路线内部波动”更远。")
    lines.append("")
    lines.append("这样读者不用先理解 `Between / Within` 的比值，就能直接看懂：")
    lines.append("")
    lines.append("- 如果两条轨迹本质一样，只是同一路线内的轻微波动，它们会一直贴得比较近。")
    lines.append("- 如果它们在同一方法下换了动作顺序、拆步方式或中间检查方式，曲线会在中后段慢慢拉开。")
    lines.append("- 如果它们连高层程序都换了，不同路线的距离通常更早、更明显地拉开。")
    lines.append("- 经典题的轨迹图现在和 progress 口径完全对齐：先把整个 `prompt` 的 hidden states 做一次 mean pool，得到一个公共起点，再把每条 rollout 等长切成 `21` 段，每段做一次 mean pool，再做 PCA。")
    lines.append("")
    lines.append("## 1. 500 题里，真正直观的全局图是什么")
    lines.append("")
    lines.append("### 1.1 先看同路距离、异路距离和分离余量")
    lines.append("")
    lines.append("![](plots/global_within_between_gap_curve.png)")
    lines.append("")
    lines.append("图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`，不再使用四分位区间。")
    lines.append("")
    lines.append("这张图只统计 `223` 道“正确 rollout 自动成多簇”的题。")
    lines.append("")
    lines.append("公式放在这里，避免图和定义分开：")
    lines.append("")
    lines.append("$$")
    lines.append(r"\mathrm{SameRoute}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在同一正确簇}\}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"\mathrm{DifferentRoute}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在不同正确簇}\}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"\mathrm{Gap}(p)=\mathrm{DifferentRoute}(p)-\mathrm{SameRoute}(p)")
    lines.append("$$")
    lines.append("")
    lines.append("这里的 `Gap(p)` 比 `ratio` 更直观，因为：")
    lines.append("")
    lines.append("- `Gap(p) > 0`：不同路线真的更远。")
    lines.append("- `Gap(p) = 0`：不同路线和同一路线内部波动差不多。")
    lines.append("- `Gap(p) < 0`：这时还不能说路线真的分开了。")
    lines.append("")
    lines.append("500 题里的关键统计是：")
    lines.append("")
    lines.append(md_table(
        ["量", "数值"],
        [
            ["多簇正确题数", str(int(global_stats["multi_question_count"]))],
            ["中后段分离余量均值", fmt(global_stats["gap_midlate_mean"])],
            ["中后段分离余量中位数", fmt(global_stats["gap_midlate_median"])],
            ["中后段分离余量 25% 分位", fmt(global_stats["gap_midlate_q25"])],
            ["中后段分离余量 75% 分位", fmt(global_stats["gap_midlate_q75"])],
            ["中后段分离余量为正的题目占比", fmt(global_stats["gap_midlate_positive_fraction"] * 100, 1) + "%"],
            ["后段分离余量为正的题目占比", fmt(global_stats["gap_late_positive_fraction"] * 100, 1) + "%"],
        ],
    ))
    lines.append("")
    lines.append("这组数很关键：它说明 500 题里，探索不是只在开头晃一下。对于绝大多数多簇正确题，中后段和后段的分离余量都仍然是正的。")
    lines.append("")
    lines.append("### 1.2 再看 223 道多簇题的中后段分离余量分布")
    lines.append("")
    lines.append("![](plots/global_gap_midlate_histogram.png)")
    lines.append("")
    lines.append("这张图的作用是让人一眼看到：分离余量不是个别极端题撑起来的，而是在 223 道多簇题里普遍为正。")
    lines.append("")
    lines.append("## 2. 如果把文本关系也加进来，曲线会怎么变")
    lines.append("")
    lines.append("为了把“不同方法”和“不同组织方式”说得更直观，我用已经有 LLM 标注的 24 道代表题，把正确 pair 分成三类：")
    lines.append("")
    lines.append("1. `同方法同走法`：同一个 `method_family`，而且 hidden cluster 也相同。")
    lines.append("2. `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。这里最常见的就是同方法下的动作组合差异。")
    lines.append("3. `不同方法`：`method_family` 不同。")
    lines.append("")
    lines.append("### 2.1 三类 pair 的 progress 曲线")
    lines.append("")
    lines.append("![](plots/labeled24_pair_type_curves.png)")
    lines.append("")
    lines.append("图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append("这张图最值得看的地方在中后段：")
    lines.append("")
    lines.append("- `同方法同走法` 最低，说明它们大多只是同一路线内的轻微波动。")
    lines.append("- `同方法不同走法` 明显更高，说明即便高层方法没变，动作组合已经能把 hidden route 拉开。")
    lines.append("- `不同方法` 最高，说明高层程序改变通常会带来更大的轨迹分离。")
    lines.append("")
    lines.append("### 2.2 三类 pair 的标量摘要")
    lines.append("")
    lines.append("![](plots/labeled24_pair_type_summary.png)")
    lines.append("")
    lines.append(md_table(
        ["Pair 类型", "Pair 数", "前段均值", "中后段均值", "后段均值", "终点均值"],
        pair_type_table_rows,
    ))
    lines.append("")
    lines.append("这张表的结论非常直接：")
    lines.append("")
    lines.append("- `同方法同走法` 的中后段均值是 `" + fmt(pair_type_summary["same_family_same_route"]["midlate"]) + "`。")
    lines.append("- `同方法不同走法` 提高到 `" + fmt(pair_type_summary["same_family_diff_route"]["midlate"]) + "`。")
    lines.append("- `不同方法` 进一步提高到 `" + fmt(pair_type_summary["diff_family"]["midlate"]) + "`。")
    lines.append("- 终点三类都只有 `0.005` 到 `0.006` 左右，说明单看终点很不直观，也解释了为什么 endpoint 只能当辅助。")
    lines.append("")
    lines.append("换句话说：**真正该看的不是“最后站在哪里”，而是“中后段是不是一直走得不一样”。**")
    lines.append("")
    lines.append("## 3. 三道经典题：文本、降维轨迹图和 pair 曲线一起看")
    lines.append("")
    for case in case_bundle:
        qid = case["question_id"]
        lines.append(f"### 3.{case_bundle.index(case) + 1} `{qid}`：{next(item['title_zh'] for item in CASE_CONFIG if item['question_id'] == qid)}")
        lines.append("")
        lines.append("> " + case["question_text"])
        lines.append("")
        lines.append("先看 8 条 rollout 的降维轨迹图：")
        lines.append("")
        lines.append("先看两张只放两条轨迹的降维图。第一点是整个 `prompt` hidden states mean pool 后的公共起点，后面每个点都对应这条 rollout 的 `21` 个等长 progress 段之一，箭头表示推理沿时间向前推进的方向。")
        lines.append("")
        for pair in case["pairs"]:
            lines.append(f"#### {CASE_PAIR_NAME_ZH.get(pair['name'], pair['name'])}：A{pair['answers'][0]} vs A{pair['answers'][1]}")
            lines.append("")
            lines.append(f"![](plots/{pair['trajectory_plot']})")
            lines.append("")
            if pair["name"] == "same route":
                lines.append("这张图应该主要看两条线是否大体贴着走。如果是这样，说明这两条 rollout 虽然措辞有差异，但大体还是同一路线。")
            elif pair["name"] == "different method":
                lines.append("这张图主要看两条线是否从较早阶段就朝不同区域展开，并且中后段不再并回。这更像高层程序真的变了。")
            elif pair["name"] == "same family diff route":
                lines.append("这张图主要看两条线是否在高层方法不变的前提下，于中后段逐渐拉开。这就是同方法里的动作组合探索。")
            else:
                lines.append("这张图主要看：即便文本上有一点说法差异，两条线是否仍很快回到公共路线。")
            lines.append("")
        lines.append("作为补充，再看 8 条 rollout 放在一起的整题概览图：")
        lines.append("")
        lines.append(f"![](plots/{qid}_trajectory.png)")
        lines.append("")
        lines.append("这张整题概览图里，所有轨迹也都从同一个 `prompt mean pool` 起点出发，然后才进入各自的 21 段 response 轨迹。")
        lines.append("")
        if qid == "question_00405":
            lines.append("这题的 8 条轨迹在概览图里也能看到两团结构。这里不是简单的长短差异，而是两套计数程序真的分开了：一团是按人顺序乘 `5×4×3`，另一团是先选办公室再排人。")
        elif qid == "question_00387":
            lines.append("这题的 8 条轨迹虽然都在做“代入求值”，但概览图里能看到它们没有塌成一团，而是在中后段分出几条稳定子路线。这正是同方法内动作组合探索。")
        else:
            lines.append("这题的 8 条轨迹整体贴得更近，即便文本上有细小变化，概览图上仍更像同一路线附近的小抖动，而不是稳定分叉。")
        lines.append("")
        lines.append("再看这题对应的 pair 距离曲线：")
        lines.append("")
        lines.append(f"![](plots/{qid}_pair_intuitive.png)")
        lines.append("")
        pair_rows = []
        for pair in case["pairs"]:
            pair_rows.append(
                [
                    pair["name"],
                    CASE_PAIR_NAME_ZH.get(pair["name"], pair["name"]),
                    f"A{pair['answers'][0]} vs A{pair['answers'][1]}",
                    f"{pair['left_family']} / {pair['right_family']}",
                    f"{pair['left_cluster']} / {pair['right_cluster']}",
                    fmt(pair["summary"]["early"]),
                    fmt(pair["summary"]["midlate"]),
                    fmt(pair["summary"]["late"]),
                    fmt(pair["summary"]["endpoint"], 4),
                ]
            )
        lines.append(md_table(
            ["Pair 英文标签", "Pair 中文解释", "答案", "Family", "簇", "前段", "中后段", "后段", "终点"],
            pair_rows,
        ))
        lines.append("")
        lines.append("对应的 rollout 文本片段如下：")
        lines.append("")
        for text_row in case["texts"]:
            lines.append(f"- `A{text_row['answer_index']}`")
            lines.append(f"  组别：`{text_row['cluster']}`，family：`{text_row['family']}`，style：`{text_row['style']}`")
            lines.append(f"  中文摘要：{text_row['summary_zh']}")
            lines.append(f"  文本片段：`{text_row['excerpt']}`")
        lines.append("")
        if qid == "question_00405":
            lines.append("这题最能说明“不同方法”的样子。`A0/A5` 都是按人顺序乘法，所以曲线整体较低；`A0/A1` 则跨了两种 family，中后段明显更高。降维轨迹图里两团路径也对应这个事实。")
        elif qid == "question_00387":
            lines.append("这题最能说明“同方法也能探索”。`A0/A1` 文本几乎是同一路线的重复，曲线较低；`A0/A2` 虽然 family 没变，仍都是代入求值，但中后段曲线明显抬升，说明动作顺序和展开粒度已经把 hidden route 拉开。")
        else:
            lines.append("这题最能说明“低探索”的样子。`A0/A2` 和 `A0/A3` 都没有形成持续高的中后段距离。即便 `A3` 在文本上先枚举旋转对称角，再取最小非零角，整体 hidden 仍很快回到公共路线。")
        lines.append("")
    lines.append("## 4. 这些现象推广到 500 题后，还成不成立吗")
    lines.append("")
    lines.append("![](plots/global_gap_vs_candidate_spread.png)")
    lines.append("")
    lines.append("这张图把 500 题里每道题的“中后段分离余量”与两个 reward 候选量的题内离散度放在一起：")
    lines.append("")
    lines.append("- `整条非重复度`：`Whole NN` 的题内离散度")
    lines.append("- `中后段第二近替代路线距离`：`Local MidLate 2NN` 的题内离散度")
    lines.append("")
    lines.append("如果一类量真的在量化探索，它应该随着题目的分离余量增大而更能把组内轨迹拉开。")
    lines.append("")
    gap_vs_signal = pair_stats["gap_vs_signal"]
    lines.append(md_table(
        ["关系", "相关系数"],
        [
            ["404 道可比较题：GapMidLate vs Whole NN 题内离散度", fmt(gap_vs_signal["corr_all_whole"])],
            ["404 道可比较题：GapMidLate vs Local MidLate 2NN 题内离散度", fmt(gap_vs_signal["corr_all_k2"])],
            ["223 道多簇题：GapMidLate vs Whole NN 题内离散度", fmt(gap_vs_signal["corr_multi_whole"])],
            ["223 道多簇题：GapMidLate vs Local MidLate 2NN 题内离散度", fmt(gap_vs_signal["corr_multi_k2"])],
        ],
    ))
    lines.append("")
    lines.append("所以推广到 500 题后的结论是稳定的：")
    lines.append("")
    lines.append("- `Whole NN` 更像整条路线的非重复度，能抓住组内不要塌到复制品。")
    lines.append("- `Local MidLate 2NN` 更像中后段替代路线距离，能抓住持续的 route exploration。")
    lines.append("- 两者都比 `endpoint` 更贴近探索本身。")
    lines.append("")
    lines.append("## 5. 因而，reward 应该怎么设计")
    lines.append("")
    lines.append("这版更直观的结论可以压成一句话：")
    lines.append("")
    lines.append("> 值得奖励的探索，不是“写得更长”，也不是“终点更远”；而是同一道题的一组 rollout 里，有些轨迹在中后段沿着一条新的有效动作组合持续走下去。")
    lines.append("")
    lines.append("因此我建议把 reward 里的主量重命名得更直白一些：")
    lines.append("")
    lines.append("1. `整条非重复度` = `Whole NN`")
    lines.append("2. `中后段替代路线距离` = `Local MidLate 2NN`")
    lines.append("")
    lines.append("对应公式可以写成：")
    lines.append("")
    lines.append("$$")
    lines.append(r"r_i^{whole}=z_{\text{group}}\left(n^{whole}_{NN}(i)\right)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"r_i^{route}=z_{\text{group}}\left(n^{midlate,2}(i)\right)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"r_i^{int}=\left(\alpha\, r_i^{whole}+\beta\, r_i^{route}\right)\cdot G_i")
    lines.append("$$")
    lines.append("")
    lines.append("其中：")
    lines.append("")
    lines.append("- `r_i^{whole}` 负责防止整组 rollout 塌成复制品。")
    lines.append("- `r_i^{route}` 负责奖励中后段仍持续分开的替代路线。")
    lines.append("- `G_i` 不负责定义探索，只负责判断这条探索到当前 prefix 为止是否仍可能通向正确答案。这个 gate 更适合交给 classifier，输入则可以用 `ER / Entropy / Anisotropy / ID` 等结构量。")
    lines.append("")
    lines.append("这也解释了为什么前面的图里 endpoint 不够好：终点只告诉你“最后站位像不像”，却不告诉你“这一路是不是在探索”。")
    lines.append("")
    lines.append("## 6. 最后收束成一句给 PPT 的话")
    lines.append("")
    lines.append("> 在 500 题 x 8 rollout 的 hidden trajectory 分析里，我们看到探索最常见的形态，不是少数题目上的完全换方法，而是同一方法框架下新的动作组合。它的直观表现是：在降维轨迹图上，几条正确 rollout 会在中后段分成稳定子路线；在 pair 曲线上，同方法同走法最靠近，同方法不同走法更远，不同方法通常最远。推广到 500 题后，这种现象仍普遍成立，因此 intrinsic reward 应该主要奖励“组内非重复”和“中后段替代路线距离”，而把结构指标交给 classifier 去判断这种探索是否仍有效。")
    lines.append("")
    return "\n".join(lines) + "\n"


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    needle = "- [06_intrinsic_reward_hidden_state_talks.md](06_intrinsic_reward_hidden_state_talks.md)\n"
    addition = "- [07_intuitive_exploration_story.md](07_intuitive_exploration_story.md)\n"
    if addition in text:
        return
    if needle in text:
        text = text.replace(needle, needle + addition)
    else:
        text += "\n" + addition
    write_text(readme_path, text)


def main() -> None:
    question_rows = read_json(QUESTION_METRICS_PATH)
    answer_rows = read_csv(ANSWER_METRICS_PATH)
    label_blocks = read_json(LLM_LABELS_PATH)

    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    global_stats = plot_global_within_between_gap(question_rows, PLOTS_DIR / "global_within_between_gap_curve.png")
    plot_gap_histogram(question_rows, PLOTS_DIR / "global_gap_midlate_histogram.png")

    pair_stats = compute_pair_type_stats(answer_rows, question_rows, label_blocks)
    plot_pair_type_curves(pair_stats["pair_type_curves"], PLOTS_DIR / "labeled24_pair_type_curves.png")
    pair_type_summary = plot_pair_type_summary(pair_stats["pair_type_scalars"], PLOTS_DIR / "labeled24_pair_type_summary.png")
    plot_gap_vs_signal(pair_stats["gap_vs_signal"]["points_all"], PLOTS_DIR / "global_gap_vs_candidate_spread.png")

    label_lookup = {row["question_id"]: row for row in label_blocks}
    case_bundle = []
    for question_id in ALL_CASE_TRAJECTORY_IDS:
        redraw_case_trajectory(question_id, by_question_answer, PLOTS_DIR / f"{question_id}_trajectory.png")

    for case_cfg in CASE_CONFIG:
        case_data = build_case_data(case_cfg["question_id"], label_lookup[case_cfg["question_id"]], by_question_answer)
        for pair in case_data["pairs"]:
            plot_case_pair_trajectory(case_data, pair, PLOTS_DIR / pair["trajectory_plot"])
        plot_case_pair_curves(case_data, PLOTS_DIR / f"{case_cfg['question_id']}_pair_intuitive.png")
        case_bundle.append(case_data)

    markdown = build_markdown(global_stats, pair_type_summary, pair_stats, case_bundle)
    write_text(NEW_DOC_PATH, markdown)

    summary = {
        "global_stats": global_stats,
        "pair_type_summary": pair_type_summary,
        "gap_vs_signal": pair_stats["gap_vs_signal"],
        "cases": case_bundle,
    }
    write_text(SUMMARY_JSON_PATH, json.dumps(summary, ensure_ascii=False, indent=2))

    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    update_readme()


if __name__ == "__main__":
    main()
