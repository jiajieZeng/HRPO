from __future__ import annotations

import json
import math
import os
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis_scripts.generate_semantic_ppt_report import (
    ANSWER_COLORS,
    FAMILY_INFO,
    QUESTION_IDEA,
    QUESTION_SHORT_NOTES,
    SEMANTIC_LABELS,
    clean_reasoning_text,
    compute_pairwise_newline_matrices,
    cosine_distance,
    gap_by_family,
    load_tensor,
    mean_or_zero,
    pick_progress_vec,
    split_reasoning_steps,
)
from analysis_scripts.content_correctness import (
    QUESTION_DATA_NOTES,
    content_status_bucket,
    infer_content_correct,
)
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
REPORT_DIR = BASE / "text_family_markdown_report_20260404"
QUESTIONS_REPORT_DIR = REPORT_DIR / "questions"
PLOTS_DIR = REPORT_DIR / "plots"
DATA_DIR = REPORT_DIR / "report_data"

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

STATUS_LABELS = {
    "content_correct_official_correct": "内容对 / 官方对",
    "content_correct_official_wrong": "内容对 / 官方错",
    "content_wrong": "内容错",
}

STATUS_STYLES = {
    "content_correct_official_correct": {"linestyle": "-", "color": "#2E7D32"},
    "content_correct_official_wrong": {"linestyle": "--", "color": "#F9A825"},
    "content_wrong": {"linestyle": ":", "color": "#C62828"},
}

METRIC_KEYS = [
    ("prefix_erank", "ER"),
    ("prefix_entropy", "Entropy"),
    ("prefix_anisotropy", "Anisotropy"),
    ("prefix_id", "ID"),
    ("prefix_cosdissum", "CosDistSum"),
    ("progress_endpointcos", "EndpointCos"),
]

OFFICIAL_METRICS = [
    ("official_mean_erank", "MeanPool ER"),
    ("official_mean_entropy", "MeanPool Entropy"),
    ("official_mean_anisotropy", "MeanPool Anisotropy"),
    ("official_mean_id", "MeanPool ID"),
    ("official_mean_cosdissum", "MeanPool CosDistSum"),
    ("official_endpointcos", "Endpoint Mean CosDist"),
]


def ensure_dirs() -> None:
    for path in [REPORT_DIR, QUESTIONS_REPORT_DIR, PLOTS_DIR, DATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def fmt(x: float | int | str, digits: int = 3) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    return f"{float(x):.{digits}f}"


def escape_md(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", "<br>")
    )


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def relpath(path: Path, start_file: Path) -> str:
    return os.path.relpath(str(path), str(start_file.parent))


def family_code_map(family_ids: list[str]) -> dict[str, str]:
    unique = []
    for family_id in family_ids:
        if family_id not in unique:
            unique.append(family_id)
    return {family_id: f"F{idx + 1}" for idx, family_id in enumerate(unique)}


def family_color_map(family_ids: list[str]) -> dict[str, str]:
    unique = []
    for family_id in family_ids:
        if family_id not in unique:
            unique.append(family_id)
    return {family_id: FAMILY_COLORS[idx % len(FAMILY_COLORS)] for idx, family_id in enumerate(unique)}


def original_trajectory_plot_path(qid: str, dataset_index: int) -> Path:
    return BASE / "trajectory_plots" / f"{qid}_dataset_{dataset_index:05d}_question_shared_newline_mean_pool_before_pca_traj_08.png"


def copy_original_trajectory_plot(qid: str, dataset_index: int) -> Path:
    src = original_trajectory_plot_path(qid, dataset_index)
    dst = PLOTS_DIR / f"{qid}_original_trajectory.png"
    shutil.copy2(src, dst)
    return dst


def representative_text_preview(steps: list[str]) -> str:
    preview = " / ".join(step.replace("\n", " ") for step in steps[:2])
    if len(preview) <= 160:
        return preview
    return preview[:157] + "..."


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


def build_formula_step_count(steps: list[str]) -> int:
    return sum(
        1
        for step in steps
        if ("=" in step) or ("\\[" in step) or ("\\begin" in step) or ("\\frac" in step)
    )


def compute_question_payload(qid: str) -> dict:
    record_path = QUESTIONS_DIR / qid / "question_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    answers = []

    for answer in sorted(record["answers"], key=lambda item: int(item["answer_index"])):
        answer_index = int(answer["answer_index"])
        family_id = SEMANTIC_LABELS[qid][answer_index]
        text = clean_reasoning_text(answer["trimmed_response_text"])
        steps = split_reasoning_steps(text)
        official_correct = bool(answer["correct"])
        content_correct = infer_content_correct(
            qid=qid,
            predicted_answer=str(answer["predicted_answer"]),
            reference_answer=str(answer["reference_answer"]),
            official_correct=official_correct,
        )
        status_bucket = content_status_bucket(content_correct, official_correct)
        hidden_states = load_tensor(answer["hidden_state_artifacts"]["response_hidden_state_file"]).to(torch.float32)
        newline_spans = build_newline_spans(answer["response_token_text_pieces"])
        newline_seq, valid_spans = mean_pool_sequence_by_spans(hidden_states, newline_spans)
        if newline_seq.size(0) == 0:
            newline_seq = hidden_states.mean(dim=0, keepdim=True)
            valid_spans = [(0, int(hidden_states.size(0)))]

        mean_pool_size = int(answer["hidden_state_metrics"]["mean_pool"]["segment_size"])
        fixed_mean_pool_seq, _ = mean_pool_sequence(hidden_states, mean_pool_size)
        official_endpoint = fixed_mean_pool_seq[-1].float() if fixed_mean_pool_seq.size(0) > 0 else None
        formula_step_count = build_formula_step_count(steps)

        answers.append(
            {
                "answer_index": answer_index,
                "family_id": family_id,
                "family_name": FAMILY_INFO[family_id]["name"],
                "family_difference": FAMILY_INFO[family_id]["difference"],
                "predicted_answer": str(answer["predicted_answer"]),
                "reference_answer": str(answer["reference_answer"]),
                "official_correct": official_correct,
                "content_correct": content_correct,
                "status_bucket": status_bucket,
                "status_label": STATUS_LABELS[status_bucket],
                "response_text": text,
                "steps": steps,
                "response_tokens": int(answer["sequence_lengths"]["response_tokens"]),
                "formula_step_count": formula_step_count,
                "formula_step_ratio": (formula_step_count / len(steps)) if steps else 0.0,
                "newline_seq": newline_seq,
                "newline_step_count": int(newline_seq.size(0)),
                "newline_valid_spans": valid_spans,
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
    family_codes = family_code_map(family_ids)
    family_colors = family_color_map(family_ids)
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
    for answer in answers:
        family_members[answer["family_id"]].append(answer["answer_index"])

    family_rows = []
    family_stats = []
    for family_id, members in family_members.items():
        subset = [answers[idx] for idx in members]
        rep_answer = subset[0]
        family_rows.append(
            {
                "family_id": family_id,
                "family_code": family_codes[family_id],
                "family_name": FAMILY_INFO[family_id]["name"],
                "members": members,
                "difference": FAMILY_INFO[family_id]["difference"],
                "rep_answer": rep_answer["answer_index"],
                "rep_text": representative_text_preview(rep_answer["steps"]),
            }
        )
        family_stats.append(
            {
                "family_id": family_id,
                "family_code": family_codes[family_id],
                "family_name": FAMILY_INFO[family_id]["name"],
                "members": members,
                "color": family_colors[family_id],
                "official_correct_count": sum(1 for answer in subset if answer["official_correct"]),
                "content_correct_count": sum(1 for answer in subset if answer["content_correct"]),
                "format_mismatch_count": sum(
                    1 for answer in subset if answer["content_correct"] and not answer["official_correct"]
                ),
                "answer_count": len(subset),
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
            }
        )

    original_plot = copy_original_trajectory_plot(qid, int(record["dataset_index"]))
    return {
        "qid": qid,
        "question_index": int(record["question_index"]),
        "dataset_index": int(record["dataset_index"]),
        "question": record["question"],
        "question_idea": QUESTION_IDEA[qid],
        "reference_answer": str(record["reference_answer"]),
        "official_correct_count": int(record["correct_answer_count"]),
        "content_correct_count": sum(1 for answer in answers if answer["content_correct"]),
        "format_mismatch_count": sum(1 for answer in answers if answer["content_correct"] and not answer["official_correct"]),
        "answers": answers,
        "family_codes": family_codes,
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
        "original_trajectory_plot": original_plot,
        "note": QUESTION_SHORT_NOTES[qid],
        "data_note": QUESTION_DATA_NOTES.get(qid),
    }


def save_metric_progress_grid(payload: dict) -> Path:
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)
    for ax, (metric_key, title) in zip(axes.flat, METRIC_KEYS):
        for answer in payload["answers"]:
            xs = [float(row["progress"]) for row in answer["step_rows"]]
            ys = [float(row[metric_key]) for row in answer["step_rows"]]
            style = STATUS_STYLES[answer["status_bucket"]]
            label = (
                f"A{answer['answer_index']} "
                f"[{payload['family_codes'][answer['family_id']]} | {answer['status_label']}]"
            )
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=1.8,
                markersize=3,
                color=ANSWER_COLORS[answer["answer_index"]],
                linestyle=style["linestyle"],
                label=label,
            )
        ax.set_title(f"{payload['qid']} {title} by Progress")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_step_metric_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_official_metric_bar_grid(payload: dict) -> Path:
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
    labels = [f"A{answer['answer_index']}\n{payload['family_codes'][answer['family_id']]}" for answer in payload["answers"]]
    xs = np.arange(len(labels))
    colors = [STATUS_STYLES[answer["status_bucket"]]["color"] for answer in payload["answers"]]

    for ax, (metric_key, title) in zip(axes.flat, OFFICIAL_METRICS):
        ys = [float(answer[metric_key]) for answer in payload["answers"]]
        ax.bar(xs, ys, color=colors)
        ax.set_xticks(xs, labels)
        ax.set_title(f"{payload['qid']} {title}")
        ax.grid(axis="y", alpha=0.25)
        for idx, y in enumerate(ys):
            ax.text(idx, y, f"{y:.2f}", ha="center", va="bottom", fontsize=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS_STYLES[key]["color"]) for key in STATUS_LABELS]
    legend_labels = [STATUS_LABELS[key] for key in STATUS_LABELS]
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_official_metric_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_question_gap_plot(question_payloads: list[dict]) -> Path:
    labels = [payload["qid"] for payload in question_payloads]
    traj_values = [payload["newline_traj_gap"] for payload in question_payloads]
    endpoint_values = [payload["official_endpoint_gap"] for payload in question_payloads]
    xs = np.arange(len(labels))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    axes[0].bar(xs, traj_values, color="#2F6DB3")
    axes[0].axhline(0.0, color="black", linewidth=1)
    axes[0].set_title("Family Gap by Question: newline trajectory")
    axes[0].set_ylabel("between - within")
    axes[0].set_xticks(xs, labels, rotation=45, ha="right")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(xs, endpoint_values, color="#E45756")
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_title("Family Gap by Question: official endpoint cosine distance")
    axes[1].set_ylabel("between - within")
    axes[1].set_xticks(xs, labels, rotation=45, ha="right")
    axes[1].grid(axis="y", alpha=0.25)

    out = PLOTS_DIR / "all_questions_family_gap.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def compute_global_stats(question_payloads: list[dict]) -> dict:
    all_answers = [answer for payload in question_payloads for answer in payload["answers"]]
    official_correct_answers = [answer for answer in all_answers if answer["official_correct"]]
    content_correct_answers = [answer for answer in all_answers if answer["content_correct"]]
    content_correct_official_wrong_answers = [
        answer for answer in all_answers if answer["content_correct"] and not answer["official_correct"]
    ]
    content_wrong_answers = [answer for answer in all_answers if not answer["content_correct"]]
    multi_family_payloads = [payload for payload in question_payloads if len(payload["family_rows"]) > 1]
    single_family_payloads = [payload for payload in question_payloads if len(payload["family_rows"]) == 1]

    def mean_metric(answers: list[dict], key: str) -> float:
        return mean_or_zero([float(answer[key]) for answer in answers]) if answers else 0.0

    metric_pairs = [
        ("official_mean_erank", "MeanPool ER"),
        ("official_mean_entropy", "MeanPool Entropy"),
        ("official_mean_anisotropy", "MeanPool Anisotropy"),
        ("official_mean_id", "MeanPool ID"),
        ("official_mean_cosdissum", "MeanPool CosDistSum"),
        ("official_endpointcos", "Endpoint Mean CosDist"),
    ]

    status_metric_rows = []
    for key, label in metric_pairs:
        status_metric_rows.append(
            {
                "metric_key": key,
                "metric_label": label,
                "official_correct_mean": mean_metric(official_correct_answers, key),
                "content_correct_mean": mean_metric(content_correct_answers, key),
                "content_correct_official_wrong_mean": mean_metric(content_correct_official_wrong_answers, key),
                "content_wrong_mean": mean_metric(content_wrong_answers, key),
            }
        )

    question_summary_rows = []
    for payload in question_payloads:
        dominant_family = max(payload["family_stats"], key=lambda item: item["answer_count"])
        highest_path_family = max(payload["family_stats"], key=lambda item: item["mean_newline_path_sum"])
        question_summary_rows.append(
            {
                "qid": payload["qid"],
                "topic": payload["question_idea"],
                "family_count": len(payload["family_rows"]),
                "official_correct_count": payload["official_correct_count"],
                "content_correct_count": payload["content_correct_count"],
                "format_mismatch_count": payload["format_mismatch_count"],
                "traj_gap": payload["newline_traj_gap"],
                "endpoint_gap": payload["official_endpoint_gap"],
                "dominant_family": dominant_family["family_name"],
                "highest_path_family": highest_path_family["family_name"],
                "note": payload["note"],
            }
        )

    return {
        "answer_count": len(all_answers),
        "question_count": len(question_payloads),
        "official_correct_count": len(official_correct_answers),
        "official_wrong_count": len(all_answers) - len(official_correct_answers),
        "content_correct_count": len(content_correct_answers),
        "content_wrong_count": len(content_wrong_answers),
        "format_mismatch_count": len(content_correct_official_wrong_answers),
        "multi_family_questions": [payload["qid"] for payload in multi_family_payloads],
        "single_family_questions": [payload["qid"] for payload in single_family_payloads],
        "status_metric_rows": status_metric_rows,
        "question_summary_rows": question_summary_rows,
        "top_traj_gap_questions": sorted(question_summary_rows, key=lambda row: row["traj_gap"], reverse=True)[:5],
        "top_endpoint_gap_questions": sorted(question_summary_rows, key=lambda row: row["endpoint_gap"], reverse=True)[:5],
        "format_mismatch_questions": [
            row for row in question_summary_rows if row["format_mismatch_count"] > 0
        ],
    }


def save_correct_vs_wrong_plot(global_stats: dict) -> Path:
    rows = global_stats["status_metric_rows"]
    labels = [row["metric_label"] for row in rows]
    official_correct_vals = [row["official_correct_mean"] for row in rows]
    content_format_vals = [row["content_correct_official_wrong_mean"] for row in rows]
    content_wrong_vals = [row["content_wrong_mean"] for row in rows]
    content_correct_vals = [row["content_correct_mean"] for row in rows]
    xs = np.arange(len(labels))
    width = 0.25

    fig, axes = plt.subplots(2, 1, figsize=(15, 10), constrained_layout=True)

    axes[0].bar(xs - width, official_correct_vals, width=width, label="内容对 / 官方对", color="#2E7D32")
    axes[0].bar(xs, content_format_vals, width=width, label="内容对 / 官方错", color="#F9A825")
    axes[0].bar(xs + width, content_wrong_vals, width=width, label="内容错", color="#C62828")
    axes[0].set_title("Status-Aware Means: Official vs Content-Corrected")
    axes[0].set_xticks(xs, labels, rotation=30, ha="right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(xs - width / 2, content_correct_vals, width=width, label="内容对", color="#2E7D32")
    axes[1].bar(xs + width / 2, content_wrong_vals, width=width, label="内容错", color="#C62828")
    axes[1].set_title("Content-Correct vs Content-Wrong")
    axes[1].set_xticks(xs, labels, rotation=30, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    out = PLOTS_DIR / "correct_vs_wrong_metric_means.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def serialize_payload(payload: dict) -> dict:
    answers = []
    for answer in payload["answers"]:
        answers.append(
            {
                "answer_index": answer["answer_index"],
                "family_id": answer["family_id"],
                "family_name": answer["family_name"],
                "predicted_answer": answer["predicted_answer"],
                "reference_answer": answer["reference_answer"],
                "official_correct": answer["official_correct"],
                "content_correct": answer["content_correct"],
                "status_bucket": answer["status_bucket"],
                "status_label": answer["status_label"],
                "response_tokens": answer["response_tokens"],
                "formula_step_count": answer["formula_step_count"],
                "formula_step_ratio": answer["formula_step_ratio"],
                "newline_step_count": answer["newline_step_count"],
                "steps": answer["steps"],
                "official_mean_erank": answer["official_mean_erank"],
                "official_mean_entropy": answer["official_mean_entropy"],
                "official_mean_anisotropy": answer["official_mean_anisotropy"],
                "official_mean_id": answer["official_mean_id"],
                "official_mean_cosdissum": answer["official_mean_cosdissum"],
                "official_endpointcos": answer["official_endpointcos"],
                "newline_final_erank": answer["newline_final_erank"],
                "newline_final_entropy": answer["newline_final_entropy"],
                "newline_final_anisotropy": answer["newline_final_anisotropy"],
                "newline_final_id": answer["newline_final_id"],
                "newline_path_sum": answer["newline_path_sum"],
                "newline_endpointcos": answer["newline_endpointcos"],
                "step_rows": answer["step_rows"],
            }
        )

    return {
        "qid": payload["qid"],
        "question_index": payload["question_index"],
        "dataset_index": payload["dataset_index"],
        "question": payload["question"],
        "question_idea": payload["question_idea"],
        "reference_answer": payload["reference_answer"],
        "official_correct_count": payload["official_correct_count"],
        "content_correct_count": payload["content_correct_count"],
        "format_mismatch_count": payload["format_mismatch_count"],
        "family_rows": payload["family_rows"],
        "family_stats": payload["family_stats"],
        "newline_traj_gap": payload["newline_traj_gap"],
        "official_endpoint_gap": payload["official_endpoint_gap"],
        "note": payload["note"],
        "data_note": payload["data_note"],
        "answers": answers,
    }


def question_analysis_bullets(payload: dict) -> list[str]:
    family_count = len(payload["family_rows"])
    bullets = []
    if payload.get("data_note"):
        bullets.append(
            f"这题存在答案抽取误判，最终分析口径改为“内容正确性”：官方正确 {payload['official_correct_count']}/8，"
            f"内容正确 {payload['content_correct_count']}/8，其中格式型误判 {payload['format_mismatch_count']} 条。"
        )

    member_text = "；".join(
        f"{row['family_code']}={row['family_name']} ({', '.join(f'A{m}' for m in row['members'])})"
        for row in payload["family_rows"]
    )
    bullets.append(f"文本上共分为 {family_count} 个 family：{member_text}。")

    if family_count > 1:
        bullets.append(
            "family 分离度上，"
            f"newline trajectory gap={fmt(payload['newline_traj_gap'], 4)}，"
            f"official endpoint gap={fmt(payload['official_endpoint_gap'], 4)}。"
            "前者看过程分离，后者看终点分离。"
        )
        highest_path_family = max(payload["family_stats"], key=lambda item: item["mean_newline_path_sum"])
        lowest_aniso_family = min(payload["family_stats"], key=lambda item: item["mean_newline_anisotropy"])
        bullets.append(
            f"局部轨迹最“走动”的 family 是 {highest_path_family['family_code']} "
            f"{highest_path_family['family_name']}，其平均 newline path sum={fmt(highest_path_family['mean_newline_path_sum'])}；"
            f"最不模板化的 family 是 {lowest_aniso_family['family_code']} {lowest_aniso_family['family_name']}，"
            f"其平均 final-step anisotropy={fmt(lowest_aniso_family['mean_newline_anisotropy'])}。"
        )
    else:
        only_family = payload["family_stats"][0]
        bullets.append(
            f"这题只有单一语义骨架 {only_family['family_code']} {only_family['family_name']}，"
            "因此 family gap 本身不重要，更应该看每条 answer 的 step 级 ER / entropy / anisotropy / ID 变化。"
        )

    content_correct_answers = [answer for answer in payload["answers"] if answer["content_correct"]]
    content_wrong_answers = [answer for answer in payload["answers"] if not answer["content_correct"]]
    if content_correct_answers and content_wrong_answers:
        bullets.append(
            "同题内对比内容正确/内容错误 rollout："
            f"内容正确组的 mean endpointcos={fmt(mean_or_zero([a['official_endpointcos'] for a in content_correct_answers]))}，"
            f"内容错误组为 {fmt(mean_or_zero([a['official_endpointcos'] for a in content_wrong_answers]))}；"
            f"内容正确组的 mean cosdissum={fmt(mean_or_zero([a['official_mean_cosdissum'] for a in content_correct_answers]))}，"
            f"内容错误组为 {fmt(mean_or_zero([a['official_mean_cosdissum'] for a in content_wrong_answers]))}。"
        )
    elif content_correct_answers and not content_wrong_answers:
        bullets.append("这题在内容上没有真正错误 rollout，主要差异来自方法骨架和解释细度，而不是答案对错。")
    elif content_wrong_answers and not content_correct_answers:
        bullets.append("这题没有内容正确 rollout，因此更值得分析的是错误内部有没有接近正确边界的分叉。")

    most_exploratory = max(payload["answers"], key=lambda answer: answer["newline_path_sum"])
    widest_er = max(payload["answers"], key=lambda answer: answer["prefix_erank_range"])
    bullets.append(
        f"A{most_exploratory['answer_index']} 的 final path sum 最高 ({fmt(most_exploratory['newline_path_sum'])})，"
        f"A{widest_er['answer_index']} 的 ER 波动范围最大 ({fmt(widest_er['prefix_erank_range'])})，"
        "这两条通常是该题最值得截图展示的“探索型”轨迹。"
    )
    return bullets


def build_question_markdown(
    payload: dict,
    metric_plot: Path,
    official_plot: Path,
) -> str:
    page_path = QUESTIONS_REPORT_DIR / f"{payload['qid']}.md"
    original_plot_rel = relpath(payload["original_trajectory_plot"], page_path)
    metric_plot_rel = relpath(metric_plot, page_path)
    official_plot_rel = relpath(official_plot, page_path)

    family_rows = []
    for row in payload["family_rows"]:
        family_rows.append(
            [
                row["family_code"],
                escape_md(row["family_name"]),
                escape_md(", ".join(f"A{member}" for member in row["members"])),
                escape_md(row["difference"]),
                escape_md(f"A{row['rep_answer']}: {row['rep_text']}"),
            ]
        )

    answer_rows = []
    for answer in payload["answers"]:
        answer_rows.append(
            [
                f"A{answer['answer_index']}",
                payload["family_codes"][answer["family_id"]],
                escape_md(answer["family_name"]),
                escape_md(answer["predicted_answer"]),
                "T" if answer["official_correct"] else "F",
                "T" if answer["content_correct"] else "F",
                escape_md(answer["status_label"]),
                str(answer["newline_step_count"]),
                str(answer["formula_step_count"]),
                fmt(answer["official_mean_erank"]),
                fmt(answer["official_mean_entropy"]),
                fmt(answer["official_mean_anisotropy"]),
                fmt(answer["official_mean_id"]),
                fmt(answer["official_mean_cosdissum"]),
                fmt(answer["official_endpointcos"]),
            ]
        )

    family_metric_rows = []
    for row in payload["family_stats"]:
        family_metric_rows.append(
            [
                row["family_code"],
                escape_md(row["family_name"]),
                escape_md(", ".join(f"A{member}" for member in row["members"])),
                f"{row['official_correct_count']}/{row['answer_count']}",
                f"{row['content_correct_count']}/{row['answer_count']}",
                fmt(row["format_mismatch_count"], 0),
                fmt(row["mean_official_erank"]),
                fmt(row["mean_official_entropy"]),
                fmt(row["mean_official_anisotropy"]),
                fmt(row["mean_official_id"]),
                fmt(row["mean_official_cosdissum"]),
                fmt(row["mean_official_endpointcos"]),
                fmt(row["mean_newline_path_sum"]),
            ]
        )

    lines = []
    lines.append(f"# {payload['qid']} {payload['question_idea']}")
    lines.append("")
    lines.append(f"- 返回总览：[`../00_overview.md`](../00_overview.md)")
    lines.append(f"- 题号：`{payload['qid']}`")
    lines.append(f"- 题目：{payload['question']}")
    lines.append(f"- 标准答案：`{payload['reference_answer']}`")
    lines.append(f"- 官方正确 rollout 数：`{payload['official_correct_count']}/8`")
    lines.append(f"- 内容正确 rollout 数：`{payload['content_correct_count']}/8`")
    lines.append(f"- 内容对 / 官方错：`{payload['format_mismatch_count']}/8`")
    if payload.get("data_note"):
        lines.append(f"- 抽取修正说明：{payload['data_note']}")
    lines.append("")
    lines.append("## 1. 本题 family 定义")
    lines.append("")
    lines.append(payload["note"])
    lines.append("")
    lines.append(
        md_table(
            ["Family", "Family 名称", "成员", "文本动作差异", "代表文本片段"],
            family_rows,
        )
    )
    lines.append("")
    lines.append("## 2. 图和总表")
    lines.append("")
    lines.append("说明：本页有两种口径。")
    lines.append("- `MeanPool` 总表直接来自原始 `question_record.json -> hidden_state_metrics.mean_pool`。")
    lines.append("- `Step` 表和进度曲线则按 `newline` 文本分段后，对前缀 hidden states 逐步重算，用来和文本步骤对齐。")
    lines.append("- `官方正确` 保留原始 `correct` 字段；`内容正确` 是按修正后的答案抽取口径重新判断。")
    lines.append("")
    lines.append("### 2.1 原始 trajectory 图")
    lines.append("")
    lines.append(f"![{payload['qid']} 原始 trajectory 图]({escape_md(original_plot_rel)})")
    lines.append("")
    lines.append("### 2.2 Step 级 progress 曲线图")
    lines.append("")
    lines.append(f"![{payload['qid']} step metric progress grid]({escape_md(metric_plot_rel)})")
    lines.append("")
    lines.append("### 2.3 Answer-level 指标柱状图")
    lines.append("")
    lines.append(f"![{payload['qid']} status-aware metric bars]({escape_md(official_plot_rel)})")
    lines.append("")
    lines.append("### 2.4 A0-A7 总表")
    lines.append("")
    lines.append(
        md_table(
            [
                "A",
                "Family",
                "Family 名称",
                "Pred",
                "官方",
                "内容",
                "状态",
                "Step 数",
                "公式步数",
                "ER",
                "Entropy",
                "Anisotropy",
                "ID",
                "CosDistSum",
                "EndpointCos",
            ],
            answer_rows,
        )
    )
    lines.append("")
    lines.append("### 2.5 Family 均值总表")
    lines.append("")
    lines.append(
        md_table(
            [
                "Family",
                "Family 名称",
                "成员",
                "官方正确",
                "内容正确",
                "格式误判",
                "ER",
                "Entropy",
                "Anisotropy",
                "ID",
                "CosDistSum",
                "EndpointCos",
                "StepPathSum",
            ],
            family_metric_rows,
        )
    )
    lines.append("")
    lines.append("## 3. Step-by-step 明细")
    lines.append("")

    for answer in payload["answers"]:
        lines.append(f"### A{answer['answer_index']}")
        lines.append("")
        lines.append(f"- Family：`{payload['family_codes'][answer['family_id']]}` {answer['family_name']}")
        lines.append(f"- Pred / Ref：`{answer['predicted_answer']}` / `{answer['reference_answer']}`")
        lines.append(f"- 官方 Correct：`{answer['official_correct']}`")
        lines.append(f"- 内容 Correct：`{answer['content_correct']}`")
        lines.append(f"- 状态：`{answer['status_label']}`")
        lines.append(f"- 文本 step 数：`{len(answer['steps'])}`；hidden newline step 数：`{answer['newline_step_count']}`")
        lines.append(
            "- Answer-level MeanPool 指标："
            f"ER={fmt(answer['official_mean_erank'])}, "
            f"Entropy={fmt(answer['official_mean_entropy'])}, "
            f"Anisotropy={fmt(answer['official_mean_anisotropy'])}, "
            f"ID={fmt(answer['official_mean_id'])}, "
            f"CosDistSum={fmt(answer['official_mean_cosdissum'])}, "
            f"EndpointCos={fmt(answer['official_endpointcos'])}"
        )
        lines.append("")
        lines.append("文本步骤：")
        if answer["steps"]:
            for idx, step in enumerate(answer["steps"], start=1):
                lines.append(f"{idx}. {step}")
        else:
            lines.append("1. （无明确空行分步，保留原始整段回答）")
        lines.append("")
        step_rows = []
        for row in answer["step_rows"]:
            step_rows.append(
                [
                    str(row["step"]),
                    fmt(row["progress"]),
                    fmt(row["prefix_erank"]),
                    fmt(row["prefix_entropy"]),
                    fmt(row["prefix_anisotropy"]),
                    fmt(row["prefix_id"]),
                    fmt(row["prefix_cosdissum"]),
                    fmt(row["progress_endpointcos"]),
                ]
            )
        lines.append(
            md_table(
                ["step", "progress", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "EndpointCos"],
                step_rows,
            )
        )
        lines.append("")

    lines.append("## 4. 本题规律总结")
    lines.append("")
    for bullet in question_analysis_bullets(payload):
        lines.append(f"- {bullet}")
    lines.append("")
    return "\n".join(lines)


def build_overview_markdown(
    question_payloads: list[dict],
    global_stats: dict,
    gap_plot: Path,
    correct_wrong_plot: Path,
) -> str:
    overview_path = REPORT_DIR / "00_overview.md"
    gap_plot_rel = relpath(gap_plot, overview_path)
    correct_wrong_plot_rel = relpath(correct_wrong_plot, overview_path)

    todo_rows = [
        ["1", "按文本语义重新定义 family，不按距离聚类", "已完成"],
        ["2", "逐题生成 Markdown 页面，收拢图、指标、文字分析", "已完成"],
        ["3", "为每个 A0-A7 生成 step-by-step 指标表", "已完成"],
        ["4", "把 progress 曲线图直接嵌进报告", "已完成"],
        ["5", "补 family 对比分析和 12 题总览总结", "已完成"],
        ["6", "输出可追溯 JSON，方便后续核查", "已完成"],
    ]

    metric_rows = [
        ["ER", "effective rank", "越高表示 hidden direction 更分散，不那么塌缩到少数主方向。"],
        ["Entropy", "hidden-state entropy", "看 hidden spectrum 的分散程度，越高通常说明结构更丰富。"],
        ["Anisotropy", "top singular energy ratio", "越高表示越模板化、越被少数主方向支配。"],
        ["ID", "intrinsic dimension", "估计局部流形维度，越高表示可用维度更丰富。"],
        ["CosDistSum", "consecutive cosine distance sum", "同一 answer 内相邻 step 的累积位移，越高说明过程走动更大。"],
        ["EndpointCos", "mean cosine distance to other answers at same progress or endpoint", "越高说明该 answer 在同题其它答案中更离群。"],
    ]

    question_rows = []
    for row in global_stats["question_summary_rows"]:
        question_rows.append(
            [
                f"[{row['qid']}](questions/{row['qid']}.md)",
                escape_md(row["topic"]),
                str(row["family_count"]),
                str(row["official_correct_count"]),
                str(row["content_correct_count"]),
                str(row["format_mismatch_count"]),
                fmt(row["traj_gap"], 4),
                fmt(row["endpoint_gap"], 4),
                escape_md(row["dominant_family"]),
                escape_md(row["highest_path_family"]),
                escape_md(row["note"]),
            ]
        )

    status_metric_rows = []
    for row in global_stats["status_metric_rows"]:
        status_metric_rows.append(
            [
                row["metric_label"],
                fmt(row["official_correct_mean"]),
                fmt(row["content_correct_mean"]),
                fmt(row["content_correct_official_wrong_mean"]),
                fmt(row["content_wrong_mean"]),
                fmt(row["content_wrong_mean"] - row["content_correct_mean"]),
            ]
        )

    top_traj_text = "；".join(
        f"{row['qid']}({fmt(row['traj_gap'], 4)})" for row in global_stats["top_traj_gap_questions"]
    )
    top_endpoint_text = "；".join(
        f"{row['qid']}({fmt(row['endpoint_gap'], 4)})" for row in global_stats["top_endpoint_gap_questions"]
    )
    format_mismatch_text = "；".join(
        f"{row['qid']}({row['format_mismatch_count']} 条)" for row in global_stats["format_mismatch_questions"]
    ) or "无"

    lines = []
    lines.append("# 文本 Family + Hidden Metric 重分析总览")
    lines.append("")
    lines.append(f"- 数据目录：`{BASE}`")
    lines.append(f"- 报告目录：`{REPORT_DIR}`")
    lines.append(f"- 题目数：`{global_stats['question_count']}`")
    lines.append(f"- answer 数：`{global_stats['answer_count']}`")
    lines.append(f"- 官方正确 / 官方错误：`{global_stats['official_correct_count']}` / `{global_stats['official_wrong_count']}`")
    lines.append(f"- 内容正确 / 内容错误：`{global_stats['content_correct_count']}` / `{global_stats['content_wrong_count']}`")
    lines.append(f"- 内容对 / 官方错：`{global_stats['format_mismatch_count']}`")
    lines.append("")
    lines.append("## 1. Todo")
    lines.append("")
    lines.append(md_table(["序号", "任务", "状态"], todo_rows))
    lines.append("")
    lines.append("## 2. 误判修正口径")
    lines.append("")
    lines.append("这次总览不再直接把原始 `correct` 字段当最终真值，而是把 `官方正确性` 和 `内容正确性` 拆开。")
    lines.append("- `官方正确`：保留原始 `question_record.json` 里的 `correct` 字段，便于追溯。")
    lines.append("- `内容正确`：修正答案抽取误判后重新判断，当前主要影响 `question_00001 / question_00003 / question_00005`。")
    lines.append("- `内容对 / 官方错`：数学内容正确，但被格式或抽取规则误杀；这类样本不能被当作真实错误。")
    lines.append(f"- 本次确认的格式型误判分布：{format_mismatch_text}。")
    lines.append("")
    lines.append("## 3. 指标口径")
    lines.append("")
    lines.append(
        "这次报告统一把文本、family、图和指标放在同一份 Markdown 里。每题页同时给两层口径："
    )
    lines.append("- `MeanPool 总表`：直接读取原始 `question_record.json -> hidden_state_metrics.mean_pool`。")
    lines.append("- `Step 表 / progress 图`：按回答里的 blank-line / newline 分段，对前缀 hidden states 逐步重算。")
    lines.append("- `对错分析`：统一以“内容正确性”为主，避免答案抽取误差把分析结论带偏。")
    lines.append("")
    lines.append(md_table(["指标", "英文", "本报告里的解释"], metric_rows))
    lines.append("")
    lines.append("## 4. 12 题总览")
    lines.append("")
    lines.append(
        md_table(
            [
                "题号",
                "题型",
                "family 数",
                "官方正确数",
                "内容正确数",
                "格式误判",
                "traj gap",
                "endpoint gap",
                "主 family",
                "最高 path family",
                "题目备注",
            ],
            question_rows,
        )
    )
    lines.append("")
    lines.append("## 5. 跨题总图")
    lines.append("")
    lines.append(f"![12 题 family gap 汇总图]({escape_md(gap_plot_rel)})")
    lines.append("")
    lines.append(f"![状态修正后的指标均值对比图]({escape_md(correct_wrong_plot_rel)})")
    lines.append("")
    lines.append("## 6. 状态修正后的整体均值")
    lines.append("")
    lines.append(
        md_table(
            ["指标", "官方对", "内容对", "内容对/官方错", "内容错", "内容错-内容对"],
            status_metric_rows,
        )
    )
    lines.append("")
    lines.append("## 7. 跨题规律与总结")
    lines.append("")
    lines.append(
        f"- family 分离最强的题，按 newline trajectory gap 看主要是：{top_traj_text}。这几题共同点是文本动作真的不同，例如分组方向、单位率/比例缩放、因子组织方式。"
    )
    lines.append(
        f"- 如果看终点 hidden 的 official endpoint gap，分离最强的是：{top_endpoint_text}。这说明有些题不仅过程不同，连终点 hidden 也能稳定分家。"
    )
    lines.append(
        f"- 抽取修正后，全体 96 条 rollout 里真正的内容正确从 50 条上修到 {global_stats['content_correct_count']} 条；"
        f"其中 {global_stats['format_mismatch_count']} 条原先被错误打成了“错”。"
    )
    lines.append(
        "- 单 family 题主要是："
        + "、".join(global_stats["single_family_questions"])
        + "。这类题不能靠 family gap 判断，而要看单条 answer 的 step 级 ER/entropy/anisotropy/path 是否在中途出现明显拐点。"
    )
    lines.append(
        "- 多 family 题主要是："
        + "、".join(global_stats["multi_family_questions"])
        + "。这些题更适合先讲 family，再展示该 family 的 step 级指标曲线和 family 均值表。"
    )
    lines.append(
        "- 修正后仍能看到：内容错误 rollout 往往更离群、path 更长、endpointcos 更高；但 `question_00001 / 00003 / 00005` 说明“被抽取器判错”并不等于“内容错误”。因此不能拿 raw exact-match 当分析真值。"
    )
    lines.append(
        "- 从全体 answer 的均值看，内容错误答案并不总是简单地“ER 更高”或“Anisotropy 更低”；因此不能拿单个阈值粗暴判错。更可靠的做法是题内 family 对比：先看同题 family 是否分叉，再看 family 内部谁的 path sum / endpointcos / anisotropy 更异常。"
    )
    lines.append(
        "- 这份报告的使用方式是：先从本页选题，再进对应题目页截图。题目页已经把原始轨迹图、A0-A7 总表、family 总表、step 曲线图和每条 rollout 的完整 step 表放在一起，不需要再手动回到别的目录找图或找数。"
    )
    lines.append("")
    return "\n".join(lines)


def build_readme() -> str:
    lines = []
    lines.append("# 报告入口")
    lines.append("")
    lines.append("- 总览页：[`00_overview.md`](00_overview.md)")
    lines.append("- Todo：[`TODO.md`](TODO.md)")
    lines.append("- 逐题页目录：[`questions/`](questions)")
    lines.append("- 图目录：[`plots/`](plots)")
    lines.append("- 可追溯 JSON：[`report_data/`](report_data)")
    lines.append("")
    return "\n".join(lines)


def build_todo_markdown() -> str:
    lines = []
    lines.append("# Todo")
    lines.append("")
    lines.append("- [x] 重新按文本语义定义 family，不按距离 family。")
    lines.append("- [x] 为 12 题分别生成独立 Markdown 报告页。")
    lines.append("- [x] 在每题页嵌入原始 trajectory 图。")
    lines.append("- [x] 生成 A0-A7 answer-level 指标总表。")
    lines.append("- [x] 生成 step-by-step 指标表：progress / ER / entropy / anisotropy / ID / cosdissum / endpointcos。")
    lines.append("- [x] 生成每题的 progress 曲线图并嵌入 Markdown。")
    lines.append("- [x] 输出 family 对比分析、跨题规律和总览页。")
    lines.append("- [x] 保存 report_data JSON，保证 family 和指标都可追溯。")
    lines.append("")
    return "\n".join(lines)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    qids = sorted(path.name for path in QUESTIONS_DIR.iterdir() if path.is_dir())
    question_payloads = []

    for qid in qids:
        payload = compute_question_payload(qid)
        metric_plot = save_metric_progress_grid(payload)
        official_plot = save_official_metric_bar_grid(payload)
        question_md = build_question_markdown(payload, metric_plot, official_plot)
        write_text(QUESTIONS_REPORT_DIR / f"{qid}.md", question_md)
        write_text(DATA_DIR / f"{qid}.json", json.dumps(serialize_payload(payload), ensure_ascii=False, indent=2))
        question_payloads.append(payload)

    global_stats = compute_global_stats(question_payloads)
    gap_plot = save_question_gap_plot(question_payloads)
    correct_wrong_plot = save_correct_vs_wrong_plot(global_stats)

    write_text(REPORT_DIR / "README.md", build_readme())
    write_text(REPORT_DIR / "TODO.md", build_todo_markdown())
    write_text(
        REPORT_DIR / "00_overview.md",
        build_overview_markdown(question_payloads, global_stats, gap_plot, correct_wrong_plot),
    )
    write_text(DATA_DIR / "global_summary.json", json.dumps(global_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
