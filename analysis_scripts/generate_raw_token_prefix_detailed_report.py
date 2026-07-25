from __future__ import annotations

import json
import math
import os
import shutil
import string
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from analysis_scripts.generate_semantic_ppt_report import (
    FAMILY_INFO,
    QUESTION_IDEA,
    QUESTION_SHORT_NOTES,
    SEMANTIC_LABELS,
    clean_reasoning_text,
    cosine_distance,
    gap_by_family,
    load_tensor,
    mean_or_zero,
    pick_progress_vec,
    split_reasoning_steps,
)
from gsm8k_analysis.analysis import (
    hidden_state_anisotropy,
    hidden_state_effective_rank,
    hidden_state_entropy,
    hidden_state_intrinsic_dimension,
)


BASE = REPO_ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260403_085837"
QUESTIONS_DIR = BASE / "questions"
PARENT_REPORT_DIR = BASE / "text_family_markdown_report_20260404"
REPORT_DIR = PARENT_REPORT_DIR / "raw_token_prefix_detailed_report_20260404"
QUESTIONS_REPORT_DIR = REPORT_DIR / "questions"
PLOTS_DIR = REPORT_DIR / "plots"
DATA_DIR = REPORT_DIR / "report_data"
LABEL_FIX_REPORT = BASE / "label_fix_report.json"

CHECKPOINT_PROGRESS = [i / 20.0 for i in range(21)]
SNAPSHOT_PROGRESS = [0.0, 0.25, 0.50, 0.75, 1.0]

METRIC_KEYS = [
    ("prefix_erank", "ER"),
    ("prefix_entropy", "Entropy"),
    ("prefix_anisotropy", "Anisotropy"),
    ("prefix_id", "ID"),
    ("prefix_cosdissum", "CosDistSum"),
    ("progress_endpointcos", "EndpointCos"),
]

ANSWER_METRICS = [
    ("raw_erank", "Raw ER"),
    ("raw_entropy", "Raw Entropy"),
    ("raw_anisotropy", "Raw Anisotropy"),
    ("raw_id", "Raw ID"),
    ("raw_path_sum", "Raw CosDistSum"),
    ("raw_endpointcos", "Raw EndpointCos"),
]

STATUS_LABELS = {
    "correct": "Correct",
    "wrong": "Wrong",
}

STATUS_STYLES = {
    "correct": {"linestyle": "-", "color": "#2E7D32"},
    "wrong": {"linestyle": "--", "color": "#C62828"},
}

GROUP_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
]

ROOT_FIX_NOTES = {
    "question_00001": "Root labels were fixed for tuple-style polar answers; `(3, π/2)` is now counted as correct.",
    "question_00003": "Root labels were fixed for base-eight formatting; `2516` is now counted as correct for `2516_8`.",
    "question_00005": "Root labels were fixed for grade formatting; `12th` / `12th grade` are now counted as correct for `12`.",
}

QUESTION_STATUS_NOTES = {
    "question_00000": "Key comparison: different correct solution styles versus the single wrong arithmetic-slip rollout.",
    "question_00001": "Almost all rollouts are correct; the useful signal is explanation detail, not answer polarity.",
    "question_00002": "All rollouts are wrong; the question is whether wrong paths stay similar or branch into distinct failure modes.",
    "question_00003": "After root-label repair, the main comparison is correct base-conversion variants versus wrong grouping variants.",
    "question_00004": "This question is mainly a detail-level comparison inside one stable correct method family.",
    "question_00005": "After root-label repair, the main comparison is concise percentage comparison versus more explicit count-based explanation.",
    "question_00006": "Most rollouts are correct, but they vary in whether they list factors directly or derive them via factorization structure.",
    "question_00007": "This question has both correct-style variation and wrong divisibility slips, so mid-progress branching matters.",
    "question_00008": "This is the clearest case for discussing productive exploration versus drift from unit or setup confusion.",
    "question_00009": "All rollouts are wrong, but the wrong answers are not one blob; several distinct wrong constructions appear.",
    "question_00010": "Correct rollouts are very stable; the single wrong rollout mainly deviates near the end of the derivation.",
    "question_00011": "Only one correct skeleton exists; the interesting signal is whether longer answers add structure or just length.",
}

EXTRA_METHOD_INFO = {
    "direct_formula_arithmetic_slip": {
        "name": "Direct formula with final arithmetic slip",
        "difference": "The rollout keeps the right combinatorial skeleton but drifts at the last arithmetic step.",
    },
    "treat_k0_and_k8_both_valid": {
        "name": "Quadratic route with domain slip",
        "difference": "The rollout reaches the discriminant-based skeleton but fails to remove the invalid logarithm case.",
    },
    "palindrome_scan_with_202_divisibility_slip": {
        "name": "Palindrome scan with divisibility slip",
        "difference": "The rollout follows the correct palindrome-enumeration skeleton but incorrectly accepts a non-integer division.",
    },
    "construct_multiples_then_backtrack": {
        "name": "Construct multiples then backtrack",
        "difference": "The rollout scans multiples of 3 first and then backtracks to a palindrome candidate instead of enumerating palindromes directly.",
    },
}

ANSWER_METHOD_OVERRIDES = {
    ("question_00000", 1): "direct_formula_arithmetic_slip",
    ("question_00002", 7): "treat_k0_and_k8_both_valid",
    ("question_00007", 2): "palindrome_scan_with_202_divisibility_slip",
    ("question_00007", 6): "construct_multiples_then_backtrack",
}


def ensure_dirs() -> None:
    for path in [REPORT_DIR, QUESTIONS_REPORT_DIR, PLOTS_DIR, DATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def fmt(x: float | int | str | None, digits: int = 3) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    return f"{float(x):.{digits}f}"


def escape_md(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def relpath(path: Path, start_file: Path) -> str:
    return os.path.relpath(str(path), str(start_file.parent))


def representative_text_preview(steps: list[str]) -> str:
    preview = " / ".join(step.replace("\n", " ") for step in steps[:2])
    if len(preview) <= 180:
        return preview
    return preview[:177] + "..."


def build_formula_step_count(steps: list[str]) -> int:
    return sum(
        1
        for step in steps
        if ("=" in step) or ("\\[" in step) or ("\\begin" in step) or ("\\frac" in step)
    )


def original_trajectory_plot_path(qid: str, dataset_index: int) -> Path:
    return BASE / "trajectory_plots" / f"{qid}_dataset_{dataset_index:05d}_question_shared_mean_pool_before_pca_traj_08.png"


def copy_original_trajectory_plot(qid: str, dataset_index: int) -> Path:
    src = original_trajectory_plot_path(qid, dataset_index)
    dst = PLOTS_DIR / f"{qid}_original_trajectory.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def merged_method_info() -> dict[str, dict[str, str]]:
    info = {}
    info.update(FAMILY_INFO)
    info.update(EXTRA_METHOD_INFO)
    return info


def method_code_for_answer(qid: str, answer_index: int) -> str:
    return ANSWER_METHOD_OVERRIDES.get((qid, answer_index), SEMANTIC_LABELS[qid][answer_index])


def progress_to_index(length: int, frac: float) -> int:
    if length <= 1:
        return 0
    frac = min(1.0, max(0.0, float(frac)))
    return int(round(frac * float(length - 1)))


def cumulative_cosine_path(seq: torch.Tensor) -> torch.Tensor:
    seq = seq.detach().to(torch.float32)
    if seq.ndim != 2 or seq.size(0) == 0:
        return torch.zeros(0, dtype=torch.float32)
    if seq.size(0) == 1:
        return torch.zeros(1, dtype=torch.float32)
    distances = 1.0 - F.cosine_similarity(seq[1:], seq[:-1], dim=-1)
    return torch.cat([torch.zeros(1, dtype=torch.float32), distances.to(torch.float32).cumsum(dim=0)], dim=0)


def compute_pairwise_raw_progress_matrices(answers: list[dict]) -> tuple[list[list[float]], list[list[float]]]:
    n = len(answers)
    traj_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    endpoint_matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        seq_i = answers[i]["raw_seq"]
        for j in range(n):
            if i == j:
                continue
            seq_j = answers[j]["raw_seq"]
            dvals = []
            for frac in CHECKPOINT_PROGRESS:
                dvals.append(cosine_distance(pick_progress_vec(seq_i, frac), pick_progress_vec(seq_j, frac)))
            traj_matrix[i][j] = mean_or_zero(dvals)
            endpoint_matrix[i][j] = cosine_distance(seq_i[-1].float(), seq_j[-1].float())
    return traj_matrix, endpoint_matrix


def compute_answer_checkpoint_metrics(
    seq: torch.Tensor,
    peer_seqs: list[torch.Tensor],
) -> list[dict[str, float | int]]:
    seq = seq.detach().to(torch.float32)
    if seq.ndim != 2 or seq.size(0) == 0:
        return []

    path_cumsum = cumulative_cosine_path(seq)
    rows: list[dict[str, float | int]] = []
    for checkpoint, frac in enumerate(CHECKPOINT_PROGRESS, start=1):
        token_idx = progress_to_index(int(seq.size(0)), frac)
        prefix = seq[: token_idx + 1]

        other_distances = []
        for other_seq in peer_seqs:
            other_distances.append(cosine_distance(seq[token_idx].float(), pick_progress_vec(other_seq, frac)))

        rows.append(
            {
                "checkpoint": checkpoint,
                "progress": frac,
                "token_end": token_idx + 1,
                "prefix_entropy": hidden_state_entropy(prefix),
                "prefix_erank": hidden_state_effective_rank(prefix),
                "prefix_anisotropy": hidden_state_anisotropy(prefix),
                "prefix_id": hidden_state_intrinsic_dimension(prefix),
                "prefix_cosdissum": float(path_cumsum[token_idx].item()),
                "progress_endpointcos": mean_or_zero(other_distances),
            }
        )
    return rows


def sample_metric_at_progress(rows: list[dict], metric_key: str, frac: float) -> float:
    if not rows:
        return 0.0
    if len(rows) == 1:
        return float(rows[0][metric_key])

    progresses = [float(row["progress"]) for row in rows]
    values = [float(row[metric_key]) for row in rows]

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
            weight = (frac - p0) / (p1 - p0)
            return (1.0 - weight) * v0 + weight * v1
    return values[-1]


def status_gap_from_matrix(matrix: list[list[float]], labels: list[str]) -> tuple[float, float, float]:
    within = []
    between = []
    for i, j in combinations(range(len(labels)), 2):
        if labels[i] == labels[j]:
            within.append(matrix[i][j])
        else:
            between.append(matrix[i][j])
    within_mean = mean_or_zero(within)
    between_mean = mean_or_zero(between)
    gap = between_mean - within_mean if within and between else 0.0
    return within_mean, between_mean, gap


def detail_split_groups(answers: list[dict]) -> dict[int, str]:
    if not answers:
        return {}
    if len(answers) == 1:
        return {answers[0]["answer_index"]: "single"}

    ordered = sorted(
        answers,
        key=lambda item: (
            item["response_tokens"],
            len(item["steps"]),
            item["formula_step_count"],
            item["answer_index"],
        ),
    )
    mid = len(ordered) // 2
    left = ordered[:mid]
    right = ordered[mid:]
    split = {}
    for answer in left:
        split[answer["answer_index"]] = "concise_half"
    for answer in right:
        split[answer["answer_index"]] = "detailed_half"
    return split


def compute_progress_snapshot_rows(answers: list[dict]) -> list[dict[str, float]]:
    rows = []
    if not answers:
        return rows
    for frac in SNAPSHOT_PROGRESS:
        row = {"progress": frac}
        for metric_key, _ in METRIC_KEYS:
            row[metric_key] = mean_or_zero(
                [sample_metric_at_progress(answer["checkpoint_rows"], metric_key, frac) for answer in answers]
            )
        rows.append(row)
    return rows


def group_code_map(method_codes: list[str]) -> dict[str, str]:
    counts: dict[str, int] = defaultdict(int)
    first_index: dict[str, int] = {}
    for idx, method_code in enumerate(method_codes):
        counts[method_code] += 1
        if method_code not in first_index:
            first_index[method_code] = idx
    ordered = sorted(counts, key=lambda code: (-counts[code], first_index[code], code))
    return {code: f"Group {string.ascii_uppercase[idx]}" for idx, code in enumerate(ordered)}


def summarize_group(
    group_code: str,
    group_name: str,
    group_rule: str,
    group_type: str,
    answers: list[dict],
) -> dict:
    preview_answer = max(answers, key=lambda item: item["response_tokens"])
    return {
        "group_code": group_code,
        "group_name": group_name,
        "group_rule": group_rule,
        "group_type": group_type,
        "members": [answer["answer_index"] for answer in answers],
        "answer_count": len(answers),
        "correct_count": sum(1 for answer in answers if answer["correct"]),
        "wrong_count": sum(1 for answer in answers if not answer["correct"]),
        "mean_response_tokens": mean_or_zero([float(answer["response_tokens"]) for answer in answers]),
        "mean_text_steps": mean_or_zero([float(len(answer["steps"])) for answer in answers]),
        "mean_formula_steps": mean_or_zero([float(answer["formula_step_count"]) for answer in answers]),
        "mean_raw_erank": mean_or_zero([float(answer["raw_erank"]) for answer in answers]),
        "mean_raw_entropy": mean_or_zero([float(answer["raw_entropy"]) for answer in answers]),
        "mean_raw_anisotropy": mean_or_zero([float(answer["raw_anisotropy"]) for answer in answers]),
        "mean_raw_id": mean_or_zero([float(answer["raw_id"]) for answer in answers]),
        "mean_raw_path_sum": mean_or_zero([float(answer["raw_path_sum"]) for answer in answers]),
        "mean_raw_endpointcos": mean_or_zero([float(answer["raw_endpointcos"]) for answer in answers]),
        "progress_rows": compute_progress_snapshot_rows(answers),
        "preview": representative_text_preview(preview_answer["steps"]),
    }


def build_method_summaries(answers: list[dict], code_map: dict[str, str]) -> list[dict]:
    groups = defaultdict(list)
    for answer in answers:
        groups[answer["method_code"]].append(answer)

    summaries = []
    info_map = merged_method_info()
    for method_code, subset in groups.items():
        info = info_map[method_code]
        summary = summarize_group(
            group_code=code_map[method_code],
            group_name=info["name"],
            group_rule=info["difference"],
            group_type="method",
            answers=subset,
        )
        summary["method_code"] = method_code
        summaries.append(summary)
    return sorted(summaries, key=lambda item: (item["group_code"], item["group_name"]))


def build_detail_summaries(answers: list[dict], detail_map: dict[int, str]) -> list[dict]:
    label_to_name = {
        "single": "Single",
        "concise_half": "Concise Half",
        "detailed_half": "Detailed Half",
    }
    groups = defaultdict(list)
    for answer in answers:
        groups[detail_map[answer["answer_index"]]].append(answer)

    summaries = []
    for detail_code, subset in groups.items():
        summary = summarize_group(
            group_code=label_to_name[detail_code],
            group_name=label_to_name[detail_code],
            group_rule="Split only by answer length and text-step granularity inside the same correctness bucket.",
            group_type="detail",
            answers=subset,
        )
        summary["detail_code"] = detail_code
        summaries.append(summary)

    order = {"single": 0, "concise_half": 1, "detailed_half": 2}
    return sorted(summaries, key=lambda item: order[item["detail_code"]])


def compute_question_payload(qid: str) -> dict:
    record_path = QUESTIONS_DIR / qid / "question_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    answers = []

    for answer in sorted(record["answers"], key=lambda item: int(item["answer_index"])):
        answer_index = int(answer["answer_index"])
        method_code = method_code_for_answer(qid, answer_index)
        method_info = merged_method_info()[method_code]
        text = clean_reasoning_text(answer["trimmed_response_text"])
        steps = split_reasoning_steps(text)
        raw_seq = load_tensor(answer["hidden_state_artifacts"]["response_hidden_state_file"]).to(torch.float32)
        formula_step_count = build_formula_step_count(steps)
        correct = bool(answer["correct"])
        status_key = "correct" if correct else "wrong"

        answers.append(
            {
                "answer_index": answer_index,
                "method_code": method_code,
                "method_name": method_info["name"],
                "method_difference": method_info["difference"],
                "predicted_answer": str(answer["predicted_answer"]),
                "reference_answer": str(answer["reference_answer"]),
                "correct": correct,
                "status_key": status_key,
                "status_label": STATUS_LABELS[status_key],
                "response_text": text,
                "steps": steps,
                "response_tokens": int(answer["sequence_lengths"]["response_tokens"]),
                "formula_step_count": formula_step_count,
                "raw_seq": raw_seq,
                "raw_erank": float(answer["hidden_state_metrics"]["raw"]["effective_rank"]),
                "raw_entropy": float(answer["hidden_state_metrics"]["raw"]["entropy"]),
                "raw_anisotropy": float(answer["hidden_state_metrics"]["raw"]["anisotropy"]),
                "raw_id": float(answer["hidden_state_metrics"]["raw"]["intrinsic_dimension"]),
                "raw_point_count": int(answer["hidden_state_metrics"]["raw"]["point_count"]),
            }
        )

    traj_matrix, raw_endpoint_matrix = compute_pairwise_raw_progress_matrices(answers)

    for idx, answer in enumerate(answers):
        peer_seqs = [other["raw_seq"] for j, other in enumerate(answers) if j != idx]
        checkpoint_rows = compute_answer_checkpoint_metrics(answer["raw_seq"], peer_seqs)
        answer["checkpoint_rows"] = checkpoint_rows
        answer["raw_path_sum"] = float(checkpoint_rows[-1]["prefix_cosdissum"]) if checkpoint_rows else 0.0
        answer["raw_endpointcos"] = float(checkpoint_rows[-1]["progress_endpointcos"]) if checkpoint_rows else 0.0
        answer["prefix_erank_range"] = (
            max(float(row["prefix_erank"]) for row in checkpoint_rows) - min(float(row["prefix_erank"]) for row in checkpoint_rows)
            if checkpoint_rows
            else 0.0
        )
        answer["prefix_entropy_range"] = (
            max(float(row["prefix_entropy"]) for row in checkpoint_rows) - min(float(row["prefix_entropy"]) for row in checkpoint_rows)
            if checkpoint_rows
            else 0.0
        )
        answer["prefix_anisotropy_range"] = (
            max(float(row["prefix_anisotropy"]) for row in checkpoint_rows)
            - min(float(row["prefix_anisotropy"]) for row in checkpoint_rows)
            if checkpoint_rows
            else 0.0
        )
        answer["prefix_id_range"] = (
            max(float(row["prefix_id"]) for row in checkpoint_rows) - min(float(row["prefix_id"]) for row in checkpoint_rows)
            if checkpoint_rows
            else 0.0
        )

    correct_answers = [answer for answer in answers if answer["correct"]]
    wrong_answers = [answer for answer in answers if not answer["correct"]]

    global_group_codes = group_code_map([answer["method_code"] for answer in answers])
    for answer in answers:
        answer["method_group_code"] = global_group_codes[answer["method_code"]]

    detail_map = {}
    detail_map.update(detail_split_groups(correct_answers))
    detail_map.update(detail_split_groups(wrong_answers))
    for answer in answers:
        answer["detail_bucket"] = detail_map[answer["answer_index"]]

    status_labels = [answer["status_key"] for answer in answers]
    status_traj_within, status_traj_between, status_traj_gap = status_gap_from_matrix(traj_matrix, status_labels)
    status_endpoint_within, status_endpoint_between, status_endpoint_gap = status_gap_from_matrix(
        raw_endpoint_matrix,
        status_labels,
    )

    method_gap_correct = {"within": 0.0, "between": 0.0, "gap": 0.0}
    if len(correct_answers) >= 2:
        idxs = [idx for idx, answer in enumerate(answers) if answer["correct"]]
        labels = [answers[idx]["method_code"] for idx in idxs]
        sub_matrix = [[traj_matrix[i][j] for j in idxs] for i in idxs]
        within, between, gap = gap_by_family(sub_matrix, labels)
        method_gap_correct = {"within": within, "between": between, "gap": gap}

    method_gap_wrong = {"within": 0.0, "between": 0.0, "gap": 0.0}
    if len(wrong_answers) >= 2:
        idxs = [idx for idx, answer in enumerate(answers) if not answer["correct"]]
        labels = [answers[idx]["method_code"] for idx in idxs]
        sub_matrix = [[traj_matrix[i][j] for j in idxs] for i in idxs]
        within, between, gap = gap_by_family(sub_matrix, labels)
        method_gap_wrong = {"within": within, "between": between, "gap": gap}

    status_summaries = {}
    for status_name, subset in [("correct", correct_answers), ("wrong", wrong_answers)]:
        status_summaries[status_name] = {
            "answer_count": len(subset),
            "mean_response_tokens": mean_or_zero([float(answer["response_tokens"]) for answer in subset]),
            "mean_text_steps": mean_or_zero([float(len(answer["steps"])) for answer in subset]),
            "mean_formula_steps": mean_or_zero([float(answer["formula_step_count"]) for answer in subset]),
            "mean_raw_erank": mean_or_zero([float(answer["raw_erank"]) for answer in subset]),
            "mean_raw_entropy": mean_or_zero([float(answer["raw_entropy"]) for answer in subset]),
            "mean_raw_anisotropy": mean_or_zero([float(answer["raw_anisotropy"]) for answer in subset]),
            "mean_raw_id": mean_or_zero([float(answer["raw_id"]) for answer in subset]),
            "mean_raw_path_sum": mean_or_zero([float(answer["raw_path_sum"]) for answer in subset]),
            "mean_raw_endpointcos": mean_or_zero([float(answer["raw_endpointcos"]) for answer in subset]),
            "method_summaries": build_method_summaries(subset, global_group_codes),
            "detail_summaries": build_detail_summaries(subset, detail_map),
        }

    original_plot = copy_original_trajectory_plot(qid, int(record["dataset_index"]))
    return {
        "qid": qid,
        "question_index": int(record["question_index"]),
        "dataset_index": int(record["dataset_index"]),
        "question": record["question"],
        "question_idea": QUESTION_IDEA[qid],
        "reference_answer": str(record["reference_answer"]),
        "correct_count": sum(1 for answer in answers if answer["correct"]),
        "wrong_count": sum(1 for answer in answers if not answer["correct"]),
        "answers": answers,
        "traj_matrix": traj_matrix,
        "raw_endpoint_matrix": raw_endpoint_matrix,
        "status_traj_within": status_traj_within,
        "status_traj_between": status_traj_between,
        "status_traj_gap": status_traj_gap,
        "status_endpoint_within": status_endpoint_within,
        "status_endpoint_between": status_endpoint_between,
        "status_endpoint_gap": status_endpoint_gap,
        "method_gap_correct": method_gap_correct,
        "method_gap_wrong": method_gap_wrong,
        "status_summaries": status_summaries,
        "global_group_codes": global_group_codes,
        "original_trajectory_plot": original_plot,
        "question_note": QUESTION_SHORT_NOTES[qid],
        "status_note": QUESTION_STATUS_NOTES[qid],
        "root_fix_note": ROOT_FIX_NOTES.get(qid),
    }


def unique_group_color_map(payload: dict) -> dict[str, str]:
    unique = []
    for answer in payload["answers"]:
        if answer["method_group_code"] not in unique:
            unique.append(answer["method_group_code"])
    return {group_code: GROUP_COLORS[idx % len(GROUP_COLORS)] for idx, group_code in enumerate(unique)}


def save_answer_progress_grid(payload: dict) -> Path:
    color_map = unique_group_color_map(payload)
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)

    for ax, (metric_key, title) in zip(axes.flat, METRIC_KEYS):
        for answer in payload["answers"]:
            xs = [float(row["progress"]) for row in answer["checkpoint_rows"]]
            ys = [float(row[metric_key]) for row in answer["checkpoint_rows"]]
            style = STATUS_STYLES[answer["status_key"]]
            label = f"A{answer['answer_index']} | {answer['status_label']} | {answer['method_group_code']}"
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=1.8,
                markersize=3,
                color=color_map[answer["method_group_code"]],
                linestyle=style["linestyle"],
                label=label,
            )
        ax.set_title(f"{payload['qid']} Raw {title} by Progress")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_answer_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_group_mean_progress_grid(payload: dict) -> Path:
    color_map = unique_group_color_map(payload)
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)

    lines = []
    for status_name in ["correct", "wrong"]:
        for summary in payload["status_summaries"][status_name]["method_summaries"]:
            lines.append(
                {
                    "label": f"{STATUS_LABELS[status_name]} | {summary['group_code']}",
                    "group_code": summary["group_code"],
                    "status_key": status_name,
                    "progress_rows": summary["progress_rows"],
                }
            )

    for ax, (metric_key, title) in zip(axes.flat, METRIC_KEYS):
        for line in lines:
            xs = [float(row["progress"]) for row in line["progress_rows"]]
            ys = [float(row[metric_key]) for row in line["progress_rows"]]
            style = STATUS_STYLES[line["status_key"]]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.2,
                markersize=4,
                color=color_map[line["group_code"]],
                linestyle=style["linestyle"],
                label=line["label"],
            )
        ax.set_title(f"{payload['qid']} Group Mean Raw {title}")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_group_mean_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_answer_metric_bar_grid(payload: dict) -> Path:
    labels = [f"A{answer['answer_index']}\n{answer['method_group_code'].replace('Group ', 'G')}" for answer in payload["answers"]]
    xs = np.arange(len(labels))
    colors = [STATUS_STYLES[answer["status_key"]]["color"] for answer in payload["answers"]]
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)

    for ax, (metric_key, title) in zip(axes.flat, ANSWER_METRICS):
        ys = [float(answer[metric_key]) for answer in payload["answers"]]
        ax.bar(xs, ys, color=colors)
        ax.set_xticks(xs, labels)
        ax.set_title(f"{payload['qid']} {title}")
        ax.grid(axis="y", alpha=0.25)
        for idx, value in enumerate(ys):
            ax.text(idx, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS_STYLES[key]["color"]) for key in ["correct", "wrong"]]
    legend_labels = [STATUS_LABELS[key] for key in ["correct", "wrong"]]
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_answer_metric_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def detail_delta_text(detail_summaries: list[dict]) -> str | None:
    concise = next((item for item in detail_summaries if item.get("detail_code") == "concise_half"), None)
    detailed = next((item for item in detail_summaries if item.get("detail_code") == "detailed_half"), None)
    if concise is None or detailed is None:
        return None
    return (
        f"Detailed Half exceeds Concise Half by "
        f"{fmt(detailed['mean_response_tokens'] - concise['mean_response_tokens'])} tokens and "
        f"{fmt(detailed['mean_text_steps'] - concise['mean_text_steps'])} text steps; "
        f"Raw ER delta={fmt(detailed['mean_raw_erank'] - concise['mean_raw_erank'])}, "
        f"Raw Entropy delta={fmt(detailed['mean_raw_entropy'] - concise['mean_raw_entropy'])}, "
        f"Raw Anisotropy delta={fmt(detailed['mean_raw_anisotropy'] - concise['mean_raw_anisotropy'])}, "
        f"Raw CosDistSum delta={fmt(detailed['mean_raw_path_sum'] - concise['mean_raw_path_sum'])}, "
        f"Raw EndpointCos delta={fmt(detailed['mean_raw_endpointcos'] - concise['mean_raw_endpointcos'])}."
    )


def status_analysis_bullets(payload: dict, status_name: str) -> list[str]:
    summary = payload["status_summaries"][status_name]
    label_zh = "正确组" if status_name == "correct" else "错误组"
    bullets = []

    if summary["answer_count"] == 0:
        bullets.append(f"{label_zh}为空。")
        return bullets

    method_text = "；".join(
        f"{item['group_code']}={item['group_name']} ({', '.join(f'A{x}' for x in item['members'])})"
        for item in summary["method_summaries"]
    )
    bullets.append(f"{label_zh}共有 {summary['answer_count']} 条 rollout，分组为：{method_text}。")

    highest_path = max(summary["method_summaries"], key=lambda item: item["mean_raw_path_sum"])
    highest_endpoint = max(summary["method_summaries"], key=lambda item: item["mean_raw_endpointcos"])
    lowest_aniso = min(summary["method_summaries"], key=lambda item: item["mean_raw_anisotropy"])
    bullets.append(
        f"{label_zh}里 raw path 最大的是 {highest_path['group_code']} "
        f"(mean path={fmt(highest_path['mean_raw_path_sum'])})；"
        f"终点最离群的是 {highest_endpoint['group_code']} "
        f"(mean endpointcos={fmt(highest_endpoint['mean_raw_endpointcos'])})；"
        f"anisotropy 最低的是 {lowest_aniso['group_code']} "
        f"(mean anisotropy={fmt(lowest_aniso['mean_raw_anisotropy'])})。"
    )

    if len(summary["method_summaries"]) > 1:
        gap_value = payload["method_gap_correct"]["gap"] if status_name == "correct" else payload["method_gap_wrong"]["gap"]
        bullets.append(
            f"{label_zh}内部的方法 raw trajectory gap={fmt(gap_value, 4)}，说明这组内部存在真正的语义分叉，而不只是答案长短差。"
        )

    detail_text = detail_delta_text(summary["detail_summaries"])
    if detail_text is not None:
        bullets.append(f"{label_zh}的 detailed vs concise 对比：{detail_text}")

    return bullets


def exploration_bullets(payload: dict) -> list[str]:
    correct_summary = payload["status_summaries"]["correct"]
    wrong_summary = payload["status_summaries"]["wrong"]
    bullets = []

    if correct_summary["answer_count"] > 0 and len(correct_summary["method_summaries"]) > 1:
        bullets.append(
            "这题存在 productive exploration：正确组内部不止一种文本方法，而且正确方法间 raw trajectory gap 为 "
            f"{fmt(payload['method_gap_correct']['gap'], 4)}。"
        )
    elif correct_summary["answer_count"] > 0:
        bullets.append("这题的有效探索主要不是换方法，而是同一方法内部把解释展开得更细。")
    else:
        bullets.append("这题没有正确 rollout，因此这里讨论的探索主要是错误内部的分叉和漂移。")

    if wrong_summary["answer_count"] > 0:
        bullets.append(
            f"正确/错误的 raw trajectory gap={fmt(payload['status_traj_gap'], 4)}，"
            f"raw endpoint gap={fmt(payload['status_endpoint_gap'], 4)}。"
            "gap 越大，越说明错误不是末步失手，而是中途已经脱离正确流形。"
        )
        highest_wrong_path = max(wrong_summary["method_summaries"], key=lambda item: item["mean_raw_path_sum"])
        bullets.append(
            f"错误组里最像漂移式探索的是 {highest_wrong_path['group_code']}，"
            f"其 mean raw path={fmt(highest_wrong_path['mean_raw_path_sum'])}。"
        )

    bullets.append("在这份口径下，ER / Entropy / Anisotropy / ID 直接基于 raw token hidden states 计算，不按 newline 分段。")
    bullets.append("Raw CosDistSum 对 token 长度更敏感，因此比较时要优先看同题同组内部，再结合 EndpointCos 和方法分组来判断。")
    return bullets


def group_summary_table_rows(group_summaries: list[dict]) -> list[list[str]]:
    rows = []
    for item in group_summaries:
        rows.append(
            [
                escape_md(item["group_code"]),
                escape_md(item["group_name"]),
                escape_md(", ".join(f"A{x}" for x in item["members"])),
                escape_md(item["group_rule"]),
                fmt(item["mean_response_tokens"]),
                fmt(item["mean_text_steps"]),
                fmt(item["mean_formula_steps"]),
                fmt(item["mean_raw_erank"]),
                fmt(item["mean_raw_entropy"]),
                fmt(item["mean_raw_anisotropy"]),
                fmt(item["mean_raw_id"]),
                fmt(item["mean_raw_path_sum"]),
                fmt(item["mean_raw_endpointcos"]),
                escape_md(item["preview"]),
            ]
        )
    return rows


def progress_snapshot_table_rows(group_summaries: list[dict]) -> list[list[str]]:
    rows = []
    for item in group_summaries:
        for row in item["progress_rows"]:
            rows.append(
                [
                    escape_md(item["group_code"]),
                    fmt(row["progress"], 2),
                    fmt(row["prefix_erank"]),
                    fmt(row["prefix_entropy"]),
                    fmt(row["prefix_anisotropy"]),
                    fmt(row["prefix_id"]),
                    fmt(row["prefix_cosdissum"]),
                    fmt(row["progress_endpointcos"]),
                ]
            )
    return rows


def build_question_markdown(
    payload: dict,
    answer_progress_plot: Path,
    group_progress_plot: Path,
    answer_bar_plot: Path,
) -> str:
    page_path = QUESTIONS_REPORT_DIR / f"{payload['qid']}.md"
    original_plot_rel = relpath(payload["original_trajectory_plot"], page_path)
    answer_progress_rel = relpath(answer_progress_plot, page_path)
    group_progress_rel = relpath(group_progress_plot, page_path)
    answer_bar_rel = relpath(answer_bar_plot, page_path)

    answer_rows = []
    for answer in payload["answers"]:
        answer_rows.append(
            [
                f"A{answer['answer_index']}",
                escape_md(answer["predicted_answer"]),
                "T" if answer["correct"] else "F",
                escape_md(answer["status_label"]),
                escape_md(answer["method_group_code"]),
                escape_md(answer["method_name"]),
                str(answer["response_tokens"]),
                str(len(answer["steps"])),
                str(answer["formula_step_count"]),
                fmt(answer["raw_erank"]),
                fmt(answer["raw_entropy"]),
                fmt(answer["raw_anisotropy"]),
                fmt(answer["raw_id"]),
                fmt(answer["raw_path_sum"]),
                fmt(answer["raw_endpointcos"]),
            ]
        )

    lines = []
    lines.append(f"# {payload['qid']} {payload['question_idea']}")
    lines.append("")
    lines.append(f"- 返回总览：[`../00_overview.md`](../00_overview.md)")
    lines.append(f"- 题目：{payload['question']}")
    lines.append(f"- 标准答案：`{payload['reference_answer']}`")
    lines.append(f"- 正确数：`{payload['correct_count']}/8`")
    lines.append(f"- 错误数：`{payload['wrong_count']}/8`")
    lines.append("")
    lines.append("## 1. 分析口径")
    lines.append("")
    lines.append(f"- 题目备注：{payload['question_note']}")
    lines.append(f"- 本题关注点：{payload['status_note']}")
    if payload["root_fix_note"]:
        lines.append(f"- 根源修正说明：{payload['root_fix_note']}")
    lines.append("- 数值指标直接基于 `response_hidden_states` 的 raw token hidden trajectory 计算，不按 newline 分段。")
    lines.append("- `ER / Entropy / Anisotropy / ID` 都是 raw token-prefix 指标；progress 曲线按 21 个 shared progress checkpoint 抽样。")
    lines.append("- `CosDistSum / EndpointCos` 也按 raw trajectory 计算；不做 newline mean-pool。")
    lines.append("- 下面的 PCA 轨迹图使用现成的 `question_shared_mean_pool_before_pca` 图，只作为可视化参照，不参与数值计算。")
    lines.append(
        f"- 本题 correct-vs-wrong raw trajectory gap={fmt(payload['status_traj_gap'], 4)}；"
        f"raw endpoint gap={fmt(payload['status_endpoint_gap'], 4)}。"
    )
    lines.append("- 图中的 `Group A/B/C...` 是本题语义分组代码，按组内成员数从多到少编号；同一题内字母固定，不跨题共用。")
    lines.append("")
    lines.append("## 2. Group A/B/C 分组原则")
    lines.append("")
    all_groups = sorted(
        payload["status_summaries"]["correct"]["method_summaries"] + payload["status_summaries"]["wrong"]["method_summaries"],
        key=lambda item: item["group_code"],
    )
    dedup = []
    seen = set()
    for item in all_groups:
        if item["group_code"] in seen:
            continue
        seen.add(item["group_code"])
        dedup.append(item)
    lines.append(
        md_table(
            ["Group", "方法类型", "成员", "分组原则"],
            [
                [
                    escape_md(item["group_code"]),
                    escape_md(item["group_name"]),
                    escape_md(", ".join(f"A{x}" for x in item["members"])),
                    escape_md(item["group_rule"]),
                ]
                for item in dedup
            ],
        )
    )
    lines.append("")
    lines.append("## 3. 原始图和全部 rollout 总表")
    lines.append("")
    lines.append(f"![{payload['qid']} original trajectory]({escape_md(original_plot_rel)})")
    lines.append("")
    lines.append(f"![{payload['qid']} answer progress curves]({escape_md(answer_progress_rel)})")
    lines.append("")
    lines.append(f"![{payload['qid']} group mean progress curves]({escape_md(group_progress_rel)})")
    lines.append("")
    lines.append(f"![{payload['qid']} answer metric bars]({escape_md(answer_bar_rel)})")
    lines.append("")
    lines.append(
        md_table(
            [
                "A",
                "Pred",
                "Correct",
                "Status",
                "Group",
                "Method",
                "Tok",
                "TextStep",
                "公式步",
                "Raw ER",
                "Raw Entropy",
                "Raw Anisotropy",
                "Raw ID",
                "Raw CosDistSum",
                "Raw EndpointCos",
            ],
            answer_rows,
        )
    )
    lines.append("")

    for status_name, title in [("correct", "正确组"), ("wrong", "错误组")]:
        summary = payload["status_summaries"][status_name]
        lines.append(f"## 4.{1 if status_name == 'correct' else 2} {title}")
        lines.append("")
        for bullet in status_analysis_bullets(payload, status_name):
            lines.append(f"- {bullet}")
        lines.append("")
        if summary["answer_count"] == 0:
            continue

        lines.append(f"### {title} 方法组总表")
        lines.append("")
        lines.append(
            md_table(
                [
                    "Group",
                    "方法类型",
                    "成员",
                    "分组原则",
                    "Tok",
                    "TextStep",
                    "公式步",
                    "Raw ER",
                    "Raw Entropy",
                    "Raw Anisotropy",
                    "Raw ID",
                    "Raw CosDistSum",
                    "Raw EndpointCos",
                    "代表片段",
                ],
                group_summary_table_rows(summary["method_summaries"]),
            )
        )
        lines.append("")

        lines.append(f"### {title} 方法组 progress 快照")
        lines.append("")
        lines.append(
            md_table(
                ["Group", "progress", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "EndpointCos"],
                progress_snapshot_table_rows(summary["method_summaries"]),
            )
        )
        lines.append("")

        if summary["detail_summaries"]:
            lines.append(f"### {title} Detailed vs Concise")
            lines.append("")
            lines.append(
                md_table(
                    [
                        "Detail Group",
                        "成员",
                        "分组原则",
                        "Tok",
                        "TextStep",
                        "公式步",
                        "Raw ER",
                        "Raw Entropy",
                        "Raw Anisotropy",
                        "Raw ID",
                        "Raw CosDistSum",
                        "Raw EndpointCos",
                        "代表片段",
                    ],
                    group_summary_table_rows(summary["detail_summaries"]),
                )
            )
            lines.append("")
            lines.append(f"### {title} Detailed vs Concise progress 快照")
            lines.append("")
            lines.append(
                md_table(
                    ["Detail Group", "progress", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "EndpointCos"],
                    progress_snapshot_table_rows(summary["detail_summaries"]),
                )
            )
            lines.append("")

    lines.append("## 5. A0-A7 Raw Token-Prefix 明细")
    lines.append("")
    for answer in payload["answers"]:
        lines.append(f"### A{answer['answer_index']}")
        lines.append("")
        lines.append(f"- Correct：`{answer['correct']}`")
        lines.append(f"- Status：`{answer['status_label']}`")
        lines.append(f"- Group：`{answer['method_group_code']}`")
        lines.append(f"- 方法类型：`{answer['method_name']}`")
        lines.append(f"- 分组原则：{answer['method_difference']}")
        lines.append(f"- Pred / Ref：`{answer['predicted_answer']}` / `{answer['reference_answer']}`")
        lines.append(
            f"- 文本 step 数：`{len(answer['steps'])}`；raw token 数：`{answer['response_tokens']}`；checkpoint 数：`{len(answer['checkpoint_rows'])}`"
        )
        lines.append(
            "- Answer-level Raw 指标："
            f"ER={fmt(answer['raw_erank'])}, "
            f"Entropy={fmt(answer['raw_entropy'])}, "
            f"Anisotropy={fmt(answer['raw_anisotropy'])}, "
            f"ID={fmt(answer['raw_id'])}, "
            f"CosDistSum={fmt(answer['raw_path_sum'])}, "
            f"EndpointCos={fmt(answer['raw_endpointcos'])}"
        )
        lines.append("- 文本步骤只用于阅读；下面的表不按这些步骤切段，而是按 shared progress checkpoint 直接看 raw token-prefix。")
        lines.append("")
        lines.append("文本步骤：")
        for idx, step in enumerate(answer["steps"], start=1):
            lines.append(f"{idx}. {step}")
        lines.append("")
        checkpoint_rows = []
        for row in answer["checkpoint_rows"]:
            checkpoint_rows.append(
                [
                    str(row["checkpoint"]),
                    fmt(row["progress"]),
                    str(row["token_end"]),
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
                ["ckpt", "progress", "token_end", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "EndpointCos"],
                checkpoint_rows,
            )
        )
        lines.append("")

    lines.append("## 6. 本题规律、探索、结论")
    lines.append("")
    for bullet in exploration_bullets(payload):
        lines.append(f"- {bullet}")
    lines.append("")
    return "\n".join(lines)


def serialize_payload(payload: dict) -> dict:
    answers = []
    for answer in payload["answers"]:
        answers.append(
            {
                "answer_index": answer["answer_index"],
                "predicted_answer": answer["predicted_answer"],
                "correct": answer["correct"],
                "status_key": answer["status_key"],
                "status_label": answer["status_label"],
                "method_code": answer["method_code"],
                "method_name": answer["method_name"],
                "method_group_code": answer["method_group_code"],
                "method_difference": answer["method_difference"],
                "response_tokens": answer["response_tokens"],
                "text_step_count": len(answer["steps"]),
                "formula_step_count": answer["formula_step_count"],
                "raw_erank": answer["raw_erank"],
                "raw_entropy": answer["raw_entropy"],
                "raw_anisotropy": answer["raw_anisotropy"],
                "raw_id": answer["raw_id"],
                "raw_path_sum": answer["raw_path_sum"],
                "raw_endpointcos": answer["raw_endpointcos"],
                "prefix_erank_range": answer["prefix_erank_range"],
                "prefix_entropy_range": answer["prefix_entropy_range"],
                "prefix_anisotropy_range": answer["prefix_anisotropy_range"],
                "prefix_id_range": answer["prefix_id_range"],
                "steps": answer["steps"],
                "checkpoint_rows": answer["checkpoint_rows"],
            }
        )

    return {
        "qid": payload["qid"],
        "question_index": payload["question_index"],
        "dataset_index": payload["dataset_index"],
        "question": payload["question"],
        "question_idea": payload["question_idea"],
        "reference_answer": payload["reference_answer"],
        "correct_count": payload["correct_count"],
        "wrong_count": payload["wrong_count"],
        "checkpoint_progress_grid": CHECKPOINT_PROGRESS,
        "status_traj_gap": payload["status_traj_gap"],
        "status_endpoint_gap": payload["status_endpoint_gap"],
        "method_gap_correct": payload["method_gap_correct"],
        "method_gap_wrong": payload["method_gap_wrong"],
        "question_note": payload["question_note"],
        "status_note": payload["status_note"],
        "root_fix_note": payload["root_fix_note"],
        "status_summaries": payload["status_summaries"],
        "answers": answers,
    }


def question_summary_row(payload: dict) -> dict:
    return {
        "qid": payload["qid"],
        "topic": payload["question_idea"],
        "correct_count": payload["correct_count"],
        "wrong_count": payload["wrong_count"],
        "status_traj_gap": payload["status_traj_gap"],
        "status_endpoint_gap": payload["status_endpoint_gap"],
        "method_gap_correct": payload["method_gap_correct"]["gap"],
        "method_gap_wrong": payload["method_gap_wrong"]["gap"],
        "note": payload["status_note"],
        "root_fix_note": payload["root_fix_note"] or "",
    }


def save_global_count_plot(question_payloads: list[dict]) -> Path:
    labels = [payload["qid"] for payload in question_payloads]
    correct_counts = [payload["correct_count"] for payload in question_payloads]
    wrong_counts = [payload["wrong_count"] for payload in question_payloads]
    xs = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(xs, correct_counts, label="Correct", color="#2E7D32")
    ax.bar(xs, wrong_counts, bottom=correct_counts, label="Wrong", color="#C62828")
    ax.set_title("Per-Question Correct/Wrong Counts")
    ax.set_xticks(xs, labels, rotation=45, ha="right")
    ax.set_ylabel("count")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    out = PLOTS_DIR / "global_correct_wrong_counts.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_gap_plot(question_payloads: list[dict]) -> Path:
    labels = [payload["qid"] for payload in question_payloads]
    status_gap = [payload["status_traj_gap"] for payload in question_payloads]
    correct_method_gap = [payload["method_gap_correct"]["gap"] for payload in question_payloads]
    wrong_method_gap = [payload["method_gap_wrong"]["gap"] for payload in question_payloads]
    xs = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(xs - width, status_gap, width=width, label="Correct vs Wrong", color="#4C78A8")
    ax.bar(xs, correct_method_gap, width=width, label="Correct Group Gap", color="#54A24B")
    ax.bar(xs + width, wrong_method_gap, width=width, label="Wrong Group Gap", color="#E45756")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Per-Question Raw Trajectory Gaps")
    ax.set_xticks(xs, labels, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    out = PLOTS_DIR / "global_gap_summary.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def compute_global_stats(question_payloads: list[dict]) -> dict:
    all_answers = [answer for payload in question_payloads for answer in payload["answers"]]
    correct_answers = [answer for answer in all_answers if answer["correct"]]
    wrong_answers = [answer for answer in all_answers if not answer["correct"]]

    def mean_metric(answers: list[dict], key: str) -> float:
        return mean_or_zero([float(answer[key]) for answer in answers]) if answers else 0.0

    metric_rows = []
    for key, label in ANSWER_METRICS:
        metric_rows.append(
            {
                "metric_label": label,
                "correct": mean_metric(correct_answers, key),
                "wrong": mean_metric(wrong_answers, key),
                "delta_wrong_minus_correct": mean_metric(wrong_answers, key) - mean_metric(correct_answers, key),
            }
        )

    detail_rows = []
    for status_name in ["correct", "wrong"]:
        concise = []
        detailed = []
        for payload in question_payloads:
            for answer in payload["answers"]:
                if answer["status_key"] != status_name:
                    continue
                if answer["detail_bucket"] == "concise_half":
                    concise.append(answer)
                elif answer["detail_bucket"] == "detailed_half":
                    detailed.append(answer)
        detail_rows.append(
            {
                "status_name": status_name,
                "concise_count": len(concise),
                "detailed_count": len(detailed),
                "concise_er": mean_metric(concise, "raw_erank"),
                "detailed_er": mean_metric(detailed, "raw_erank"),
                "concise_entropy": mean_metric(concise, "raw_entropy"),
                "detailed_entropy": mean_metric(detailed, "raw_entropy"),
                "concise_anisotropy": mean_metric(concise, "raw_anisotropy"),
                "detailed_anisotropy": mean_metric(detailed, "raw_anisotropy"),
                "concise_id": mean_metric(concise, "raw_id"),
                "detailed_id": mean_metric(detailed, "raw_id"),
                "concise_path": mean_metric(concise, "raw_path_sum"),
                "detailed_path": mean_metric(detailed, "raw_path_sum"),
                "concise_endpointcos": mean_metric(concise, "raw_endpointcos"),
                "detailed_endpointcos": mean_metric(detailed, "raw_endpointcos"),
            }
        )

    question_rows = [question_summary_row(payload) for payload in question_payloads]
    return {
        "question_count": len(question_payloads),
        "answer_count": len(all_answers),
        "correct_count": len(correct_answers),
        "wrong_count": len(wrong_answers),
        "checkpoint_count": len(CHECKPOINT_PROGRESS),
        "metric_rows": metric_rows,
        "detail_rows": detail_rows,
        "question_rows": question_rows,
        "top_status_gap": sorted(question_rows, key=lambda row: row["status_traj_gap"], reverse=True)[:5],
        "top_correct_method_gap": sorted(question_rows, key=lambda row: row["method_gap_correct"], reverse=True)[:5],
        "top_wrong_method_gap": sorted(question_rows, key=lambda row: row["method_gap_wrong"], reverse=True)[:5],
        "root_fixed_questions": [row["qid"] for row in question_rows if row["root_fix_note"]],
    }


def load_label_fix_report() -> dict | None:
    if not LABEL_FIX_REPORT.exists():
        return None
    return json.loads(LABEL_FIX_REPORT.read_text(encoding="utf-8"))


def build_overview_markdown(
    question_payloads: list[dict],
    global_stats: dict,
    count_plot: Path,
    gap_plot: Path,
) -> str:
    overview_path = REPORT_DIR / "00_overview.md"
    count_plot_rel = relpath(count_plot, overview_path)
    gap_plot_rel = relpath(gap_plot, overview_path)
    fix_report = load_label_fix_report()

    todo_rows = [
        ["1", "保留修正后的根源标签，只看 corrected correct/wrong", "已完成"],
        ["2", "去掉 newline 分段，改用 raw token hidden trajectory", "已完成"],
        ["3", "progress 曲线改成 21 个 shared raw prefix checkpoint", "已完成"],
        ["4", "逐题保留 Group A/B/C、Correct/Wrong、A0-A7 详细明细", "已完成"],
        ["5", "PCA 图改用 shared mean_pool_before_pca 版本", "已完成"],
    ]

    question_rows = []
    for row in global_stats["question_rows"]:
        question_rows.append(
            [
                f"[{row['qid']}](questions/{row['qid']}.md)",
                escape_md(row["topic"]),
                str(row["correct_count"]),
                str(row["wrong_count"]),
                fmt(row["status_traj_gap"], 4),
                fmt(row["status_endpoint_gap"], 4),
                fmt(row["method_gap_correct"], 4),
                fmt(row["method_gap_wrong"], 4),
                escape_md(row["root_fix_note"] or "-"),
                escape_md(row["note"]),
            ]
        )

    metric_rows = []
    for row in global_stats["metric_rows"]:
        metric_rows.append(
            [
                row["metric_label"],
                fmt(row["correct"]),
                fmt(row["wrong"]),
                fmt(row["delta_wrong_minus_correct"]),
            ]
        )

    detail_rows = []
    for row in global_stats["detail_rows"]:
        detail_rows.append(
            [
                "Correct" if row["status_name"] == "correct" else "Wrong",
                str(row["concise_count"]),
                str(row["detailed_count"]),
                fmt(row["concise_er"]),
                fmt(row["detailed_er"]),
                fmt(row["concise_entropy"]),
                fmt(row["detailed_entropy"]),
                fmt(row["concise_anisotropy"]),
                fmt(row["detailed_anisotropy"]),
                fmt(row["concise_path"]),
                fmt(row["detailed_path"]),
                fmt(row["concise_endpointcos"]),
                fmt(row["detailed_endpointcos"]),
            ]
        )

    top_status_text = "；".join(f"{row['qid']}({fmt(row['status_traj_gap'],4)})" for row in global_stats["top_status_gap"])
    top_correct_method_text = "；".join(
        f"{row['qid']}({fmt(row['method_gap_correct'],4)})" for row in global_stats["top_correct_method_gap"]
    )
    top_wrong_method_text = "；".join(
        f"{row['qid']}({fmt(row['method_gap_wrong'],4)})" for row in global_stats["top_wrong_method_gap"]
    )

    lines = []
    lines.append("# Raw Token-Prefix 详细重分析总览")
    lines.append("")
    lines.append(f"- 数据目录：`{BASE}`")
    lines.append(f"- 报告目录：`{REPORT_DIR}`")
    lines.append(f"- 题目数：`{global_stats['question_count']}`")
    lines.append(f"- answer 数：`{global_stats['answer_count']}`")
    lines.append(f"- 正确数：`{global_stats['correct_count']}`")
    lines.append(f"- 错误数：`{global_stats['wrong_count']}`")
    lines.append(f"- shared checkpoint 数：`{global_stats['checkpoint_count']}`")
    if fix_report is not None:
        lines.append(f"- 根源修正样本数：`{fix_report['fixed_answer_count']}`")
        fixed_q_text = "；".join(
            f"{qid}({payload['fixed_answer_count']})"
            for qid, payload in sorted(fix_report["questions"].items())
            if payload["fixed_answer_count"] > 0
        )
        lines.append(f"- 已修正题目：`{fixed_q_text}`")
    lines.append("")
    lines.append("## 1. Todo")
    lines.append("")
    lines.append(md_table(["序号", "任务", "状态"], todo_rows))
    lines.append("")
    lines.append("## 2. 报告口径")
    lines.append("")
    lines.append("- 这份报告直接使用修正后的 `correct` 字段：对就是对，错就是错。")
    lines.append("- 数值指标直接使用 raw `response_hidden_states`；`ER / Entropy / Anisotropy / ID` 不做 newline 分段，不做 mean-pool。")
    lines.append("- progress 曲线和 A0-A7 明细使用 21 个 shared progress checkpoint，对 raw token-prefix 直接重算。")
    lines.append("- PCA 图只放 `question_shared_mean_pool_before_pca` 版本，作为可视化参照，不参与数值计算。")
    lines.append("- `Group A/B/C...` 是题内语义方法组代码，图里只显示代码，分组原则写在每题正文中。")
    lines.append("- 图的标题、坐标轴、图例全部使用 ASCII，避免中文乱码。")
    lines.append("")
    lines.append("## 3. 12 题总表")
    lines.append("")
    lines.append(
        md_table(
            [
                "题号",
                "题型",
                "正确",
                "错误",
                "raw correct-vs-wrong traj gap",
                "raw correct-vs-wrong endpoint gap",
                "正确组方法 gap",
                "错误组方法 gap",
                "根源修正",
                "题目备注",
            ],
            question_rows,
        )
    )
    lines.append("")
    lines.append("## 4. 跨题图")
    lines.append("")
    lines.append(f"![correct wrong counts]({escape_md(count_plot_rel)})")
    lines.append("")
    lines.append(f"![raw trajectory gap summary]({escape_md(gap_plot_rel)})")
    lines.append("")
    lines.append("## 5. 全局指标均值")
    lines.append("")
    lines.append(md_table(["指标", "Correct", "Wrong", "Wrong-Correct"], metric_rows))
    lines.append("")
    lines.append("## 6. 全局 detailed vs concise")
    lines.append("")
    lines.append(
        md_table(
            [
                "Bucket",
                "Concise n",
                "Detailed n",
                "Concise ER",
                "Detailed ER",
                "Concise Entropy",
                "Detailed Entropy",
                "Concise Anisotropy",
                "Detailed Anisotropy",
                "Concise CosDistSum",
                "Detailed CosDistSum",
                "Concise EndpointCos",
                "Detailed EndpointCos",
            ],
            detail_rows,
        )
    )
    lines.append("")
    lines.append("## 7. 跨题规律与探索结论")
    lines.append("")
    lines.append(
        f"- 根源修正主要集中在：`{'、'.join(global_stats['root_fixed_questions'])}`。修正后全局正确数稳定为 `{global_stats['correct_count']}`。"
    )
    lines.append(
        f"- raw correct-vs-wrong trajectory gap 最大的题主要是：{top_status_text}。这些题说明正确和错误在过程上早就分开。"
    )
    lines.append(
        f"- 正确组内部方法分叉最明显的题主要是：{top_correct_method_text}。这些题最适合作为 productive exploration 的证据。"
    )
    lines.append(
        f"- 错误组内部方法分叉最明显的题主要是：{top_wrong_method_text}。这些题说明错误不是单一路径崩掉，而是多种 drift 模式。"
    )
    lines.append("- 在 raw token 口径下，ER 和 Entropy 的绝对数值会显著高于旧版 newline 口径，这是正常现象，因为现在保留了更多 hidden states。")
    lines.append("- raw CosDistSum 对长度更敏感，所以它更适合题内、组内比较；跨题或跨长短答案比较时必须同时看 EndpointCos、方法分组和 correct/wrong 分离。")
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
    lines.append("- [x] 基于修正后的 `correct`，保留 corrected root labels。")
    lines.append("- [x] 去掉 newline 分段，改成 raw token hidden trajectory 分析。")
    lines.append("- [x] 为每题生成 Group A/B/C 分组原则、方法组总表、progress 快照表。")
    lines.append("- [x] 为每题保留 A0-A7 的完整 raw token-prefix checkpoint 指标表。")
    lines.append("- [x] 轨迹图改用 `shared_mean_pool_before_pca` 类型。")
    lines.append("- [x] 图标题和图例使用 ASCII，避免中文乱码。")
    lines.append("")
    return "\n".join(lines)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    qids = sorted(path.name for path in QUESTIONS_DIR.iterdir() if path.is_dir())
    payloads = []

    for qid in qids:
        payload = compute_question_payload(qid)
        answer_progress_plot = save_answer_progress_grid(payload)
        group_progress_plot = save_group_mean_progress_grid(payload)
        answer_bar_plot = save_answer_metric_bar_grid(payload)
        question_md = build_question_markdown(payload, answer_progress_plot, group_progress_plot, answer_bar_plot)
        write_text(QUESTIONS_REPORT_DIR / f"{qid}.md", question_md)
        write_text(DATA_DIR / f"{qid}.json", json.dumps(serialize_payload(payload), ensure_ascii=False, indent=2))
        payloads.append(payload)

    global_stats = compute_global_stats(payloads)
    count_plot = save_global_count_plot(payloads)
    gap_plot = save_global_gap_plot(payloads)

    write_text(REPORT_DIR / "00_overview.md", build_overview_markdown(payloads, global_stats, count_plot, gap_plot))
    write_text(REPORT_DIR / "README.md", build_readme())
    write_text(REPORT_DIR / "TODO.md", build_todo_markdown())
    write_text(DATA_DIR / "global_summary.json", json.dumps(global_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
