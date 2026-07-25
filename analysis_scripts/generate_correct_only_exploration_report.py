from __future__ import annotations

import json
import math
import os
import shutil
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis_scripts.generate_semantic_ppt_report import cosine_distance, pick_progress_vec
BASE = REPO_ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260403_085837"
QUESTIONS_DIR = BASE / "questions"
PARENT_REPORT_DIR = BASE / "text_family_markdown_report_20260404"
RAW_TOKEN_REPORT_DIR = PARENT_REPORT_DIR / "raw_token_prefix_detailed_report_20260404"
RAW_TOKEN_DATA_DIR = RAW_TOKEN_REPORT_DIR / "report_data"

REPORT_DIR = PARENT_REPORT_DIR / "correct_only_exploration_report_20260404"
QUESTIONS_REPORT_DIR = REPORT_DIR / "questions"
PLOTS_DIR = REPORT_DIR / "plots"
DATA_DIR = REPORT_DIR / "report_data"

CHECKPOINT_SNAPSHOT_INDEXES = [0, 5, 10, 15, 20]
CHECKPOINT_SNAPSHOT_PROGRESS = [0.0, 0.25, 0.50, 0.75, 1.0]
CHECKPOINT_PROGRESS = [i / 20.0 for i in range(21)]

STYLE_MIN_GROUP_SIZE = 4
STYLE_MIN_SCORE_RANGE = 1.2
STYLE_THRESHOLD = 0.8

STYLE_LABELS = {
    "concise": "Concise",
    "standard": "Standard",
    "detailed": "Detailed",
}

STYLE_LINESTYLES = {
    "Concise": "-.",
    "Standard": "-",
    "Detailed": "--",
}

STYLE_COLORS = {
    "Concise": "#54A24B",
    "Standard": "#4C78A8",
    "Detailed": "#E45756",
}

STYLE_ORDER = {
    "concise": 0,
    "standard": 1,
    "detailed": 2,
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

PROGRESS_METRICS = [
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
    ("er_per_token", "ER/token"),
    ("er_per_path", "ER/Path"),
]

RAW_DETAIL_DELTA_METRICS = [
    ("raw_erank", "Raw ER"),
    ("raw_entropy", "Raw Entropy"),
    ("raw_anisotropy", "Raw Anisotropy"),
    ("raw_id", "Raw ID"),
    ("raw_path_sum", "Raw CosDistSum"),
    ("raw_endpointcos", "Raw EndpointCos"),
]

NORMALIZED_DETAIL_DELTA_METRICS = [
    ("er_per_token", "ER/token"),
    ("path_per_token", "Path/token"),
    ("er_per_path", "ER/Path"),
    ("raw_entropy", "Raw Entropy"),
    ("raw_anisotropy", "Raw Anisotropy"),
    ("raw_id", "Raw ID"),
    ("raw_endpointcos", "Raw EndpointCos"),
]

METHOD_DELTA_METRICS = [
    ("mean_response_tokens", "Tok"),
    ("mean_raw_erank", "ER"),
    ("mean_raw_entropy", "Entropy"),
    ("mean_raw_anisotropy", "Anisotropy"),
    ("mean_raw_id", "ID"),
    ("mean_raw_path_sum", "CosDistSum"),
    ("mean_raw_endpointcos", "EndpointCos"),
    ("mean_er_per_token", "ER/token"),
    ("mean_path_per_token", "Path/token"),
    ("mean_er_per_path", "ER/Path"),
]

PAIR_METRICS = [
    ("traj_dist_mean", "TrajDist"),
    ("traj_dist_late", "LateTrajDist"),
    ("traj_dist_peak", "PeakTrajDist"),
    ("endpoint_dist", "EndpointDist"),
    ("delta_raw_erank", "dER"),
    ("delta_raw_entropy", "dEntropy"),
    ("delta_raw_anisotropy", "dAnisotropy"),
    ("delta_raw_id", "dID"),
    ("delta_raw_path_sum", "dPath"),
    ("delta_er_per_token", "dER/token"),
]

SCALAR_EVIDENCE_METRICS = [
    ("raw_erank", "Raw ER"),
    ("raw_path_sum", "Raw CosDistSum"),
    ("raw_entropy", "Raw Entropy"),
    ("raw_id", "Raw ID"),
    ("raw_anisotropy", "Raw Anisotropy"),
    ("raw_endpointcos", "Raw EndpointCos"),
    ("er_per_token", "ER/token"),
    ("er_per_path", "ER/Path"),
]

NOVELTY_EVIDENCE_METRICS = [
    ("nn_traj_novelty", "NN Traj Novelty"),
    ("mean_traj_novelty", "Mean Traj Novelty"),
    ("mean_endpoint_novelty", "Mean Endpoint Novelty"),
]


def ensure_dirs() -> None:
    for path in [QUESTIONS_REPORT_DIR, PLOTS_DIR, DATA_DIR]:
        if path.exists():
            shutil.rmtree(path)
    for path in [REPORT_DIR, QUESTIONS_REPORT_DIR, PLOTS_DIR, DATA_DIR]:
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


def escape_md(text: str | int | float) -> str:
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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if not values:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def zscores(values: list[float]) -> list[float]:
    if not values:
        return []
    m = mean(values)
    s = std(values) or 1.0
    return [(v - m) / s for v in values]


def cosine_similarity_of_lists(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    if da == 0.0 or db == 0.0:
        return 0.0
    return num / (da * db)


def clean_excerpt(text: str, limit: int = 240) -> str:
    text = text.replace("\n", " / ").strip()
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def answer_text_map(question_record: dict) -> dict[int, str]:
    out = {}
    for answer in question_record["answers"]:
        out[int(answer["answer_index"])] = str(answer["trimmed_response_text"])
    return out


def hidden_state_file_map(question_record: dict) -> dict[int, str]:
    out = {}
    for answer in question_record["answers"]:
        out[int(answer["answer_index"])] = str(answer["hidden_state_artifacts"]["response_hidden_state_file"])
    return out


def method_summary_map(payload: dict) -> dict[str, dict]:
    return {
        item["group_code"]: item
        for item in payload["status_summaries"]["correct"]["method_summaries"]
    }


def add_summary_normalized_metrics(summary: dict) -> dict:
    tokens = float(summary.get("mean_response_tokens", 0.0)) or 1.0
    path = float(summary.get("mean_raw_path_sum", 0.0))
    er = float(summary.get("mean_raw_erank", 0.0))
    summary = dict(summary)
    summary["mean_er_per_token"] = er / tokens
    summary["mean_path_per_token"] = path / tokens
    summary["mean_er_per_path"] = er / path if path > 0 else 0.0
    return summary


def snapshot_rows(checkpoint_rows: list[dict]) -> list[dict]:
    rows = []
    for idx in CHECKPOINT_SNAPSHOT_INDEXES:
        if idx < len(checkpoint_rows):
            rows.append(checkpoint_rows[idx])
    return rows


def sample_metric_at_progress(checkpoint_rows: list[dict], metric_key: str, frac: float) -> float:
    if not checkpoint_rows:
        return 0.0
    progresses = [float(row["progress"]) for row in checkpoint_rows]
    values = [float(row[metric_key]) for row in checkpoint_rows]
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


def compute_progress_snapshot_rows(answers: list[dict]) -> list[dict]:
    rows = []
    if not answers:
        return rows
    for frac in CHECKPOINT_SNAPSHOT_PROGRESS:
        row = {"progress": frac}
        for metric_key, _title in PROGRESS_METRICS:
            row[metric_key] = mean(
                [sample_metric_at_progress(answer["checkpoint_rows"], metric_key, frac) for answer in answers]
            )
        rows.append(row)
    return rows


def phase_shares(checkpoint_rows: list[dict], metric_key: str) -> list[float]:
    rows = snapshot_rows(checkpoint_rows)
    if len(rows) != 5:
        return [0.0, 0.0, 0.0, 0.0]
    values = [float(row[metric_key]) for row in rows]
    final = values[-1]
    if final == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        (values[1] - values[0]) / final,
        (values[2] - values[1]) / final,
        (values[3] - values[2]) / final,
        (values[4] - values[3]) / final,
    ]


def normalized_curve(progress_rows: list[dict], metric_key: str) -> list[float]:
    if not progress_rows:
        return []
    final = float(progress_rows[-1][metric_key])
    if final == 0:
        return [0.0 for _ in progress_rows]
    return [float(row[metric_key]) / final for row in progress_rows]


def original_trajectory_plot_path(qid: str, dataset_index: int) -> Path:
    return BASE / "trajectory_plots" / f"{qid}_dataset_{dataset_index:05d}_question_shared_mean_pool_before_pca_traj_08.png"


def copy_original_trajectory_plot(qid: str, dataset_index: int) -> Path:
    src = original_trajectory_plot_path(qid, dataset_index)
    dst = PLOTS_DIR / f"{qid}_original_trajectory.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def question_category(correct_count: int, method_group_count: int) -> str:
    if correct_count == 0:
        return "No Correct Rollout"
    if method_group_count <= 1:
        return "Detail Only"
    return "Multi-Method Correct"


def style_rule_text() -> str:
    return (
        "Within each correct method group g, style_score=(z_tok+z_textstep+z_formulastep)/3. "
        f"Only if |g|>={STYLE_MIN_GROUP_SIZE}, score_range>={STYLE_MIN_SCORE_RANGE}, and both concise/detailed "
        "extremes exist do we keep the split; otherwise every rollout in that method group is Standard."
    )


def build_correct_answers(payload: dict, question_record: dict) -> list[dict]:
    text_map = answer_text_map(question_record)
    hidden_map = hidden_state_file_map(question_record)
    correct_answers = []
    for answer in payload["answers"]:
        if not answer["correct"]:
            continue
        answer = dict(answer)
        answer["text"] = text_map.get(int(answer["answer_index"]), "")
        answer["hidden_state_file"] = hidden_map.get(int(answer["answer_index"]), "")
        answer["text_preview"] = clean_excerpt(answer["text"])
        tokens = float(answer["response_tokens"]) or 1.0
        path = float(answer["raw_path_sum"])
        er = float(answer["raw_erank"])
        answer["er_per_token"] = er / tokens
        answer["path_per_token"] = path / tokens
        answer["er_per_path"] = er / path if path > 0 else 0.0
        answer["style_code"] = "standard"
        answer["style_label"] = STYLE_LABELS["standard"]
        answer["style_score"] = 0.0
        answer["style_reason"] = "not_computed_yet"
        answer["style_z_tokens"] = 0.0
        answer["style_z_text_steps"] = 0.0
        answer["style_z_formula_steps"] = 0.0
        answer["nn_traj_novelty"] = 0.0
        answer["mean_traj_novelty"] = 0.0
        answer["mean_endpoint_novelty"] = 0.0
        answer["er_phase_shares"] = phase_shares(answer["checkpoint_rows"], "prefix_erank")
        answer["path_phase_shares"] = phase_shares(answer["checkpoint_rows"], "prefix_cosdissum")
        answer["late_er_share"] = sum(answer["er_phase_shares"][2:4])
        answer["late_path_share"] = sum(answer["path_phase_shares"][2:4])
        correct_answers.append(answer)
    return sorted(correct_answers, key=lambda item: int(item["answer_index"]))


def enrich_method_summaries(payload: dict, correct_answers: list[dict]) -> list[dict]:
    answer_map = {int(answer["answer_index"]): answer for answer in correct_answers}
    summaries = []
    for summary in payload["status_summaries"]["correct"]["method_summaries"]:
        item = add_summary_normalized_metrics(summary)
        member_answers = [answer_map[int(member)] for member in summary["members"] if int(member) in answer_map]
        representative = ""
        if member_answers:
            representative = max(member_answers, key=lambda ans: ans["response_tokens"])["text_preview"]
        item["representative_excerpt"] = representative
        summaries.append(item)
    return summaries


def summarize_answer_subset(
    group_code: str,
    group_name: str,
    group_rule: str,
    group_type: str,
    answers: list[dict],
) -> dict:
    representative = max(answers, key=lambda ans: ans["response_tokens"])["text_preview"] if answers else ""
    return {
        "group_code": group_code,
        "group_name": group_name,
        "group_rule": group_rule,
        "group_type": group_type,
        "members": [int(answer["answer_index"]) for answer in answers],
        "answer_count": len(answers),
        "mean_response_tokens": mean([float(answer["response_tokens"]) for answer in answers]),
        "mean_text_steps": mean([float(answer["text_step_count"]) for answer in answers]),
        "mean_formula_steps": mean([float(answer["formula_step_count"]) for answer in answers]),
        "mean_raw_erank": mean([float(answer["raw_erank"]) for answer in answers]),
        "mean_raw_entropy": mean([float(answer["raw_entropy"]) for answer in answers]),
        "mean_raw_anisotropy": mean([float(answer["raw_anisotropy"]) for answer in answers]),
        "mean_raw_id": mean([float(answer["raw_id"]) for answer in answers]),
        "mean_raw_path_sum": mean([float(answer["raw_path_sum"]) for answer in answers]),
        "mean_raw_endpointcos": mean([float(answer["raw_endpointcos"]) for answer in answers]),
        "progress_rows": compute_progress_snapshot_rows(answers),
        "representative_excerpt": representative,
    }


def assign_style_labels(correct_answers: list[dict]) -> dict:
    by_method: dict[str, list[dict]] = defaultdict(list)
    for answer in correct_answers:
        by_method[str(answer["method_group_code"])].append(answer)

    style_split_method_count = 0
    for method_group_code, items in by_method.items():
        ordered = sorted(items, key=lambda item: int(item["answer_index"]))
        if len(ordered) < STYLE_MIN_GROUP_SIZE:
            for answer in ordered:
                answer["style_reason"] = f"{method_group_code}: correct_count<{STYLE_MIN_GROUP_SIZE}"
            continue

        token_z = zscores([float(answer["response_tokens"]) for answer in ordered])
        text_step_z = zscores([float(answer["text_step_count"]) for answer in ordered])
        formula_step_z = zscores([float(answer["formula_step_count"]) for answer in ordered])
        scores = []
        for answer, z_tok, z_text, z_formula in zip(ordered, token_z, text_step_z, formula_step_z):
            answer["style_z_tokens"] = z_tok
            answer["style_z_text_steps"] = z_text
            answer["style_z_formula_steps"] = z_formula
            score = (z_tok + z_text + z_formula) / 3.0
            answer["style_score"] = score
            scores.append(score)

        score_range = max(scores) - min(scores) if scores else 0.0
        if score_range < STYLE_MIN_SCORE_RANGE:
            for answer in ordered:
                answer["style_reason"] = f"{method_group_code}: score_range<{STYLE_MIN_SCORE_RANGE}"
            continue

        provisional_codes = []
        for answer in ordered:
            if float(answer["style_score"]) >= STYLE_THRESHOLD:
                provisional_codes.append("detailed")
            elif float(answer["style_score"]) <= -STYLE_THRESHOLD:
                provisional_codes.append("concise")
            else:
                provisional_codes.append("standard")

        if "concise" not in provisional_codes or "detailed" not in provisional_codes:
            for answer in ordered:
                answer["style_reason"] = f"{method_group_code}: concise/detailed extremes not both present"
            continue

        style_split_method_count += 1
        for answer, style_code in zip(ordered, provisional_codes):
            answer["style_code"] = style_code
            answer["style_label"] = STYLE_LABELS[style_code]
            answer["style_reason"] = f"{method_group_code}: thresholded by style_score"

    style_counts = defaultdict(int)
    for answer in correct_answers:
        style_counts[str(answer["style_code"])] += 1
    return {
        "style_split_method_count": style_split_method_count,
        "style_counts": dict(style_counts),
    }


def build_style_summaries(correct_answers: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for answer in correct_answers:
        groups[str(answer["style_code"])].append(answer)

    summaries = []
    for style_code in sorted(groups, key=lambda key: STYLE_ORDER.get(key, 99)):
        subset = groups[style_code]
        summary = summarize_answer_subset(
            group_code=STYLE_LABELS[style_code],
            group_name=STYLE_LABELS[style_code],
            group_rule=style_rule_text(),
            group_type="style",
            answers=subset,
        )
        summary["style_code"] = style_code
        summaries.append(add_summary_normalized_metrics(summary))
    return summaries


def build_method_pair_deltas(method_summaries: list[dict]) -> list[dict]:
    rows = []
    for left, right in combinations(method_summaries, 2):
        row = {
            "pair_label": f"{left['group_code']} vs {right['group_code']}",
            "left_group": left["group_code"],
            "right_group": right["group_code"],
        }
        for key, _label in METHOD_DELTA_METRICS:
            row[key] = abs(float(left[key]) - float(right[key]))
        rows.append(row)
    return rows


def build_style_delta(style_summaries: list[dict]) -> dict | None:
    concise = next((item for item in style_summaries if item["style_code"] == "concise"), None)
    detailed = next((item for item in style_summaries if item["style_code"] == "detailed"), None)
    if concise is None or detailed is None:
        return None
    return {
        "raw_erank": float(detailed["mean_raw_erank"]) - float(concise["mean_raw_erank"]),
        "raw_entropy": float(detailed["mean_raw_entropy"]) - float(concise["mean_raw_entropy"]),
        "raw_anisotropy": float(detailed["mean_raw_anisotropy"]) - float(concise["mean_raw_anisotropy"]),
        "raw_id": float(detailed["mean_raw_id"]) - float(concise["mean_raw_id"]),
        "raw_path_sum": float(detailed["mean_raw_path_sum"]) - float(concise["mean_raw_path_sum"]),
        "raw_endpointcos": float(detailed["mean_raw_endpointcos"]) - float(concise["mean_raw_endpointcos"]),
        "er_per_token": float(detailed["mean_er_per_token"]) - float(concise["mean_er_per_token"]),
        "path_per_token": float(detailed["mean_path_per_token"]) - float(concise["mean_path_per_token"]),
        "er_per_path": float(detailed["mean_er_per_path"]) - float(concise["mean_er_per_path"]),
        "token_delta": float(detailed["mean_response_tokens"]) - float(concise["mean_response_tokens"]),
        "text_step_delta": float(detailed["mean_text_steps"]) - float(concise["mean_text_steps"]),
        "formula_step_delta": float(detailed["mean_formula_steps"]) - float(concise["mean_formula_steps"]),
    }


def build_curve_similarity(style_summaries: list[dict]) -> dict | None:
    concise = next((item for item in style_summaries if item["style_code"] == "concise"), None)
    detailed = next((item for item in style_summaries if item["style_code"] == "detailed"), None)
    if concise is None or detailed is None:
        return None
    concise_er_curve = normalized_curve(concise["progress_rows"], "prefix_erank")
    detailed_er_curve = normalized_curve(detailed["progress_rows"], "prefix_erank")
    concise_path_curve = normalized_curve(concise["progress_rows"], "prefix_cosdissum")
    detailed_path_curve = normalized_curve(detailed["progress_rows"], "prefix_cosdissum")
    concise_late_er = (
        float(concise["progress_rows"][-1]["prefix_erank"]) - float(concise["progress_rows"][2]["prefix_erank"])
    ) / (float(concise["progress_rows"][-1]["prefix_erank"]) or 1.0)
    detailed_late_er = (
        float(detailed["progress_rows"][-1]["prefix_erank"]) - float(detailed["progress_rows"][2]["prefix_erank"])
    ) / (float(detailed["progress_rows"][-1]["prefix_erank"]) or 1.0)
    return {
        "er_curve_cosine": cosine_similarity_of_lists(concise_er_curve, detailed_er_curve),
        "path_curve_cosine": cosine_similarity_of_lists(concise_path_curve, detailed_path_curve),
        "concise_late_er_share": concise_late_er,
        "detailed_late_er_share": detailed_late_er,
        "late_er_delta": detailed_late_er - concise_late_er,
    }


def build_style_family_deltas(correct_answers: list[dict]) -> list[dict]:
    rows = []
    by_method: dict[str, list[dict]] = defaultdict(list)
    for answer in correct_answers:
        by_method[str(answer["method_group_code"])].append(answer)

    for method_group_code, items in sorted(by_method.items()):
        concise = [answer for answer in items if answer["style_code"] == "concise"]
        detailed = [answer for answer in items if answer["style_code"] == "detailed"]
        if not concise or not detailed:
            continue
        concise_summary = add_summary_normalized_metrics(
            summarize_answer_subset(
                group_code="Concise",
                group_name="Concise",
                group_rule=style_rule_text(),
                group_type="style_family",
                answers=concise,
            )
        )
        detailed_summary = add_summary_normalized_metrics(
            summarize_answer_subset(
                group_code="Detailed",
                group_name="Detailed",
                group_rule=style_rule_text(),
                group_type="style_family",
                answers=detailed,
            )
        )
        rows.append(
            {
                "method_group_code": method_group_code,
                "concise_members": [int(answer["answer_index"]) for answer in concise],
                "detailed_members": [int(answer["answer_index"]) for answer in detailed],
                "token_delta": float(detailed_summary["mean_response_tokens"]) - float(concise_summary["mean_response_tokens"]),
                "text_step_delta": float(detailed_summary["mean_text_steps"]) - float(concise_summary["mean_text_steps"]),
                "formula_step_delta": float(detailed_summary["mean_formula_steps"]) - float(concise_summary["mean_formula_steps"]),
                "raw_erank": float(detailed_summary["mean_raw_erank"]) - float(concise_summary["mean_raw_erank"]),
                "raw_entropy": float(detailed_summary["mean_raw_entropy"]) - float(concise_summary["mean_raw_entropy"]),
                "raw_anisotropy": float(detailed_summary["mean_raw_anisotropy"]) - float(concise_summary["mean_raw_anisotropy"]),
                "raw_id": float(detailed_summary["mean_raw_id"]) - float(concise_summary["mean_raw_id"]),
                "raw_path_sum": float(detailed_summary["mean_raw_path_sum"]) - float(concise_summary["mean_raw_path_sum"]),
                "raw_endpointcos": float(detailed_summary["mean_raw_endpointcos"]) - float(concise_summary["mean_raw_endpointcos"]),
                "er_per_token": float(detailed_summary["mean_er_per_token"]) - float(concise_summary["mean_er_per_token"]),
                "path_per_token": float(detailed_summary["mean_path_per_token"]) - float(concise_summary["mean_path_per_token"]),
                "er_per_path": float(detailed_summary["mean_er_per_path"]) - float(concise_summary["mean_er_per_path"]),
            }
        )
    return rows


def load_hidden_sequence(path: str) -> torch.Tensor:
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    return tensor.detach().to(torch.float32)


def pair_relation_code(left: dict, right: dict) -> str:
    if str(left["method_group_code"]) != str(right["method_group_code"]):
        return "different_method"
    if str(left["style_code"]) == str(right["style_code"]):
        return "same_method_same_style"
    if {str(left["style_code"]), str(right["style_code"])} == {"concise", "detailed"}:
        return "same_method_concise_vs_detailed"
    return "same_method_with_standard"


def pair_relation_label(code: str) -> str:
    return {
        "different_method": "Different Method",
        "same_method_same_style": "Same Method / Same Style",
        "same_method_concise_vs_detailed": "Same Method / Concise vs Detailed",
        "same_method_with_standard": "Same Method / Mixed With Standard",
    }[code]


def shared_progress_distances(seq_i: torch.Tensor, seq_j: torch.Tensor) -> list[float]:
    return [float(cosine_distance(pick_progress_vec(seq_i, frac), pick_progress_vec(seq_j, frac))) for frac in CHECKPOINT_PROGRESS]


def compute_pairwise_analysis(correct_answers: list[dict]) -> dict:
    if len(correct_answers) < 2:
        return {
            "pair_rows": [],
            "relation_summaries": [],
            "method_separation": {},
        }

    seq_map = {
        int(answer["answer_index"]): load_hidden_sequence(str(answer["hidden_state_file"]))
        for answer in correct_answers
    }
    answer_map = {int(answer["answer_index"]): answer for answer in correct_answers}
    novelty_cache = {
        int(answer["answer_index"]): {"traj": [], "endpoint": []}
        for answer in correct_answers
    }
    pair_rows = []

    for left, right in combinations(correct_answers, 2):
        left_idx = int(left["answer_index"])
        right_idx = int(right["answer_index"])
        seq_i = seq_map[left_idx]
        seq_j = seq_map[right_idx]
        checkpoint_dists = shared_progress_distances(seq_i, seq_j)
        endpoint_dist = float(cosine_distance(seq_i[-1], seq_j[-1]))
        traj_dist_mean = mean(checkpoint_dists)
        traj_dist_late = mean(checkpoint_dists[15:])
        traj_dist_peak = max(checkpoint_dists) if checkpoint_dists else 0.0
        relation_code = pair_relation_code(left, right)
        pair_row = {
            "left_answer": left_idx,
            "right_answer": right_idx,
            "left_method": str(left["method_group_code"]),
            "right_method": str(right["method_group_code"]),
            "left_style": str(left["style_label"]),
            "right_style": str(right["style_label"]),
            "relation_code": relation_code,
            "relation_label": pair_relation_label(relation_code),
            "traj_dist_mean": traj_dist_mean,
            "traj_dist_late": traj_dist_late,
            "traj_dist_peak": traj_dist_peak,
            "endpoint_dist": endpoint_dist,
            "delta_raw_erank": abs(float(left["raw_erank"]) - float(right["raw_erank"])),
            "delta_raw_entropy": abs(float(left["raw_entropy"]) - float(right["raw_entropy"])),
            "delta_raw_anisotropy": abs(float(left["raw_anisotropy"]) - float(right["raw_anisotropy"])),
            "delta_raw_id": abs(float(left["raw_id"]) - float(right["raw_id"])),
            "delta_raw_path_sum": abs(float(left["raw_path_sum"]) - float(right["raw_path_sum"])),
            "delta_raw_endpointcos": abs(float(left["raw_endpointcos"]) - float(right["raw_endpointcos"])),
            "delta_er_per_token": abs(float(left["er_per_token"]) - float(right["er_per_token"])),
            "delta_er_per_path": abs(float(left["er_per_path"]) - float(right["er_per_path"])),
        }
        pair_rows.append(pair_row)

        novelty_cache[left_idx]["traj"].append(traj_dist_mean)
        novelty_cache[left_idx]["endpoint"].append(endpoint_dist)
        novelty_cache[right_idx]["traj"].append(traj_dist_mean)
        novelty_cache[right_idx]["endpoint"].append(endpoint_dist)

    for answer_idx, values in novelty_cache.items():
        answer_map[answer_idx]["nn_traj_novelty"] = min(values["traj"]) if values["traj"] else 0.0
        answer_map[answer_idx]["mean_traj_novelty"] = mean(values["traj"])
        answer_map[answer_idx]["mean_endpoint_novelty"] = mean(values["endpoint"])

    relation_groups: dict[str, list[dict]] = defaultdict(list)
    for row in pair_rows:
        relation_groups[str(row["relation_code"])].append(row)

    relation_summaries = []
    for relation_code in [
        "different_method",
        "same_method_same_style",
        "same_method_concise_vs_detailed",
        "same_method_with_standard",
    ]:
        rows = relation_groups.get(relation_code, [])
        if not rows:
            continue
        summary = {
            "relation_code": relation_code,
            "relation_label": pair_relation_label(relation_code),
            "pair_count": len(rows),
        }
        for metric_key, _title in PAIR_METRICS:
            summary[metric_key] = mean([float(row[metric_key]) for row in rows])
        relation_summaries.append(summary)

    different_rows = relation_groups.get("different_method", [])
    same_method_rows = relation_groups.get("same_method_same_style", []) + relation_groups.get("same_method_concise_vs_detailed", []) + relation_groups.get("same_method_with_standard", [])
    method_separation = {}
    for metric_key, _title in PAIR_METRICS:
        within_mean = mean([float(row[metric_key]) for row in same_method_rows])
        between_mean = mean([float(row[metric_key]) for row in different_rows])
        method_separation[metric_key] = {
            "within_mean": within_mean,
            "between_mean": between_mean,
            "ratio": (between_mean / within_mean) if within_mean > 0 else 0.0,
        }

    return {
        "pair_rows": pair_rows,
        "relation_summaries": relation_summaries,
        "method_separation": method_separation,
    }


def build_metric_spreads(correct_answers: list[dict]) -> dict:
    if not correct_answers:
        return {
            "er_per_token_spread": 0.0,
            "path_per_token_spread": 0.0,
            "raw_id_spread": 0.0,
            "raw_entropy_spread": 0.0,
            "raw_anisotropy_spread": 0.0,
            "raw_endpointcos_spread": 0.0,
        }
    def spread(key: str) -> float:
        values = [float(answer[key]) for answer in correct_answers]
        return max(values) - min(values)
    return {
        "er_per_token_spread": spread("er_per_token"),
        "path_per_token_spread": spread("path_per_token"),
        "raw_id_spread": spread("raw_id"),
        "raw_entropy_spread": spread("raw_entropy"),
        "raw_anisotropy_spread": spread("raw_anisotropy"),
        "raw_endpointcos_spread": spread("raw_endpointcos"),
    }


def build_reward_feature_rows(correct_answers: list[dict]) -> list[dict]:
    if not correct_answers:
        return []
    return [
        {
            "answer_index": int(answer["answer_index"]),
            "method_group_code": str(answer["method_group_code"]),
            "style_label": str(answer["style_label"]),
            "style_score": float(answer["style_score"]),
            "nn_traj_novelty": float(answer["nn_traj_novelty"]),
            "mean_traj_novelty": float(answer["mean_traj_novelty"]),
            "mean_endpoint_novelty": float(answer["mean_endpoint_novelty"]),
            "raw_entropy": float(answer["raw_entropy"]),
            "raw_id": float(answer["raw_id"]),
            "raw_anisotropy": float(answer["raw_anisotropy"]),
            "er_per_path": float(answer["er_per_path"]),
            "path_per_token": float(answer["path_per_token"]),
        }
        for answer in correct_answers
    ]


def build_question_payload(qid: str) -> dict:
    raw_payload = json.loads((RAW_TOKEN_DATA_DIR / f"{qid}.json").read_text(encoding="utf-8"))
    question_record = json.loads((QUESTIONS_DIR / qid / "question_record.json").read_text(encoding="utf-8"))

    correct_answers = build_correct_answers(raw_payload, question_record)
    method_summaries = enrich_method_summaries(raw_payload, correct_answers)
    style_analysis = assign_style_labels(correct_answers)
    style_summaries = build_style_summaries(correct_answers)
    method_pair_deltas = build_method_pair_deltas(method_summaries)
    style_delta = build_style_delta(style_summaries)
    curve_similarity = build_curve_similarity(style_summaries)
    style_family_deltas = build_style_family_deltas(correct_answers)
    for row in style_family_deltas:
        row["qid"] = qid
    pairwise_analysis = compute_pairwise_analysis(correct_answers)
    metric_spreads = build_metric_spreads(correct_answers)
    reward_feature_rows = build_reward_feature_rows(correct_answers)
    original_plot = copy_original_trajectory_plot(qid, int(raw_payload["dataset_index"]))

    category = question_category(len(correct_answers), len(method_summaries))
    representative_concise = next((item["representative_excerpt"] for item in style_summaries if item["style_code"] == "concise"), "")
    representative_detailed = next((item["representative_excerpt"] for item in style_summaries if item["style_code"] == "detailed"), "")

    return {
        "qid": qid,
        "question_index": int(raw_payload["question_index"]),
        "dataset_index": int(raw_payload["dataset_index"]),
        "question": raw_payload["question"],
        "question_idea": raw_payload["question_idea"],
        "reference_answer": raw_payload["reference_answer"],
        "question_note": raw_payload["question_note"],
        "status_note": raw_payload["status_note"],
        "root_fix_note": raw_payload["root_fix_note"],
        "correct_count": int(raw_payload["correct_count"]),
        "wrong_count": int(raw_payload["wrong_count"]),
        "category": category,
        "correct_answers": correct_answers,
        "method_summaries": method_summaries,
        "style_summaries": style_summaries,
        "style_analysis": style_analysis,
        "style_family_deltas": style_family_deltas,
        "method_pair_deltas": method_pair_deltas,
        "style_delta": style_delta,
        "curve_similarity": curve_similarity,
        "pairwise_analysis": pairwise_analysis,
        "metric_spreads": metric_spreads,
        "reward_feature_rows": reward_feature_rows,
        "method_gap_correct": float(raw_payload["method_gap_correct"]["gap"]),
        "original_plot": original_plot,
        "representative_concise": representative_concise,
        "representative_detailed": representative_detailed,
    }


def unique_group_color_map(payload: dict) -> dict[str, str]:
    seen = []
    for answer in payload["correct_answers"]:
        code = answer["method_group_code"]
        if code not in seen:
            seen.append(code)
    return {code: GROUP_COLORS[idx % len(GROUP_COLORS)] for idx, code in enumerate(seen)}


def save_correct_answer_progress_grid(payload: dict) -> Path | None:
    if not payload["correct_answers"]:
        return None
    color_map = unique_group_color_map(payload)
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)
    for ax, (metric_key, title) in zip(axes.flat, PROGRESS_METRICS):
        for answer in payload["correct_answers"]:
            xs = [float(row["progress"]) for row in answer["checkpoint_rows"]]
            ys = [float(row[metric_key]) for row in answer["checkpoint_rows"]]
            label = f"A{answer['answer_index']} | {answer['method_group_code']} | {answer['style_label']}"
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=1.8,
                markersize=3,
                color=color_map[answer["method_group_code"]],
                linestyle=STYLE_LINESTYLES[answer["style_label"]],
                label=label,
            )
        ax.set_title(f"{payload['qid']} Correct Raw {title}")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_correct_answer_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_correct_method_progress_grid(payload: dict) -> Path | None:
    if not payload["method_summaries"]:
        return None
    color_map = unique_group_color_map(payload)
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)
    for ax, (metric_key, title) in zip(axes.flat, PROGRESS_METRICS):
        for summary in payload["method_summaries"]:
            xs = [float(row["progress"]) for row in summary["progress_rows"]]
            ys = [float(row[metric_key]) for row in summary["progress_rows"]]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.2,
                markersize=4,
                color=color_map[summary["group_code"]],
                linestyle="-",
                label=f"{summary['group_code']}",
            )
        ax.set_title(f"{payload['qid']} Correct Method Mean {title}")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_correct_method_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_correct_style_progress_grid(payload: dict) -> Path | None:
    if not payload["style_summaries"]:
        return None
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)
    for ax, (metric_key, title) in zip(axes.flat, PROGRESS_METRICS):
        for summary in payload["style_summaries"]:
            label = summary["group_code"]
            xs = [float(row["progress"]) for row in summary["progress_rows"]]
            ys = [float(row[metric_key]) for row in summary["progress_rows"]]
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
        ax.set_title(f"{payload['qid']} Correct Style Mean {title}")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_correct_style_progress_grid.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_correct_answer_metric_bars(payload: dict) -> Path | None:
    if not payload["correct_answers"]:
        return None
    labels = [
        f"A{answer['answer_index']}\n{answer['method_group_code'].replace('Group ', 'G')}\n{answer['style_label']}"
        for answer in payload["correct_answers"]
    ]
    xs = np.arange(len(labels))
    color_map = unique_group_color_map(payload)
    colors = [color_map[answer["method_group_code"]] for answer in payload["correct_answers"]]
    fig, axes = plt.subplots(4, 2, figsize=(16, 18), constrained_layout=True)
    for ax, (metric_key, title) in zip(axes.flat, ANSWER_METRICS):
        ys = [float(answer[metric_key]) for answer in payload["correct_answers"]]
        ax.bar(xs, ys, color=colors)
        ax.set_xticks(xs, labels)
        ax.set_title(f"{payload['qid']} Correct {title}")
        ax.grid(axis="y", alpha=0.25)
        for idx, value in enumerate(ys):
            ax.text(idx, value, fmt(value, 2), ha="center", va="bottom", fontsize=7)
    out = PLOTS_DIR / f"{payload['qid']}_correct_answer_metric_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_style_label_distribution_plot(question_payloads: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(16, 6), constrained_layout=True)
    xs = []
    ys = []
    colors = []
    texts = []
    qlabels = []
    for q_index, payload in enumerate(question_payloads):
        qlabels.append(payload["qid"])
        answers = payload["correct_answers"]
        if not answers:
            continue
        jitter = np.linspace(-0.22, 0.22, num=len(answers))
        for dx, answer in zip(jitter, answers):
            xs.append(q_index + dx)
            ys.append(float(answer["style_score"]))
            colors.append(STYLE_COLORS[answer["style_label"]])
            texts.append(f"A{answer['answer_index']} {answer['method_group_code']}")
    ax.scatter(xs, ys, c=colors, s=60, alpha=0.85, edgecolors="black", linewidths=0.3)
    ax.axhline(-STYLE_THRESHOLD, color="#888888", linestyle="--", linewidth=1)
    ax.axhline(STYLE_THRESHOLD, color="#888888", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(qlabels)), qlabels, rotation=45, ha="right")
    ax.set_ylabel("Style Score")
    ax.set_title("Style Score Within Method Families")
    ax.grid(alpha=0.25)
    out = PLOTS_DIR / "global_style_label_distribution.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_style_delta_raw_plot(question_payloads: list[dict]) -> Path:
    records = [
        row
        for payload in question_payloads
        for row in payload["style_family_deltas"]
    ]
    if not records:
        fallback = {"qid": "none", "method_group_code": "Group A"}
        fallback.update({key: 0.0 for key, _ in RAW_DETAIL_DELTA_METRICS})
        records = [fallback]
    labels = [f"{row['qid']}|{row['method_group_code'].replace('Group ', 'G')}" for row in records]
    xs = np.arange(len(labels))
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
    for ax, (metric_key, title) in zip(axes.flat, RAW_DETAIL_DELTA_METRICS):
        ys = [float(row[metric_key]) for row in records]
        ax.bar(xs, ys, color="#4C78A8")
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_title(f"Detailed minus Concise | {title}")
        ax.set_xticks(xs, labels, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.25)
    out = PLOTS_DIR / "global_style_delta_raw_metrics.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_style_delta_normalized_plot(question_payloads: list[dict]) -> Path:
    records = [
        row
        for payload in question_payloads
        for row in payload["style_family_deltas"]
    ]
    if not records:
        fallback = {"qid": "none", "method_group_code": "Group A"}
        fallback.update({key: 0.0 for key, _ in NORMALIZED_DETAIL_DELTA_METRICS})
        records = [fallback]
    labels = [f"{row['qid']}|{row['method_group_code'].replace('Group ', 'G')}" for row in records]
    xs = np.arange(len(labels))
    fig, axes = plt.subplots(4, 2, figsize=(16, 18), constrained_layout=True)
    metric_list = NORMALIZED_DETAIL_DELTA_METRICS + [("curve_late_er_delta", "Late ER Share")]
    for ax, (metric_key, title) in zip(axes.flat, metric_list):
        ys = []
        for row in records:
            if metric_key == "curve_late_er_delta":
                ys.append(0.0)
            else:
                ys.append(float(row[metric_key]))
        ax.bar(xs, ys, color="#54A24B")
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_title(f"Detailed minus Concise | {title}")
        ax.set_xticks(xs, labels, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.25)
    out = PLOTS_DIR / "global_style_delta_normalized_metrics.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_length_correlation_plot(question_payloads: list[dict]) -> Path:
    all_answers = [answer for payload in question_payloads for answer in payload["correct_answers"]]
    tokens = [float(answer["response_tokens"]) for answer in all_answers]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    plots = [
        ("raw_erank", "Raw ER vs Tokens", "#4C78A8"),
        ("raw_path_sum", "Raw CosDistSum vs Tokens", "#E45756"),
        ("nn_traj_novelty", "NN Traj Novelty vs Tokens", "#54A24B"),
        ("mean_endpoint_novelty", "Mean Endpoint Novelty vs Tokens", "#B279A2"),
    ]
    for ax, (key, title, color) in zip(axes.flat, plots):
        ys = [float(answer[key]) for answer in all_answers]
        ax.scatter(tokens, ys, alpha=0.75, s=28, color=color)
        ax.set_title(title)
        ax.set_xlabel("Response Tokens")
        ax.set_ylabel(title.split(" vs ")[0])
        ax.grid(alpha=0.25)
    out = PLOTS_DIR / "global_length_correlation.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_method_separation_plot(question_payloads: list[dict]) -> Path:
    rows = []
    for payload in question_payloads:
        if len(payload["method_summaries"]) < 2:
            continue
        sep = payload["pairwise_analysis"]["method_separation"]
        if not sep:
            continue
        rows.append(
            {
                "qid": payload["qid"],
                "traj_dist_mean": float(sep["traj_dist_mean"]["ratio"]),
                "traj_dist_late": float(sep["traj_dist_late"]["ratio"]),
                "endpoint_dist": float(sep["endpoint_dist"]["ratio"]),
                "delta_raw_entropy": float(sep["delta_raw_entropy"]["ratio"]),
                "delta_raw_id": float(sep["delta_raw_id"]["ratio"]),
                "delta_er_per_token": float(sep["delta_er_per_token"]["ratio"]),
            }
        )
    if not rows:
        rows = [
            {
                "qid": "none",
                "traj_dist_mean": 0.0,
                "traj_dist_late": 0.0,
                "endpoint_dist": 0.0,
                "delta_raw_entropy": 0.0,
                "delta_raw_id": 0.0,
                "delta_er_per_token": 0.0,
            }
        ]
    labels = [row["qid"] for row in rows]
    xs = np.arange(len(labels))
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
    for ax, (metric_key, title) in zip(
        axes.flat,
        [
            ("traj_dist_mean", "Between/Within | TrajDist"),
            ("traj_dist_late", "Between/Within | LateTrajDist"),
            ("endpoint_dist", "Between/Within | EndpointDist"),
            ("delta_raw_entropy", "Between/Within | dEntropy"),
            ("delta_raw_id", "Between/Within | dID"),
            ("delta_er_per_token", "Between/Within | dER/token"),
        ],
    ):
        ys = [float(row[metric_key]) for row in rows]
        ax.bar(xs, ys, color="#4C78A8")
        ax.axhline(1.0, color="black", linewidth=1)
        ax.set_title(title)
        ax.set_xticks(xs, labels, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.25)
    out = PLOTS_DIR / "global_method_separation_ratios.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def serialize_question_payload(payload: dict) -> dict:
    return {
        "qid": payload["qid"],
        "question_index": payload["question_index"],
        "dataset_index": payload["dataset_index"],
        "question": payload["question"],
        "question_idea": payload["question_idea"],
        "reference_answer": payload["reference_answer"],
        "question_note": payload["question_note"],
        "status_note": payload["status_note"],
        "root_fix_note": payload["root_fix_note"],
        "correct_count": payload["correct_count"],
        "wrong_count": payload["wrong_count"],
        "category": payload["category"],
        "method_gap_correct": payload["method_gap_correct"],
        "metric_spreads": payload["metric_spreads"],
        "style_analysis": payload["style_analysis"],
        "style_delta": payload["style_delta"],
        "style_family_deltas": payload["style_family_deltas"],
        "curve_similarity": payload["curve_similarity"],
        "method_summaries": payload["method_summaries"],
        "style_summaries": payload["style_summaries"],
        "method_pair_deltas": payload["method_pair_deltas"],
        "pairwise_analysis": payload["pairwise_analysis"],
        "correct_answers": payload["correct_answers"],
        "reward_feature_rows": payload["reward_feature_rows"],
        "representative_concise": payload["representative_concise"],
        "representative_detailed": payload["representative_detailed"],
    }


def positive_counts(rows: list[dict], metric_keys: list[str]) -> dict[str, int]:
    counts = {key: 0 for key in metric_keys}
    for row in rows:
        for key in metric_keys:
            if float(row[key]) > 0:
                counts[key] += 1
    return counts


def corr(xs: list[float], ys: list[float]) -> float:
    if not xs or not ys or len(xs) != len(ys):
        return 0.0
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    if den == 0:
        return 0.0
    return num / den


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def compute_global_summary(question_payloads: list[dict]) -> dict:
    all_correct = [answer for payload in question_payloads for answer in payload["correct_answers"]]
    style_payloads = [payload for payload in question_payloads if payload["style_delta"] is not None]
    multi_method_payloads = [payload for payload in question_payloads if len(payload["method_summaries"]) >= 2]
    detail_only_payloads = [
        payload for payload in question_payloads if payload["correct_count"] > 0 and len(payload["method_summaries"]) <= 1
    ]
    no_correct_payloads = [payload for payload in question_payloads if payload["correct_count"] == 0]
    style_family_rows = [row for payload in question_payloads for row in payload["style_family_deltas"]]

    tokens = [float(answer["response_tokens"]) for answer in all_correct]
    style_scores = [float(answer["style_score"]) for answer in all_correct]
    correlations = {
        "raw_erank_vs_tokens": corr(tokens, [float(answer["raw_erank"]) for answer in all_correct]),
        "raw_path_sum_vs_tokens": corr(tokens, [float(answer["raw_path_sum"]) for answer in all_correct]),
        "er_per_token_vs_tokens": corr(tokens, [float(answer["er_per_token"]) for answer in all_correct]),
        "path_per_token_vs_tokens": corr(tokens, [float(answer["path_per_token"]) for answer in all_correct]),
        "raw_entropy_vs_tokens": corr(tokens, [float(answer["raw_entropy"]) for answer in all_correct]),
        "raw_anisotropy_vs_tokens": corr(tokens, [float(answer["raw_anisotropy"]) for answer in all_correct]),
        "raw_id_vs_tokens": corr(tokens, [float(answer["raw_id"]) for answer in all_correct]),
        "raw_endpointcos_vs_tokens": corr(tokens, [float(answer["raw_endpointcos"]) for answer in all_correct]),
        "nn_traj_novelty_vs_tokens": corr(tokens, [float(answer["nn_traj_novelty"]) for answer in all_correct]),
        "mean_traj_novelty_vs_tokens": corr(tokens, [float(answer["mean_traj_novelty"]) for answer in all_correct]),
        "mean_endpoint_novelty_vs_tokens": corr(tokens, [float(answer["mean_endpoint_novelty"]) for answer in all_correct]),
    }
    style_correlations = {
        "raw_erank_vs_style_score": corr(style_scores, [float(answer["raw_erank"]) for answer in all_correct]),
        "raw_path_sum_vs_style_score": corr(style_scores, [float(answer["raw_path_sum"]) for answer in all_correct]),
        "raw_entropy_vs_style_score": corr(style_scores, [float(answer["raw_entropy"]) for answer in all_correct]),
        "raw_id_vs_style_score": corr(style_scores, [float(answer["raw_id"]) for answer in all_correct]),
        "raw_anisotropy_vs_style_score": corr(style_scores, [float(answer["raw_anisotropy"]) for answer in all_correct]),
        "nn_traj_novelty_vs_style_score": corr(style_scores, [float(answer["nn_traj_novelty"]) for answer in all_correct]),
    }

    raw_positive_counts = positive_counts(
        style_family_rows,
        ["raw_erank", "raw_entropy", "raw_anisotropy", "raw_id", "raw_path_sum", "raw_endpointcos"],
    )
    normalized_positive_counts = positive_counts(
        style_family_rows,
        ["er_per_token", "path_per_token", "er_per_path", "raw_entropy", "raw_anisotropy", "raw_id", "raw_endpointcos"],
    )

    curve_sims = [payload["curve_similarity"] for payload in style_payloads if payload["curve_similarity"] is not None]
    style_label_counts = defaultdict(int)
    for answer in all_correct:
        style_label_counts[str(answer["style_label"])] += 1

    scalar_to_pair_metric = {
        "raw_erank": "delta_raw_erank",
        "raw_path_sum": "delta_raw_path_sum",
        "raw_entropy": "delta_raw_entropy",
        "raw_id": "delta_raw_id",
        "raw_anisotropy": "delta_raw_anisotropy",
        "raw_endpointcos": "delta_raw_endpointcos",
        "er_per_token": "delta_er_per_token",
        "er_per_path": "delta_er_per_path",
    }
    scalar_evidence_rows = []
    for metric_key, metric_name in SCALAR_EVIDENCE_METRICS:
        method_ratios = []
        for payload in multi_method_payloads:
            sep = payload["pairwise_analysis"]["method_separation"]
            pair_metric_key = scalar_to_pair_metric[metric_key]
            if pair_metric_key in sep:
                method_ratios.append(float(sep[pair_metric_key]["ratio"]))
        scalar_evidence_rows.append(
            {
                "metric_key": metric_key,
                "metric_name": metric_name,
                "corr_tokens": correlations.get(f"{metric_key}_vs_tokens", 0.0),
                "corr_style_score": style_correlations.get(f"{metric_key}_vs_style_score", 0.0),
                "detailed_gt_concise_count": raw_positive_counts.get(metric_key, normalized_positive_counts.get(metric_key, 0)),
                "style_family_count": len(style_family_rows),
                "median_method_ratio": median(method_ratios) if method_ratios else None,
            }
        )

    novelty_evidence_rows = []
    novelty_pair_metric_map = {
        "nn_traj_novelty": "traj_dist_mean",
        "mean_traj_novelty": "traj_dist_mean",
        "mean_endpoint_novelty": "endpoint_dist",
    }
    for metric_key, metric_name in NOVELTY_EVIDENCE_METRICS:
        method_ratios = []
        pair_metric_key = novelty_pair_metric_map[metric_key]
        for payload in multi_method_payloads:
            sep = payload["pairwise_analysis"]["method_separation"]
            if pair_metric_key in sep:
                method_ratios.append(float(sep[pair_metric_key]["ratio"]))
        novelty_evidence_rows.append(
            {
                "metric_key": metric_key,
                "metric_name": metric_name,
                "corr_tokens": correlations.get(f"{metric_key}_vs_tokens", 0.0),
                "corr_style_score": style_correlations.get(f"{metric_key}_vs_style_score", 0.0),
                "median_method_ratio": median(method_ratios) if method_ratios else None,
            }
        )

    pair_metric_ratios = {}
    for pair_metric_key, metric_name in PAIR_METRICS:
        values = []
        for payload in multi_method_payloads:
            sep = payload["pairwise_analysis"]["method_separation"]
            if pair_metric_key in sep:
                values.append(float(sep[pair_metric_key]["ratio"]))
        pair_metric_ratios[pair_metric_key] = {
            "metric_name": metric_name,
            "median_ratio": median(values),
            "question_count": len(values),
        }

    question_rows = []
    for payload in question_payloads:
        method_count = len(payload["method_summaries"])
        style_counts = payload["style_analysis"]["style_counts"]
        pair_sep = payload["pairwise_analysis"]["method_separation"]
        question_rows.append(
            {
                "qid": payload["qid"],
                "topic": payload["question_idea"],
                "category": payload["category"],
                "correct_count": payload["correct_count"],
                "method_group_count": method_count,
                "style_split_method_count": int(payload["style_analysis"]["style_split_method_count"]),
                "style_counts": style_counts,
                "style_delta_er": payload["style_delta"]["raw_erank"] if payload["style_delta"] else 0.0,
                "style_delta_path": payload["style_delta"]["raw_path_sum"] if payload["style_delta"] else 0.0,
                "style_delta_er_per_token": payload["style_delta"]["er_per_token"] if payload["style_delta"] else 0.0,
                "style_delta_er_per_path": payload["style_delta"]["er_per_path"] if payload["style_delta"] else 0.0,
                "curve_cos_er": payload["curve_similarity"]["er_curve_cosine"] if payload["curve_similarity"] else 0.0,
                "curve_cos_path": payload["curve_similarity"]["path_curve_cosine"] if payload["curve_similarity"] else 0.0,
                "method_gap_correct": payload["method_gap_correct"],
                "traj_ratio": float(pair_sep["traj_dist_mean"]["ratio"]) if "traj_dist_mean" in pair_sep else 0.0,
                "late_traj_ratio": float(pair_sep["traj_dist_late"]["ratio"]) if "traj_dist_late" in pair_sep else 0.0,
                "endpoint_ratio": float(pair_sep["endpoint_dist"]["ratio"]) if "endpoint_dist" in pair_sep else 0.0,
                "endpoint_spread": payload["metric_spreads"]["raw_endpointcos_spread"],
                "id_spread": payload["metric_spreads"]["raw_id_spread"],
                "note": payload["status_note"],
            }
        )

    reward_design = {
        "selected_core_metric": "nearest-neighbor trajectory novelty among correct rollouts",
        "distance_formula": r"d_{\mathrm{traj}}(i,j)=\frac{1}{21}\sum_{t\in\{0,0.05,\dots,1\}}\left(1-\cos\!\big(h_i(t),h_j(t)\big)\right)",
        "novelty_formula": r"n_{\mathrm{NN}}(i,S_q)=\min_{j\in S_q\setminus\{i\}} d_{\mathrm{traj}}(i,j)",
        "intrinsic_formula": r"r_{\mathrm{int}}(i)=\mathbf{1}[r_{\mathrm{task}}(i)\ge\tau_q]\cdot \mathrm{clip}\!\left(n_{\mathrm{NN}}(i,S_q)-\delta_q,\,0,\,r_{\max}\right)",
        "grpo_total_reward": r"r_{\mathrm{total}}(i)=r_{\mathrm{task}}(i)+\lambda(t)\,r_{\mathrm{int}}(i)",
        "quality_gate": "Only correct or high-task-reward rollouts enter S_q; if |S_q| < 2 then r_int = 0.",
        "warmup_schedule": "Start lambda(t) near 0 and only raise it after task reward stabilizes.",
        "diagnostics_only": ["Raw ER", "Raw CosDistSum", "Raw Entropy", "Raw ID", "Raw Anisotropy", "EndpointCos"],
    }

    return {
        "question_count": len(question_payloads),
        "correct_answer_count": len(all_correct),
        "correct_question_count": len([payload for payload in question_payloads if payload["correct_count"] > 0]),
        "multi_method_question_count": len(multi_method_payloads),
        "detail_only_question_count": len(detail_only_payloads),
        "no_correct_question_count": len(no_correct_payloads),
        "style_split_question_count": len([payload for payload in question_payloads if payload["style_analysis"]["style_split_method_count"] > 0]),
        "style_split_method_count": sum(int(payload["style_analysis"]["style_split_method_count"]) for payload in question_payloads),
        "style_label_counts": dict(style_label_counts),
        "correlations": correlations,
        "style_correlations": style_correlations,
        "raw_positive_counts": raw_positive_counts,
        "normalized_positive_counts": normalized_positive_counts,
        "mean_curve_cos_er": mean([item["er_curve_cosine"] for item in curve_sims]),
        "mean_curve_cos_path": mean([item["path_curve_cosine"] for item in curve_sims]),
        "style_family_count": len(style_family_rows),
        "style_family_rows": style_family_rows,
        "scalar_evidence_rows": scalar_evidence_rows,
        "novelty_evidence_rows": novelty_evidence_rows,
        "pair_metric_ratios": pair_metric_ratios,
        "question_rows": question_rows,
        "top_multi_method_questions": sorted(
            [row for row in question_rows if row["category"] == "Multi-Method Correct"],
            key=lambda row: (row["traj_ratio"], row["late_traj_ratio"], row["endpoint_ratio"]),
            reverse=True,
        ),
        "reward_design": reward_design,
    }


def question_bullets(payload: dict) -> list[str]:
    bullets = []
    if payload["correct_count"] == 0:
        bullets.append("这题没有正确 rollout，因此不纳入 correct-only 探索奖励的主分析。")
        bullets.append("后续如果扩到 500 题，这类题更适合单独做 wrong-only failure mode 统计。")
        return bullets

    if payload["category"] == "Multi-Method Correct":
        bullets.append(
            f"这题属于多正确方法题，correct method gap={fmt(payload['method_gap_correct'], 4)}，"
            f"更适合观察真正的 method-level exploration。"
        )
    else:
        bullets.append("这题只有一个稳定的正确方法骨架，更适合观察同一 method 内部的 concise / standard / detailed 风格差异。")

    if payload["style_analysis"]["style_split_method_count"] > 0:
        style_counts = payload["style_analysis"]["style_counts"]
        bullets.append(
            f"这题有 `{payload['style_analysis']['style_split_method_count']}` 个 method family 通过了 style split 判定；"
            f"全题 style 计数为 Concise={style_counts.get('concise', 0)}, "
            f"Standard={style_counts.get('standard', 0)}, Detailed={style_counts.get('detailed', 0)}。"
        )

    if payload["style_delta"] is not None and payload["curve_similarity"] is not None:
        bullets.append(
            f"按新的 style 判定，Detailed 相比 Concise 的 raw ER delta={fmt(payload['style_delta']['raw_erank'])}，"
            f"raw CosDistSum delta={fmt(payload['style_delta']['raw_path_sum'])}；"
            f"但 ER/token delta={fmt(payload['style_delta']['er_per_token'], 4)}，"
            f"ER/Path delta={fmt(payload['style_delta']['er_per_path'], 4)}。"
        )
        bullets.append(
            f"Detailed vs Concise 的归一化 ER 曲线 cosine={fmt(payload['curve_similarity']['er_curve_cosine'], 5)}，"
            f"归一化 path 曲线 cosine={fmt(payload['curve_similarity']['path_curve_cosine'], 5)}，"
            "说明 style 差异更多是在拉长或展开同一条轨迹，而不是自动等价于新解法。"
        )

    spreads = payload["metric_spreads"]
    bullets.append(
        f"本题正确组内部 spread 最大的结构性指标是：ID={fmt(spreads['raw_id_spread'])}，"
        f"Entropy={fmt(spreads['raw_entropy_spread'])}，"
        f"Anisotropy={fmt(spreads['raw_anisotropy_spread'])}，"
        f"EndpointCos={fmt(spreads['raw_endpointcos_spread'])}。"
    )
    pair_sep = payload["pairwise_analysis"]["method_separation"]
    if pair_sep and "traj_dist_mean" in pair_sep:
        bullets.append(
            f"按 correct-only pairwise hidden distance 看，本题 between/within ratio: "
            f"TrajDist={fmt(pair_sep['traj_dist_mean']['ratio'], 3)}, "
            f"LateTrajDist={fmt(pair_sep['traj_dist_late']['ratio'], 3)}, "
            f"EndpointDist={fmt(pair_sep['endpoint_dist']['ratio'], 3)}。"
        )
    bullets.append(
        "reward 设计上，这题不能直接奖励 raw ER 或 raw CosDistSum。更稳妥的做法是只对正确 rollout 计算 prompt 内 trajectory novelty，"
        "把 ER / Entropy / ID / Anisotropy 留作诊断，而不是直接堆进奖励。"
    )
    return bullets


def group_summary_rows(group_summaries: list[dict]) -> list[list[str]]:
    rows = []
    for summary in group_summaries:
        rows.append(
            [
                escape_md(summary["group_code"]),
                escape_md(summary["group_name"]),
                escape_md(", ".join(f"A{x}" for x in summary["members"])),
                escape_md(summary["group_rule"]),
                fmt(summary["mean_response_tokens"]),
                fmt(summary["mean_text_steps"]),
                fmt(summary["mean_formula_steps"]),
                fmt(summary["mean_raw_erank"]),
                fmt(summary["mean_raw_entropy"]),
                fmt(summary["mean_raw_anisotropy"]),
                fmt(summary["mean_raw_id"]),
                fmt(summary["mean_raw_path_sum"]),
                fmt(summary["mean_raw_endpointcos"]),
                fmt(summary["mean_er_per_token"], 4),
                fmt(summary["mean_path_per_token"], 4),
                fmt(summary["mean_er_per_path"], 4),
                escape_md(summary.get("representative_excerpt", "")),
            ]
        )
    return rows


def method_pair_delta_rows(method_pair_deltas: list[dict]) -> list[list[str]]:
    rows = []
    for row in method_pair_deltas:
        rows.append(
            [
                escape_md(row["pair_label"]),
                fmt(row["mean_response_tokens"]),
                fmt(row["mean_raw_erank"]),
                fmt(row["mean_raw_entropy"]),
                fmt(row["mean_raw_anisotropy"]),
                fmt(row["mean_raw_id"]),
                fmt(row["mean_raw_path_sum"]),
                fmt(row["mean_raw_endpointcos"]),
                fmt(row["mean_er_per_token"], 4),
                fmt(row["mean_path_per_token"], 4),
                fmt(row["mean_er_per_path"], 4),
            ]
        )
    return rows


def progress_snapshot_rows(group_summaries: list[dict]) -> list[list[str]]:
    rows = []
    for summary in group_summaries:
        for row in summary["progress_rows"]:
            if float(row["progress"]) not in CHECKPOINT_SNAPSHOT_PROGRESS:
                continue
            rows.append(
                [
                    escape_md(summary["group_code"]),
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


def style_evidence_rows(correct_answers: list[dict]) -> list[list[str]]:
    rows = []
    for answer in correct_answers:
        rows.append(
            [
                f"A{answer['answer_index']}",
                escape_md(answer["method_group_code"]),
                fmt(answer["style_z_tokens"], 3),
                fmt(answer["style_z_text_steps"], 3),
                fmt(answer["style_z_formula_steps"], 3),
                fmt(answer["style_score"], 3),
                escape_md(answer["style_label"]),
                escape_md(answer["style_reason"]),
            ]
        )
    return rows


def pairwise_relation_rows(relation_summaries: list[dict]) -> list[list[str]]:
    rows = []
    for summary in relation_summaries:
        rows.append(
            [
                escape_md(summary["relation_label"]),
                str(summary["pair_count"]),
                fmt(summary["traj_dist_mean"], 4),
                fmt(summary["traj_dist_late"], 4),
                fmt(summary["traj_dist_peak"], 4),
                fmt(summary["endpoint_dist"], 4),
                fmt(summary["delta_raw_erank"]),
                fmt(summary["delta_raw_entropy"]),
                fmt(summary["delta_raw_anisotropy"]),
                fmt(summary["delta_raw_id"]),
                fmt(summary["delta_raw_path_sum"]),
                fmt(summary["delta_er_per_token"], 4),
            ]
        )
    return rows


def build_question_markdown(
    payload: dict,
    answer_progress_plot: Path | None,
    method_progress_plot: Path | None,
    style_progress_plot: Path | None,
    answer_metric_plot: Path | None,
) -> str:
    page_path = QUESTIONS_REPORT_DIR / f"{payload['qid']}.md"
    lines = []
    lines.append(f"# {payload['qid']} Correct-Only Exploration")
    lines.append("")
    lines.append("- 返回总览：[`../00_overview.md`](../00_overview.md)")
    lines.append("- 返回 reward 设计：[`../01_intrinsic_reward_design.md`](../01_intrinsic_reward_design.md)")
    lines.append(f"- 题目：{payload['question']}")
    lines.append(f"- 标准答案：`{payload['reference_answer']}`")
    lines.append(f"- 正确 rollout 数：`{payload['correct_count']}/8`")
    lines.append(f"- 题目类型：`{payload['category']}`")
    lines.append("")
    lines.append("## 1. 分析口径")
    lines.append("")
    lines.append(f"- 题意标签：{payload['question_idea']}")
    lines.append(f"- 题目备注：{payload['question_note']}")
    lines.append(f"- 本题关注点：{payload['status_note']}")
    if payload["root_fix_note"]:
        lines.append(f"- 根源修正：{payload['root_fix_note']}")
    lines.append("- 这份报告只看修正后的正确 rollout。")
    lines.append("- 指标全部沿用 raw token hidden trajectory 口径，不按 newline 分段。")
    lines.append("- PCA 轨迹图只作为可视化参照，仍使用 shared mean-pool before PCA 的原始图。")
    lines.append(f"- Style 判定：`{style_rule_text()}`")
    lines.append("")
    lines.append("## 2. 图和总表")
    lines.append("")
    lines.append(f"![{payload['qid']} original trajectory]({escape_md(relpath(payload['original_plot'], page_path))})")
    lines.append("")
    if answer_progress_plot is not None:
        lines.append(f"![{payload['qid']} correct answer progress]({escape_md(relpath(answer_progress_plot, page_path))})")
        lines.append("")
    if method_progress_plot is not None:
        lines.append(f"![{payload['qid']} correct method progress]({escape_md(relpath(method_progress_plot, page_path))})")
        lines.append("")
    if style_progress_plot is not None:
        lines.append(f"![{payload['qid']} correct style progress]({escape_md(relpath(style_progress_plot, page_path))})")
        lines.append("")
    if answer_metric_plot is not None:
        lines.append(f"![{payload['qid']} correct answer metrics]({escape_md(relpath(answer_metric_plot, page_path))})")
        lines.append("")

    if payload["correct_answers"]:
        answer_rows = []
        for answer in payload["correct_answers"]:
            answer_rows.append(
                [
                    f"A{answer['answer_index']}",
                    escape_md(answer["method_group_code"]),
                    escape_md(answer["style_label"]),
                    str(answer["response_tokens"]),
                    str(answer["text_step_count"]),
                    str(answer["formula_step_count"]),
                    fmt(answer["raw_erank"]),
                    fmt(answer["raw_entropy"]),
                    fmt(answer["raw_anisotropy"]),
                    fmt(answer["raw_id"]),
                    fmt(answer["raw_path_sum"]),
                    fmt(answer["raw_endpointcos"]),
                    fmt(answer["er_per_token"], 4),
                    fmt(answer["path_per_token"], 4),
                    fmt(answer["er_per_path"], 4),
                    fmt(answer["nn_traj_novelty"], 4),
                    fmt(answer["mean_traj_novelty"], 4),
                    escape_md(answer["text_preview"]),
                ]
            )
        lines.append(
            md_table(
                [
                    "A",
                    "Group",
                    "Style",
                    "Tok",
                    "TextStep",
                    "公式步",
                    "Raw ER",
                    "Raw Entropy",
                    "Raw Anisotropy",
                    "Raw ID",
                    "Raw CosDistSum",
                    "Raw EndpointCos",
                    "ER/token",
                    "Path/token",
                    "ER/Path",
                    "NNTrajNovelty",
                    "MeanTrajNovelty",
                    "原始文本片段",
                ],
                answer_rows,
            )
        )
        lines.append("")
    else:
        lines.append("这题没有正确 rollout，本页只保留基本信息和原始轨迹图。")
        lines.append("")

    lines.append("## 3. 正确方法组")
    lines.append("")
    if not payload["method_summaries"]:
        lines.append("本题没有正确方法组。")
        lines.append("")
    else:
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
                    "ER/token",
                    "Path/token",
                    "ER/Path",
                    "原始文本片段",
                ],
                group_summary_rows(payload["method_summaries"]),
            )
        )
        lines.append("")
        lines.append("### 方法组 progress 快照")
        lines.append("")
        lines.append(
            md_table(
                ["Group", "progress", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "EndpointCos"],
                progress_snapshot_rows(payload["method_summaries"]),
            )
        )
        lines.append("")
        if payload["method_pair_deltas"]:
            lines.append("### 方法组 pairwise delta")
            lines.append("")
            lines.append(
                md_table(
                    ["Pair", "Tok", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "EndpointCos", "ER/token", "Path/token", "ER/Path"],
                    method_pair_delta_rows(payload["method_pair_deltas"]),
                )
            )
            lines.append("")

    lines.append("## 4. Style Labels Within Method")
    lines.append("")
    if not payload["style_summaries"]:
        lines.append("本题没有正确 rollout，因此没有 style 分组。")
        lines.append("")
    else:
        style_counts = payload["style_analysis"]["style_counts"]
        lines.append(
            f"- Style counts：Concise=`{style_counts.get('concise', 0)}`，"
            f"Standard=`{style_counts.get('standard', 0)}`，"
            f"Detailed=`{style_counts.get('detailed', 0)}`。"
        )
        lines.append(
            f"- 通过 stable style split 的 method family 数：`{payload['style_analysis']['style_split_method_count']}`。"
        )
        lines.append("")
        lines.append("### 每条正确 rollout 的 style 证据")
        lines.append("")
        lines.append(
            md_table(
                ["A", "Group", "zTok", "zTextStep", "zFormulaStep", "StyleScore", "Style", "Reason"],
                style_evidence_rows(payload["correct_answers"]),
            )
        )
        lines.append("")
        lines.append("### Style 组均值")
        lines.append("")
        lines.append(
            md_table(
                [
                    "Style Group",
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
                    "ER/token",
                    "Path/token",
                    "ER/Path",
                    "原始文本片段",
                ],
                group_summary_rows(payload["style_summaries"]),
            )
        )
        lines.append("")
        lines.append("### Style progress 快照")
        lines.append("")
        lines.append(
            md_table(
                ["Style Group", "progress", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "EndpointCos"],
                progress_snapshot_rows(payload["style_summaries"]),
            )
        )
        lines.append("")
        if payload["style_delta"] is not None:
            lines.append("### Detailed minus Concise delta")
            lines.append("")
            lines.append(
                md_table(
                    ["Tok", "TextStep", "公式步", "Raw ER", "Raw Entropy", "Raw Anisotropy", "Raw ID", "Raw CosDistSum", "Raw EndpointCos", "ER/token", "Path/token", "ER/Path"],
                    [[
                        fmt(payload["style_delta"]["token_delta"]),
                        fmt(payload["style_delta"]["text_step_delta"]),
                        fmt(payload["style_delta"]["formula_step_delta"]),
                        fmt(payload["style_delta"]["raw_erank"]),
                        fmt(payload["style_delta"]["raw_entropy"]),
                        fmt(payload["style_delta"]["raw_anisotropy"]),
                        fmt(payload["style_delta"]["raw_id"]),
                        fmt(payload["style_delta"]["raw_path_sum"]),
                        fmt(payload["style_delta"]["raw_endpointcos"]),
                        fmt(payload["style_delta"]["er_per_token"], 4),
                        fmt(payload["style_delta"]["path_per_token"], 4),
                        fmt(payload["style_delta"]["er_per_path"], 4),
                    ]],
                )
            )
            lines.append("")
        if payload["curve_similarity"] is not None:
            lines.append("### Curve similarity")
            lines.append("")
            lines.append(
                md_table(
                    ["ER Curve Cosine", "Path Curve Cosine", "Concise Late ER Share", "Detailed Late ER Share", "Late ER Delta"],
                    [[
                        fmt(payload["curve_similarity"]["er_curve_cosine"], 5),
                        fmt(payload["curve_similarity"]["path_curve_cosine"], 5),
                        fmt(payload["curve_similarity"]["concise_late_er_share"], 4),
                        fmt(payload["curve_similarity"]["detailed_late_er_share"], 4),
                        fmt(payload["curve_similarity"]["late_er_delta"], 4),
                    ]],
                )
            )
            lines.append("")
        if payload["representative_concise"]:
            lines.append(f"- Representative Concise：{payload['representative_concise']}")
        if payload["representative_detailed"]:
            lines.append(f"- Representative Detailed：{payload['representative_detailed']}")
        lines.append("")

    lines.append("## 5. Pairwise Evidence")
    lines.append("")
    relation_rows = pairwise_relation_rows(payload["pairwise_analysis"]["relation_summaries"])
    if not relation_rows:
        lines.append("本题正确 rollout 不足 2 条，因此没有 pairwise evidence。")
        lines.append("")
    else:
        lines.append(
            md_table(
                [
                    "Relation",
                    "Pairs",
                    "TrajDist",
                    "LateTrajDist",
                    "PeakTrajDist",
                    "EndpointDist",
                    "dER",
                    "dEntropy",
                    "dAnisotropy",
                    "dID",
                    "dPath",
                    "dER/token",
                ],
                relation_rows,
            )
        )
        lines.append("")

    lines.append("## 6. A-level Raw Token Checkpoints")
    lines.append("")
    if not payload["correct_answers"]:
        lines.append("本题没有正确 rollout，因此不展开 A-level checkpoint 表。")
        lines.append("")
    else:
        for answer in payload["correct_answers"]:
            lines.append(f"### A{answer['answer_index']}")
            lines.append("")
            lines.append(f"- Group：`{answer['method_group_code']}`")
            lines.append(f"- Style：`{answer['style_label']}`")
            lines.append(f"- StyleScore：`{fmt(answer['style_score'], 3)}`")
            lines.append(f"- Pred / Ref：`{answer['predicted_answer']}` / `{payload['reference_answer']}`")
            lines.append(
                f"- Raw 指标：ER={fmt(answer['raw_erank'])}, Entropy={fmt(answer['raw_entropy'])}, "
                f"Anisotropy={fmt(answer['raw_anisotropy'])}, ID={fmt(answer['raw_id'])}, "
                f"CosDistSum={fmt(answer['raw_path_sum'])}, EndpointCos={fmt(answer['raw_endpointcos'])}"
            )
            lines.append(
                f"- Normalized 指标：ER/token={fmt(answer['er_per_token'], 4)}, "
                f"Path/token={fmt(answer['path_per_token'], 4)}, ER/Path={fmt(answer['er_per_path'], 4)}, "
                f"NNTrajNovelty={fmt(answer['nn_traj_novelty'], 4)}, "
                f"MeanTrajNovelty={fmt(answer['mean_traj_novelty'], 4)}, "
                f"MeanEndpointNovelty={fmt(answer['mean_endpoint_novelty'], 4)}"
            )
            lines.append(f"- 原始文本片段：{answer['text_preview']}")
            lines.append("")
            checkpoint_rows = []
            for row in answer["checkpoint_rows"]:
                checkpoint_rows.append(
                    [
                        str(row["checkpoint"]),
                        fmt(row["progress"], 2),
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

    lines.append("## 7. 本题规律与 Reward 启示")
    lines.append("")
    for bullet in question_bullets(payload):
        lines.append(f"- {bullet}")
    lines.append("")
    return "\n".join(lines)


def build_overview_markdown(
    question_payloads: list[dict],
    global_summary: dict,
    style_label_plot: Path,
    raw_delta_plot: Path,
    normalized_delta_plot: Path,
    length_corr_plot: Path,
    method_separation_plot: Path,
) -> str:
    page_path = REPORT_DIR / "00_overview.md"
    lines = []
    lines.append("# Correct-Only Raw Exploration 总览")
    lines.append("")
    lines.append(f"- 数据目录：`{BASE}`")
    lines.append(f"- 原始 raw-token 报告目录：`{RAW_TOKEN_REPORT_DIR}`")
    lines.append(f"- 修正版报告目录：`{REPORT_DIR}`")
    lines.append(f"- 题目数：`{global_summary['question_count']}`")
    lines.append(f"- 正确 rollout 总数：`{global_summary['correct_answer_count']}`")
    lines.append(f"- 有正确 rollout 的题数：`{global_summary['correct_question_count']}`")
    lines.append(f"- 多正确方法题数：`{global_summary['multi_method_question_count']}`")
    lines.append(f"- 单一正确方法题数：`{global_summary['detail_only_question_count']}`")
    lines.append(f"- 通过 stable style split 的题数：`{global_summary['style_split_question_count']}`")
    lines.append(f"- 通过 stable style split 的 method family 数：`{global_summary['style_split_method_count']}`")
    lines.append(f"- 无正确 rollout 题数：`{global_summary['no_correct_question_count']}`")
    lines.append("")
    lines.append("## 1. 这次修了什么")
    lines.append("")
    lines.append("- 旧版 `concise / detailed` 的确是错误的，因为它来自上游脚本的长度中位数硬切分，所以天然接近 50/50。")
    lines.append("- 这版不再沿用上游的对半切，而是在**同一 correct method family 内**重新计算 style score。")
    lines.append("- 只有当一个 method family 同时满足 `|g| >= 4`、`score_range >= 1.2`、且两端都出现时，才保留 `Concise / Detailed`；否则统一记为 `Standard`。")
    lines.append("- 因此这版的 style 标签不再追求“每题都分成两半”，而是只在证据足够时才分。")
    lines.append("")
    lines.append("## 2. Style 判定标准")
    lines.append("")
    lines.append("对同一 method family `g` 内的 rollout `i`，定义")
    lines.append("")
    lines.append("$$")
    lines.append("z_{\\mathrm{tok}}(i\\mid g)=\\frac{\\mathrm{Tok}_i-\\mu_{\\mathrm{Tok}}(g)}{\\sigma_{\\mathrm{Tok}}(g)+\\varepsilon},\\quad")
    lines.append("z_{\\mathrm{text}}(i\\mid g)=\\frac{\\mathrm{TextStep}_i-\\mu_{\\mathrm{TextStep}}(g)}{\\sigma_{\\mathrm{TextStep}}(g)+\\varepsilon},\\quad")
    lines.append("z_{\\mathrm{formula}}(i\\mid g)=\\frac{\\mathrm{FormulaStep}_i-\\mu_{\\mathrm{FormulaStep}}(g)}{\\sigma_{\\mathrm{FormulaStep}}(g)+\\varepsilon}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{StyleScore}(i\\mid g)=\\frac{z_{\\mathrm{tok}}(i\\mid g)+z_{\\mathrm{text}}(i\\mid g)+z_{\\mathrm{formula}}(i\\mid g)}{3}")
    lines.append("$$")
    lines.append("")
    lines.append("- 若 `StyleScore >= 0.8`，标为 `Detailed`。")
    lines.append("- 若 `StyleScore <= -0.8`，标为 `Concise`。")
    lines.append("- 其余标为 `Standard`。")
    lines.append("- 若一个 method family 不满足上面的稳定性条件，则该 family 全部记为 `Standard`。")
    lines.append("")
    lines.append(f"- 全部正确 rollout 的 style 计数：Concise=`{global_summary['style_label_counts'].get('Concise', 0)}`，Standard=`{global_summary['style_label_counts'].get('Standard', 0)}`，Detailed=`{global_summary['style_label_counts'].get('Detailed', 0)}`。")
    lines.append("")
    lines.append(f"![global style label distribution]({escape_md(relpath(style_label_plot, page_path))})")
    lines.append("")
    lines.append("## 3. 关键结论")
    lines.append("")
    lines.append(
        f"- 正确 rollout 上，raw ER 与 token 数相关系数为 `{fmt(global_summary['correlations']['raw_erank_vs_tokens'], 3)}`，"
        f"raw CosDistSum 与 token 数相关系数为 `{fmt(global_summary['correlations']['raw_path_sum_vs_tokens'], 3)}`。"
    )
    lines.append(
        f"- 相比之下，NN trajectory novelty 与 token 数相关系数为 `{fmt(global_summary['correlations']['nn_traj_novelty_vs_tokens'], 3)}`，"
        f"mean endpoint novelty 与 token 数相关系数为 `{fmt(global_summary['correlations']['mean_endpoint_novelty_vs_tokens'], 3)}`，"
        "说明 progress-normalized novelty 至少不像 raw ER / raw path 那样直接等价于长度。"
    )
    lines.append(
        f"- 在 `{global_summary['style_family_count']}` 个通过 stable split 的 method family 里，Detailed 的 raw ER 增大次数是 "
        f"`{global_summary['raw_positive_counts']['raw_erank']}/{global_summary['style_family_count']}`，"
        f"raw CosDistSum 增大次数是 `{global_summary['raw_positive_counts']['raw_path_sum']}/{global_summary['style_family_count']}`；"
        f"但 ER/token 增大次数是 `{global_summary['normalized_positive_counts']['er_per_token']}/{global_summary['style_family_count']}`，"
        f"ER/Path 增大次数是 `{global_summary['normalized_positive_counts']['er_per_path']}/{global_summary['style_family_count']}`。"
    )
    lines.append(
        f"- style-split family 上，Concise vs Detailed 的归一化 ER 曲线平均 cosine=`{fmt(global_summary['mean_curve_cos_er'], 5)}`，"
        f"归一化 path 曲线平均 cosine=`{fmt(global_summary['mean_curve_cos_path'], 5)}`。这说明“更详细”大多是在展开同一条解题轨迹，不等于在 hidden space 里走了另一条方法路径。"
    )
    lines.append(
        f"- 多方法题里，pairwise between/within median ratio 分别是：TrajDist=`{fmt(global_summary['pair_metric_ratios']['traj_dist_mean']['median_ratio'], 3)}`，"
        f"LateTrajDist=`{fmt(global_summary['pair_metric_ratios']['traj_dist_late']['median_ratio'], 3)}`，"
        f"EndpointDist=`{fmt(global_summary['pair_metric_ratios']['endpoint_dist']['median_ratio'], 3)}`。"
    )
    lines.append("")
    lines.append("## 4. 全局图")
    lines.append("")
    lines.append(f"![global raw style delta]({escape_md(relpath(raw_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global normalized style delta]({escape_md(relpath(normalized_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global length correlation]({escape_md(relpath(length_corr_plot, page_path))})")
    lines.append("")
    lines.append(f"![global method separation]({escape_md(relpath(method_separation_plot, page_path))})")
    lines.append("")
    lines.append("## 5. 候选指标证据表")
    lines.append("")
    scalar_rows = []
    for row in global_summary["scalar_evidence_rows"]:
        verdict = "Diagnostic Only"
        if row["metric_key"] in {"raw_erank", "raw_path_sum"}:
            verdict = "Reject: length/style proxy"
        scalar_rows.append(
            [
                escape_md(row["metric_name"]),
                fmt(row["corr_tokens"], 3),
                fmt(row["corr_style_score"], 3),
                f"{row['detailed_gt_concise_count']}/{row['style_family_count']}",
                fmt(row["median_method_ratio"], 3),
                verdict,
            ]
        )
    novelty_rows = []
    for row in global_summary["novelty_evidence_rows"]:
        verdict = "Keep"
        if row["metric_key"] != "nn_traj_novelty":
            verdict = "Secondary Diagnostic"
        novelty_rows.append(
            [
                escape_md(row["metric_name"]),
                fmt(row["corr_tokens"], 3),
                fmt(row["corr_style_score"], 3),
                fmt(row["median_method_ratio"], 3),
                verdict,
            ]
        )
    lines.append("### Scalar 指标")
    lines.append("")
    lines.append(
        md_table(
            ["Metric", "corr(tokens)", "corr(style_score)", "Detailed>Concise", "Median Between/Within", "Verdict"],
            scalar_rows,
        )
    )
    lines.append("")
    lines.append("### Novelty 指标")
    lines.append("")
    lines.append(
        md_table(
            ["Metric", "corr(tokens)", "corr(style_score)", "Median Between/Within", "Verdict"],
            novelty_rows,
        )
    )
    lines.append("")
    lines.append("## 6. 逐题索引")
    lines.append("")
    question_rows = []
    for row in global_summary["question_rows"]:
        style_counts = row["style_counts"]
        question_rows.append(
            [
                f"[{row['qid']}](questions/{row['qid']}.md)",
                escape_md(row["topic"]),
                escape_md(row["category"]),
                str(row["correct_count"]),
                str(row["method_group_count"]),
                str(row["style_split_method_count"]),
                f"{style_counts.get('concise', 0)}/{style_counts.get('standard', 0)}/{style_counts.get('detailed', 0)}",
                fmt(row["style_delta_er"]),
                fmt(row["style_delta_path"]),
                fmt(row["style_delta_er_per_token"], 4),
                fmt(row["style_delta_er_per_path"], 4),
                fmt(row["curve_cos_er"], 5),
                fmt(row["traj_ratio"], 3),
                fmt(row["late_traj_ratio"], 3),
                fmt(row["endpoint_ratio"], 3),
                escape_md(row["note"]),
            ]
        )
    lines.append(
        md_table(
            [
                "题号",
                "题型",
                "类别",
                "正确",
                "方法组数",
                "StyleSplit Methods",
                "C/S/D",
                "Style dER",
                "Style dPath",
                "Style dER/token",
                "Style dER/Path",
                "ER Curve Cos",
                "TrajRatio",
                "LateTrajRatio",
                "EndpointRatio",
                "备注",
            ],
            question_rows,
        )
    )
    lines.append("")
    lines.append("## 7. 对 Reward 的直接启发")
    lines.append("")
    lines.append("- `Raw ER` 和 `Raw CosDistSum` 继续保留在分析报告里，但它们的证据更像“展开度 / 冗长度代理”，不该直接进 reward。")
    lines.append("- `Entropy / ID / Anisotropy / EndpointCos` 这组量在题内有时有用，但跨 12 题并不稳定，更适合作诊断而不是硬堆到奖励。")
    lines.append("- 这版最终保留的核心探索信号只有一个：correct-only 的 `NN trajectory novelty`。")
    lines.append("- 也就是说，reward 要奖的是“在正确集合里离已有正确轨迹有多远”，而不是“ER 大不大”“答案长不长”。")
    lines.append("")
    lines.append("## 8. 代表题")
    lines.append("")
    top_rows = global_summary["top_multi_method_questions"][:4]
    for row in top_rows:
        lines.append(
            f"- [{row['qid']}](questions/{row['qid']}.md)：TrajRatio={fmt(row['traj_ratio'],3)}，"
            f"LateTrajRatio={fmt(row['late_traj_ratio'],3)}，EndpointRatio={fmt(row['endpoint_ratio'],3)}。"
        )
    lines.append("")
    return "\n".join(lines)


def build_reward_markdown(
    global_summary: dict,
    raw_delta_plot: Path,
    normalized_delta_plot: Path,
    length_corr_plot: Path,
    method_separation_plot: Path,
) -> str:
    page_path = REPORT_DIR / "01_intrinsic_reward_design.md"
    rd = global_summary["reward_design"]
    lines = []
    lines.append("# Intrinsic Reward 设计")
    lines.append("")
    lines.append("- 返回总览：[`00_overview.md`](00_overview.md)")
    lines.append("")
    lines.append("## 1. 指标定义")
    lines.append("")
    lines.append("对某条正确 rollout 的 raw response hidden states 记为")
    lines.append("")
    lines.append("$$")
    lines.append("H_i=[h_{i,1},\\dots,h_{i,T_i}]\\in \\mathbb{R}^{T_i\\times d}")
    lines.append("$$")
    lines.append("")
    lines.append("设 `H_i` 的奇异值为 `\\sigma_1,\\dots,\\sigma_r`，则这次报告里几个结构指标的实现口径是：")
    lines.append("")
    lines.append("$$")
    lines.append("p_k=\\frac{\\sigma_k^2}{\\sum_j \\sigma_j^2},\\qquad")
    lines.append("q_k=\\frac{\\sigma_k}{\\sum_j \\sigma_j}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{Entropy}(H_i)=-\\sum_k p_k\\log p_k")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{ER}(H_i)=\\exp\\!\\left(-\\sum_k q_k\\log q_k\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{Anisotropy}(H_i)=\\frac{\\sigma_1^2}{\\sum_j \\sigma_j^2}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{CosDistSum}(H_i)=\\sum_{t=2}^{T_i}\\left(1-\\cos(h_{i,t},h_{i,t-1})\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("其中 `ID` 使用 2-NN 距离比的 MLE slope 实现，`EndpointCos` 是最终 hidden endpoint 到同题其他 rollout endpoint 的 cosine distance。")
    lines.append("")
    lines.append("## 2. 为什么这次不再把很多指标硬堆进奖励")
    lines.append("")
    lines.append(
        f"- 在这 12 题的正确 rollout 上，`corr(tokens, raw ER)={fmt(global_summary['correlations']['raw_erank_vs_tokens'],3)}`，"
        f"`corr(tokens, raw CosDistSum)={fmt(global_summary['correlations']['raw_path_sum_vs_tokens'],3)}`。"
    )
    lines.append(
        f"- 在 `{global_summary['style_family_count']}` 个 stable style family 里，Detailed 相比 Concise，raw ER 增大次数是 "
        f"`{global_summary['raw_positive_counts']['raw_erank']}/{global_summary['style_family_count']}`，"
        f"raw CosDistSum 增大次数是 `{global_summary['raw_positive_counts']['raw_path_sum']}/{global_summary['style_family_count']}`，"
        f"但 ER/token 增大次数只有 `{global_summary['normalized_positive_counts']['er_per_token']}/{global_summary['style_family_count']}`。"
    )
    lines.append(
        f"- `corr(tokens, NN Traj Novelty)={fmt(global_summary['correlations']['nn_traj_novelty_vs_tokens'],3)}`，"
        f"`corr(style_score, NN Traj Novelty)={fmt(global_summary['style_correlations']['nn_traj_novelty_vs_style_score'],3)}`，"
        "说明 trajectory novelty 至少没有像 raw ER 那样直接塌缩成长度代理。"
    )
    lines.append("")
    lines.append("## 3. 证据图")
    lines.append("")
    lines.append(f"![global style delta raw]({escape_md(relpath(raw_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global style delta normalized]({escape_md(relpath(normalized_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global length correlation]({escape_md(relpath(length_corr_plot, page_path))})")
    lines.append("")
    lines.append(f"![global method separation]({escape_md(relpath(method_separation_plot, page_path))})")
    lines.append("")
    lines.append("## 4. 候选指标证据表")
    lines.append("")
    scalar_rows = []
    for row in global_summary["scalar_evidence_rows"]:
        verdict = "Diagnostic Only"
        if row["metric_key"] in {"raw_erank", "raw_path_sum"}:
            verdict = "Reject"
        scalar_rows.append(
            [
                escape_md(row["metric_name"]),
                fmt(row["corr_tokens"], 3),
                fmt(row["corr_style_score"], 3),
                f"{row['detailed_gt_concise_count']}/{row['style_family_count']}",
                fmt(row["median_method_ratio"], 3),
                verdict,
            ]
        )
    novelty_rows = []
    for row in global_summary["novelty_evidence_rows"]:
        verdict = "Selected" if row["metric_key"] == "nn_traj_novelty" else "Secondary"
        novelty_rows.append(
            [
                escape_md(row["metric_name"]),
                fmt(row["corr_tokens"], 3),
                fmt(row["corr_style_score"], 3),
                fmt(row["median_method_ratio"], 3),
                verdict,
            ]
        )
    lines.append("### Scalar 指标")
    lines.append("")
    lines.append(
        md_table(
            ["Metric", "corr(tokens)", "corr(style_score)", "Detailed>Concise", "Median Between/Within", "Decision"],
            scalar_rows,
        )
    )
    lines.append("")
    lines.append("### Novelty 指标")
    lines.append("")
    lines.append(
        md_table(
            ["Metric", "corr(tokens)", "corr(style_score)", "Median Between/Within", "Decision"],
            novelty_rows,
        )
    )
    lines.append("")
    lines.append("## 5. 最终保留的 reward")
    lines.append("")
    lines.append("这次我不再把很多指标相加。最后只保留一个核心探索信号：`NN trajectory novelty`。")
    lines.append("")
    lines.append("定义 shared-progress trajectory distance：")
    lines.append("")
    lines.append("$$")
    lines.append(rd["distance_formula"])
    lines.append("$$")
    lines.append("")
    lines.append("其中 `h_i(t)` 是 rollout `i` 在 shared progress `t \\in \\{0,0.05,\\dots,1\\}` 处取到的 hidden state。")
    lines.append("")
    lines.append("定义 prompt 内正确集合的最近邻 novelty：")
    lines.append("")
    lines.append("$$")
    lines.append(rd["novelty_formula"])
    lines.append("$$")
    lines.append("")
    lines.append("最终 intrinsic reward：")
    lines.append("")
    lines.append("$$")
    lines.append(rd["intrinsic_formula"])
    lines.append("$$")
    lines.append("")
    lines.append("总 reward：")
    lines.append("")
    lines.append("$$")
    lines.append(rd["grpo_total_reward"])
    lines.append("$$")
    lines.append("")
    lines.append("- quality gate：只让正确或高 task-reward rollout 进入 `S_q`。")
    lines.append(f"- 规则：{rd['quality_gate']}")
    lines.append(f"- warmup：{rd['warmup_schedule']}")
    lines.append("")
    lines.append("## 6. 为什么只留这一个信号")
    lines.append("")
    lines.append("- `Raw ER / Raw CosDistSum`：长度相关太强，且对 style 很敏感，不能当探索奖励。")
    lines.append("- `Entropy / ID / Anisotropy / EndpointCos`：可用于解释轨迹，但跨题不稳定，直接堆进去只会让奖励变成大杂烩。")
    lines.append("- `NN trajectory novelty`：它直接回答“这条正确 rollout 相对已有正确 rollout 是否真的走了另一条 hidden trajectory”，语义最贴近探索。")
    lines.append("")
    lines.append("## 7. 训练时要监控什么")
    lines.append("")
    lines.append("- `mean task reward`")
    lines.append("- `accepted correct ratio`")
    lines.append("- `mean nn trajectory novelty inside accepted set`")
    lines.append("- `style label counts`")
    lines.append("- `raw ER / raw CosDistSum vs tokens`")
    lines.append("- `between/within trajectory ratio on held-out prompts`")
    lines.append("")
    return "\n".join(lines)


def build_readme() -> str:
    lines = []
    lines.append("# Correct-Only Exploration Report")
    lines.append("")
    lines.append("- 总览：[`00_overview.md`](00_overview.md)")
    lines.append("- Reward 设计：[`01_intrinsic_reward_design.md`](01_intrinsic_reward_design.md)")
    lines.append("- 逐题页：[`questions/`](questions)")
    lines.append("- 图：[`plots/`](plots)")
    lines.append("- 数据：[`report_data/`](report_data)")
    lines.append("")
    return "\n".join(lines)


def build_todo() -> str:
    return "\n".join(
        [
            "# Todo",
            "",
            "1. 只保留修正后标签下的正确 rollout。",
            "2. 不再用长度中位数硬切 concise/detailed，改成 method 内 style score 判定。",
            "3. 逐题补上 style 证据表、pairwise hidden-distance 证据表和题内规律。",
            "4. 把 intrinsic reward 收缩到单一核心信号，并补齐公式、图和证据表。",
            "",
        ]
    )


def main() -> None:
    ensure_dirs()
    question_payloads = []
    for question_file in sorted(RAW_TOKEN_DATA_DIR.glob("question_*.json")):
        qid = question_file.stem
        payload = build_question_payload(qid)
        question_payloads.append(payload)

        answer_progress_plot = save_correct_answer_progress_grid(payload)
        method_progress_plot = save_correct_method_progress_grid(payload)
        style_progress_plot = save_correct_style_progress_grid(payload)
        answer_metric_plot = save_correct_answer_metric_bars(payload)

        write_text(
            QUESTIONS_REPORT_DIR / f"{qid}.md",
            build_question_markdown(
                payload,
                answer_progress_plot,
                method_progress_plot,
                style_progress_plot,
                answer_metric_plot,
            ),
        )
        write_text(DATA_DIR / f"{qid}.json", json.dumps(serialize_question_payload(payload), ensure_ascii=False, indent=2))

    global_summary = compute_global_summary(question_payloads)
    style_label_plot = save_global_style_label_distribution_plot(question_payloads)
    raw_delta_plot = save_global_style_delta_raw_plot(question_payloads)
    normalized_delta_plot = save_global_style_delta_normalized_plot(question_payloads)
    length_corr_plot = save_global_length_correlation_plot(question_payloads)
    method_separation_plot = save_global_method_separation_plot(question_payloads)

    write_text(
        REPORT_DIR / "00_overview.md",
        build_overview_markdown(
            question_payloads,
            global_summary,
            style_label_plot,
            raw_delta_plot,
            normalized_delta_plot,
            length_corr_plot,
            method_separation_plot,
        ),
    )
    write_text(
        REPORT_DIR / "01_intrinsic_reward_design.md",
        build_reward_markdown(
            global_summary,
            raw_delta_plot,
            normalized_delta_plot,
            length_corr_plot,
            method_separation_plot,
        ),
    )
    write_text(REPORT_DIR / "README.md", build_readme())
    write_text(REPORT_DIR / "TODO.md", build_todo())
    write_text(DATA_DIR / "global_summary.json", json.dumps(global_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
