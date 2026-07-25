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

REPORT_DIR = PARENT_REPORT_DIR / "pairwise_metric_deep_report_20260406"
QUESTIONS_REPORT_DIR = REPORT_DIR / "questions"
PLOTS_DIR = REPORT_DIR / "plots"
DATA_DIR = REPORT_DIR / "report_data"
GLOBAL_PATTERNS_PAGE = REPORT_DIR / "02_global_style_and_structure_patterns.md"
ENDPOINT_PAGE = REPORT_DIR / "03_pairwise_and_endpoint_evidence.md"
REWARD_PAGE = REPORT_DIR / "04_intrinsic_reward_design.md"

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

RELATION_COLORS = {
    "different_method": "#E45756",
    "same_method_same_style": "#54A24B",
    "same_method_concise_vs_detailed": "#F58518",
    "same_method_with_standard": "#4C78A8",
}

PROGRESS_METRICS = [
    ("prefix_erank", "ER"),
    ("prefix_entropy", "Entropy"),
    ("prefix_anisotropy", "Anisotropy"),
    ("prefix_id", "ID"),
    ("prefix_cosdissum", "CosDistSum"),
]

PROGRESS_PEERDIST_METRIC = ("progress_endpointcos", "PeerDist@p")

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
    ("raw_endpointcos", "Final EndpointDist"),
    ("er_per_token", "ER/token"),
    ("er_per_path", "ER/Path"),
]

NOVELTY_EVIDENCE_METRICS = [
    ("nn_traj_novelty", "NN Traj Novelty"),
    ("mean_traj_novelty", "Mean Traj Novelty"),
    ("mean_endpoint_novelty", "Mean Endpoint Novelty"),
]

QUESTION_FOCUS_CN = {
    "question_00000": "重点看两种正确方法的 hidden 轨迹差异，以及 Group A 内部 concise / detailed 的拉长效应。",
    "question_00001": "只有一个正确方法，重点看更短和更长的极坐标解释在结构指标上怎样变化。",
    "question_00002": "这题没有正确 rollout，本报告只保留背景与原图，不把它纳入正确探索规律。",
    "question_00003": "正确答案只有一个稳定方法组，观察是否真的存在 style 层次，而不是强行切分。",
    "question_00004": "这是典型的单方法 detail 题，适合看 Entropy / Anisotropy / ID 在同方法内部的变化。",
    "question_00005": "同时存在两种正确语义骨架，重点比较方法差异和 Group A 内部 style 差异。",
    "question_00006": "同一 method 下有明显的列因子详细程度差异，适合看 raw ER / path 与结构指标的分工。",
    "question_00007": "虽然有多种正确写法，但它们在 hidden 轨迹上的方法分离并不总是稳定，需要具体看 pairwise ratio。",
    "question_00008": "这是最像 productive exploration 的题，重点看不同正确方法在 trajectory 和 endpoint 上是否真正分开。",
    "question_00009": "这题没有正确 rollout，本报告不把它用于正确探索奖励结论。",
    "question_00010": "单方法、强 style 差异题，适合验证“更详细是否只是把同一条轨迹拉长”。",
    "question_00011": "单方法、终点稳定题，重点看更详细是否提升结构展开，还是只增加长度。",
}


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
        for metric_key, _title in PROGRESS_METRICS + [PROGRESS_PEERDIST_METRIC]:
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


def category_cn(category: str) -> str:
    return {
        "No Correct Rollout": "无正确 rollout",
        "Detail Only": "单一正确方法题",
        "Multi-Method Correct": "多正确方法题",
    }.get(category, category)


def style_rule_text() -> str:
    return (
        "在同一正确方法组 g 内，先计算 "
        "style_score=(z_tok+z_textstep+z_formulastep)/3。"
        f"只有当 |g|>={STYLE_MIN_GROUP_SIZE}、score_range>={STYLE_MIN_SCORE_RANGE}，"
        "并且 concise 与 detailed 两端都真实出现时，才保留这组的 style 切分；"
        "否则该方法组全部记为 Standard。"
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
                answer["style_reason"] = f"{method_group_code}: 成员数<{STYLE_MIN_GROUP_SIZE}，不足以稳定切分"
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
                answer["style_reason"] = f"{method_group_code}: style_score 范围<{STYLE_MIN_SCORE_RANGE}"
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
                answer["style_reason"] = f"{method_group_code}: concise 与 detailed 两端没有同时出现"
            continue

        style_split_method_count += 1
        for answer, style_code in zip(ordered, provisional_codes):
            answer["style_code"] = style_code
            answer["style_label"] = STYLE_LABELS[style_code]
            answer["style_reason"] = f"{method_group_code}: 依据 style_score 阈值切分"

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
        "different_method": "不同方法",
        "same_method_same_style": "同方法同风格",
        "same_method_concise_vs_detailed": "同方法下 concise 对 detailed",
        "same_method_with_standard": "同方法且含 standard",
    }[code]


def pair_relation_plot_label(code: str) -> str:
    return {
        "different_method": "DifferentMethod",
        "same_method_same_style": "SameMethodSameStyle",
        "same_method_concise_vs_detailed": "SameMethodCvsD",
        "same_method_with_standard": "SameMethodWithStd",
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
            "pair_label": f"A{left_idx}-A{right_idx}",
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
            values = [float(row[metric_key]) for row in rows]
            summary[metric_key] = mean(values)
            summary[f"{metric_key}_median"] = median(values)
            summary[f"{metric_key}_min"] = min(values) if values else 0.0
            summary[f"{metric_key}_max"] = max(values) if values else 0.0
        relation_summaries.append(summary)

    different_rows = relation_groups.get("different_method", [])
    same_method_rows = relation_groups.get("same_method_same_style", []) + relation_groups.get("same_method_concise_vs_detailed", []) + relation_groups.get("same_method_with_standard", [])
    method_separation = {}
    for metric_key, _title in PAIR_METRICS:
        within_values = [float(row[metric_key]) for row in same_method_rows]
        between_values = [float(row[metric_key]) for row in different_rows]
        within_mean = mean(within_values)
        between_mean = mean(between_values)
        within_median = median(within_values)
        between_median = median(between_values)
        method_separation[metric_key] = {
            "within_count": len(within_values),
            "between_count": len(between_values),
            "within_values": within_values,
            "between_values": between_values,
            "within_mean": within_mean,
            "between_mean": between_mean,
            "mean_gap": between_mean - within_mean,
            "mean_ratio": (between_mean / within_mean) if within_mean > 0 else 0.0,
            "within_median": within_median,
            "between_median": between_median,
            "median_gap": between_median - within_median,
            "median_ratio": (between_median / within_median) if within_median > 0 else 0.0,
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
            "raw_erank_spread": 0.0,
            "raw_path_sum_spread": 0.0,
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
        "raw_erank_spread": spread("raw_erank"),
        "raw_path_sum_spread": spread("raw_path_sum"),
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
        "question_focus_cn": QUESTION_FOCUS_CN[qid],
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
        ax.set_title(f"{payload['qid']} Correct Rollout Progress | {title}")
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
        ax.set_title(f"{payload['qid']} Method Mean Progress | {title}")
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
        ax.set_title(f"{payload['qid']} Style Mean Progress | {title}")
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
        ax.set_title(f"{payload['qid']} Final Metrics | {title}")
        ax.grid(axis="y", alpha=0.25)
        for idx, value in enumerate(ys):
            ax.text(idx, value, fmt(value, 2), ha="center", va="bottom", fontsize=7)
    out = PLOTS_DIR / f"{payload['qid']}_correct_answer_metric_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_correct_progress_peer_distance_plot(payload: dict) -> Path | None:
    if not payload["correct_answers"]:
        return None
    color_map = unique_group_color_map(payload)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for answer in payload["correct_answers"]:
        xs = [float(row["progress"]) for row in answer["checkpoint_rows"]]
        ys = [float(row[PROGRESS_PEERDIST_METRIC[0]]) for row in answer["checkpoint_rows"]]
        label = f"A{answer['answer_index']} | {answer['method_group_code']} | {answer['style_label']}"
        axes[0].plot(
            xs,
            ys,
            marker="o",
            linewidth=1.6,
            markersize=3,
            color=color_map[answer["method_group_code"]],
            linestyle=STYLE_LINESTYLES[answer["style_label"]],
            label=label,
        )
    for summary in payload["style_summaries"]:
        label = summary["group_code"]
        xs = [float(row["progress"]) for row in summary["progress_rows"]]
        ys = [float(row[PROGRESS_PEERDIST_METRIC[0]]) for row in summary["progress_rows"]]
        axes[1].plot(
            xs,
            ys,
            marker="o",
            linewidth=2.0,
            markersize=4,
            color=STYLE_COLORS[label],
            linestyle=STYLE_LINESTYLES[label],
            label=label,
        )
    axes[0].set_title(f"{payload['qid']} Answer PeerDist@p")
    axes[1].set_title(f"{payload['qid']} Style Mean PeerDist@p")
    for ax in axes:
        ax.set_xlabel("Progress")
        ax.set_ylabel("PeerDist@p")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_progress_peer_distance.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_correct_final_endpoint_plot(payload: dict) -> Path | None:
    if not payload["correct_answers"]:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    labels = [f"A{answer['answer_index']}" for answer in payload["correct_answers"]]
    xs = np.arange(len(labels))
    answer_colors = [unique_group_color_map(payload)[answer["method_group_code"]] for answer in payload["correct_answers"]]
    answer_vals = [float(answer["raw_endpointcos"]) for answer in payload["correct_answers"]]
    axes[0].bar(xs, answer_vals, color=answer_colors)
    axes[0].set_xticks(xs, labels)
    axes[0].set_title(f"{payload['qid']} Final EndpointDist by Answer")
    axes[0].grid(axis="y", alpha=0.25)

    style_summaries = payload["style_summaries"]
    s_labels = [summary["group_code"] for summary in style_summaries]
    s_xs = np.arange(len(s_labels))
    s_vals = [float(summary["mean_raw_endpointcos"]) for summary in style_summaries]
    s_colors = [STYLE_COLORS[label] for label in s_labels]
    axes[1].bar(s_xs, s_vals, color=s_colors)
    axes[1].set_xticks(s_xs, s_labels)
    axes[1].set_title(f"{payload['qid']} Final EndpointDist by Style")
    axes[1].grid(axis="y", alpha=0.25)
    out = PLOTS_DIR / f"{payload['qid']}_final_endpoint.png"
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
    ax.set_ylabel("StyleScore")
    ax.set_title("StyleScore Within Method Groups")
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
        ax.set_title(f"Detailed - Concise | {title}")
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
        ax.set_title(f"Detailed - Concise | {title}")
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
        ("nn_traj_novelty", "NN Trajectory Novelty vs Tokens", "#54A24B"),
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


def save_global_method_mean_comparison_plot(question_payloads: list[dict]) -> Path:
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
                "traj_within": float(sep["traj_dist_mean"]["within_mean"]),
                "traj_between": float(sep["traj_dist_mean"]["between_mean"]),
                "late_within": float(sep["traj_dist_late"]["within_mean"]),
                "late_between": float(sep["traj_dist_late"]["between_mean"]),
                "endpoint_within": float(sep["endpoint_dist"]["within_mean"]),
                "endpoint_between": float(sep["endpoint_dist"]["between_mean"]),
            }
        )
    if not rows:
        rows = [
            {
                "qid": "none",
                "traj_within": 0.0,
                "traj_between": 0.0,
                "late_within": 0.0,
                "late_between": 0.0,
                "endpoint_within": 0.0,
                "endpoint_between": 0.0,
            }
        ]
    labels = [row["qid"] for row in rows]
    xs = np.arange(len(labels))
    width = 0.35
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), constrained_layout=True)
    metric_specs = [
        ("traj_within", "traj_between", "TrajDist"),
        ("late_within", "late_between", "LateTrajDist"),
        ("endpoint_within", "endpoint_between", "EndpointDist"),
    ]
    for ax, (within_key, between_key, title) in zip(axes, metric_specs):
        within_vals = [float(row[within_key]) for row in rows]
        between_vals = [float(row[between_key]) for row in rows]
        ax.bar(xs - width / 2, within_vals, width=width, color="#4C78A8", label="Within")
        ax.bar(xs + width / 2, between_vals, width=width, color="#E45756", label="Between")
        ax.set_xticks(xs, labels, rotation=45, ha="right")
        ax.set_title(f"Within vs Between Mean | {title}")
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    out = PLOTS_DIR / "global_method_within_between_means.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_question_pairwise_distance_plot(payload: dict) -> Path | None:
    pair_rows = payload["pairwise_analysis"]["pair_rows"]
    if not pair_rows:
        return None
    labels = [row["pair_label"] for row in pair_rows]
    xs = np.arange(len(labels))
    colors = [RELATION_COLORS[row["relation_code"]] for row in pair_rows]
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), constrained_layout=True)
    metric_specs = [
        ("traj_dist_mean", "TrajDist"),
        ("traj_dist_late", "LateTrajDist"),
        ("endpoint_dist", "EndpointDist"),
    ]
    for ax, (metric_key, title) in zip(axes, metric_specs):
        ys = [float(row[metric_key]) for row in pair_rows]
        ax.bar(xs, ys, color=colors)
        ax.set_xticks(xs, labels, rotation=45, ha="right")
        ax.set_title(f"{payload['qid']} Pairwise Raw Values | {title}")
        ax.grid(axis="y", alpha=0.25)
    legend_handles = [
        plt.Line2D([0], [0], color=color, lw=6, label=pair_relation_plot_label(code))
        for code, color in RELATION_COLORS.items()
        if any(row["relation_code"] == code for row in pair_rows)
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False)
    out = PLOTS_DIR / f"{payload['qid']}_pairwise_distance_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_question_pairwise_ratio_plot(payload: dict) -> Path | None:
    sep = payload["pairwise_analysis"]["method_separation"]
    if not sep or len(payload["method_summaries"]) < 2:
        return None
    metric_specs = [
        ("traj_dist_mean", "TrajDist"),
        ("traj_dist_late", "LateTrajDist"),
        ("endpoint_dist", "EndpointDist"),
        ("delta_raw_erank", "dER"),
        ("delta_raw_entropy", "dEntropy"),
        ("delta_raw_anisotropy", "dAnisotropy"),
        ("delta_raw_id", "dID"),
        ("delta_raw_path_sum", "dPath"),
        ("delta_er_per_token", "dER/token"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(18, 14), constrained_layout=True)
    for ax, (metric_key, title) in zip(axes.flat, metric_specs):
        row = sep[metric_key]
        values = [float(row["within_mean"]), float(row["between_mean"])]
        ax.bar([0, 1], values, color=["#4C78A8", "#E45756"])
        ax.set_xticks([0, 1], ["Within", "Between"])
        ax.axhline(values[0], color="#4C78A8", linewidth=0.8, alpha=0.35)
        ax.set_title(f"{payload['qid']} | {title}")
        ax.grid(axis="y", alpha=0.25)
        ax.text(
            0.5,
            max(values) if values else 0.0,
            f"mean ratio={fmt(row['mean_ratio'], 3)}\nmedian ratio={fmt(row['median_ratio'], 3)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    out = PLOTS_DIR / f"{payload['qid']}_pairwise_within_between.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_style_curve_plot(global_summary: dict) -> Path:
    style_curve_means = global_summary["style_curve_means"]
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)
    metric_list = PROGRESS_METRICS + [PROGRESS_PEERDIST_METRIC]
    for ax, (metric_key, title) in zip(axes.flat, metric_list):
        for label in ["Concise", "Standard", "Detailed"]:
            frac_map = style_curve_means.get(label, {})
            if not frac_map:
                continue
            xs = [float(frac) for frac in CHECKPOINT_SNAPSHOT_PROGRESS if str(frac) in frac_map]
            ys = [float(frac_map[str(frac)][metric_key]) for frac in xs]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.0,
                markersize=4,
                color=STYLE_COLORS[label],
                linestyle=STYLE_LINESTYLES[label],
                label=label,
            )
        ax.set_title(f"Family-Equal Mean | {title}")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, frameon=False)
    out = PLOTS_DIR / "global_style_family_equal_curves.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_style_delta_progress_plot(global_summary: dict) -> Path:
    delta_map = global_summary["style_progress_delta_summary"]
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), constrained_layout=True)
    metric_list = [
        ("prefix_erank", "dER"),
        ("prefix_entropy", "dEntropy"),
        ("prefix_anisotropy", "dAnisotropy"),
        ("prefix_id", "dID"),
        ("prefix_cosdissum", "dCosDistSum"),
        (PROGRESS_PEERDIST_METRIC[0], "dPeerDist@p"),
    ]
    for ax, (metric_key, title) in zip(axes.flat, metric_list):
        frac_map = delta_map.get(metric_key, {})
        xs = [float(frac) for frac in CHECKPOINT_SNAPSHOT_PROGRESS if str(frac) in frac_map]
        ys = [float(frac_map[str(frac)]["mean_delta"]) for frac in xs]
        ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=4, color="#4C78A8")
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_title(f"Detailed - Concise | {title}")
        ax.set_xlabel("Progress")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    out = PLOTS_DIR / "global_style_delta_progress.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_global_endpoint_pattern_plot(global_summary: dict) -> Path:
    family_rows = global_summary["endpoint_family_rows"]
    if not family_rows:
        family_rows = [{"qid": "none", "method_group_code": "Group A", "endpoint_delta": 0.0}]
    labels = [f"{row['qid']}|{row['method_group_code'].replace('Group ', 'G')}" for row in family_rows]
    xs = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), constrained_layout=True)
    axes[0].bar(xs, [float(row["endpoint_delta"]) for row in family_rows], color="#4C78A8")
    axes[0].axhline(0.0, color="black", linewidth=1)
    axes[0].set_xticks(xs, labels, rotation=45, ha="right")
    axes[0].set_title("Detailed - Concise | Final EndpointDist")
    axes[0].grid(axis="y", alpha=0.25)

    style_means = global_summary["pooled_style_endpoint_means"]
    style_labels = ["Concise", "Standard", "Detailed"]
    axes[1].bar(
        np.arange(len(style_labels)),
        [float(style_means.get(label, 0.0)) for label in style_labels],
        color=[STYLE_COLORS[label] for label in style_labels],
    )
    axes[1].set_xticks(np.arange(len(style_labels)), style_labels)
    axes[1].set_title("Style-Split Answers | Final EndpointDist Mean")
    axes[1].grid(axis="y", alpha=0.25)
    out = PLOTS_DIR / "global_endpoint_patterns.png"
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
        "question_focus_cn": payload["question_focus_cn"],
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

    split_payloads = [payload for payload in question_payloads if payload["style_analysis"]["style_split_method_count"] > 0]
    style_curve_means: dict[str, dict[float, dict[str, float]]] = defaultdict(dict)
    style_progress_delta_summary: dict[str, dict[float, dict[str, float | int]]] = defaultdict(dict)
    for label in ["Concise", "Standard", "Detailed"]:
        for frac in CHECKPOINT_SNAPSHOT_PROGRESS:
            rows = []
            for payload in split_payloads:
                summary_map = {summary["group_code"]: summary for summary in payload["style_summaries"]}
                if label in summary_map:
                    row = next(
                        item for item in summary_map[label]["progress_rows"] if abs(float(item["progress"]) - frac) < 1e-9
                    )
                    rows.append(row)
            if rows:
                style_curve_means[label][frac] = {
                    metric_key: mean([float(row[metric_key]) for row in rows])
                    for metric_key, _title in PROGRESS_METRICS + [PROGRESS_PEERDIST_METRIC]
                }

    for metric_key, _title in PROGRESS_METRICS + [PROGRESS_PEERDIST_METRIC]:
        for frac in CHECKPOINT_SNAPSHOT_PROGRESS:
            values = []
            for payload in split_payloads:
                summary_map = {summary["group_code"]: summary for summary in payload["style_summaries"]}
                if "Concise" not in summary_map or "Detailed" not in summary_map:
                    continue
                row_c = next(item for item in summary_map["Concise"]["progress_rows"] if abs(float(item["progress"]) - frac) < 1e-9)
                row_d = next(item for item in summary_map["Detailed"]["progress_rows"] if abs(float(item["progress"]) - frac) < 1e-9)
                values.append(float(row_d[metric_key]) - float(row_c[metric_key]))
            if values:
                style_progress_delta_summary[metric_key][frac] = {
                    "mean_delta": mean(values),
                    "positive_count": sum(value > 0 for value in values),
                    "negative_count": sum(value < 0 for value in values),
                    "question_count": len(values),
                }

    style_metric_pattern_rows = []
    style_metric_name_map = {
        "raw_erank": "Raw ER",
        "raw_entropy": "Raw Entropy",
        "raw_anisotropy": "Raw Anisotropy",
        "raw_id": "Raw ID",
        "raw_path_sum": "Raw CosDistSum",
        "raw_endpointcos": "Final EndpointDist",
        "er_per_token": "ER/token",
        "path_per_token": "Path/token",
        "er_per_path": "ER/Path",
    }
    for metric_key, metric_name in style_metric_name_map.items():
        values = [float(row[metric_key]) for row in style_family_rows]
        style_metric_pattern_rows.append(
            {
                "metric_key": metric_key,
                "metric_name": metric_name,
                "positive_count": sum(value > 0 for value in values),
                "negative_count": sum(value < 0 for value in values),
                "mean_delta": mean(values) if values else 0.0,
                "family_count": len(values),
            }
        )

    endpoint_family_rows = []
    for row in style_family_rows:
        endpoint_family_rows.append(
            {
                "qid": row["qid"],
                "method_group_code": row["method_group_code"],
                "endpoint_delta": float(row["raw_endpointcos"]),
            }
        )

    pooled_style_endpoint_means = {}
    for label in ["Concise", "Standard", "Detailed"]:
        values = [
            float(answer["raw_endpointcos"])
            for payload in split_payloads
            for answer in payload["correct_answers"]
            if str(answer["style_label"]) == label
        ]
        pooled_style_endpoint_means[label] = mean(values) if values else 0.0

    method_ratio_question_rows = []
    for payload in multi_method_payloads:
        sep = payload["pairwise_analysis"]["method_separation"]
        method_ratio_question_rows.append(
            {
                "qid": payload["qid"],
                "traj_ratio": float(sep["traj_dist_mean"]["ratio"]) if "traj_dist_mean" in sep else 0.0,
                "late_traj_ratio": float(sep["traj_dist_late"]["ratio"]) if "traj_dist_late" in sep else 0.0,
                "endpoint_ratio": float(sep["endpoint_dist"]["ratio"]) if "endpoint_dist" in sep else 0.0,
                "entropy_ratio": float(sep["delta_raw_entropy"]["ratio"]) if "delta_raw_entropy" in sep else 0.0,
                "id_ratio": float(sep["delta_raw_id"]["ratio"]) if "delta_raw_id" in sep else 0.0,
                "anis_ratio": float(sep["delta_raw_anisotropy"]["ratio"]) if "delta_raw_anisotropy" in sep else 0.0,
            }
        )

    style_middle_counts = defaultdict(int)
    style_middle_family_count = 0
    middle_metric_map = {
        "mean_raw_erank": "Raw ER",
        "mean_raw_path_sum": "Raw CosDistSum",
        "mean_raw_entropy": "Raw Entropy",
        "mean_raw_anisotropy": "Raw Anisotropy",
        "mean_raw_id": "Raw ID",
        "mean_raw_endpointcos": "Final EndpointDist",
        "mean_er_per_token": "ER/token",
        "mean_path_per_token": "Path/token",
        "mean_er_per_path": "ER/Path",
    }
    for payload in question_payloads:
        answers_by_method: dict[str, list[dict]] = defaultdict(list)
        for answer in payload["correct_answers"]:
            answers_by_method[str(answer["method_group_code"])].append(answer)
        for method_group_code, items in answers_by_method.items():
            style_groups = {
                code: [item for item in items if str(item["style_code"]) == code]
                for code in ["concise", "standard", "detailed"]
            }
            if not all(style_groups.values()):
                continue
            style_middle_family_count += 1
            summaries = {}
            for code, subset in style_groups.items():
                summaries[code] = add_summary_normalized_metrics(
                    summarize_answer_subset(
                        group_code=STYLE_LABELS[code],
                        group_name=STYLE_LABELS[code],
                        group_rule=style_rule_text(),
                        group_type="style_family_middle_check",
                        answers=subset,
                    )
                )
            for metric_key in middle_metric_map:
                value_c = float(summaries["concise"][metric_key])
                value_s = float(summaries["standard"][metric_key])
                value_d = float(summaries["detailed"][metric_key])
                if min(value_c, value_d) <= value_s <= max(value_c, value_d):
                    style_middle_counts[metric_key] += 1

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
                "note": payload["question_focus_cn"],
            }
        )

    reward_design = {
        "selected_core_metric": "nearest-neighbor trajectory novelty among correct rollouts",
        "distance_formula": r"d_{\mathrm{traj}}(i,j)=\frac{1}{21}\sum_{t\in\{0,0.05,\dots,1\}}\left(1-\cos\!\big(h_i(t),h_j(t)\big)\right)",
        "novelty_formula": r"n_{\mathrm{NN}}(i,S_q)=\min_{j\in S_q\setminus\{i\}} d_{\mathrm{traj}}(i,j)",
        "intrinsic_formula": r"r_{\mathrm{int}}(i)=\mathbf{1}[r_{\mathrm{task}}(i)\ge\tau_q]\cdot \mathrm{clip}\!\left(n_{\mathrm{NN}}(i,S_q)-\delta_q,\,0,\,r_{\max}\right)",
        "grpo_total_reward": r"r_{\mathrm{total}}(i)=r_{\mathrm{task}}(i)+\lambda(t)\,r_{\mathrm{int}}(i)",
        "quality_gate": "只让正确或 task reward 足够高的 rollout 进入 S_q；若 |S_q|<2，则 r_int=0。",
        "warmup_schedule": "先把 lambda(t) 设得接近 0，等 task reward 稳定后再逐步抬升。",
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
        "style_metric_pattern_rows": style_metric_pattern_rows,
        "style_curve_means": {label: {str(frac): values for frac, values in rows.items()} for label, rows in style_curve_means.items()},
        "style_progress_delta_summary": {
            metric_key: {str(frac): values for frac, values in frac_map.items()}
            for metric_key, frac_map in style_progress_delta_summary.items()
        },
        "endpoint_family_rows": endpoint_family_rows,
        "pooled_style_endpoint_means": pooled_style_endpoint_means,
        "method_ratio_question_rows": method_ratio_question_rows,
        "style_middle_counts": dict(style_middle_counts),
        "style_middle_family_count": style_middle_family_count,
        "style_middle_metric_map": middle_metric_map,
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

def style_summary_map_local(payload: dict) -> dict[str, dict]:
    return {summary["group_code"]: summary for summary in payload["style_summaries"]}


def question_style_progress_delta_rows(payload: dict) -> list[list[str]]:
    summary_map = style_summary_map_local(payload)
    if "Concise" not in summary_map or "Detailed" not in summary_map:
        return []
    rows = []
    for row_c, row_d in zip(summary_map["Concise"]["progress_rows"], summary_map["Detailed"]["progress_rows"]):
        rows.append(
            [
                fmt(row_c["progress"], 2),
                fmt(float(row_d["prefix_erank"]) - float(row_c["prefix_erank"])),
                fmt(float(row_d["prefix_entropy"]) - float(row_c["prefix_entropy"]), 4),
                fmt(float(row_d["prefix_anisotropy"]) - float(row_c["prefix_anisotropy"]), 4),
                fmt(float(row_d["prefix_id"]) - float(row_c["prefix_id"]), 4),
                fmt(float(row_d["prefix_cosdissum"]) - float(row_c["prefix_cosdissum"])),
                fmt(float(row_d["progress_endpointcos"]) - float(row_c["progress_endpointcos"]), 4),
            ]
        )
    return rows


def question_endpoint_rows(payload: dict) -> list[list[str]]:
    rows = []
    for answer in payload["correct_answers"]:
        rows.append(
            [
                f"A{answer['answer_index']}",
                escape_md(answer["method_group_code"]),
                escape_md(answer["style_label"]),
                fmt(answer["raw_endpointcos"], 4),
                fmt(answer["mean_endpoint_novelty"], 4),
                escape_md(answer["text_preview"]),
            ]
        )
    return rows


def question_style_explanations(payload: dict) -> list[str]:
    lines = []
    if payload["correct_count"] == 0:
        return ["本题没有正确 rollout，因此不存在组内 style 变化可解释。"]

    summary_map = style_summary_map_local(payload)
    style_counts = payload["style_analysis"]["style_counts"]
    lines.append(
        f"style 计数为 Concise={style_counts.get('concise', 0)}、Standard={style_counts.get('standard', 0)}、Detailed={style_counts.get('detailed', 0)}。"
    )
    if "Concise" not in summary_map or "Detailed" not in summary_map:
        lines.append("这题没有通过 stable style split 的 concise/detailed 极值组，因此不能把长度差异硬解释成稳定的 style 规律。")
        return lines

    style_delta = payload["style_delta"]
    curve_similarity = payload["curve_similarity"]
    lines.append(
        f"在这题里，Detailed 相比 Concise 的最终差值是：Raw ER {fmt(style_delta['raw_erank'])}、"
        f"Raw CosDistSum {fmt(style_delta['raw_path_sum'])}、ER/token {fmt(style_delta['er_per_token'], 4)}、"
        f"ER/Path {fmt(style_delta['er_per_path'], 4)}。这说明更详细的写法确实把 hidden trajectory 拉长了，但单位长度上的展开效率并没有同步上升。"
    )
    lines.append(
        f"ER 曲线 cosine={fmt(curve_similarity['er_curve_cosine'], 5)}，Path 曲线 cosine={fmt(curve_similarity['path_curve_cosine'], 5)}。"
        "也就是说，concise 和 detailed 多数时候是在走同一条轨迹的放大版，而不是换了一种新的求解方法。"
    )
    entropy_delta = float(style_delta["raw_entropy"])
    anis_delta = float(style_delta["raw_anisotropy"])
    id_delta = float(style_delta["raw_id"])
    lines.append(
        f"结构指标上，本题最终时刻的差值是：Entropy {fmt(entropy_delta, 4)}、Anisotropy {fmt(anis_delta, 4)}、ID {fmt(id_delta, 4)}。"
        "这三个量不一定一起单调变化，所以它们更适合解释“展开成什么样”，不适合单独当 reward。"
    )
    return lines


def question_progress_explanations(payload: dict) -> list[str]:
    lines = []
    if payload["correct_count"] == 0:
        return ["本题没有正确 rollout，因此不展开 progress 趋势分析。"]
    summary_map = style_summary_map_local(payload)
    if "Concise" in summary_map and "Detailed" in summary_map:
        row_c_025 = next(row for row in summary_map["Concise"]["progress_rows"] if abs(float(row["progress"]) - 0.25) < 1e-9)
        row_d_025 = next(row for row in summary_map["Detailed"]["progress_rows"] if abs(float(row["progress"]) - 0.25) < 1e-9)
        row_c_100 = next(row for row in summary_map["Concise"]["progress_rows"] if abs(float(row["progress"]) - 1.0) < 1e-9)
        row_d_100 = next(row for row in summary_map["Detailed"]["progress_rows"] if abs(float(row["progress"]) - 1.0) < 1e-9)
        lines.append(
            f"从 0.25 到 1.00 的快照看，Detailed 相对 Concise 的 ER 差值从 "
            f"{fmt(float(row_d_025['prefix_erank']) - float(row_c_025['prefix_erank']))} 扩大到 "
            f"{fmt(float(row_d_100['prefix_erank']) - float(row_c_100['prefix_erank']))}，"
            f"CosDistSum 差值从 {fmt(float(row_d_025['prefix_cosdissum']) - float(row_c_025['prefix_cosdissum']))} 扩大到 "
            f"{fmt(float(row_d_100['prefix_cosdissum']) - float(row_c_100['prefix_cosdissum']))}。"
            "这说明更详细的写法主要是在中后段持续增加 hidden trajectory 的长度。"
        )
        lines.append(
            f"同样在 0.25 和 1.00 两个时刻，Entropy 差值分别是 "
            f"{fmt(float(row_d_025['prefix_entropy']) - float(row_c_025['prefix_entropy']), 4)} 和 "
            f"{fmt(float(row_d_100['prefix_entropy']) - float(row_c_100['prefix_entropy']), 4)}；"
            f"Anisotropy 差值分别是 {fmt(float(row_d_025['prefix_anisotropy']) - float(row_c_025['prefix_anisotropy']), 4)} 和 "
            f"{fmt(float(row_d_100['prefix_anisotropy']) - float(row_c_100['prefix_anisotropy']), 4)}；"
            f"ID 差值分别是 {fmt(float(row_d_025['prefix_id']) - float(row_c_025['prefix_id']), 4)} 和 "
            f"{fmt(float(row_d_100['prefix_id']) - float(row_c_100['prefix_id']), 4)}。"
            "这些结构指标是否稳定同向，要结合本题具体方法组来看。"
        )
    else:
        lines.append("这题没有形成稳定的 concise/detailed 对，因此 progress 图主要用于看不同正确 rollout 是否沿同一方法骨架平行展开。")
    return lines


def question_endpoint_explanations(payload: dict) -> list[str]:
    lines = []
    if payload["correct_count"] == 0:
        return ["本题没有正确 rollout，因此不展开 endpoint 分析。"]

    values = [float(answer["raw_endpointcos"]) for answer in payload["correct_answers"]]
    lines.append(
        f"这里的 Final EndpointDist 只看最后一个 hidden state：它不随 progress 变化，也不应该和 progress 曲线混在一起。"
        f"本题正确 rollout 的 final endpoint 距离范围是 {fmt(min(values), 4)} 到 {fmt(max(values), 4)}。"
    )
    if payload["style_delta"] is not None:
        lines.append(
            f"Detailed 相对 Concise 的最终 endpoint 差值为 {fmt(payload['style_delta']['raw_endpointcos'], 4)}。"
            "如果这个量很小，说明虽然文本更长，但最终仍然落在相近的终点 basin。"
        )
    pair_sep = payload["pairwise_analysis"]["method_separation"]
    if pair_sep and "endpoint_dist" in pair_sep:
        lines.append(
            f"按正确 rollout 的 pairwise 关系看，EndpointDist 的 within_mean="
            f"{fmt(pair_sep['endpoint_dist']['within_mean'], 4)}，between_mean={fmt(pair_sep['endpoint_dist']['between_mean'], 4)}，"
            f"mean_ratio={fmt(pair_sep['endpoint_dist']['mean_ratio'], 3)}。"
            "这里的 1 只是参照线。只有当 between 原值、gap 和 ratio 同时抬高时，endpoint 才更像方法切换的证据；否则它只能做辅助证据。"
        )
    return lines


def question_method_explanations(payload: dict) -> list[str]:
    lines = []
    if payload["correct_count"] == 0:
        return ["本题没有正确 rollout，因此没有方法层面的探索可讨论。"]
    if payload["category"] != "Multi-Method Correct":
        return ["本题只有一个稳定的正确方法组，因此重点不是方法探索，而是同一方法内部的风格展开方式。"]
    pair_sep = payload["pairwise_analysis"]["method_separation"]
    lines.append(
        f"多方法题最重要的是看 pairwise 的 within / between 原值：TrajDist 的 within_mean={fmt(pair_sep['traj_dist_mean']['within_mean'], 4)}，"
        f"between_mean={fmt(pair_sep['traj_dist_mean']['between_mean'], 4)}，mean_ratio={fmt(pair_sep['traj_dist_mean']['mean_ratio'], 3)}；"
        f"LateTrajDist 的 mean_ratio={fmt(pair_sep['traj_dist_late']['mean_ratio'], 3)}；"
        f"EndpointDist 的 mean_ratio={fmt(pair_sep['endpoint_dist']['mean_ratio'], 3)}。"
    )
    lines.append(
        "这里的 1 只是相对参照线，不是绝对分界。只有当 TrajDist 和 LateTrajDist 的 between 原值稳定高于 within，且文本方法本身也确实不同，才更像真正的方法探索；"
        "如果只有 ER / path 差而 trajectory 的 within / between 差不明显，就更像是写法长度差异，而不是方法探索。"
    )
    return lines


def question_bullets(payload: dict) -> list[str]:
    bullets = []
    if payload["correct_count"] == 0:
        bullets.append("这题没有正确 rollout，因此不纳入正确探索奖励的主结论。")
        bullets.append("这类题更适合单独做错误模式统计，而不是拿来学习探索奖励。")
        return bullets

    if payload["category"] == "Multi-Method Correct":
        bullets.append(
            f"这题属于多正确方法题，correct method gap={fmt(payload['method_gap_correct'], 4)}，要同时看方法差异和组内风格差异。"
        )
    else:
        bullets.append("这题只有一个稳定的正确方法骨架，重点是看同一方法内部 concise / standard / detailed 如何改变 hidden 展开。")

    if payload["style_analysis"]["style_split_method_count"] > 0:
        style_counts = payload["style_analysis"]["style_counts"]
        bullets.append(
            f"这题有 `{payload['style_analysis']['style_split_method_count']}` 个方法组通过了 style split 判定；"
            f"全题 style 计数为 Concise={style_counts.get('concise', 0)}, "
            f"Standard={style_counts.get('standard', 0)}, Detailed={style_counts.get('detailed', 0)}。"
        )

    if payload["style_delta"] is not None and payload["curve_similarity"] is not None:
        bullets.append(
            f"按新的 style 判定，Detailed 相对 Concise 的 raw ER 差值={fmt(payload['style_delta']['raw_erank'])}，"
            f"raw CosDistSum 差值={fmt(payload['style_delta']['raw_path_sum'])}；"
            f"但 ER/token 差值={fmt(payload['style_delta']['er_per_token'], 4)}，"
            f"ER/Path 差值={fmt(payload['style_delta']['er_per_path'], 4)}。这更像“同轨迹变长”，不是“换了一条新轨迹”。"
        )
        bullets.append(
            f"Detailed 对 Concise 的归一化 ER 曲线余弦={fmt(payload['curve_similarity']['er_curve_cosine'], 5)}，"
            f"归一化 path 曲线余弦={fmt(payload['curve_similarity']['path_curve_cosine'], 5)}，"
            "说明 concise / detailed 的形状高度同构，不能把详细写法直接当探索成功。"
        )

    spreads = payload["metric_spreads"]
    bullets.append(
        f"本题正确组内部 spread 最大的结构性指标是：ID={fmt(spreads['raw_id_spread'])}，"
        f"Entropy={fmt(spreads['raw_entropy_spread'])}，"
        f"Anisotropy={fmt(spreads['raw_anisotropy_spread'])}，"
        f"Final EndpointDist={fmt(spreads['raw_endpointcos_spread'])}。"
    )
    pair_sep = payload["pairwise_analysis"]["method_separation"]
    if pair_sep and "traj_dist_mean" in pair_sep:
        bullets.append(
            f"按正确 rollout 的 pairwise hidden distance 看，本题组间/组内比值为："
            f"TrajDist={fmt(pair_sep['traj_dist_mean']['ratio'], 3)}, "
            f"LateTrajDist={fmt(pair_sep['traj_dist_late']['ratio'], 3)}, "
            f"EndpointDist={fmt(pair_sep['endpoint_dist']['ratio'], 3)}。"
        )
    bullets.append(
        "reward 设计上，这题不能直接奖励 raw ER 或 raw CosDistSum。更稳妥的是只对正确 rollout 计算 prompt 内 trajectory novelty，"
        "而把 Entropy / ID / Anisotropy / Final EndpointDist 留作诊断与解释。"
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


def pairwise_relation_detail_rows(relation_summaries: list[dict]) -> list[list[str]]:
    rows = []
    for summary in relation_summaries:
        rows.append(
            [
                escape_md(summary["relation_label"]),
                str(summary["pair_count"]),
                fmt(summary["traj_dist_mean"], 4),
                fmt(summary["traj_dist_mean_median"], 4),
                fmt(summary["traj_dist_late"], 4),
                fmt(summary["traj_dist_late_median"], 4),
                fmt(summary["endpoint_dist"], 4),
                fmt(summary["endpoint_dist_median"], 4),
                fmt(summary["delta_raw_erank"], 4),
                fmt(summary["delta_raw_path_sum"], 4),
                fmt(summary["delta_raw_entropy"], 4),
                fmt(summary["delta_raw_anisotropy"], 4),
                fmt(summary["delta_raw_id"], 4),
            ]
        )
    return rows


def pairwise_raw_rows(pair_rows: list[dict]) -> list[list[str]]:
    rows = []
    for row in pair_rows:
        rows.append(
            [
                escape_md(row["pair_label"]),
                escape_md(row["relation_label"]),
                escape_md(row["left_method"]),
                escape_md(row["right_method"]),
                escape_md(row["left_style"]),
                escape_md(row["right_style"]),
                fmt(row["traj_dist_mean"], 4),
                fmt(row["traj_dist_late"], 4),
                fmt(row["traj_dist_peak"], 4),
                fmt(row["endpoint_dist"], 4),
                fmt(row["delta_raw_erank"], 4),
                fmt(row["delta_raw_path_sum"], 4),
                fmt(row["delta_raw_entropy"], 4),
                fmt(row["delta_raw_anisotropy"], 4),
                fmt(row["delta_raw_id"], 4),
                fmt(row["delta_er_per_token"], 4),
            ]
        )
    return rows


def pairwise_metric_ratio_rows(payload: dict) -> list[list[str]]:
    sep = payload["pairwise_analysis"]["method_separation"]
    if not sep or len(payload["method_summaries"]) < 2:
        return []
    metric_specs = [
        ("traj_dist_mean", "TrajDist"),
        ("traj_dist_late", "LateTrajDist"),
        ("traj_dist_peak", "PeakTrajDist"),
        ("endpoint_dist", "EndpointDist"),
        ("delta_raw_erank", "dER"),
        ("delta_raw_path_sum", "dPath"),
        ("delta_raw_entropy", "dEntropy"),
        ("delta_raw_anisotropy", "dAnisotropy"),
        ("delta_raw_id", "dID"),
        ("delta_er_per_token", "dER/token"),
    ]
    rows = []
    for metric_key, metric_name in metric_specs:
        row = sep[metric_key]
        rows.append(
            [
                metric_name,
                str(row["within_count"]),
                fmt(row["within_mean"], 4),
                fmt(row["within_median"], 4),
                str(row["between_count"]),
                fmt(row["between_mean"], 4),
                fmt(row["between_median"], 4),
                fmt(row["mean_gap"], 4),
                fmt(row["mean_ratio"], 3),
                fmt(row["median_ratio"], 3),
            ]
        )
    return rows


def question_pairwise_explanations(payload: dict) -> list[str]:
    pair_rows = payload["pairwise_analysis"]["pair_rows"]
    if not pair_rows:
        return ["本题正确 rollout 不足两条，因此不存在 pairwise 分析。"]

    relation_summaries = {row["relation_code"]: row for row in payload["pairwise_analysis"]["relation_summaries"]}
    if payload["category"] != "Multi-Method Correct":
        lines = [
            "这题只有一个正确方法组，因此没有 between-method；pairwise 的作用是看同一方法内部的写法差异到底大不大。"
        ]
        same_style = relation_summaries.get("same_method_same_style")
        cd = relation_summaries.get("same_method_concise_vs_detailed")
        mixed = relation_summaries.get("same_method_with_standard")
        if same_style and cd:
            lines.append(
                f"同方法同风格 pair 的 TrajDist 均值是 {fmt(same_style['traj_dist_mean'],4)}，"
                f"而 concise 对 detailed 的 TrajDist 均值是 {fmt(cd['traj_dist_mean'],4)}；"
                f"dER 从 {fmt(same_style['delta_raw_erank'],4)} 提高到 {fmt(cd['delta_raw_erank'],4)}，"
                f"dPath 从 {fmt(same_style['delta_raw_path_sum'],4)} 提高到 {fmt(cd['delta_raw_path_sum'],4)}。"
            )
            lines.append(
                "如果同方法 concise 对 detailed 主要抬高的是 dER 与 dPath，而 TrajDist 并没有成倍拉开，那更像是同一解法写得更长，不是探索出新方法。"
            )
        elif mixed:
            lines.append(
                f"本题最主要的 pairwise 差异来自“同方法且含 standard”，其 TrajDist 均值为 {fmt(mixed['traj_dist_mean'],4)}，"
                f"dER={fmt(mixed['delta_raw_erank'],4)}，dPath={fmt(mixed['delta_raw_path_sum'],4)}。"
            )
        return lines

    sep = payload["pairwise_analysis"]["method_separation"]
    method_desc = "；".join(
        f"{item['group_code']}={item['group_name']}" for item in payload["method_summaries"]
    )
    traj = sep["traj_dist_mean"]
    late = sep["traj_dist_late"]
    endpoint = sep["endpoint_dist"]
    d_er = sep["delta_raw_erank"]
    d_path = sep["delta_raw_path_sum"]
    d_entropy = sep["delta_raw_entropy"]
    d_id = sep["delta_raw_id"]
    d_anis = sep["delta_raw_anisotropy"]
    lines = [
        f"本题的方法组文本定义是：{method_desc}。",
        f"between 只取不同方法 pair，共 {traj['between_count']} 对；within 取所有同方法 pair，共 {traj['within_count']} 对。",
        f"TrajDist 上，within_mean={fmt(traj['within_mean'],4)}、between_mean={fmt(traj['between_mean'],4)}、mean_ratio={fmt(traj['mean_ratio'],3)}；within_median={fmt(traj['within_median'],4)}、between_median={fmt(traj['between_median'],4)}、median_ratio={fmt(traj['median_ratio'],3)}。",
        f"LateTrajDist 上，within_mean={fmt(late['within_mean'],4)}、between_mean={fmt(late['between_mean'],4)}、mean_ratio={fmt(late['mean_ratio'],3)}；EndpointDist 上，within_mean={fmt(endpoint['within_mean'],4)}、between_mean={fmt(endpoint['between_mean'],4)}、mean_ratio={fmt(endpoint['mean_ratio'],3)}。",
        "这里的 1 只是相对参照线，不是绝对阈值。ratio=1 表示 between 和 within 一样远；ratio>1 表示不同方法 pair 平均更远；ratio<1 表示组内写法差异反而更大。",
        f"dER 的 between/within mean_ratio={fmt(d_er['mean_ratio'],3)}，dPath 的 mean_ratio={fmt(d_path['mean_ratio'],3)}，dEntropy={fmt(d_entropy['mean_ratio'],3)}，dID={fmt(d_id['mean_ratio'],3)}，dAnisotropy={fmt(d_anis['mean_ratio'],3)}。",
    ]
    if float(traj["mean_ratio"]) > 1.0 and float(late["mean_ratio"]) > 1.0:
        lines.append("这说明不同方法 pair 在整条轨迹上整体比同方法 pair 更远，属于更强的方法级探索证据。")
    elif float(traj["mean_ratio"]) > 1.0 and float(late["mean_ratio"]) <= 1.0:
        lines.append("这说明不同方法主要在前中段分开，到了后段又重新收敛，因此更像“前期路径不同、最终收敛相近”的弱方法分叉。")
    else:
        lines.append("这说明不同方法 pair 并没有稳定地比组内 pair 更远。即使文本上看起来是两种写法，hidden 轨迹也未必形成强分叉。")
    if float(d_path["mean_ratio"]) > 1.0 and float(traj["mean_ratio"]) <= 1.0:
        lines.append("本题的 dPath 或 dER 更大，但 TrajDist 并未同步拉开，这更像长度/详细程度差异，而不是新方法探索。")
    if float(d_entropy["mean_ratio"]) > 1.0 or float(d_id["mean_ratio"]) > 1.0 or float(d_anis["mean_ratio"]) > 1.0:
        lines.append("结构指标里如果只有 dEntropy / dID / dAnisotropy 某一项抬高，而轨迹距离没有同步抬高，只能说明结构组织不同，不能单独认定为方法探索。")
    return lines


def build_question_markdown(
    payload: dict,
    answer_progress_plot: Path | None,
    method_progress_plot: Path | None,
    style_progress_plot: Path | None,
    answer_metric_plot: Path | None,
    peer_distance_plot: Path | None,
    final_endpoint_plot: Path | None,
    pairwise_distance_plot: Path | None,
    pairwise_ratio_plot: Path | None,
) -> str:
    page_path = QUESTIONS_REPORT_DIR / f"{payload['qid']}.md"
    lines = []
    lines.append(f"# {payload['qid']} 逐题详细分析")
    lines.append("")
    lines.append("- 返回总览：[`../00_overview.md`](../00_overview.md)")
    lines.append("- 指标定义：[`../01_metric_definitions.md`](../01_metric_definitions.md)")
    lines.append("- 全局风格规律：[`../02_global_style_and_structure_patterns.md`](../02_global_style_and_structure_patterns.md)")
    lines.append("- pairwise 与 endpoint：[`../03_pairwise_and_endpoint_evidence.md`](../03_pairwise_and_endpoint_evidence.md)")
    lines.append("- intrinsic reward 设计：[`../04_intrinsic_reward_design.md`](../04_intrinsic_reward_design.md)")
    lines.append(f"- 题目：{payload['question']}")
    lines.append(f"- 标准答案：`{payload['reference_answer']}`")
    lines.append(f"- 正确 rollout 数：`{payload['correct_count']}/8`")
    lines.append(f"- 题目类型：`{category_cn(payload['category'])}`")
    lines.append("")
    lines.append("## 1. 分析口径与这题关注点")
    lines.append("")
    lines.append(f"- 题意标签：{payload['question_idea']}")
    lines.append(f"- 题目备注：{payload['question_note']}")
    lines.append(f"- 本题关注点：{payload['question_focus_cn']}")
    if payload["root_fix_note"]:
        lines.append(f"- 根源修正：{payload['root_fix_note']}")
    lines.append("- 这份报告只看修正后的正确 rollout。")
    lines.append("- 指标全部沿用 raw token hidden trajectory 口径，不按 newline 分段。")
    lines.append("- `PeerDist@p` 表示同一道题、同一 progress 位置下，与其他正确 rollout 的平均 hidden cosine 距离。它是 progress 指标，不是最终 endpoint。")
    lines.append("- `Final EndpointDist` 只看 rollout 最后一个 hidden state 到同题其他正确 rollout 终点的平均 cosine 距离。它没有 progress，不应混进 progress 曲线。")
    lines.append("- PCA 轨迹图只用于看整体几何分布，图本身仍沿用 shared mean-pool before PCA 的原始可视化。")
    lines.append(f"- 风格判定规则：`{style_rule_text()}`")
    lines.append("")
    lines.append("## 2. 原始轨迹图与答案总表")
    lines.append("")
    lines.append(f"![{payload['qid']} original trajectory]({escape_md(relpath(payload['original_plot'], page_path))})")
    lines.append("")
    lines.append("- 这张 PCA 图只回答“整体轨迹有没有分叉”，不直接给出某个指标为什么变大。后面的 progress 图和表格才负责解释 ER、Entropy、Anisotropy、ID、CosDistSum 的具体走势。")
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
                    fmt(answer["raw_endpointcos"], 4),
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
                    "Final EndpointDist",
                    "ER/token",
                    "Path/token",
                    "ER/Path",
                    "NN Traj Novelty",
                    "Mean Traj Novelty",
                    "原始文本片段",
                ],
                answer_rows,
            )
        )
        lines.append("")
        lines.append(
            f"- 先看终值总表：本题正确 rollout 内部，ER 的 spread=`{fmt(payload['metric_spreads']['raw_erank_spread'])}`，"
            f"Entropy spread=`{fmt(payload['metric_spreads']['raw_entropy_spread'], 4)}`，"
            f"Anisotropy spread=`{fmt(payload['metric_spreads']['raw_anisotropy_spread'], 4)}`，"
            f"ID spread=`{fmt(payload['metric_spreads']['raw_id_spread'], 4)}`，"
            f"Final EndpointDist spread=`{fmt(payload['metric_spreads']['raw_endpointcos_spread'], 4)}`。"
        )
        lines.append(
            "- 如果 spread 大但 pairwise 轨迹比值不大，更可能是同一方法内部的长短与展开差异；如果 spread 和 pairwise 轨迹分离同时变大，才更像真正的方法探索。"
        )
        lines.append("")
    else:
        lines.append("这题没有正确 rollout，本页只保留基本信息和原始轨迹图。")
        lines.append("")

    lines.append("## 3. 方法组分析")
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
                    "Final EndpointDist",
                    "ER/token",
                    "Path/token",
                    "ER/Path",
                    "原始文本片段",
                ],
                group_summary_rows(payload["method_summaries"]),
            )
        )
        lines.append("")
        if method_progress_plot is not None:
            lines.append(f"![{payload['qid']} correct method progress]({escape_md(relpath(method_progress_plot, page_path))})")
            lines.append("")
        for bullet in question_method_explanations(payload):
            lines.append(f"- {bullet}")
        lines.append("")
        lines.append("### 方法组 progress 快照")
        lines.append("")
        lines.append(
            md_table(
                ["Group", "progress", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "PeerDist@p"],
                progress_snapshot_rows(payload["method_summaries"]),
            )
        )
        lines.append("")
        lines.append("- 这张表是 progress 维度的“组均值轨迹快照”。最后一列是 `PeerDist@p`，表示同进度位置的 peer 距离，不是最终 endpoint。")
        lines.append("")
        if payload["method_pair_deltas"]:
            lines.append("### 方法组终值差值")
            lines.append("")
            lines.append(
                md_table(
                    ["Pair", "Tok", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "Final EndpointDist", "ER/token", "Path/token", "ER/Path"],
                    method_pair_delta_rows(payload["method_pair_deltas"]),
                )
            )
            lines.append("")
            lines.append("- 这张表看的是方法组终值差异。若同题不同组的 TrajDist 比值明显高于 1，同时这些终值也显著分开，才说明 hidden 轨迹上真的存在不同正确方法。")
            lines.append("")

    lines.append("## 4. 组内风格分析：concise / standard / detailed")
    lines.append("")
    if not payload["style_summaries"]:
        lines.append("本题没有正确 rollout，因此没有 style 分组。")
        lines.append("")
    else:
        style_counts = payload["style_analysis"]["style_counts"]
        lines.append(
            f"- 风格计数：Concise=`{style_counts.get('concise', 0)}`，"
            f"Standard=`{style_counts.get('standard', 0)}`，"
            f"Detailed=`{style_counts.get('detailed', 0)}`。"
        )
        lines.append(
            f"- 通过 stable style split 的方法组数：`{payload['style_analysis']['style_split_method_count']}`。"
        )
        lines.append("")
        lines.append("### 每条正确 rollout 的风格判定证据")
        lines.append("")
        lines.append(
            md_table(
                ["A", "Group", "zTok", "zTextStep", "zFormulaStep", "StyleScore", "Style", "判定原因"],
                style_evidence_rows(payload["correct_answers"]),
            )
        )
        lines.append("")
        lines.append("- 这张证据表不是“对半切”。它直接展示 style score 的构成，看一条 rollout 是因为 token 更长、文本步骤更多、还是公式步骤更多而落到 concise / detailed。")
        lines.append("")
        lines.append("### 风格组终值均值")
        lines.append("")
        lines.append(
            md_table(
                [
                    "Style",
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
                    "Final EndpointDist",
                    "ER/token",
                    "Path/token",
                    "ER/Path",
                    "原始文本片段",
                ],
                group_summary_rows(payload["style_summaries"]),
            )
        )
        lines.append("")
        if style_progress_plot is not None:
            lines.append(f"![{payload['qid']} correct style progress]({escape_md(relpath(style_progress_plot, page_path))})")
            lines.append("")
        lines.append("### 风格组 progress 快照")
        lines.append("")
        lines.append(
            md_table(
                ["Style", "progress", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "PeerDist@p"],
                progress_snapshot_rows(payload["style_summaries"]),
            )
        )
        lines.append("")
        if answer_progress_plot is not None:
            lines.append(f"![{payload['qid']} correct answer progress]({escape_md(relpath(answer_progress_plot, page_path))})")
            lines.append("")
        if payload["style_delta"] is not None:
            lines.append("### Detailed 相对 Concise 的终值差")
            lines.append("")
            lines.append(
                md_table(
                    ["Tok", "TextStep", "公式步", "Raw ER", "Raw Entropy", "Raw Anisotropy", "Raw ID", "Raw CosDistSum", "Final EndpointDist", "ER/token", "Path/token", "ER/Path"],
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
        progress_delta_rows = question_style_progress_delta_rows(payload)
        if progress_delta_rows:
            lines.append("### Detailed 相对 Concise 的 progress 差值表")
            lines.append("")
            lines.append(
                md_table(
                    ["progress", "dER", "dEntropy", "dAnisotropy", "dID", "dCosDistSum", "dPeerDist@p"],
                    progress_delta_rows,
                )
            )
            lines.append("")
        if payload["curve_similarity"] is not None:
            lines.append("### 风格曲线相似度")
            lines.append("")
            lines.append(
                md_table(
                    ["ER 曲线余弦", "Path 曲线余弦", "Concise 后段 ER 占比", "Detailed 后段 ER 占比", "后段 ER 差值"],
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
        for bullet in question_style_explanations(payload):
            lines.append(f"- {bullet}")
        for bullet in question_progress_explanations(payload):
            lines.append(f"- {bullet}")
        lines.append("")
        if payload["representative_concise"]:
            lines.append(f"- 代表性 Concise 文本：{payload['representative_concise']}")
        if payload["representative_detailed"]:
            lines.append(f"- 代表性 Detailed 文本：{payload['representative_detailed']}")
        lines.append("")

    lines.append("## 5. endpoint 与同进度 peer 距离")
    lines.append("")
    if not payload["correct_answers"]:
        lines.append("本题没有正确 rollout，因此不展开 endpoint 分析。")
        lines.append("")
    else:
        if peer_distance_plot is not None:
            lines.append(f"![{payload['qid']} progress peer distance]({escape_md(relpath(peer_distance_plot, page_path))})")
            lines.append("")
        if final_endpoint_plot is not None:
            lines.append(f"![{payload['qid']} final endpoint]({escape_md(relpath(final_endpoint_plot, page_path))})")
            lines.append("")
        lines.append(
            md_table(
                ["A", "Group", "Style", "Final EndpointDist", "Mean Endpoint Novelty", "原始文本片段"],
                question_endpoint_rows(payload),
            )
        )
        lines.append("")
        for bullet in question_endpoint_explanations(payload):
            lines.append(f"- {bullet}")
        lines.append("")

    lines.append("## 6. Pairwise 证据")
    lines.append("")
    pair_rows = payload["pairwise_analysis"]["pair_rows"]
    relation_rows = pairwise_relation_rows(payload["pairwise_analysis"]["relation_summaries"])
    if not relation_rows:
        lines.append("本题正确 rollout 不足 2 条，因此没有 pairwise 证据。")
        lines.append("")
    else:
        lines.append("- `pairwise` 的意思是：对本题所有正确 rollout，枚举所有无序 pair，例如 `(A0,A3)`、`(A2,A6)`。")
        lines.append("- 每个 pair 都会得到一行 raw 指标：`TrajDist / LateTrajDist / PeakTrajDist / EndpointDist / dER / dEntropy / dAnisotropy / dID / dPath / dER/token`。")
        lines.append("- `between` 只取“不同方法组”的 pair；`within` 则把“同方法同风格 / concise 对 detailed / 含 standard”的 pair 全部合并。")
        lines.append("- `ratio=1` 是相对参照线，不是绝对阈值。它只表示 between 和 within 一样大；`>1` 表示不同方法 pair 更远，`<1` 表示同方法内部差异更大。")
        lines.append("- 由于高维向量的 cosine distance 本来就可能很小，所以看 pairwise 时必须同时看原值、gap、ratio 和 pair 数，不能只看一个大于 1。")
        lines.append("")
        if pairwise_distance_plot is not None:
            lines.append(f"![{payload['qid']} pairwise raw values]({escape_md(relpath(pairwise_distance_plot, page_path))})")
            lines.append("")
        if pairwise_ratio_plot is not None:
            lines.append(f"![{payload['qid']} pairwise within between]({escape_md(relpath(pairwise_ratio_plot, page_path))})")
            lines.append("")
        if len(payload["method_summaries"]) >= 2:
            ratio_rows = pairwise_metric_ratio_rows(payload)
            lines.append("### within / between 原值与比值")
            lines.append("")
            lines.append(
                md_table(
                    ["指标", "Within Pairs", "Within Mean", "Within Median", "Between Pairs", "Between Mean", "Between Median", "Mean Gap", "Mean Ratio", "Median Ratio"],
                    ratio_rows,
                )
            )
            lines.append("")
            lines.append("- 这张表把 between 和 within 的原值、均值、中位数、gap 和 ratio 全列出来。这样可以直接看到 ratio 的来源，而不是只看一句“比值大于 1”。")
            lines.append("")
        lines.append("### relation 级汇总")
        lines.append("")
        lines.append(
            md_table(
                [
                    "关系",
                    "Pairs",
                    "TrajMean",
                    "TrajMedian",
                    "LateMean",
                    "LateMedian",
                    "EndpointMean",
                    "EndpointMedian",
                    "dER",
                    "dPath",
                    "dEntropy",
                    "dAnisotropy",
                    "dID",
                ],
                pairwise_relation_detail_rows(payload["pairwise_analysis"]["relation_summaries"]),
            )
        )
        lines.append("")
        lines.append("### raw pair 明细")
        lines.append("")
        lines.append(
            md_table(
                [
                    "Pair",
                    "关系",
                    "左方法",
                    "右方法",
                    "左风格",
                    "右风格",
                    "TrajDist",
                    "LateTrajDist",
                    "PeakTrajDist",
                    "EndpointDist",
                    "dER",
                    "dPath",
                    "dEntropy",
                    "dAnisotropy",
                    "dID",
                    "dER/token",
                ],
                pairwise_raw_rows(pair_rows),
            )
        )
        lines.append("")
        for bullet in question_pairwise_explanations(payload):
            lines.append(f"- {bullet}")
        lines.append("")

    lines.append("## 7. A-level raw token checkpoint 明细")
    lines.append("")
    if not payload["correct_answers"]:
        lines.append("本题没有正确 rollout，因此不展开 A-level checkpoint 表。")
        lines.append("")
    else:
        for answer in payload["correct_answers"]:
            lines.append(f"### A{answer['answer_index']}")
            lines.append("")
            lines.append(f"- 方法组：`{answer['method_group_code']}`")
            lines.append(f"- 风格：`{answer['style_label']}`")
            lines.append(f"- StyleScore：`{fmt(answer['style_score'], 3)}`")
            lines.append(f"- Pred / Ref：`{answer['predicted_answer']}` / `{payload['reference_answer']}`")
            lines.append(
                f"- 终值指标：ER={fmt(answer['raw_erank'])}, Entropy={fmt(answer['raw_entropy'])}, "
                f"Anisotropy={fmt(answer['raw_anisotropy'])}, ID={fmt(answer['raw_id'])}, "
                f"CosDistSum={fmt(answer['raw_path_sum'])}, Final EndpointDist={fmt(answer['raw_endpointcos'], 4)}"
            )
            lines.append(
                f"- 归一化与探索指标：ER/token={fmt(answer['er_per_token'], 4)}, "
                f"Path/token={fmt(answer['path_per_token'], 4)}, ER/Path={fmt(answer['er_per_path'], 4)}, "
                f"NN Traj Novelty={fmt(answer['nn_traj_novelty'], 4)}, "
                f"Mean Traj Novelty={fmt(answer['mean_traj_novelty'], 4)}, "
                f"Mean Endpoint Novelty={fmt(answer['mean_endpoint_novelty'], 4)}"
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
                    ["ckpt", "progress", "token_end", "ER", "Entropy", "Anisotropy", "ID", "CosDistSum", "PeerDist@p"],
                    checkpoint_rows,
                )
            )
            lines.append("")
            lines.append("- 这张表只放 progress 指标。最终 endpoint 不随 progress 变化，所以已经在上面的 endpoint 小节单独给出。")
            lines.append("")

    lines.append("## 8. 本题结论")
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
    method_mean_plot: Path,
) -> str:
    page_path = REPORT_DIR / "00_overview.md"
    lines = []
    lines.append("# 正确 rollout 探索分析总览")
    lines.append("")
    lines.append(f"- 数据目录：`{BASE}`")
    lines.append(f"- 原始 raw-token 报告目录：`{RAW_TOKEN_REPORT_DIR}`")
    lines.append(f"- 本次新报告目录：`{REPORT_DIR}`")
    lines.append(f"- 题目数：`{global_summary['question_count']}`")
    lines.append(f"- 正确 rollout 总数：`{global_summary['correct_answer_count']}`")
    lines.append(f"- 有正确 rollout 的题数：`{global_summary['correct_question_count']}`")
    lines.append(f"- 多正确方法题数：`{global_summary['multi_method_question_count']}`，单一正确方法题数：`{global_summary['detail_only_question_count']}`")
    lines.append(f"- 通过稳定风格切分的题数：`{global_summary['style_split_question_count']}`，对应方法组数：`{global_summary['style_split_method_count']}`")
    lines.append(f"- 无正确 rollout 题数：`{global_summary['no_correct_question_count']}`")
    lines.append("")
    lines.append("- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)")
    lines.append("- 全局风格规律：[`02_global_style_and_structure_patterns.md`](02_global_style_and_structure_patterns.md)")
    lines.append("- pairwise 与 endpoint：[`03_pairwise_and_endpoint_evidence.md`](03_pairwise_and_endpoint_evidence.md)")
    lines.append("- intrinsic reward 设计：[`04_intrinsic_reward_design.md`](04_intrinsic_reward_design.md)")
    lines.append("- 逐题页：[`questions/`](questions)")
    lines.append("")
    lines.append("## 1. 这次修正了什么")
    lines.append("")
    lines.append("- 旧版 `concise / detailed` 的问题是来自上游长度中位数硬切，所以天然接近 50/50。")
    lines.append("- 这版改成**方法组内部**的 style score 判定，只有证据足够时才允许出现 concise / detailed。")
    lines.append("- 这版把 `PeerDist@p` 和 `Final EndpointDist` 完全拆开：前者是同进度距离曲线，后者只看最后一个 hidden state。")
    lines.append("- 这版所有正文都改成中文，并在逐题页里对每张图、每张表都补了解释。")
    lines.append("")
    lines.append("## 2. 风格切分结果")
    lines.append("")
    lines.append(f"- 全部正确 rollout 的 style 计数：Concise=`{global_summary['style_label_counts'].get('Concise', 0)}`，Standard=`{global_summary['style_label_counts'].get('Standard', 0)}`，Detailed=`{global_summary['style_label_counts'].get('Detailed', 0)}`。")
    lines.append("")
    lines.append(f"![global style label distribution]({escape_md(relpath(style_label_plot, page_path))})")
    lines.append("")
    lines.append("- 从数量上已经能看出，这次不再是“机械对半开”。大多数正确 rollout 会落在 `Standard`，只有证据明确的极端样本才会进入 `Concise` 或 `Detailed`。")
    lines.append("")
    lines.append("## 3. 最重要的结论")
    lines.append("")
    lines.append(
        f"- 在全部正确 rollout 上，`corr(tokens, raw ER)={fmt(global_summary['correlations']['raw_erank_vs_tokens'], 3)}`，"
        f"`corr(tokens, raw CosDistSum)={fmt(global_summary['correlations']['raw_path_sum_vs_tokens'], 3)}`。"
    )
    lines.append(
        f"- 相比之下，`corr(tokens, NN Traj Novelty)={fmt(global_summary['correlations']['nn_traj_novelty_vs_tokens'], 3)}`，"
        f"`corr(tokens, Mean Endpoint Novelty)={fmt(global_summary['correlations']['mean_endpoint_novelty_vs_tokens'], 3)}`。"
    )
    lines.append(
        f"- 在 `{global_summary['style_family_count']}` 个稳定 style 方法组里，Detailed 相对 Concise："
        f"`raw ER` 上升 `{global_summary['raw_positive_counts']['raw_erank']}/{global_summary['style_family_count']}`，"
        f"`raw CosDistSum` 上升 `{global_summary['raw_positive_counts']['raw_path_sum']}/{global_summary['style_family_count']}`；"
        f"但 `ER/token` 上升只有 `{global_summary['normalized_positive_counts']['er_per_token']}/{global_summary['style_family_count']}`，"
        f"`ER/Path` 上升是 `{global_summary['normalized_positive_counts']['er_per_path']}/{global_summary['style_family_count']}`。"
    )
    lines.append(
        f"- 风格切分方法组上，Concise 对 Detailed 的归一化 ER 曲线平均余弦=`{fmt(global_summary['mean_curve_cos_er'], 5)}`，"
        f"归一化 path 曲线平均余弦=`{fmt(global_summary['mean_curve_cos_path'], 5)}`。这说明“更详细”大多只是把同一条轨迹拉长。"
    )
    lines.append(
        f"- 多方法题里，pairwise 的 `ratio` 定义是 `between / within`。"
        f"当前中位比值分别是：TrajDist=`{fmt(global_summary['pair_metric_ratios']['traj_dist_mean']['median_ratio'], 3)}`，"
        f"LateTrajDist=`{fmt(global_summary['pair_metric_ratios']['traj_dist_late']['median_ratio'], 3)}`，"
        f"EndpointDist=`{fmt(global_summary['pair_metric_ratios']['endpoint_dist']['median_ratio'], 3)}`。"
    )
    lines.append("")
    lines.append("- 这里的 `1` 只是参照线，不是绝对阈值。`>1` 只表示不同方法 pair 比同方法 pair 更远；是否足够构成“探索”，还要看原始 within / between 数值、gap、pair 数和 rollout 文本差异。")
    lines.append("- 因而本次的核心判断是：`raw ER / raw path` 更像展开长度代理；`Entropy / ID / Anisotropy` 题内能解释局部结构，但跨题不稳定；真正值得保留做探索奖励的，是与长度弱相关、且更直接描述“这条正确轨迹有没有离开已有正确轨迹”的 novelty 指标。")
    lines.append("")
    lines.append("## 4. 全局证据图")
    lines.append("")
    lines.append(f"![global raw style delta]({escape_md(relpath(raw_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global normalized style delta]({escape_md(relpath(normalized_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global length correlation]({escape_md(relpath(length_corr_plot, page_path))})")
    lines.append("")
    lines.append(f"![global method separation]({escape_md(relpath(method_separation_plot, page_path))})")
    lines.append("")
    lines.append(f"![global method means]({escape_md(relpath(method_mean_plot, page_path))})")
    lines.append("")
    lines.append("- 上面五张图分别回答：风格差的终值方向、风格差的归一化方向、长度相关性、ratio 图，以及 within / between 原值图。更细的 progress 规律和 endpoint 规律拆到了后面两个专题页。")
    lines.append("")
    lines.append("## 5. 指标筛选证据表")
    lines.append("")
    scalar_rows = []
    for row in global_summary["scalar_evidence_rows"]:
        verdict = "仅做诊断"
        if row["metric_key"] in {"raw_erank", "raw_path_sum"}:
            verdict = "剔除：长度/风格代理"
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
        verdict = "保留"
        if row["metric_key"] != "nn_traj_novelty":
            verdict = "次级诊断"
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
            ["指标", "corr(tokens)", "corr(style_score)", "Detailed>Concise", "组间/组内中位比", "结论"],
            scalar_rows,
        )
    )
    lines.append("")
    lines.append("### Novelty 指标")
    lines.append("")
    lines.append(
        md_table(
            ["指标", "corr(tokens)", "corr(style_score)", "组间/组内中位比", "结论"],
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
                escape_md(category_cn(row["category"])),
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
                "可切分方法组数",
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
    lines.append("## 7. 代表题")
    lines.append("")
    top_rows = global_summary["top_multi_method_questions"][:4]
    for row in top_rows:
        lines.append(
            f"- [{row['qid']}](questions/{row['qid']}.md)：TrajRatio={fmt(row['traj_ratio'],3)}，"
            f"LateTrajRatio={fmt(row['late_traj_ratio'],3)}，EndpointRatio={fmt(row['endpoint_ratio'],3)}。"
        )
    lines.append("")
    return "\n".join(lines)


def build_metric_definitions_markdown(global_summary: dict) -> str:
    page_path = REPORT_DIR / "01_metric_definitions.md"
    lines = []
    lines.append("# 指标定义与计算口径")
    lines.append("")
    lines.append("- 返回总览：[`00_overview.md`](00_overview.md)")
    lines.append("")
    lines.append("## 1. 数据口径")
    lines.append("")
    lines.append("- 每条 rollout 都直接使用原始 `response_hidden_states`，不按 newline 分段。")
    lines.append("- 记第 `i` 条 rollout 的 hidden 序列为")
    lines.append("")
    lines.append("$$")
    lines.append("H_i=[h_{i,1},h_{i,2},\\dots,h_{i,T_i}]\\in\\mathbb{R}^{T_i\\times d}")
    lines.append("$$")
    lines.append("")
    lines.append("- progress 曲线使用 shared checkpoints `p\\in\\{0,0.05,\\dots,1.0\\}`。对某个 progress `p`，先取对应 token 位置 `t_i(p)`，再用前缀")
    lines.append("")
    lines.append("$$")
    lines.append("H_i^{(p)}=[h_{i,1},\\dots,h_{i,t_i(p)}]")
    lines.append("$$")
    lines.append("")
    lines.append("- 因而 progress 指标反映的是“到当前进度为止，这条 hidden 前缀长成什么样”。")
    lines.append("")
    lines.append("## 2. 结构指标")
    lines.append("")
    lines.append("设 `H` 的奇异值为 `\\sigma_1,\\dots,\\sigma_r`。定义两组权重：")
    lines.append("")
    lines.append("$$")
    lines.append("p_k=\\frac{\\sigma_k^2}{\\sum_j \\sigma_j^2},\\qquad q_k=\\frac{\\sigma_k}{\\sum_j \\sigma_j}")
    lines.append("$$")
    lines.append("")
    lines.append("则")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{Entropy}(H)=-\\sum_k p_k\\log p_k")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{ER}(H)=\\exp\\!\\left(-\\sum_k q_k\\log q_k\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{Anisotropy}(H)=\\frac{\\sigma_1^2}{\\sum_j \\sigma_j^2}")
    lines.append("$$")
    lines.append("")
    lines.append("- `Entropy` 看的是能量分布是否均匀。更大表示能量不只集中在少数主方向。")
    lines.append("- `ER` 看的是有效展开的谱维数。更大表示 hidden states 在更多方向上铺开。")
    lines.append("- `Anisotropy` 看的是最大主方向吃掉多少能量。更大表示更“单轴化”、更模板化。")
    lines.append("")
    lines.append("## 3. Intrinsic Dimension")
    lines.append("")
    lines.append("- 对 `H` 的每个 token hidden state，计算它到其余 token hidden states 的最近邻距离 `r_1` 和次近邻距离 `r_2`。")
    lines.append("- 定义")
    lines.append("")
    lines.append("$$")
    lines.append("\\mu_t=\\frac{r_2(h_t)}{r_1(h_t)}")
    lines.append("$$")
    lines.append("")
    lines.append("- 去掉最尾部 `10%` 的大比值后，对 `x_t=\\log \\mu_t` 与经验量 `y_t=-\\log(1-\\hat F_t)` 做过原点最小二乘，斜率记为 `ID(H)`。")
    lines.append("- 直观上，`ID` 更像“局部邻域里需要多少维才能解释这些点的排布”。")
    lines.append("")
    lines.append("## 4. 轨迹长度与距离指标")
    lines.append("")
    lines.append("相邻 token hidden state 的路径长度定义为")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{CosDistSum}(H_i)=\\sum_{t=2}^{T_i}\\left(1-\\cos(h_{i,t},h_{i,t-1})\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("- 它描述的是 rollout 在 hidden space 里走了多长。这个量通常会随着答案变长而变大。")
    lines.append("")
    lines.append("## 5. Progress 距离与最终 endpoint")
    lines.append("")
    lines.append("对同题其他正确 rollout 的集合 `\\mathcal{S}_q(i)`，定义同进度平均距离")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{PeerDist@p}(i,p)=\\frac{1}{|\\mathcal{S}_q(i)|}\\sum_{j\\in\\mathcal{S}_q(i)}\\left(1-\\cos\\big(h_i(t_i(p)),h_j(t_j(p))\\big)\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("最终 endpoint 距离定义为")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{FinalEndpointDist}(i)=\\frac{1}{|\\mathcal{S}_q(i)|}\\sum_{j\\in\\mathcal{S}_q(i)}\\left(1-\\cos(h_{i,T_i},h_{j,T_j})\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("- `PeerDist@p` 是 progress 指标，会形成曲线。")
    lines.append("- `Final EndpointDist` 只看最后一个 hidden state，没有 progress。")
    lines.append("- 这两者在旧版里被混淆了，这次已经完全拆开。")
    lines.append("")
    lines.append("## 6. Pairwise 是怎么定义的")
    lines.append("")
    lines.append("- 对同一道题的正确 rollout 集合，先枚举所有无序 pair")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathcal{P}_q=\\{(i,j)\\mid i<j,\\ i,j\\in \\mathcal{C}_q\\}")
    lines.append("$$")
    lines.append("")
    lines.append("- 每个 pair 都会得到 shared-progress trajectory distance：")
    lines.append("")
    lines.append("$$")
    lines.append("d_{\\mathrm{traj}}(i,j)=\\frac{1}{21}\\sum_{p\\in\\{0,0.05,\\dots,1\\}}\\left(1-\\cos\\big(h_i(t_i(p)),h_j(t_j(p))\\big)\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("- `LateTrajDist` 取最后 6 个 shared progress 点的平均；`PeakTrajDist` 取 21 个 progress 点里的最大值；`EndpointDist` 只看最后一个 hidden state 的 cosine distance。")
    lines.append("- 然后按 pair 的文本关系把它们分成四类：")
    lines.append("- `different_method`：左右两条 rollout 属于不同方法组。")
    lines.append("- `same_method_same_style`：同一方法组且风格也相同。")
    lines.append("- `same_method_concise_vs_detailed`：同一方法组里 concise 对 detailed。")
    lines.append("- `same_method_with_standard`：同一方法组里至少一边是 standard。")
    lines.append("- 对 `dER / dEntropy / dAnisotropy / dID / dPath / dER/token`，都是先算每条 rollout 的终值指标，再对 pair 取绝对差。")
    lines.append("")
    lines.append("## 7. between / within 比值是怎么来的")
    lines.append("")
    lines.append("- `between` 只取 `different_method` 的 pair。")
    lines.append("- `within` 把三类 `same_method_*` pair 全部合并。")
    lines.append("- 对任意 pairwise 指标 `m(i,j)`，定义：")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{WithinMean}_m=\\frac{1}{|\\mathcal{P}^{\\mathrm{within}}_q|}\\sum_{(i,j)\\in \\mathcal{P}^{\\mathrm{within}}_q} m(i,j),\\qquad")
    lines.append("\\mathrm{BetweenMean}_m=\\frac{1}{|\\mathcal{P}^{\\mathrm{between}}_q|}\\sum_{(i,j)\\in \\mathcal{P}^{\\mathrm{between}}_q} m(i,j)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append("\\mathrm{MeanRatio}_m=\\frac{\\mathrm{BetweenMean}_m}{\\mathrm{WithinMean}_m}")
    lines.append("$$")
    lines.append("")
    lines.append("- 同时也会算 `WithinMedian / BetweenMedian / MedianRatio`，避免只被少数大 pair 带偏。")
    lines.append("- `1` 只是相对参照线，不是绝对阈值。")
    lines.append("- `MeanRatio > 1` 表示不同方法 pair 平均更远。")
    lines.append("- `MeanRatio = 1` 表示不同方法和同方法一样远。")
    lines.append("- `MeanRatio < 1` 表示同方法内部差异反而更大。")
    lines.append("- 因为高维 hidden 向量的距离本来就可能整体偏小，所以必须连同原始 `within / between` 数值、gap、pair 数一起看，不能只看比值本身。")
    lines.append("")
    lines.append("## 8. 探索候选指标")
    lines.append("")
    lines.append("shared-progress 轨迹距离定义为")
    lines.append("")
    lines.append("$$")
    lines.append("d_{\\mathrm{traj}}(i,j)=\\frac{1}{21}\\sum_{p\\in\\{0,0.05,\\dots,1\\}}\\left(1-\\cos\\big(h_i(t_i(p)),h_j(t_j(p))\\big)\\right)")
    lines.append("$$")
    lines.append("")
    lines.append("最近邻轨迹新颖度定义为")
    lines.append("")
    lines.append("$$")
    lines.append("n_{\\mathrm{NN}}(i,S_q)=\\min_{j\\in S_q\\setminus\\{i\\}} d_{\\mathrm{traj}}(i,j)")
    lines.append("$$")
    lines.append("")
    lines.append("- 这个量直接衡量“这条正确 rollout 离已有正确轨迹最近还有多远”。")
    lines.append("- 在本次 12 题里，它和 token 数的相关性是 "
                 f"`{fmt(global_summary['correlations']['nn_traj_novelty_vs_tokens'], 3)}`，"
                 "明显弱于 raw ER 与 raw CosDistSum。")
    lines.append("")
    lines.append("## 9. 这页怎么用")
    lines.append("")
    lines.append("- 看逐题页时，凡是 progress 曲线和 progress 表，默认都不包含最终 endpoint。")
    lines.append("- 看 `Entropy / ER / Anisotropy / ID` 时，要分两层理解：")
    lines.append("- 一层是题内组内变化，回答“同一种方法写得更详细时，hidden 结构怎么变”。")
    lines.append("- 一层是跨题稳定性，回答“这个指标能不能拿来做通用探索奖励”。")
    return "\n".join(lines)


def build_global_patterns_markdown(
    global_summary: dict,
    style_curve_plot: Path,
    style_delta_progress_plot: Path,
    raw_delta_plot: Path,
    normalized_delta_plot: Path,
) -> str:
    page_path = GLOBAL_PATTERNS_PAGE
    lines = []
    lines.append("# 全局风格与结构指标规律")
    lines.append("")
    lines.append("- 返回总览：[`00_overview.md`](00_overview.md)")
    lines.append("- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)")
    lines.append("")
    lines.append("## 1. 先看最稳定的规律")
    lines.append("")
    lines.append(
        f"- 在 `{global_summary['style_family_count']}` 个稳定风格方法组里，Detailed 相对 Concise："
        f"`raw ER` 上升 `{global_summary['raw_positive_counts']['raw_erank']}/{global_summary['style_family_count']}`，"
        f"`raw CosDistSum` 上升 `{global_summary['raw_positive_counts']['raw_path_sum']}/{global_summary['style_family_count']}`。"
    )
    lines.append(
        f"- 但 `ER/token` 上升只有 `{global_summary['normalized_positive_counts']['er_per_token']}/{global_summary['style_family_count']}`，"
        f"`ER/Path` 上升只有 `{global_summary['normalized_positive_counts']['er_per_path']}/{global_summary['style_family_count']}`。"
    )
    lines.append(
        "- 因此，对正确 rollout 而言，“更详细”最稳定的现象不是单位长度更会展开，而是整条 hidden 轨迹被拉长。"
    )
    lines.append("")
    lines.append("## 2. 风格组 progress 均值图")
    lines.append("")
    lines.append(f"![global style family equal curves]({escape_md(relpath(style_curve_plot, page_path))})")
    lines.append("")
    lines.append("- 这张图是对每个可切分方法组先求组内均值，再在方法组之间等权平均。它回答的是“跨题看，concise / standard / detailed 的均值轨迹怎么走”。")
    lines.append("- 从图上最稳定的是 ER 与 CosDistSum：Detailed 整段高于 Standard，Standard 又整体高于 Concise。")
    lines.append("- Entropy 往往也会随 detail 增加而上抬，但没有 ER / CosDistSum 那么稳定。")
    lines.append("- Anisotropy 与 ID 的三条曲线经常靠得很近，甚至交叉，说明它们更依赖具体题目和具体方法。")
    lines.append("")
    lines.append("## 3. Detailed - Concise 的 progress 差值")
    lines.append("")
    lines.append(f"![global style delta progress]({escape_md(relpath(style_delta_progress_plot, page_path))})")
    lines.append("")
    progress_rows = []
    for metric_key, title in [
        ("prefix_erank", "ER"),
        ("prefix_entropy", "Entropy"),
        ("prefix_anisotropy", "Anisotropy"),
        ("prefix_id", "ID"),
        ("prefix_cosdissum", "CosDistSum"),
        (PROGRESS_PEERDIST_METRIC[0], "PeerDist@p"),
    ]:
        frac_map = global_summary["style_progress_delta_summary"].get(metric_key, {})
        for frac in [0.25, 0.50, 0.75, 1.00]:
            row = frac_map.get(str(frac))
            if row is None:
                continue
            progress_rows.append(
                [
                    title,
                    fmt(frac, 2),
                    fmt(row["mean_delta"], 4),
                    f"{row['positive_count']}/{row['question_count']}",
                    f"{row['negative_count']}/{row['question_count']}",
                ]
            )
    lines.append(
        md_table(
            ["指标", "progress", "Detailed-Concise 均值", "正方向题数", "负方向题数"],
            progress_rows,
        )
    )
    lines.append("")
    lines.append("- `ER` 与 `CosDistSum` 的差值从前段到后段持续增大，这是“更详细主要把中后段轨迹继续拉长”的直接证据。")
    lines.append("- `Entropy` 在前段更稳定地为正，到了终点只剩部分题目仍为正，说明更详细在早期更容易打开分布，但到后段不一定保留。")
    lines.append("- `Anisotropy` 与 `ID` 的正负方向在不同题里会切换，不能把它们当成单调的 detail 指标。")
    lines.append("- `PeerDist@p` 也没有稳定单调性，因此它更适合作解释“组内什么时候开始分开”，不适合作统一奖励。")
    lines.append("")
    lines.append("## 4. 终值差值图")
    lines.append("")
    lines.append(f"![global raw style delta]({escape_md(relpath(raw_delta_plot, page_path))})")
    lines.append("")
    lines.append(f"![global normalized style delta]({escape_md(relpath(normalized_delta_plot, page_path))})")
    lines.append("")
    pattern_rows = []
    for row in global_summary["style_metric_pattern_rows"]:
        pattern_rows.append(
            [
                escape_md(row["metric_name"]),
                f"{row['positive_count']}/{row['family_count']}",
                f"{row['negative_count']}/{row['family_count']}",
                fmt(row["mean_delta"], 4),
            ]
        )
    lines.append(
        md_table(
            ["指标", "Detailed>Concise", "Detailed<Concise", "平均差值"],
            pattern_rows,
        )
    )
    lines.append("")
    middle_rows = []
    for metric_key, metric_name in global_summary["style_middle_metric_map"].items():
        middle_rows.append(
            [
                metric_name,
                f"{global_summary['style_middle_counts'].get(metric_key, 0)}/{global_summary['style_middle_family_count']}",
            ]
        )
    lines.append("### Standard 是否落在 Concise 与 Detailed 中间")
    lines.append("")
    lines.append(
        md_table(
            ["指标", "Standard 落在两端之间的次数"],
            middle_rows,
        )
    )
    lines.append("")
    lines.append("- `Standard` 在 `Raw ER`、`Raw CosDistSum` 上最像“中间态”；在 `Entropy / ID / Anisotropy / Final EndpointDist` 上则没有同样稳定。")
    lines.append("- 所以如果你要用 hidden 指标量化“只是更详细”这件事，ER/path 类指标更可靠；如果你要量化“是不是换了组织结构”，还得结合 pairwise trajectory 证据。")
    return "\n".join(lines)


def build_endpoint_method_markdown(
    question_payloads: list[dict],
    global_summary: dict,
    endpoint_plot: Path,
    method_separation_plot: Path,
    method_mean_plot: Path,
) -> str:
    page_path = ENDPOINT_PAGE
    lines = []
    lines.append("# Pairwise、Endpoint 与方法探索")
    lines.append("")
    lines.append("- 返回总览：[`00_overview.md`](00_overview.md)")
    lines.append("- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)")
    lines.append("")
    lines.append("## 1. 先把术语说清楚")
    lines.append("")
    lines.append("- `pairwise` 指的是：同一道题里，把所有正确 rollout 两两成对。")
    lines.append("- `between` 只取不同方法组的 pair；`within` 取所有同方法组的 pair。")
    lines.append("- `MeanRatio=BetweenMean/WithinMean`，`MedianRatio=BetweenMedian/WithinMedian`。")
    lines.append("- `1` 是参照线，不是绝对阈值。它只表示 between 和 within 一样大。")
    lines.append("- `PeerDist@p` 是 progress 指标；`Final EndpointDist` 只看终点。两者不能混着解释。")
    lines.append("")
    lines.append("## 2. 多方法题的 pairwise 比值图")
    lines.append("")
    lines.append(f"![global method separation]({escape_md(relpath(method_separation_plot, page_path))})")
    lines.append("")
    lines.append(f"![global method means]({escape_md(relpath(method_mean_plot, page_path))})")
    lines.append("")
    lines.append("- 第一张图画的是 `mean ratio=between mean / within mean`，第二张图画的是原始 `within mean / between mean`。两张图必须一起看。")
    lines.append("- 如果 ratio 稍微大于 1，但原始 gap 很小、pair 数也很少，就只能说“有弱分离趋势”，不能直接说方法一定分开。")
    lines.append("")
    lines.append("## 3. 逐题展开：between / within 原值")
    lines.append("")
    pairwise_rows = []
    for payload in question_payloads:
        if payload["category"] != "Multi-Method Correct":
            continue
        sep = payload["pairwise_analysis"]["method_separation"]
        pairwise_rows.append(
            [
                payload["qid"],
                str(sep["traj_dist_mean"]["within_count"]),
                str(sep["traj_dist_mean"]["between_count"]),
                fmt(sep["traj_dist_mean"]["within_mean"], 4),
                fmt(sep["traj_dist_mean"]["between_mean"], 4),
                fmt(sep["traj_dist_mean"]["mean_ratio"], 3),
                fmt(sep["traj_dist_late"]["within_mean"], 4),
                fmt(sep["traj_dist_late"]["between_mean"], 4),
                fmt(sep["traj_dist_late"]["mean_ratio"], 3),
                fmt(sep["endpoint_dist"]["within_mean"], 4),
                fmt(sep["endpoint_dist"]["between_mean"], 4),
                fmt(sep["endpoint_dist"]["mean_ratio"], 3),
            ]
        )
    lines.append(
        md_table(
            [
                "题号",
                "Within Pairs",
                "Between Pairs",
                "Within Traj",
                "Between Traj",
                "TrajRatio",
                "Within Late",
                "Between Late",
                "LateRatio",
                "Within Endpoint",
                "Between Endpoint",
                "EndpointRatio",
            ],
            pairwise_rows,
        )
    )
    lines.append("")
    lines.append("- `question_00008` 是这 12 题里最清楚的多方法题：Traj、Late、Endpoint 三个 ratio 都在 1 以上，且 endpoint gap 也不小。")
    lines.append("- `question_00000` 的 TrajRatio 只有轻微大于 1，LateRatio 已经回到 1 附近，EndpointRatio 还小于 1。这说明文本上有两种方法，但 hidden 轨迹只是在前段轻微分开，后段和终点并没有稳定分离。")
    lines.append("- `question_00005` 与 `question_00007` 更说明不能迷信“文本上是两种方法”。因为 between 不一定比 within 更大，组内写法差异反而可能更强。")
    lines.append("")
    lines.append("## 4. 不只看距离：其他 pairwise 指标")
    lines.append("")
    metric_rows = []
    for payload in question_payloads:
        if payload["category"] != "Multi-Method Correct":
            continue
        sep = payload["pairwise_analysis"]["method_separation"]
        metric_rows.append(
            [
                payload["qid"],
                fmt(sep["delta_raw_erank"]["mean_ratio"], 3),
                fmt(sep["delta_raw_path_sum"]["mean_ratio"], 3),
                fmt(sep["delta_raw_entropy"]["mean_ratio"], 3),
                fmt(sep["delta_raw_anisotropy"]["mean_ratio"], 3),
                fmt(sep["delta_raw_id"]["mean_ratio"], 3),
                escape_md(payload["question_focus_cn"]),
            ]
        )
    lines.append(
        md_table(
            ["题号", "dER Ratio", "dPath Ratio", "dEntropy Ratio", "dAnis Ratio", "dID Ratio", "文本说明"],
            metric_rows,
        )
    )
    lines.append("")
    lines.append("- 当 `dER / dPath` 很大，但 `TrajRatio / LateRatio` 没有同步变大时，更像是不同写法的长短差异，而不是新方法探索。")
    lines.append("- 当 `dEntropy / dID / dAnisotropy` 某一项变大，而轨迹距离没有同步变大时，它只能说明结构组织不同，不能单独被解释成探索。")
    lines.append("- `question_00008` 的 `dER Ratio` 与 `dPath Ratio` 都远高于 1，同时 TrajRatio 也高于 1，才比较像真正的方法分叉。")
    lines.append("")
    lines.append("## 5. endpoint 单独看")
    lines.append("")
    lines.append(f"![global endpoint patterns]({escape_md(relpath(endpoint_plot, page_path))})")
    lines.append("")
    lines.append(
        f"- 在 `{global_summary['style_family_count']}` 个稳定风格方法组里，Detailed 相对 Concise 的最终 endpoint 差值为正的只有 "
        f"`{global_summary['raw_positive_counts']['raw_endpointcos']}/{global_summary['style_family_count']}`。"
    )
    lines.append("- 这说明“更详细”并不会稳定地把终点推得更远。很多题里文本变长了，但最后仍然收敛到相近终点。")
    lines.append("")
    endpoint_rows = []
    for row in global_summary["endpoint_family_rows"]:
        endpoint_rows.append(
            [
                row["qid"],
                row["method_group_code"],
                fmt(row["endpoint_delta"], 4),
            ]
        )
    lines.append(
        md_table(
            ["题号", "方法组", "Detailed-Concise 的 Final EndpointDist"],
            endpoint_rows,
        )
    )
    lines.append("")
    lines.append(
        f"- 跨多方法题的中位比值里，TrajDist=`{fmt(global_summary['pair_metric_ratios']['traj_dist_mean']['median_ratio'], 3)}`，"
        f"LateTrajDist=`{fmt(global_summary['pair_metric_ratios']['traj_dist_late']['median_ratio'], 3)}`，"
        f"EndpointDist=`{fmt(global_summary['pair_metric_ratios']['endpoint_dist']['median_ratio'], 3)}`。"
    )
    lines.append("- 这说明真正的方法探索首先会体现在整条 trajectory 的分离，其次才可能体现在 endpoint。")
    lines.append("- 如果某题只有 endpoint 稍微分开，而 TrajDist 比值不明显，那通常不够构成可靠的方法探索证据。")
    lines.append("")
    lines.append("## 6. 这一页对奖励设计的启发")
    lines.append("")
    lines.append("- `Final EndpointDist` 不能单独当奖励，因为它跨题不稳定，且很容易把“同方法不同终点微扰”误判成探索。")
    lines.append("- `PeerDist@p` 也不适合作统一奖励，因为它经常只是局部进度上的暂时偏离。")
    lines.append("- 真正更稳的是 shared-progress trajectory novelty：它把整条正确轨迹都纳入比较，而不是只看某一个点。")
    lines.append("- 因而 reward 里应该把 ratio、gap 和 raw pair 表当作离线证据，而不是直接把它们硬塞进训练奖励。")
    return "\n".join(lines)


def build_reward_markdown(
    global_summary: dict,
    length_corr_plot: Path,
    method_separation_plot: Path,
) -> str:
    page_path = REWARD_PAGE
    rd = global_summary["reward_design"]
    lines = []
    lines.append("# Intrinsic Reward 设计")
    lines.append("")
    lines.append("- 返回总览：[`00_overview.md`](00_overview.md)")
    lines.append("- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)")
    lines.append("- 全局风格规律：[`02_global_style_and_structure_patterns.md`](02_global_style_and_structure_patterns.md)")
    lines.append("- pairwise 与 endpoint：[`03_pairwise_and_endpoint_evidence.md`](03_pairwise_and_endpoint_evidence.md)")
    lines.append("")
    lines.append("## 1. 先给最终结论")
    lines.append("")
    lines.append("- 这次不再把很多指标硬加在一起。最终只保留一个核心探索信号：`正确 rollout 集合内的最近邻 trajectory novelty`。")
    lines.append("- `raw ER / raw CosDistSum` 被剔除，因为它们与 token 数高度相关，主要是在奖励“写得更长”。")
    lines.append("- `Entropy / ID / Anisotropy / Final EndpointDist / PeerDist@p` 不进最终奖励，只保留为诊断图和解释指标。")
    lines.append("")
    lines.append("## 2. 为什么不用 ER / CosDistSum 当奖励")
    lines.append("")
    lines.append(
        f"- 在这 12 题的正确 rollout 上，`corr(tokens, raw ER)={fmt(global_summary['correlations']['raw_erank_vs_tokens'],3)}`，"
        f"`corr(tokens, raw CosDistSum)={fmt(global_summary['correlations']['raw_path_sum_vs_tokens'],3)}`。"
    )
    lines.append(
        f"- 在 `{global_summary['style_family_count']}` 个稳定风格方法组里，Detailed 相对 Concise，raw ER 增大次数是 "
        f"`{global_summary['raw_positive_counts']['raw_erank']}/{global_summary['style_family_count']}`，"
        f"raw CosDistSum 增大次数是 `{global_summary['raw_positive_counts']['raw_path_sum']}/{global_summary['style_family_count']}`，"
        f"但 ER/token 增大次数只有 `{global_summary['normalized_positive_counts']['er_per_token']}/{global_summary['style_family_count']}`。"
    )
    lines.append("")
    lines.append(f"![global length correlation]({escape_md(relpath(length_corr_plot, page_path))})")
    lines.append("")
    lines.append("- 这张图直接说明 raw ER 与 raw CosDistSum 会随着 token 数几乎线性抬升，因此它们更像展开长度代理，而不是方法探索信号。")
    lines.append("")
    lines.append("## 3. 为什么保留 NN Trajectory Novelty")
    lines.append("")
    lines.append(f"![global method separation]({escape_md(relpath(method_separation_plot, page_path))})")
    lines.append("")
    lines.append(
        f"- `corr(tokens, NN Traj Novelty)={fmt(global_summary['correlations']['nn_traj_novelty_vs_tokens'],3)}`，"
        f"`corr(style_score, NN Traj Novelty)={fmt(global_summary['style_correlations']['nn_traj_novelty_vs_style_score'],3)}`。"
    )
    lines.append("- 它不会像 raw ER 那样天然把长答案推高。")
    lines.append("- 更重要的是，它直接比较的是 shared-progress 的整条 trajectory，与 pairwise 方法分离的定义是同一口径。")
    lines.append("- 这里也不把 `ratio>1` 当成训练阈值；`ratio` 只是离线证据，真正进 reward 的仍然是逐条 rollout 的最近邻 trajectory novelty。")
    lines.append("")
    lines.append("## 4. 候选指标筛选表")
    lines.append("")
    scalar_rows = []
    for row in global_summary["scalar_evidence_rows"]:
        verdict = "仅做诊断"
        if row["metric_key"] in {"raw_erank", "raw_path_sum"}:
            verdict = "剔除"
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
        verdict = "保留" if row["metric_key"] == "nn_traj_novelty" else "次级诊断"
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
            ["指标", "corr(tokens)", "corr(style_score)", "Detailed>Concise", "组间/组内中位比", "决策"],
            scalar_rows,
        )
    )
    lines.append("")
    lines.append("### Novelty 指标")
    lines.append("")
    lines.append(
        md_table(
            ["指标", "corr(tokens)", "corr(style_score)", "组间/组内中位比", "决策"],
            novelty_rows,
        )
    )
    lines.append("")
    lines.append("## 5. 最终保留的 reward 公式")
    lines.append("")
    lines.append("这次不再把多个结构指标加权求和。最终只保留 `NN trajectory novelty`。")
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
    lines.append("## 6. GRPO 中怎么用")
    lines.append("")
    lines.append("- 训练初期先把 `\\lambda(t)` 设得很小，只让模型先学会做对。")
    lines.append("- 当 prompt 内已经积累到至少两条高质量正确 rollout 时，再开启 novelty 奖励。")
    lines.append("- novelty 是 prompt 内比较，不是全局比较。这样它奖励的是“同一道题内部的额外正确路径”，而不是跨题长度差异。")
    lines.append("- `Entropy / ID / Anisotropy / Final EndpointDist` 只用于离线诊断：一旦 reward 学偏了，用这些图回头看它到底在鼓励更长、还是在鼓励真正分开的轨迹。")
    lines.append("")
    lines.append("## 7. 训练时监控什么")
    lines.append("")
    lines.append("- `mean task reward`")
    lines.append("- `accepted correct ratio`")
    lines.append("- `mean nn trajectory novelty inside accepted set`")
    lines.append("- `raw ER / raw CosDistSum vs tokens` 是否重新变强")
    lines.append("- 留出题集上的 `组间/组内 trajectory ratio`")
    lines.append("- 诊断图里的 `Entropy / ID / Anisotropy / Final EndpointDist` 是否出现异常漂移")
    lines.append("")
    return "\n".join(lines)


def build_readme() -> str:
    lines = []
    lines.append("# 解释型正确探索报告")
    lines.append("")
    lines.append("- 总览：[`00_overview.md`](00_overview.md)")
    lines.append("- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)")
    lines.append("- 全局风格规律：[`02_global_style_and_structure_patterns.md`](02_global_style_and_structure_patterns.md)")
    lines.append("- pairwise 与 endpoint：[`03_pairwise_and_endpoint_evidence.md`](03_pairwise_and_endpoint_evidence.md)")
    lines.append("- Reward 设计：[`04_intrinsic_reward_design.md`](04_intrinsic_reward_design.md)")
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
            "2. 在方法组内部重新判定 concise / standard / detailed，不再中位数硬切。",
            "3. 把 progress 的 PeerDist@p 和最终 Final EndpointDist 完全拆开分析。",
            "4. 逐题补上 raw pair 表、within/between 原值、ratio 图和中文解释，说明 pairwise 到底是怎么来的。",
            "5. 逐题解释 ER / Entropy / Anisotropy / ID / dPath 在组内与组间分别意味着什么。",
            "6. 单独汇总跨题的风格规律、pairwise 规律、endpoint 规律和方法探索规律。",
            "7. 把 intrinsic reward 收缩到单一核心信号，并补齐为什么保留、为什么剔除的证据。",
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
        peer_distance_plot = save_correct_progress_peer_distance_plot(payload)
        final_endpoint_plot = save_correct_final_endpoint_plot(payload)
        pairwise_distance_plot = save_question_pairwise_distance_plot(payload)
        pairwise_ratio_plot = save_question_pairwise_ratio_plot(payload)

        write_text(
            QUESTIONS_REPORT_DIR / f"{qid}.md",
            build_question_markdown(
                payload,
                answer_progress_plot,
                method_progress_plot,
                style_progress_plot,
                answer_metric_plot,
                peer_distance_plot,
                final_endpoint_plot,
                pairwise_distance_plot,
                pairwise_ratio_plot,
            ),
        )
        write_text(DATA_DIR / f"{qid}.json", json.dumps(serialize_question_payload(payload), ensure_ascii=False, indent=2))

    global_summary = compute_global_summary(question_payloads)
    style_label_plot = save_global_style_label_distribution_plot(question_payloads)
    raw_delta_plot = save_global_style_delta_raw_plot(question_payloads)
    normalized_delta_plot = save_global_style_delta_normalized_plot(question_payloads)
    length_corr_plot = save_global_length_correlation_plot(question_payloads)
    method_separation_plot = save_global_method_separation_plot(question_payloads)
    method_mean_plot = save_global_method_mean_comparison_plot(question_payloads)
    style_curve_plot = save_global_style_curve_plot(global_summary)
    style_delta_progress_plot = save_global_style_delta_progress_plot(global_summary)
    endpoint_plot = save_global_endpoint_pattern_plot(global_summary)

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
            method_mean_plot,
        ),
    )
    write_text(
        REPORT_DIR / "01_metric_definitions.md",
        build_metric_definitions_markdown(global_summary),
    )
    write_text(
        GLOBAL_PATTERNS_PAGE,
        build_global_patterns_markdown(
            global_summary,
            style_curve_plot,
            style_delta_progress_plot,
            raw_delta_plot,
            normalized_delta_plot,
        ),
    )
    write_text(
        ENDPOINT_PAGE,
        build_endpoint_method_markdown(
            question_payloads,
            global_summary,
            endpoint_plot,
            method_separation_plot,
            method_mean_plot,
        ),
    )
    write_text(
        REWARD_PAGE,
        build_reward_markdown(
            global_summary,
            length_corr_plot,
            method_separation_plot,
        ),
    )
    write_text(REPORT_DIR / "README.md", build_readme())
    write_text(REPORT_DIR / "TODO.md", build_todo())
    write_text(DATA_DIR / "global_summary.json", json.dumps(global_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
