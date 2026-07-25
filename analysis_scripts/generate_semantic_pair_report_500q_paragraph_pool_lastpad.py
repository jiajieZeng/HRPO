from __future__ import annotations

import json
import shutil
import os
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as base  # noqa: E402
import analysis_scripts.generate_semantic_pair_report_500q_paragraph_pool_10bin as p15  # noqa: E402


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
REPORT_DIR = Path(os.environ.get("HRPO_REPORT_DIR", str(RUN_DIR / "hidden_state_action_composition_report_20260407")))
REPORT_DATA_DIR = REPORT_DIR / "report_data"
SCRIPTS_DIR = REPORT_DIR / "scripts"
FULL_LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"

PLOTS_SUBDIR = "plots_paragraph_pool_lastpad"
PLOTS_DIR = REPORT_DIR / PLOTS_SUBDIR
DOC_PATH = REPORT_DIR / "23_semantic_pair_report_500q_paragraph_pool_lastpad.md"
SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_paragraph_pool_lastpad_summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_semantic_pair_report_500q_paragraph_pool_lastpad.py"

REPRESENTATIVE_TRI_TYPE_QUESTIONS = ["question_00442", "question_00487", "question_00161"]
PAIR_TYPES = ["same_family_same_route", "same_family_diff_route", "diff_family"]


def fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.5))


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage_indices(length: int, stage: str) -> list[int]:
    centers = [(idx + 0.5) / float(length) for idx in range(length)]
    if stage == "whole":
        return list(range(length))
    if stage == "early":
        return [idx for idx, p in enumerate(centers) if p < 0.35]
    if stage == "mid":
        return [idx for idx, p in enumerate(centers) if 0.35 <= p < 0.70]
    if stage == "midlate":
        return [idx for idx, p in enumerate(centers) if p >= 0.35]
    if stage == "late":
        return [idx for idx, p in enumerate(centers) if p >= 0.70]
    raise ValueError(stage)


def stage_mean(curve: list[float], stage: str) -> float | None:
    idxs = stage_indices(len(curve), stage)
    if not idxs:
        return None
    return mean([curve[idx] for idx in idxs])


def scalar_summary(curve: list[float]) -> dict[str, float]:
    return {
        "early": stage_mean(curve, "early") or 0.0,
        "midlate": stage_mean(curve, "midlate") or 0.0,
        "late": stage_mean(curve, "late") or 0.0,
        "endpoint": curve[-1] if curve else 0.0,
    }


def pair_type_for(left_label: dict, right_label: dict, left_row: dict, right_row: dict) -> str:
    same_family = left_label["method_family"] == right_label["method_family"]
    same_route = left_row["cluster_label"] == right_row["cluster_label"]
    if same_family and same_route:
        return "same_family_same_route"
    if same_family and not same_route:
        return "same_family_diff_route"
    return "diff_family"


def cosine_curve_from_sequences(left: torch.Tensor, right: torch.Tensor) -> list[float]:
    assert int(left.size(0)) == int(right.size(0))
    return [base.cosine_distance(left[idx], right[idx]) for idx in range(int(left.size(0)))]


class LastPadSequenceCache:
    def __init__(self, max_len_by_question: dict[str, int]):
        self.max_len_by_question = max_len_by_question

    @lru_cache(maxsize=128)
    def _load(self, question_id: str, answer_index: int) -> torch.Tensor:
        seq = p15.load_paragraph_pooled_sequence(question_id, answer_index).detach().to(torch.float32)
        if seq.ndim == 1:
            seq = seq.unsqueeze(0)
        target_len = self.max_len_by_question[question_id]
        if int(seq.size(0)) < target_len:
            pad = seq[-1:].repeat(target_len - int(seq.size(0)), 1)
            seq = torch.cat([seq, pad], dim=0)
        return seq

    def __getitem__(self, key: tuple[str, int]) -> torch.Tensor:
        qid, answer_index = key
        return self._load(qid, int(answer_index))


def build_lastpad_sequence_cache(answer_rows: list[dict[str, str]]) -> tuple[LastPadSequenceCache, dict[str, int], dict[tuple[str, int], int]]:
    para_count_cache: dict[tuple[str, int], int] = {}
    max_len_by_question: dict[str, int] = defaultdict(int)

    for row in answer_rows:
        qid = row["question_id"]
        ans = int(row["answer_index"])
        key = (qid, ans)
        count = len(p15.paragraph_spans_for_answer(qid, ans))
        count = max(1, int(count))
        para_count_cache[key] = count
        max_len_by_question[qid] = max(max_len_by_question[qid], count)

    max_len_by_question = dict(max_len_by_question)
    return LastPadSequenceCache(max_len_by_question), max_len_by_question, para_count_cache


def filter_complete_label_blocks(answer_rows: list[dict[str, str]], label_blocks: list[dict]) -> tuple[list[dict], list[dict]]:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    kept = []
    skipped = []
    for block in label_blocks:
        question_id = block["question_id"]
        label_indexes = {int(item["answer_index"]) for item in block.get("labels", [])}
        correct_indexes = {idx for idx, row in by_question_answer[question_id].items() if row["correct"] == "1"}
        missing = sorted(correct_indexes - label_indexes)
        if missing:
            skipped.append(
                {
                    "question_id": question_id,
                    "missing_correct_answer_indexes": missing,
                    "label_count": len(label_indexes),
                    "correct_count": len(correct_indexes),
                }
            )
            continue
        kept.append(block)
    return kept, skipped


def build_question_curve_rows(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
    sequence_cache: dict[tuple[str, int], torch.Tensor],
    max_len_by_question: dict[str, int],
) -> list[dict]:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    rows = []
    for block in label_blocks:
        qid = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = [
            idx for idx, row in sorted(by_question_answer[qid].items()) if row["correct"] == "1" and idx in labels
        ]
        if len(correct_indexes) < 2:
            continue
        type_to_curves: dict[str, list[list[float]]] = defaultdict(list)
        for left_pos, left in enumerate(correct_indexes):
            for right in correct_indexes[left_pos + 1 :]:
                pair_type = pair_type_for(labels[left], labels[right], by_question_answer[qid][left], by_question_answer[qid][right])
                curve = cosine_curve_from_sequences(sequence_cache[(qid, left)], sequence_cache[(qid, right)])
                type_to_curves[pair_type].append(curve)

        row = {"question_id": qid, "max_paragraph_len": max_len_by_question[qid]}
        for pair_type in PAIR_TYPES:
            curves = type_to_curves[pair_type]
            row[f"{pair_type}_pair_count"] = len(curves)
            row[pair_type] = list(np.mean(np.asarray(curves, dtype=np.float64), axis=0)) if curves else None
        rows.append(row)
    return rows


def compute_pair_type_stats(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
    sequence_cache: dict[tuple[str, int], torch.Tensor],
    para_count_cache: dict[tuple[str, int], int],
) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_scalars: dict[str, list[dict[str, float]]] = defaultdict(list)
    paragraph_count_rows: list[dict[str, int | str]] = []

    for block in label_blocks:
        qid = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = [
            idx for idx, row in sorted(by_question_answer[qid].items()) if row["correct"] == "1" and idx in labels
        ]
        if len(correct_indexes) < 2:
            continue
        for idx in correct_indexes:
            paragraph_count_rows.append({"question_id": qid, "answer_index": idx, "paragraph_count": para_count_cache[(qid, idx)]})
        for left_pos, left in enumerate(correct_indexes):
            for right in correct_indexes[left_pos + 1 :]:
                pair_type = pair_type_for(labels[left], labels[right], by_question_answer[qid][left], by_question_answer[qid][right])
                curve = cosine_curve_from_sequences(sequence_cache[(qid, left)], sequence_cache[(qid, right)])
                pair_type_curves[pair_type].append(curve)
                scalar = scalar_summary(curve)
                scalar["question_id"] = qid
                scalar["left_paragraph_count"] = float(para_count_cache[(qid, left)])
                scalar["right_paragraph_count"] = float(para_count_cache[(qid, right)])
                scalar["paragraph_count_gap"] = abs(float(para_count_cache[(qid, left)] - para_count_cache[(qid, right)]))
                pair_type_scalars[pair_type].append(scalar)
    return {
        "pair_type_curves": pair_type_curves,
        "pair_type_scalars": pair_type_scalars,
        "paragraph_count_rows": paragraph_count_rows,
    }


def aggregate_step_curves(curves: list[list[float]]) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    max_len = max((len(curve) for curve in curves), default=0)
    steps = list(range(1, max_len + 1))
    means = []
    stds = []
    counts = []
    for step_idx in range(max_len):
        values = [float(curve[step_idx]) for curve in curves if len(curve) > step_idx]
        means.append(mean(values))
        stds.append(float(np.std(np.asarray(values, dtype=np.float64))) if values else 0.0)
        counts.append(len(values))
    return steps, np.asarray(means), np.asarray(stds), np.asarray(counts)


def plot_pair_type_curves(pair_type_curves: dict[str, list[list[float]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    ax = axes[0]
    count_ax = axes[1]
    for pair_type in PAIR_TYPES:
        curves = pair_type_curves[pair_type]
        if not curves:
            continue
        steps, curve_mean, curve_std, counts = aggregate_step_curves(curves)
        ax.plot(steps, curve_mean, linewidth=2.4, color=base.PAIR_TYPE_COLORS[pair_type], label=f"{base.PAIR_TYPE_LABELS_EN[pair_type]} (n={len(curves)})")
        ax.fill_between(steps, curve_mean - curve_std, curve_mean + curve_std, color=base.PAIR_TYPE_COLORS[pair_type], alpha=0.13)
        count_ax.plot(steps, counts, linewidth=2.0, color=base.PAIR_TYPE_COLORS[pair_type], label=base.PAIR_TYPE_LABELS_EN[pair_type])
    ax.set_xlabel("padded paragraph step")
    ax.set_ylabel("cosine distance")
    ax.set_title("Pair distance by padded paragraph step")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    count_ax.set_xlabel("step")
    count_ax.set_ylabel("pair count")
    count_ax.set_title("support")
    count_ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_question_level_curves(question_rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    ax = axes[0]
    count_ax = axes[1]
    for pair_type in PAIR_TYPES:
        curves = [row[pair_type] for row in question_rows if row[pair_type] is not None]
        if not curves:
            continue
        steps, curve_mean, curve_std, counts = aggregate_step_curves(curves)
        ax.plot(steps, curve_mean, linewidth=2.4, color=base.PAIR_TYPE_COLORS[pair_type], label=f"{base.PAIR_TYPE_LABELS_EN[pair_type]} (q={len(curves)})")
        ax.fill_between(steps, curve_mean - curve_std, curve_mean + curve_std, color=base.PAIR_TYPE_COLORS[pair_type], alpha=0.13)
        count_ax.plot(steps, counts, linewidth=2.0, color=base.PAIR_TYPE_COLORS[pair_type], label=base.PAIR_TYPE_LABELS_EN[pair_type])
    ax.set_xlabel("padded paragraph step")
    ax.set_ylabel("question-level mean distance")
    ax.set_title("Question-first average by padded paragraph step")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    count_ax.set_xlabel("step")
    count_ax.set_ylabel("question count")
    count_ax.set_title("support")
    count_ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def same_family_baseline(row: dict, step_idx: int) -> float | None:
    values = []
    for pair_type in ["same_family_same_route", "same_family_diff_route"]:
        curve = row[pair_type]
        if curve is not None and len(curve) > step_idx:
            values.append(float(curve[step_idx]))
    return mean(values) if values else None


def plot_ordering_fraction_curve(question_rows: list[dict], out_path: Path) -> dict[str, list[float]]:
    max_len = max((int(row["max_paragraph_len"]) for row in question_rows), default=0)
    steps = list(range(1, max_len + 1))
    same_diff_gt = []
    diff_gt_same = []
    diff_gt_same_diff = []
    support_same = []
    support_method = []
    support_extra = []
    for step_idx in range(max_len):
        same_flags = []
        method_flags = []
        extra_flags = []
        for row in question_rows:
            same_same = row["same_family_same_route"]
            same_diff = row["same_family_diff_route"]
            diff = row["diff_family"]
            if same_same is not None and same_diff is not None and len(same_same) > step_idx and len(same_diff) > step_idx:
                same_flags.append(1.0 if same_diff[step_idx] > same_same[step_idx] else 0.0)
            baseline = same_family_baseline(row, step_idx)
            if baseline is not None and diff is not None and len(diff) > step_idx:
                method_flags.append(1.0 if diff[step_idx] > baseline else 0.0)
            if same_diff is not None and diff is not None and len(same_diff) > step_idx and len(diff) > step_idx:
                extra_flags.append(1.0 if diff[step_idx] > same_diff[step_idx] else 0.0)
        same_diff_gt.append(mean(same_flags))
        diff_gt_same.append(mean(method_flags))
        diff_gt_same_diff.append(mean(extra_flags))
        support_same.append(len(same_flags))
        support_method.append(len(method_flags))
        support_extra.append(len(extra_flags))

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    ax = axes[0]
    ax.plot(steps, same_diff_gt, linewidth=2.4, color="#ee964b", label="same-diff > same-same")
    ax.plot(steps, diff_gt_same, linewidth=2.4, color="#c5283d", label="diff-family > same-family")
    ax.plot(steps, diff_gt_same_diff, linewidth=2.0, color="#287271", label="extra: diff-family > same-diff")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("padded paragraph step")
    ax.set_ylabel("question fraction")
    ax.set_title("Within-question ordering fraction by step")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    count_ax = axes[1]
    count_ax.plot(steps, support_same, color="#ee964b", linewidth=2.0, label="same comp")
    count_ax.plot(steps, support_method, color="#c5283d", linewidth=2.0, label="method comp")
    count_ax.plot(steps, support_extra, color="#287271", linewidth=2.0, label="extra comp")
    count_ax.set_xlabel("step")
    count_ax.set_ylabel("question count")
    count_ax.set_title("support")
    count_ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return {
        "steps": steps,
        "same_diff_gt_same_same": same_diff_gt,
        "diff_family_gt_same_family": diff_gt_same,
        "diff_family_gt_same_diff": diff_gt_same_diff,
        "support_same": support_same,
        "support_method": support_method,
        "support_extra": support_extra,
    }


def plot_gap_curve(question_rows: list[dict], out_path: Path) -> dict[str, float]:
    max_len = max((int(row["max_paragraph_len"]) for row in question_rows), default=0)
    steps = list(range(1, max_len + 1))
    gap1_mean = []
    gap2_mean = []
    support1 = []
    support2 = []
    for step_idx in range(max_len):
        gap1 = []
        gap2 = []
        for row in question_rows:
            same_same = row["same_family_same_route"]
            same_diff = row["same_family_diff_route"]
            diff = row["diff_family"]
            if same_same is not None and same_diff is not None and len(same_same) > step_idx and len(same_diff) > step_idx:
                gap1.append(float(same_diff[step_idx]) - float(same_same[step_idx]))
            baseline = same_family_baseline(row, step_idx)
            if baseline is not None and diff is not None and len(diff) > step_idx:
                gap2.append(float(diff[step_idx]) - baseline)
        gap1_mean.append(mean(gap1))
        gap2_mean.append(mean(gap2))
        support1.append(len(gap1))
        support2.append(len(gap2))
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    ax = axes[0]
    ax.plot(steps, gap1_mean, linewidth=2.4, color="#ee964b", label="gap1 = same-diff - same-same")
    ax.plot(steps, gap2_mean, linewidth=2.4, color="#c5283d", label="gap2 = diff-family - same-family")
    ax.axhline(0.0, color="#666666", linewidth=1.0, linestyle="--")
    ax.set_xlabel("padded paragraph step")
    ax.set_ylabel("question-internal distance gap")
    ax.set_title("Question-internal gap by step")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    count_ax = axes[1]
    count_ax.plot(steps, support1, color="#ee964b", linewidth=2.0, label="gap1 support")
    count_ax.plot(steps, support2, color="#c5283d", linewidth=2.0, label="gap2 support")
    count_ax.set_xlabel("step")
    count_ax.set_ylabel("question count")
    count_ax.set_title("support")
    count_ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    mid_start = max(0, int(round(max_len * 0.35)))
    gap1_mid = mean(gap1_mean[mid_start:]) if gap1_mean[mid_start:] else 0.0
    gap2_mid = mean(gap2_mean[mid_start:]) if gap2_mean[mid_start:] else 0.0
    return {"gap1_midlate_mean_curve": gap1_mid, "gap2_midlate_mean_curve": gap2_mid}


def plot_pair_type_summary(pair_type_scalars: dict[str, list[dict[str, float]]], out_path: Path) -> dict[str, dict[str, float]]:
    metrics = ["early", "midlate", "late", "endpoint"]
    summary: dict[str, dict[str, float]] = {}
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2))
    for metric_idx, metric in enumerate(metrics):
        ax = axes[metric_idx]
        heights = []
        colors = []
        for pair_type in PAIR_TYPES:
            values = [float(row[metric]) for row in pair_type_scalars[pair_type]]
            summary.setdefault(pair_type, {})[metric] = mean(values)
            heights.append(mean(values))
            colors.append(base.PAIR_TYPE_COLORS[pair_type])
        ax.bar(range(len(heights)), heights, color=colors, width=0.72)
        ax.set_xticks(range(len(heights)))
        ax.set_xticklabels(["same/same", "same/diff", "diff"], rotation=0)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("Last-padded paragraph hidden distance summaries", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def compute_ordering_stats(question_rows: list[dict]) -> dict:
    question_values = []
    for row in question_rows:
        same_same = row["same_family_same_route"]
        same_diff = row["same_family_diff_route"]
        diff = row["diff_family"]
        ss = stage_mean(same_same, "midlate") if same_same is not None else None
        sd = stage_mean(same_diff, "midlate") if same_diff is not None else None
        df = stage_mean(diff, "midlate") if diff is not None else None
        sf_values = [value for value in [ss, sd] if value is not None]
        question_values.append(
            {
                "question_id": row["question_id"],
                "same_family_same_route": ss,
                "same_family_diff_route": sd,
                "same_family": mean(sf_values) if sf_values else None,
                "diff_family": df,
            }
        )
    comparable_same = [row for row in question_values if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None]
    comparable_method = [row for row in question_values if row["same_family"] is not None and row["diff_family"] is not None]
    comparable_extra = [row for row in question_values if row["same_family_diff_route"] is not None and row["diff_family"] is not None]
    return {
        "question_values": question_values,
        "comparable_same_count": len(comparable_same),
        "comparable_method_count": len(comparable_method),
        "comparable_extra_count": len(comparable_extra),
        "same_diff_gt_same_same_fraction": mean([1.0 if row["same_family_diff_route"] > row["same_family_same_route"] else 0.0 for row in comparable_same]),
        "diff_family_gt_same_family_fraction": mean([1.0 if row["diff_family"] > row["same_family"] else 0.0 for row in comparable_method]),
        "diff_family_gt_same_diff_fraction": mean([1.0 if row["diff_family"] > row["same_family_diff_route"] else 0.0 for row in comparable_extra]),
    }


def plot_ordering_stats(ordering_stats: dict, out_path: Path) -> None:
    labels = ["same-diff > same-same", "diff-family > same-family", "extra: diff-family > same-diff"]
    values = [
        ordering_stats["same_diff_gt_same_same_fraction"],
        ordering_stats["diff_family_gt_same_family_fraction"],
        ordering_stats["diff_family_gt_same_diff_fraction"],
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    colors = ["#ee964b", "#c5283d", "#287271"]
    ax.bar(range(len(values)), values, color=colors, width=0.68)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0.0, 1.0)
    for idx, value in enumerate(values):
        ax.text(idx, min(0.98, value + 0.03), f"{value * 100:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("question fraction")
    ax.set_title("Mid-late per-question ordering")
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compute_stage_ordering_rows(question_rows: list[dict]) -> list[dict]:
    rows = []
    for stage in ["whole", "early", "mid", "late"]:
        same_flags = []
        method_flags = []
        extra_flags = []
        for row in question_rows:
            same_same = row["same_family_same_route"]
            same_diff = row["same_family_diff_route"]
            diff = row["diff_family"]
            ss = stage_mean(same_same, stage) if same_same is not None else None
            sd = stage_mean(same_diff, stage) if same_diff is not None else None
            df = stage_mean(diff, stage) if diff is not None else None
            if ss is not None and sd is not None:
                same_flags.append(1.0 if sd > ss else 0.0)
            sf_values = [value for value in [ss, sd] if value is not None]
            if df is not None and sf_values:
                method_flags.append(1.0 if df > mean(sf_values) else 0.0)
            if df is not None and sd is not None:
                extra_flags.append(1.0 if df > sd else 0.0)
        rows.append(
            {
                "stage": stage,
                "same_diff_gt_same_same": mean(same_flags),
                "diff_family_gt_same_family": mean(method_flags),
                "diff_family_gt_same_diff": mean(extra_flags),
                "support_same": len(same_flags),
                "support_method": len(method_flags),
                "support_extra": len(extra_flags),
            }
        )
    return rows


def plot_stage_ordering_rows(stage_rows: list[dict], out_path: Path) -> None:
    labels = ["whole", "early", "mid", "late"]
    x = np.arange(len(labels), dtype=np.float64)
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    series = [
        ("same-diff > same-same", [row["same_diff_gt_same_same"] for row in stage_rows], "#ee964b"),
        ("diff-family > same-family", [row["diff_family_gt_same_family"] for row in stage_rows], "#c5283d"),
        ("extra: diff-family > same-diff", [row["diff_family_gt_same_diff"] for row in stage_rows], "#287271"),
    ]
    for idx, (name, values, color) in enumerate(series):
        offset = (idx - 1) * width
        ax.bar(x + offset, values, width=width, color=color, label=name)
        for bar_x, value in zip(x + offset, values):
            ax.text(bar_x, min(0.98, value + 0.025), f"{value * 100:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("question fraction")
    ax.set_title("Ordering fraction by within-question stage")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_single_question_curve(row: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for pair_type in PAIR_TYPES:
        curve = row[pair_type]
        if curve is None:
            continue
        steps = list(range(1, len(curve) + 1))
        ax.plot(steps, curve, linewidth=2.4, color=base.PAIR_TYPE_COLORS[pair_type], label=base.PAIR_TYPE_LABELS_EN[pair_type])
    ax.set_xlabel("padded paragraph step")
    ax.set_ylabel("cosine distance")
    ax.set_title(f"{row['question_id']}: last-padded paragraph route")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def paragraph_count_stats(paragraph_count_rows: list[dict]) -> dict[str, float]:
    counts = [int(row["paragraph_count"]) for row in paragraph_count_rows]
    return {
        "mean": mean([float(x) for x in counts]),
        "median": median([float(x) for x in counts]),
        "min": min(counts) if counts else 0,
        "max": max(counts) if counts else 0,
    }


def group_max_len_stats(max_len_by_question: dict[str, int]) -> dict[str, float]:
    values = [int(value) for value in max_len_by_question.values()]
    return {
        "mean": mean([float(x) for x in values]),
        "median": median([float(x) for x in values]),
        "min": min(values) if values else 0,
        "max": max(values) if values else 0,
    }


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    addition = "- [23_semantic_pair_report_500q_paragraph_pool_lastpad.md](23_semantic_pair_report_500q_paragraph_pool_lastpad.md)\n"
    if addition not in text:
        text += addition
    base.write_text(readme_path, text)


def build_markdown(
    *,
    label_blocks: list[dict],
    usable_label_blocks: list[dict],
    skipped_blocks: list[dict],
    alignment_stats: dict,
    group_max_stats: dict,
    pair_type_summary: dict,
    ordering_stats: dict,
    stage_rows: list[dict],
    gap_stats: dict,
    count_stats: dict,
) -> str:
    rows = []
    for pair_type in PAIR_TYPES:
        rows.append(
            [
                base.PAIR_TYPE_LABELS_ZH[pair_type],
                fmt(pair_type_summary[pair_type]["early"]),
                fmt(pair_type_summary[pair_type]["midlate"]),
                fmt(pair_type_summary[pair_type]["late"]),
                fmt(pair_type_summary[pair_type]["endpoint"], 4),
            ]
        )
    stage_table = []
    zh_stage = {"whole": "整条", "early": "前段", "mid": "中段", "late": "后段"}
    for row in stage_rows:
        stage_table.append(
            [
                zh_stage[row["stage"]],
                f"{row['same_diff_gt_same_same'] * 100:.1f}% ({row['support_same']})",
                f"{row['diff_family_gt_same_family'] * 100:.1f}% ({row['support_method']})",
                f"{row['diff_family_gt_same_diff'] * 100:.1f}% ({row['support_extra']})",
            ]
        )

    lines = [
        "# 500 题语义版 Pair 曲线报告（`\\n\\n` 段落 mean-pool + 题内 last-padding 版）",
        "",
        "这份文档重新分析 `15_semantic_pair_report_500q_paragraph_pool_10bin.md` 的口径，但不再把每条 rollout 重采样到固定 `10` 个 progress 点。",
        "",
        "新的 reward 可实现口径是：",
        "",
        "- 每条回答仍然按答案文本里的 `\\n\\n` 段落边界切分。",
        "- 每个段落内部对对应 response hidden states 做 mean-pool，得到段落级 hidden state。",
        "- 对同一道题的一组 `8` 条 rollout，取最长段落数 `L_q` 作为共同时间轴。",
        "- 段落数短于 `L_q` 的 rollout，用自己的最后一个段落 hidden state 在右侧重复补齐到 `L_q`。",
        "- 只在正确 rollout pair 之间计算三类语义 pair 距离。",
        "",
        "这个口径更贴近 GRPO 里一组 rollout 在线计算 reward 的方式：短答案结束后，它的状态可以理解成停留在最后一个 reasoning/action state，而不是被强行插值到固定 progress。",
        "",
        "## 1. 统计范围",
        "",
        md_table(
            ["量", "数值"],
            [
                ["LLM 标注题数", str(len(label_blocks))],
                ["用于语义 pair 统计的题数", str(len(usable_label_blocks))],
                ["因缺失标签而跳过的题数", str(len(skipped_blocks))],
                ["全量题数", "500"],
                ["全量 rollout 数", "4000"],
                ["正确 rollout 数", "2806"],
                ["正确 rollout 平均段落数", fmt(alignment_stats["correct_rollouts"]["text_mean"])],
                ["正确 rollout 段落数中位数", fmt(alignment_stats["correct_rollouts"]["text_median"])],
                ["全部 rollout 真实段落数均值", fmt(alignment_stats["all_rollouts"]["text_mean"])],
                ["全部 rollout 真实段落数中位数", fmt(alignment_stats["all_rollouts"]["text_median"])],
                ["题内最长段落数均值", fmt(group_max_stats["mean"])],
                ["题内最长段落数中位数", fmt(group_max_stats["median"])],
                ["题内最长段落数范围", f"{int(group_max_stats['min'])} - {int(group_max_stats['max'])}"],
            ],
        ),
    ]
    if skipped_blocks:
        lines.extend(["", "跳过题："])
        for item in skipped_blocks:
            miss = ", ".join(f"A{idx}" for idx in item["missing_correct_answer_indexes"])
            lines.append(f"- `{item['question_id']}`：缺失 `{miss}` 的语义标签")
    lines.extend(
        [
            "",
            "## 2. 这版和 `15` 的差别",
            "",
            "`15` 的做法是把每条段落序列按完成比例重采样到固定 `10` 点，所以所有答案都有同样长度的 progress 曲线。",
            "",
            "`23` 的做法是每道题保留自己的组内最长段落长度 `L_q`，短 rollout 用最后一段补齐。这样有两个后果：",
            "",
            "- 横轴变成 `padded paragraph step`，不是 normalized progress。",
            "- 越靠后的 step，只有本来 `L_q` 足够长的题会参与跨题平均，所以图里单独画了 support 曲线。",
            "",
            "如果要把这个用于 reward，`23` 的口径更直接：同一题同一组 rollout 只需要知道各自段落 state 和组内最长长度，不需要事后重采样。",
            "",
            "## 3. 全量 pair 的 step 曲线",
            "",
            f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_lastpad.png)",
            "",
            "左图是所有正确 pair 在补齐后段落 step 上的距离均值，阴影是 `均值 ± 1 标准差`；右图是每个 step 还有多少 pair 参与统计。",
            "",
            "这张图回答的是：如果短 rollout 在结束后停留在最后一段，三类 pair 的距离随段落 step 怎样变化。",
            "",
            "## 4. 先题内平均，再跨题平均",
            "",
            f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_question_avg_lastpad.png)",
            "",
            "这张图先在每道题内部求三类 pair 的均值曲线，再跨题按 step 聚合。它比直接混合所有 pair 更能抵抗不同题距离尺度不同的问题。",
            "",
            "## 5. 每个 step 上，有多少题满足题内不等式",
            "",
            f"![]({PLOTS_SUBDIR}/labeled500_ordering_fraction_curve_lastpad.png)",
            "",
            "这张图逐 step 统计题内不等式成立率。因为每道题的 `L_q` 不同，右侧 support 曲线很重要：尾部 step 的题数会下降，所以尾部比例不应过度解读。",
            "",
            "## 6. 直接画题内 gap",
            "",
            f"![]({PLOTS_SUBDIR}/labeled500_question_internal_gap_curve_lastpad.png)",
            "",
            "这里直接画题内差值：`gap1 = 同方法不同走法 - 同方法同走法`，`gap2 = 不同方法 - 同方法`。正值越稳定，越说明该层探索在题内距离上真的拉开。",
            "",
            "## 7. 标量摘要和题内排序",
            "",
            f"![]({PLOTS_SUBDIR}/labeled500_pair_type_summary_lastpad.png)",
            "",
            md_table(["Pair 类型", "Early", "MidLate", "Late", "Endpoint"], rows),
            "",
            f"![]({PLOTS_SUBDIR}/labeled500_pair_type_ordering_lastpad.png)",
            "",
            md_table(
                ["比较", "可比较题数", "成立占比"],
                [
                    ["同方法不同走法 > 同方法同走法", str(ordering_stats["comparable_same_count"]), f"{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%"],
                    ["不同方法 > 同方法", str(ordering_stats["comparable_method_count"]), f"{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%"],
                    ["额外：不同方法 > 同方法不同走法", str(ordering_stats["comparable_extra_count"]), f"{ordering_stats['diff_family_gt_same_diff_fraction'] * 100:.1f}%"],
                ],
            ),
            "",
            "这张排序图统一使用每道题自己的 `MidLate` 段落 step 均值，不把缺类题算进分母。",
            "",
            "## 8. 前段 / 中段 / 后段排序比例",
            "",
            f"![]({PLOTS_SUBDIR}/labeled500_pair_type_ordering_stage_bars.png)",
            "",
            md_table(
                ["阶段", "同方法不同走法 > 同方法同走法", "不同方法 > 同方法", "额外：不同方法 > 同方法不同走法"],
                stage_table,
            ),
            "",
            "这张图比单个 `MidLate` 标量更适合解释 reward：如果中后段仍然保持较高成立率，说明探索不是只在开头换一种写法，而是在推理过程中仍然保留了不同动作组合。",
            "",
            "## 9. 和 `15` 的直接对比：last-padding 更可部署，但中后段信号更弱",
            "",
            "`15` 和 `23` 都使用同一套 `\\n\\n` 段落 hidden mean-pool。区别只在段落数不齐时怎么处理：",
            "",
            "- `15`：把每条 rollout 的段落序列重采样到固定 `10` 个 normalized progress 点。",
            "- `23`：每道题用组内最长段落数 `L_q`，短 rollout 用最后一段补齐到 `L_q`。",
            "",
            md_table(
                ["口径", "同方法同走法 MidLate", "同方法不同走法 MidLate", "不同方法 MidLate", "同方法不同走法 > 同方法同走法", "不同方法 > 同方法"],
                [
                    ["`15` 固定 10 点重采样", "0.160", "0.167", "0.193", "64.7%", "60.2%"],
                    [
                        "`23` 题内 last-padding",
                        fmt(pair_type_summary["same_family_same_route"]["midlate"]),
                        fmt(pair_type_summary["same_family_diff_route"]["midlate"]),
                        fmt(pair_type_summary["diff_family"]["midlate"]),
                        f"{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%",
                        f"{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%",
                    ],
                ],
            ),
            "",
            "这个对比说明：",
            "",
            "- last-padding 会把短 rollout 的最后状态延长到后面的 step，因此后段会混入“已经结束的短答案状态”和“仍在继续推理的长答案状态”。",
            "- 这使得距离整体变大，但语义排序反而更弱；特别是 `不同方法 > 同方法` 在 MidLate 只剩 `48.8%`，不能再说成稳定成立。",
            "- 前段仍然比较有信号：阶段图里 `同方法不同走法 > 同方法同走法` 是 `60.0%`，`不同方法 > 同方法` 是 `64.2%`。",
            "- 中后段和后段在 last-padding 口径下不适合单独作为强结论，因为尾部 step 的 support 下降，而且短 rollout 已经不再产生新动作，只是在重复最后状态。",
            "",
            "所以，`23` 更适合回答“reward 在线实现时能不能这样补齐”。答案是可以实现，但 reward 不应直接用最后一步距离；更合理的是用前中段或 MidLate 的题内相对统计，并且要配合 support / 有效性 gate。",
            "",
            "## 10. 代表题",
            "",
        ]
    )
    for qid in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        lines.extend(
            [
                f"### `{qid}`",
                "",
                f"![]({PLOTS_SUBDIR}/{qid}_tri_type_question_curve_lastpad.png)",
                "",
                "这张图只看单题内部，横轴是这道题自己的补齐段落 step。它展示的是 reward 在线计算时最接近的题内比较方式。",
                "",
            ]
        )
    lines.extend(
        [
            "## 11. 结论",
            "",
            f"- `23` 保留了 `15` 的 `\\n\\n` 段落 hidden mean-pool，但把固定 `10` 点重采样换成了题内 last-padding。",
            f"- 这版更适合讨论 reward 实现，因为同题组内所有 rollout 被放到同一个最长段落时间轴上，短 rollout 结束后停留在最后状态。",
            f"- `同方法不同走法 > 同方法同走法` 的 MidLate 逐题成立率是 `{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%`。",
            f"- `不同方法 > 同方法` 的 MidLate 逐题成立率是 `{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%`。",
            f"- Step 曲线尾部的 support 会下降，而且短 rollout 的后段是重复最后状态，所以不建议只盯最后一个 step。",
            f"- 对 reward 来说，last-padding 可以作为工程实现，但主奖励最好放在题内相对距离的前中段 / MidLate 统计上，并用 classifier 或有效性 gate 判断这条分叉是否仍能通向正确答案。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    if PLOTS_DIR.exists():
        shutil.rmtree(PLOTS_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    answer_rows = base.read_csv(REPORT_DATA_DIR / "derived_answer_metrics.csv")
    label_blocks = read_json(FULL_LABELS_PATH)
    usable_label_blocks, skipped_blocks = filter_complete_label_blocks(answer_rows, label_blocks)

    print("stage: compute paragraph alignment stats", flush=True)
    alignment_stats = p15.compute_paragraph_alignment_stats(answer_rows)

    print("stage: build last-padded paragraph hidden sequences", flush=True)
    sequence_cache, max_len_by_question, para_count_cache = build_lastpad_sequence_cache(answer_rows)
    count_stats = paragraph_count_stats(
        [{"paragraph_count": value, "question_id": key[0], "answer_index": key[1]} for key, value in para_count_cache.items()]
    )
    group_stats = group_max_len_stats(max_len_by_question)

    print("stage: compute pair rows", flush=True)
    pair_stats = compute_pair_type_stats(answer_rows, usable_label_blocks, sequence_cache, para_count_cache)
    question_rows = build_question_curve_rows(answer_rows, usable_label_blocks, sequence_cache, max_len_by_question)

    print("stage: draw plots", flush=True)
    plot_pair_type_curves(pair_stats["pair_type_curves"], PLOTS_DIR / "labeled500_pair_type_curves_lastpad.png")
    plot_question_level_curves(question_rows, PLOTS_DIR / "labeled500_pair_type_curves_question_avg_lastpad.png")
    ordering_curve_stats = plot_ordering_fraction_curve(question_rows, PLOTS_DIR / "labeled500_ordering_fraction_curve_lastpad.png")
    gap_stats = plot_gap_curve(question_rows, PLOTS_DIR / "labeled500_question_internal_gap_curve_lastpad.png")
    pair_type_summary = plot_pair_type_summary(pair_stats["pair_type_scalars"], PLOTS_DIR / "labeled500_pair_type_summary_lastpad.png")
    ordering_stats = compute_ordering_stats(question_rows)
    plot_ordering_stats(ordering_stats, PLOTS_DIR / "labeled500_pair_type_ordering_lastpad.png")
    stage_rows = compute_stage_ordering_rows(question_rows)
    plot_stage_ordering_rows(stage_rows, PLOTS_DIR / "labeled500_pair_type_ordering_stage_bars.png")

    for row in question_rows:
        if row["question_id"] in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
            plot_single_question_curve(row, PLOTS_DIR / f"{row['question_id']}_tri_type_question_curve_lastpad.png")

    summary = {
        "mode": "paragraph_pool_lastpad",
        "description": "Hidden-state paragraph mean-pool sequences padded within each question to the group max paragraph length by repeating each short rollout's last paragraph state.",
        "label_question_count": len(label_blocks),
        "usable_label_question_count": len(usable_label_blocks),
        "skipped_blocks": skipped_blocks,
        "alignment_stats": alignment_stats,
        "paragraph_count_stats": count_stats,
        "group_max_paragraph_count_stats": group_stats,
        "pair_type_summary": pair_type_summary,
        "ordering_stats": ordering_stats,
        "stage_ordering_rows": stage_rows,
        "ordering_curve_stats": ordering_curve_stats,
        "gap_stats": gap_stats,
    }
    base.write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2))
    base.write_text(
        DOC_PATH,
        build_markdown(
            label_blocks=label_blocks,
            usable_label_blocks=usable_label_blocks,
            skipped_blocks=skipped_blocks,
            alignment_stats=alignment_stats,
            group_max_stats=group_stats,
            pair_type_summary=pair_type_summary,
            ordering_stats=ordering_stats,
            stage_rows=stage_rows,
            gap_stats=gap_stats,
            count_stats=count_stats,
        ),
    )
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    update_readme()
    print(f"done: {DOC_PATH}", flush=True)


if __name__ == "__main__":
    main()
