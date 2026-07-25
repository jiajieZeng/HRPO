from __future__ import annotations

import csv
import gc
import json
import math
import os
import re
import shutil
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "8")
_blocked_sys_paths = {"", str(REPO_ROOT), str(Path.cwd())}
_original_sys_path = list(sys.path)
sys.path = [item for item in sys.path if item not in _blocked_sys_paths]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
sys.path = _original_sys_path
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as base  # noqa: E402


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
REPORT_DIR = Path(os.environ.get("HRPO_REPORT_DIR", str(RUN_DIR / "hidden_state_action_composition_report_20260407")))
REPORT_DATA_DIR = REPORT_DIR / "report_data"
SCRIPTS_DIR = REPORT_DIR / "scripts"

LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
MODEL_DIR = Path("/root/autodl-fs/models/Qwen3-Embedding-8B")

TEXT_POOL_PLOTS_DIR = REPORT_DIR / "plots_text_pool01_qwen3"
TEXT_POOL_DOC_PATH = REPORT_DIR / "20_semantic_pair_report_500q_text_pool01_qwen3.md"
TEXT_POOL_SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_text_pool01_qwen3_summary.json"

TEXT_PARAGRAPH_PLOTS_DIR = REPORT_DIR / "plots_text_paragraph_pool_10bin_qwen3"
TEXT_PARAGRAPH_DOC_PATH = REPORT_DIR / "21_semantic_pair_report_500q_text_paragraph_pool_10bin_qwen3.md"
TEXT_PARAGRAPH_SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_text_paragraph_pool_10bin_qwen3_summary.json"

SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_semantic_text_pair_reports_20_21_qwen3.py"

PROGRESS_SEGMENTS = 10
PROGRESS_BIN_CENTERS = [(idx + 0.5) / float(PROGRESS_SEGMENTS) for idx in range(PROGRESS_SEGMENTS)]
EARLY_INDICES = [idx for idx, start in enumerate([i / PROGRESS_SEGMENTS for i in range(PROGRESS_SEGMENTS)]) if start <= 0.30]
MIDLATE_INDICES = [idx for idx, start in enumerate([i / PROGRESS_SEGMENTS for i in range(PROGRESS_SEGMENTS)]) if start >= 0.35]
LATE_INDICES = [idx for idx, start in enumerate([i / PROGRESS_SEGMENTS for i in range(PROGRESS_SEGMENTS)]) if start >= 0.70]
REPRESENTATIVE_TRI_TYPE_QUESTIONS = ["question_00442", "question_00487", "question_00161"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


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


@lru_cache(maxsize=None)
def load_question_record(question_id: str) -> dict:
    return read_json(RUN_DIR / "questions" / question_id / "question_record.json")


@lru_cache(maxsize=None)
def answer_text_path(question_id: str, answer_index: int) -> Path:
    record = load_question_record(question_id)
    answer = next(item for item in record["answers"] if int(item["answer_index"]) == int(answer_index))
    return Path(answer["text_artifacts"]["trimmed_response_text_file"])


def normalize_text_newline_markers(text: str) -> str:
    return re.sub(r"\\n(?![A-Za-z])", "\n", text).replace("\r\n", "\n").replace("\r", "\n")


@lru_cache(maxsize=None)
def answer_text(question_id: str, answer_index: int) -> str:
    raw = answer_text_path(question_id, answer_index).read_text(encoding="utf-8")
    return normalize_text_newline_markers(raw)


def split_text_equal_bins(text: str, bins: int = PROGRESS_SEGMENTS) -> list[str]:
    text = text or ""
    length = len(text)
    if length == 0:
        return [" " for _ in range(bins)]
    out = []
    for idx in range(bins):
        start = int(math.floor(idx * length / bins))
        end = int(math.floor((idx + 1) * length / bins))
        chunk = text[start:end]
        out.append(chunk if chunk.strip() else " ")
    return out


def split_text_into_paragraphs(text: str) -> list[str]:
    parts = [part for part in re.split(r"\n\s*\n+", text) if part.strip()]
    return parts if parts else [text.strip() or " "]


def align_paragraph_texts(paragraphs: list[str], bins: int = PROGRESS_SEGMENTS) -> list[str]:
    count = len(paragraphs)
    out = []
    for idx in range(bins):
        frac = float(idx + 1) / float(bins)
        target = max(1, int(math.ceil(frac * count)))
        out.append(paragraphs[target - 1])
    return out


def clean_excerpt(text: str, limit: int = 220) -> str:
    text = " ".join(text.replace("\n", " ").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


_MODEL: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL = SentenceTransformer(str(MODEL_DIR), device=device)
    return _MODEL


def encode_texts(texts: list[str]) -> torch.Tensor:
    model = get_model()
    if "Qwen3-Embedding-8B" in str(MODEL_DIR):
        batch_size = 16 if torch.cuda.is_available() else 4
    else:
        batch_size = 2048 if torch.cuda.is_available() else 256
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return torch.tensor(np.asarray(embeddings, dtype=np.float32))


@lru_cache(maxsize=None)
def load_text_pool01_sequence(question_id: str, answer_index: int) -> torch.Tensor:
    return encode_texts(split_text_equal_bins(answer_text(question_id, answer_index), PROGRESS_SEGMENTS))


@lru_cache(maxsize=None)
def paragraph_count_for_answer(question_id: str, answer_index: int) -> int:
    return len(split_text_into_paragraphs(answer_text(question_id, answer_index)))


@lru_cache(maxsize=None)
def load_text_paragraph_aligned_sequence(question_id: str, answer_index: int) -> torch.Tensor:
    paragraphs = split_text_into_paragraphs(answer_text(question_id, answer_index))
    return encode_texts(align_paragraph_texts(paragraphs, PROGRESS_SEGMENTS))


def precompute_text_pool_sequences(answer_rows: list[dict[str, str]]) -> dict[tuple[str, int], torch.Tensor]:
    keys = [(row["question_id"], int(row["answer_index"])) for row in answer_rows]
    segmented = [split_text_equal_bins(answer_text(qid, ans), PROGRESS_SEGMENTS) for qid, ans in keys]
    flat = [chunk for chunks in segmented for chunk in chunks]
    embeddings = encode_texts(flat).view(len(keys), PROGRESS_SEGMENTS, -1)
    return {key: embeddings[idx] for idx, key in enumerate(keys)}


def precompute_text_paragraph_sequences(answer_rows: list[dict[str, str]]) -> dict[tuple[str, int], torch.Tensor]:
    keys = [(row["question_id"], int(row["answer_index"])) for row in answer_rows]
    aligned = [align_paragraph_texts(split_text_into_paragraphs(answer_text(qid, ans)), PROGRESS_SEGMENTS) for qid, ans in keys]
    flat = [chunk for chunks in aligned for chunk in chunks]
    embeddings = encode_texts(flat).view(len(keys), PROGRESS_SEGMENTS, -1)
    return {key: embeddings[idx] for idx, key in enumerate(keys)}


def pair_curve_from_sequences(left: torch.Tensor, right: torch.Tensor) -> list[float]:
    left = F.normalize(left.detach().to(torch.float32), dim=-1)
    right = F.normalize(right.detach().to(torch.float32), dim=-1)
    return [float(1.0 - torch.sum(left[idx] * right[idx]).item()) for idx in range(int(left.size(0)))]


def scalar_summary(curve: list[float]) -> dict[str, float]:
    return {
        "early": mean([curve[idx] for idx in EARLY_INDICES]) if curve else 0.0,
        "midlate": mean([curve[idx] for idx in MIDLATE_INDICES]) if curve else 0.0,
        "late": mean([curve[idx] for idx in LATE_INDICES]) if curve else 0.0,
        "endpoint": curve[-1] if curve else 0.0,
    }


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


def build_question_rows(
    answer_rows: list[dict[str, str]],
    sequence_loader,
) -> list[dict]:
    by_question: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in answer_rows:
        by_question[row["question_id"]].append(row)

    rows = []
    for question_id, qrows in sorted(by_question.items()):
        seqs = {int(row["answer_index"]): sequence_loader(question_id, int(row["answer_index"])) for row in qrows}
        correct_rows = [row for row in qrows if row["correct"] == "1"]
        correct_indices = [int(row["answer_index"]) for row in correct_rows]
        cluster_map = {int(row["answer_index"]): row["cluster_label"] for row in correct_rows}
        cluster_count = len({row["cluster_label"] for row in correct_rows})
        pair_curve_cache: dict[tuple[int, int], list[float]] = {}
        within_curve = []
        between_curve = []
        ratio_curve = []
        for idx in range(PROGRESS_SEGMENTS):
            within = []
            between = []
            if cluster_count > 1:
                for left_pos, left in enumerate(correct_indices):
                    for right in correct_indices[left_pos + 1 :]:
                        cache_key = (left, right)
                        if cache_key not in pair_curve_cache:
                            pair_curve_cache[cache_key] = pair_curve_from_sequences(seqs[left], seqs[right])
                        value = pair_curve_cache[cache_key][idx]
                        if cluster_map[left] == cluster_map[right]:
                            within.append(value)
                        else:
                            between.append(value)
            within_mean = mean(within)
            between_mean = mean(between)
            within_curve.append(within_mean)
            between_curve.append(between_mean)
            ratio_curve.append((between_mean / within_mean) if within_mean > 1e-12 and between else 0.0)
        rows.append(
            {
                "question_id": question_id,
                "cluster_count": cluster_count,
                "correct_count": len(correct_rows),
                "within_curve": within_curve,
                "between_curve": between_curve,
                "ratio_curve": ratio_curve,
                "ratio_midlate": mean([ratio_curve[idx] for idx in MIDLATE_INDICES]) if ratio_curve else 0.0,
            }
        )
    return rows


def compute_pair_type_stats(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
    sequence_loader,
    paragraph_meta: bool = False,
) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_scalars: dict[str, list[dict[str, float]]] = defaultdict(list)
    paragraph_count_rows: list[dict[str, float | int | str]] = []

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
        seqs = {idx: sequence_loader(question_id, idx) for idx in correct_indexes}
        para_counts = {idx: paragraph_count_for_answer(question_id, idx) for idx in correct_indexes} if paragraph_meta else {}
        for idx in correct_indexes:
            if paragraph_meta:
                paragraph_count_rows.append(
                    {"question_id": question_id, "answer_index": idx, "paragraph_count": para_counts[idx]}
                )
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
                curve = pair_curve_from_sequences(seqs[left], seqs[right])
                scalar = {"question_id": question_id, **scalar_summary(curve)}
                if paragraph_meta:
                    scalar["left_paragraph_count"] = float(para_counts[left])
                    scalar["right_paragraph_count"] = float(para_counts[right])
                    scalar["paragraph_count_gap"] = abs(float(para_counts[left] - para_counts[right]))
                pair_type_curves[pair_type].append(curve)
                pair_type_scalars[pair_type].append(scalar)

    out = {"pair_type_curves": pair_type_curves, "pair_type_scalars": pair_type_scalars}
    if paragraph_meta:
        out["paragraph_count_rows"] = paragraph_count_rows
    return out


def compute_question_pair_type_curve_rows(
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
    sequence_loader,
) -> list[dict]:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row
    rows = []
    for block in label_blocks:
        question_id = block["question_id"]
        labels = {int(item["answer_index"]): item for item in block["labels"]}
        correct_indexes = [idx for idx, row in sorted(by_question_answer[question_id].items()) if row["correct"] == "1" and idx in labels]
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
                type_to_curves[pair_type].append(pair_curve_from_sequences(seq_cache[left], seq_cache[right]))
        row = {"question_id": question_id}
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            curves = type_to_curves[pair_type]
            row[f"{pair_type}_pair_count"] = len(curves)
            row[pair_type] = list(np.mean(np.asarray(curves, dtype=np.float64), axis=0)) if curves else None
        rows.append(row)
    return rows


def compute_ordering_stats(question_curve_rows: list[dict]) -> dict:
    question_values = []
    for row in question_curve_rows:
        same_same = row["same_family_same_route"]
        same_diff = row["same_family_diff_route"]
        diff = row["diff_family"]
        question_values.append(
            {
                "question_id": row["question_id"],
                "same_family_same_route": mean(same_same) if same_same is not None else None,
                "same_family_diff_route": mean(same_diff[MIDLATE_INDICES[0] :]) if same_diff is not None else None,
                "diff_family": mean(diff[MIDLATE_INDICES[0] :]) if diff is not None else None,
            }
        )
    comparable_same = [row for row in question_values if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None]
    comparable_method = [row for row in question_values if row["diff_family"] is not None and row["same_family_same_route"] is not None]
    return {
        "question_values": question_values,
        "same_diff_gt_same_same_fraction": mean([1.0 if row["same_family_diff_route"] > row["same_family_same_route"] else 0.0 for row in comparable_same]),
        "diff_family_gt_same_family_fraction": mean([1.0 if row["diff_family"] > row["same_family_same_route"] else 0.0 for row in comparable_method]),
        "diff_family_gt_same_diff_fraction": mean([1.0 if row["diff_family"] > row["same_family_diff_route"] else 0.0 for row in question_values if row["diff_family"] is not None and row["same_family_diff_route"] is not None]),
    }


def plot_global_within_between_gap(question_rows: list[dict], out_path: Path, title_suffix: str) -> dict[str, float]:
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
    ax.plot(PROGRESS_BIN_CENTERS, within_mean, color="#287271", linewidth=2.4, label="same-route mean")
    ax.plot(PROGRESS_BIN_CENTERS, between_mean, color="#c5283d", linewidth=2.4, label="different-route mean")
    ax.set_xlabel("progress")
    ax.set_ylabel("embedding cosine distance")
    ax.set_title(f"Multi-cluster questions: same-route vs different-route ({title_suffix})")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(PROGRESS_BIN_CENTERS, gap_mean, color="#ee964b", linewidth=2.4, label="gap = different-route - same-route")
    ax.fill_between(PROGRESS_BIN_CENTERS, gap_mean - gap_std, gap_mean + gap_std, color="#ee964b", alpha=0.18)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xlabel("progress")
    ax.set_ylabel("distance gap")
    ax.set_title(f"Separation margin ({title_suffix})")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    gap_midlate = [mean([float(gap_curves[idx_row][idx]) for idx in MIDLATE_INDICES]) for idx_row in range(len(multi_rows))]
    return {
        "multi_question_count": len(multi_rows),
        "gap_midlate_mean": mean(gap_midlate),
        "gap_midlate_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_midlate]),
    }


def plot_pair_type_curves(pair_type_curves: dict[str, list[list[float]]], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        ax.plot(PROGRESS_BIN_CENTERS, curve_mean, linewidth=2.4, color=base.PAIR_TYPE_COLORS[pair_type], label=f"{base.PAIR_TYPE_LABELS_EN[pair_type]} (n={len(curves)})")
        ax.fill_between(PROGRESS_BIN_CENTERS, curve_mean - curve_std, curve_mean + curve_std, color=base.PAIR_TYPE_COLORS[pair_type], alpha=0.16)
    ax.set_xlabel("progress")
    ax.set_ylabel("text-embedding cosine distance")
    ax.set_title(title)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pair_type_summary(pair_type_scalars: dict[str, list[dict[str, float]]], out_path: Path, title: str) -> dict[str, dict[str, float]]:
    metrics = ["early", "midlate", "late", "endpoint"]
    summary = {}
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2))
    for metric_idx, metric in enumerate(metrics):
        ax = axes[metric_idx]
        heights = []
        colors = []
        for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
            rows = pair_type_scalars[pair_type]
            values = [float(row[metric]) for row in rows]
            summary.setdefault(pair_type, {})[metric] = mean(values)
            heights.append(mean(values))
            colors.append(base.PAIR_TYPE_COLORS[pair_type])
        ax.bar(range(len(heights)), heights, color=colors, width=0.72)
        ax.set_xticks(range(len(heights)))
        ax.set_xticklabels(["same/same", "same/diff", "diff"], rotation=0)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def plot_ordering_stats(ordering_stats: dict, out_path: Path, title: str) -> None:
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
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_paragraph_count_histogram(paragraph_count_rows: list[dict[str, float | int | str]], out_path: Path) -> dict[str, float]:
    counts = [int(row["paragraph_count"]) for row in paragraph_count_rows]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.hist(counts, bins=24, color="#4C78A8", alpha=0.85, edgecolor="white")
    ax.set_xlabel("paragraph count per answer")
    ax.set_ylabel("answer count")
    ax.set_title("Correct rollout paragraph-count distribution (text)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return {"mean": mean(counts), "median": float(np.median(np.asarray(counts))) if counts else 0.0, "min": min(counts) if counts else 0, "max": max(counts) if counts else 0}


def build_case_rows(label_blocks: list[dict], answer_rows: list[dict[str, str]], sequence_loader) -> list[dict]:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row
    label_lookup = {row["question_id"]: row for row in label_blocks}
    out = []
    for qid in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        if qid not in label_lookup:
            continue
        tri_row = compute_question_pair_type_curve_rows(answer_rows, [label_lookup[qid]], sequence_loader)[0]
        label_map = {int(item["answer_index"]): item for item in label_lookup[qid]["labels"]}
        text_rows = []
        for ans_idx in sorted(label_map)[:4]:
            text_rows.append(
                {
                    "answer_index": ans_idx,
                    "cluster": by_question_answer[qid][ans_idx]["cluster_label"],
                    "family": label_map[ans_idx]["method_family"],
                    "excerpt": clean_excerpt(answer_text(qid, ans_idx)),
                }
            )
        out.append({"question_id": qid, "tri_row": tri_row, "texts": text_rows})
    return out


def write_report(
    *,
    doc_path: Path,
    plots_dir: Path,
    summary_path: Path,
    title: str,
    intro: list[str],
    answer_rows: list[dict[str, str]],
    label_blocks: list[dict],
    sequence_loader,
    title_prefix: str,
    summary_extra: dict | None = None,
    paragraph_meta: bool = False,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    usable_label_blocks, skipped_blocks = filter_complete_label_blocks(answer_rows, label_blocks)
    question_rows = build_question_rows(answer_rows, sequence_loader)
    pair_stats = compute_pair_type_stats(answer_rows, usable_label_blocks, sequence_loader, paragraph_meta=paragraph_meta)
    question_curve_rows = compute_question_pair_type_curve_rows(answer_rows, usable_label_blocks, sequence_loader)
    global_stats = plot_global_within_between_gap(question_rows, plots_dir / "global_within_between_gap_curve.png", title_prefix)
    plot_pair_type_curves(pair_stats["pair_type_curves"], plots_dir / "labeled500_pair_type_curves.png", f"500 labeled questions: {title_prefix} pair distance curves")
    base.plot_question_level_pair_type_curves(question_curve_rows, PROGRESS_BIN_CENTERS, plots_dir / "labeled500_pair_type_curves_question_avg.png", f"500 labeled questions: {title_prefix}, question-first average")
    ordering_fraction_rows = base.compute_progress_ordering_fraction_rows(question_curve_rows)
    base.plot_progress_ordering_fraction_curves(ordering_fraction_rows, PROGRESS_BIN_CENTERS, plots_dir / "labeled500_ordering_fraction_curve.png", f"500 labeled questions: {title_prefix}, within-question ordering fraction")
    base.plot_question_gap_curves(question_curve_rows, PROGRESS_BIN_CENTERS, plots_dir / "labeled500_question_internal_gap_curve.png", f"500 labeled questions: {title_prefix}, within-question gap curves")
    pair_type_summary = plot_pair_type_summary(pair_stats["pair_type_scalars"], plots_dir / "labeled500_pair_type_summary.png", f"500 labeled questions: {title_prefix} pair distance summaries")
    ordering_stats = compute_ordering_stats(question_curve_rows)
    plot_ordering_stats(ordering_stats, plots_dir / "labeled500_pair_type_ordering.png", f"500 labeled questions: {title_prefix} per-question ordering")
    case_rows = build_case_rows(usable_label_blocks, answer_rows, sequence_loader)
    for case in case_rows:
        base.plot_single_question_pair_type_curve(case["tri_row"], PROGRESS_BIN_CENTERS, plots_dir / f"{case['question_id']}_tri_type_question_curve.png", f"{case['question_id']}: {title_prefix}, within-question pair-type mean curves")

    paragraph_count_stats = None
    if paragraph_meta:
        paragraph_count_stats = plot_paragraph_count_histogram(pair_stats["paragraph_count_rows"], plots_dir / "paragraph_count_histogram.png")

    rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows.append(
            [
                base.PAIR_TYPE_LABELS_ZH[pair_type],
                str(len(pair_stats["pair_type_scalars"][pair_type])),
                fmt(pair_type_summary[pair_type]["early"]),
                fmt(pair_type_summary[pair_type]["midlate"]),
                fmt(pair_type_summary[pair_type]["late"]),
                fmt(pair_type_summary[pair_type]["endpoint"], 4),
            ]
        )

    lines = [f"# {title}", ""]
    lines.extend(intro)
    lines.extend(["", "## 1. 统计范围", ""])
    lines.append(md_table(
        ["量", "数值"],
        [
            ["LLM 标注题数", str(len(label_blocks))],
            ["用于语义 pair 统计的题数", str(len(usable_label_blocks))],
            ["因缺失标签而跳过的题数", str(len(skipped_blocks))],
            ["全量题数", "500"],
            ["全量 rollout 数", "4000"],
            ["正确 rollout 数", "2806"],
            ["自动成多簇的正确题数", str(global_stats["multi_question_count"])],
        ],
    ))
    if skipped_blocks:
        lines.extend(["", "跳过题："])
        for item in skipped_blocks:
            miss = ", ".join(f"A{idx}" for idx in item["missing_correct_answer_indexes"])
            lines.append(f"- `{item['question_id']}`：缺失 `{miss}` 的语义标签")

    if paragraph_count_stats is not None:
        lines.extend(["", "## 2. 段落数分布", "", f"![]({plots_dir.name}/paragraph_count_histogram.png)", ""])
        lines.append(md_table(
            ["量", "数值"],
            [
                ["正确 rollout 平均段落数", fmt(paragraph_count_stats["mean"])],
                ["正确 rollout 段落数中位数", fmt(paragraph_count_stats["median"])],
                ["正确 rollout 段落数范围", f"{int(paragraph_count_stats['min'])} - {int(paragraph_count_stats['max'])}"],
            ],
        ))
        sec_idx = 3
    else:
        sec_idx = 2

    lines.extend([
        "",
        f"## {sec_idx}. 500 题语义 pair 的 progress 曲线",
        "",
        f"![]({plots_dir.name}/labeled500_pair_type_curves.png)",
        "",
        "图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。",
        "",
        f"![]({plots_dir.name}/labeled500_pair_type_curves_question_avg.png)",
        "",
        "这张图先在题内求三类 pair 的均值曲线，再跨题平均，更适合抵抗不同题绝对尺度不同的问题。",
        "",
        f"![]({plots_dir.name}/labeled500_ordering_fraction_curve.png)",
        "",
        "这张图逐 progress 统计题内不等式成立率，核心看两条：`同方法不同走法 > 同方法同走法`、`不同方法 > 同方法`。",
        "",
        f"![]({plots_dir.name}/labeled500_question_internal_gap_curve.png)",
        "",
        "gap 图直接画题内差值：`gap1 = 同方法不同走法 - 同方法同走法`，`gap2 = 不同方法 - 同方法同走法`。",
        "",
        f"![]({plots_dir.name}/labeled500_pair_type_summary.png)",
        "",
        md_table(["Pair 类型", "Pair 数", "Early", "MidLate", "Late", "Endpoint"], rows),
        "",
        f"![]({plots_dir.name}/labeled500_pair_type_ordering.png)",
        "",
        md_table(
            ["比较", "比例"],
            [
                ["同方法不同走法 > 同方法同走法", f"{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%"],
                ["不同方法 > 同方法", f"{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%"],
                ["额外：不同方法 > 同方法不同走法", f"{ordering_stats['diff_family_gt_same_diff_fraction'] * 100:.1f}%"],
            ],
        ),
        "",
        f"![]({plots_dir.name}/global_within_between_gap_curve.png)",
        "",
        f"中后段分离余量均值是 `{fmt(global_stats['gap_midlate_mean'])}`，正值占比是 `{fmt(global_stats['gap_midlate_positive_fraction'] * 100, 1)}%`。",
        "",
        f"## {sec_idx + 1}. 代表题",
        "",
    ])

    for case in case_rows:
        qid = case["question_id"]
        lines.extend([f"### {qid}", "", f"![]({plots_dir.name}/{qid}_tri_type_question_curve.png)", ""])
        text_rows = []
        for row in case["texts"]:
            text_rows.append([f"A{row['answer_index']}", row["cluster"], row["family"], row["excerpt"]])
        lines.append(md_table(["Answer", "Cluster", "Family", "文本片段"], text_rows))
        lines.append("")

    lines.extend([
        "## 结论",
        "",
        f"- 这版已经完全不使用 hidden state，而是只用 `Qwen3-Embedding-8B` 对 rollout 文本做分段嵌入。",
        f"- 在 `{title_prefix}` 口径下，500 题里最稳定的规律仍然先看题内相对关系，而不是看绝对距离阈值。",
        f"- `同方法不同走法 > 同方法同走法` 的题内成立率是 `{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%`。",
        f"- `不同方法 > 同方法` 的题内成立率是 `{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%`。",
    ])

    base.write_text(doc_path, "\n".join(lines) + "\n")
    summary = {
        "model_dir": str(MODEL_DIR),
        "progress_segments": PROGRESS_SEGMENTS,
        "global_stats": global_stats,
        "pair_type_summary": pair_type_summary,
        "ordering_stats": ordering_stats,
        "label_question_count": len(label_blocks),
        "usable_label_question_count": len(usable_label_blocks),
        "skipped_blocks": skipped_blocks,
    }
    if paragraph_count_stats is not None:
        summary["paragraph_count_stats"] = paragraph_count_stats
    if summary_extra:
        summary.update(summary_extra)
    base.write_text(summary_path, json.dumps(summary, ensure_ascii=False, indent=2))


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    additions = [
        "- [20_semantic_pair_report_500q_text_pool01_qwen3.md](20_semantic_pair_report_500q_text_pool01_qwen3.md)\n",
        "- [21_semantic_pair_report_500q_text_paragraph_pool_10bin_qwen3.md](21_semantic_pair_report_500q_text_paragraph_pool_10bin_qwen3.md)\n",
    ]
    for addition in additions:
        if addition not in text:
            text += addition
    base.write_text(readme_path, text)


def main() -> None:
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"Missing model dir: {MODEL_DIR}")

    for path in [TEXT_POOL_PLOTS_DIR, TEXT_PARAGRAPH_PLOTS_DIR]:
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)

    answer_rows = read_csv(REPORT_DATA_DIR / "derived_answer_metrics.csv")
    label_blocks = read_json(LABELS_PATH)
    print("stage: precompute qwen3 text pool01 sequences", flush=True)
    text_pool_cache = precompute_text_pool_sequences(answer_rows)

    print("stage: write report 20", flush=True)
    write_report(
        doc_path=TEXT_POOL_DOC_PATH,
        plots_dir=TEXT_POOL_PLOTS_DIR,
        summary_path=TEXT_POOL_SUMMARY_PATH,
        title="500 题语义版 Pair 曲线报告（Qwen3 文本嵌入 0.1 长度分段版）",
        intro=[
            "这份文档对应 `17_semantic_pair_report_500q_pool01.md`，但不再用 hidden state。",
            f"现在只用本地 `{MODEL_DIR}` 的 `Qwen3-Embedding-8B` 对答案文本做嵌入。",
            "具体做法是：先把每条回答按文本长度等长切成 `10` 个 `0.1` bin；每个 bin 的文本块单独编码；再在同一 bin 上计算 pair cosine distance。",
        ],
        answer_rows=answer_rows,
        label_blocks=label_blocks,
        sequence_loader=lambda qid, ans: text_pool_cache[(qid, int(ans))],
        title_prefix="text 0.1 progress bin",
        summary_extra={"mode": "text_pool01_qwen3"},
    )
    del text_pool_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("stage: precompute qwen3 text paragraph sequences", flush=True)
    text_paragraph_cache = precompute_text_paragraph_sequences(answer_rows)
    print("stage: write report 21", flush=True)
    write_report(
        doc_path=TEXT_PARAGRAPH_DOC_PATH,
        plots_dir=TEXT_PARAGRAPH_PLOTS_DIR,
        summary_path=TEXT_PARAGRAPH_SUMMARY_PATH,
        title="500 题语义版 Pair 曲线报告（Qwen3 文本 paragraph pooled 10bin 版）",
        intro=[
            "这份文档对应 `15_semantic_pair_report_500q_paragraph_pool_10bin.md`，但不再用 hidden state。",
            f"现在只用本地 `{MODEL_DIR}` 的 `Qwen3-Embedding-8B` 对每个段落文本做嵌入。",
            "具体做法是：先把文本里的字面量 `\\n` 还原成换行，再按空段切段；每段单独编码；再把段落序列按完成比例对齐到统一的 `10` 个 progress 点。",
        ],
        answer_rows=answer_rows,
        label_blocks=label_blocks,
        sequence_loader=lambda qid, ans: text_paragraph_cache[(qid, int(ans))],
        title_prefix="text paragraph pooled",
        summary_extra={"mode": "text_paragraph_pool_10bin_qwen3"},
        paragraph_meta=True,
    )
    del text_paragraph_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    update_readme()
    print("done: text reports 20 and 21", flush=True)


if __name__ == "__main__":
    main()
