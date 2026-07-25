from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis_scripts.analyze_rollout_hidden_exploration import (
    CLUSTER_COLORS,
    DENSE_PROGRESS,
    RAW_STRUCTURE_PROGRESS,
    STATUS_COLORS,
    STYLE_COLORS,
    cosine_distance,
    corrcoef,
    escape_md,
    fmt,
    load_equal_sequence_from_file,
    load_tensor,
    md_table,
    mean,
    pick_progress_vec,
    project_hidden_states_pca,
    relpath,
    std,
    write_text,
)


SEGMENTS = {
    "early": [idx for idx, frac in enumerate(DENSE_PROGRESS) if frac <= 0.30],
    "mid": [idx for idx, frac in enumerate(DENSE_PROGRESS) if 0.35 <= frac <= 0.65],
    "late": [idx for idx, frac in enumerate(DENSE_PROGRESS) if frac >= 0.70],
}
SEGMENTS["midlate"] = sorted(set(SEGMENTS["mid"] + SEGMENTS["late"]))

CASE_POSITIVE_IDS = ["question_00405", "question_00384", "question_00161"]
CASE_PSEUDO_IDS = ["question_00442", "question_00387", "question_00488"]
CASE_COLLAPSE_IDS = ["question_00037", "question_00087"]


@dataclass(slots=True)
class OutputPaths:
    root: Path
    plots: Path
    cases: Path
    report_data: Path
    scripts: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a deep hidden-state exploration report for the 500Q rollout.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def ensure_dirs(root: Path) -> OutputPaths:
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    plots = root / "plots"
    cases = root / "cases"
    report_data = root / "report_data"
    scripts = root / "scripts"
    for path in [plots, cases, report_data, scripts]:
        path.mkdir(parents=True, exist_ok=True)
    return OutputPaths(root=root, plots=plots, cases=cases, report_data=report_data, scripts=scripts)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def maybe_float(value: str | None) -> float:
    if value is None or value == "":
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def maybe_int(value: str | None) -> int:
    if value is None or value == "":
        return 0
    try:
        return int(float(value))
    except ValueError:
        return 0


def row_bool(value: str | None) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def question_record_path(run_dir: Path, question_id: str) -> Path:
    return run_dir / "questions" / question_id / "question_record.json"


def load_question_record(run_dir: Path, question_id: str) -> dict:
    path = question_record_path(run_dir, question_id)
    return json.loads(path.read_text(encoding="utf-8"))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def average(values: list[float]) -> float:
    return mean(values) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return 0.5 * float(ordered[mid - 1] + ordered[mid])


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(sorted(values), dtype=np.float64)
    return float(np.quantile(arr, q))


def zscore_by_question(rows: list[dict], metric_key: str) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["question_id"]].append(row)
    for group_rows in grouped.values():
        values = [float(row[metric_key]) for row in group_rows]
        mu = average(values)
        sigma = std(values) or 1.0
        for row in group_rows:
            row[f"{metric_key}_z"] = (float(row[metric_key]) - mu) / sigma


def group_answer_rows(answer_rows: list[dict]) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for row in answer_rows:
        out[row["question_id"]].append(row)
    for rows in out.values():
        rows.sort(key=lambda item: int(item["answer_index"]))
    return out


def group_prefix_rows(prefix_rows: list[dict]) -> dict[tuple[str, int], list[dict]]:
    out = defaultdict(list)
    for row in prefix_rows:
        key = (row["question_id"], int(row["answer_index"]))
        out[key].append(row)
    for rows in out.values():
        rows.sort(key=lambda item: float(item["progress"]))
    return out


def llm_family_count(label_block: dict | None) -> int:
    if not label_block:
        return 0
    return len({row["method_family"] for row in label_block["labels"]})


def llm_style_count(label_block: dict | None) -> Counter:
    counter = Counter()
    if not label_block:
        return counter
    for row in label_block["labels"]:
        counter[str(row["style_label"]).lower()] += 1
    return counter


def compute_family_alignment(cluster_labels: list[str], family_labels: list[str]) -> dict[str, float]:
    n = len(cluster_labels)
    if n <= 1:
        return {
            "cluster_family_purity": 0.0,
            "within_same_family_rate": 0.0,
            "between_diff_family_rate": 0.0,
            "alignment_score": 0.0,
        }
    by_cluster = defaultdict(list)
    for cluster_label, family_label in zip(cluster_labels, family_labels):
        by_cluster[cluster_label].append(family_label)
    purity = sum(max(Counter(fams).values()) for fams in by_cluster.values()) / float(n)
    within_total = 0
    within_same = 0
    between_total = 0
    between_diff = 0
    for left in range(n):
        for right in range(left + 1, n):
            if cluster_labels[left] == cluster_labels[right]:
                within_total += 1
                if family_labels[left] == family_labels[right]:
                    within_same += 1
            else:
                between_total += 1
                if family_labels[left] != family_labels[right]:
                    between_diff += 1
    within_rate = within_same / within_total if within_total else 0.0
    between_rate = between_diff / between_total if between_total else 0.0
    return {
        "cluster_family_purity": purity,
        "within_same_family_rate": within_rate,
        "between_diff_family_rate": between_rate,
        "alignment_score": 0.5 * (within_rate + between_rate),
    }


def question_progress_pairwise(
    answer_rows: list[dict],
) -> tuple[list[dict], dict]:
    sequences = []
    for row in answer_rows:
        sequence = load_tensor(str(row["hidden_state_file"]))
        vectors = [pick_progress_vec(sequence, frac) for frac in DENSE_PROGRESS]
        sequences.append(vectors)

    n = len(answer_rows)
    local_nn_curves = [[0.0 for _ in DENSE_PROGRESS] for _ in range(n)]
    local_k2_curves = [[0.0 for _ in DENSE_PROGRESS] for _ in range(n)]
    local_mean_curves = [[0.0 for _ in DENSE_PROGRESS] for _ in range(n)]
    pairwise_by_progress: list[list[list[float]]] = [[[0.0 for _ in range(n)] for _ in range(n)] for _ in DENSE_PROGRESS]

    for left in range(n):
        for right in range(left + 1, n):
            for p_idx, _frac in enumerate(DENSE_PROGRESS):
                value = cosine_distance(sequences[left][p_idx], sequences[right][p_idx])
                pairwise_by_progress[p_idx][left][right] = value
                pairwise_by_progress[p_idx][right][left] = value

    for index in range(n):
        for p_idx, _frac in enumerate(DENSE_PROGRESS):
            peers = sorted(pairwise_by_progress[p_idx][index][peer] for peer in range(n) if peer != index)
            local_nn_curves[index][p_idx] = peers[0] if peers else 0.0
            local_k2_curves[index][p_idx] = peers[1] if len(peers) >= 2 else (peers[0] if peers else 0.0)
            local_mean_curves[index][p_idx] = average(peers)

    derived_answer_rows = []
    correct_indices = [idx for idx, row in enumerate(answer_rows) if row["correct"]]
    cluster_count = max([int(row["cluster_count"]) for row in answer_rows if row["correct"]], default=0)
    ratio_curve = []
    within_curve = []
    between_curve = []
    for p_idx, _frac in enumerate(DENSE_PROGRESS):
        within = []
        between = []
        if cluster_count > 1:
            for left_i, left in enumerate(correct_indices):
                for right in correct_indices[left_i + 1 :]:
                    value = pairwise_by_progress[p_idx][left][right]
                    if answer_rows[left]["cluster_label"] == answer_rows[right]["cluster_label"]:
                        within.append(value)
                    else:
                        between.append(value)
        within_mean = average(within)
        between_mean = average(between)
        within_curve.append(within_mean)
        between_curve.append(between_mean)
        ratio_curve.append((between_mean / within_mean) if within_mean > 1e-12 and between else 0.0)

    for index, row in enumerate(answer_rows):
        curve = local_nn_curves[index]
        curve_k2 = local_k2_curves[index]
        curve_mean = local_mean_curves[index]
        derived = dict(row)
        derived["local_nn_curve"] = curve
        derived["local_nn_mean"] = average(curve)
        derived["local_nn_early"] = average([curve[idx] for idx in SEGMENTS["early"]])
        derived["local_nn_mid"] = average([curve[idx] for idx in SEGMENTS["mid"]])
        derived["local_nn_late"] = average([curve[idx] for idx in SEGMENTS["late"]])
        derived["local_nn_midlate"] = average([curve[idx] for idx in SEGMENTS["midlate"]])
        derived["local_nn_peak"] = max(curve) if curve else 0.0
        derived["local_k2_curve"] = curve_k2
        derived["local_k2_mean"] = average(curve_k2)
        derived["local_k2_midlate"] = average([curve_k2[idx] for idx in SEGMENTS["midlate"]])
        derived["local_mean_curve"] = curve_mean
        derived["local_mean_peer"] = average(curve_mean)
        derived["local_mean_peer_midlate"] = average([curve_mean[idx] for idx in SEGMENTS["midlate"]])
        derived_answer_rows.append(derived)

    question_summary = {
        "ratio_curve": ratio_curve,
        "within_curve": within_curve,
        "between_curve": between_curve,
        "ratio_early": average([ratio_curve[idx] for idx in SEGMENTS["early"]]) if ratio_curve else 0.0,
        "ratio_mid": average([ratio_curve[idx] for idx in SEGMENTS["mid"]]) if ratio_curve else 0.0,
        "ratio_late": average([ratio_curve[idx] for idx in SEGMENTS["late"]]) if ratio_curve else 0.0,
        "ratio_midlate": average([ratio_curve[idx] for idx in SEGMENTS["midlate"]]) if ratio_curve else 0.0,
        "ratio_area_above1": average([max(0.0, value - 1.0) for value in ratio_curve]) if ratio_curve else 0.0,
        "ratio_fraction_above1": average([1.0 if value > 1.0 else 0.0 for value in ratio_curve]) if ratio_curve else 0.0,
    }
    return derived_answer_rows, question_summary


def aggregate_curve(rows: list[dict], curve_key: str) -> dict[str, list[float]]:
    curves = [row[curve_key] for row in rows if row.get(curve_key)]
    if not curves:
        return {"mean": [], "q25": [], "q75": []}
    columns = list(zip(*curves))
    return {
        "mean": [average(list(column)) for column in columns],
        "q25": [percentile(list(column), 0.25) for column in columns],
        "q75": [percentile(list(column), 0.75) for column in columns],
    }


def bucket_by_local_novelty(answer_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    correct_rows = [row for row in answer_rows if row["correct"]]
    zscore_by_question(correct_rows, "local_nn_midlate")
    high = [row for row in correct_rows if float(row["local_nn_midlate_z"]) >= 0.75]
    low = [row for row in correct_rows if float(row["local_nn_midlate_z"]) <= -0.75]
    return high, low


def build_prefix_lookup(prefix_rows: dict[tuple[str, int], list[dict]], answer_rows: list[dict], metric_keys: list[str]) -> dict[str, dict[str, list[float]]]:
    out = {}
    for bucket_name, rows in [("high", answer_rows[0] if False else None)]:
        pass
    return out


def average_prefix_metric(rows: list[dict], prefix_lookup: dict[tuple[str, int], list[dict]], metric_keys: list[str]) -> dict[str, list[float]]:
    if not rows:
        return {"progress": [], **{key: [] for key in metric_keys}}
    progress = [float(item["progress"]) for item in prefix_lookup[(rows[0]["question_id"], int(rows[0]["answer_index"]))]]
    result = {"progress": progress}
    for key in metric_keys:
        values = []
        for idx in range(len(progress)):
            bucket = []
            for row in rows:
                prefix_rows = prefix_lookup[(row["question_id"], int(row["answer_index"]))]
                bucket.append(float(prefix_rows[idx][key]))
            values.append(average(bucket))
        result[key] = values
    return result


def plot_curve_with_band(ax, x: list[float], mean_values: list[float], q25: list[float], q75: list[float], *, color: str, label: str) -> None:
    if not x or not mean_values:
        return
    ax.plot(x, mean_values, color=color, linewidth=2.0, label=label)
    ax.fill_between(x, q25, q75, color=color, alpha=0.15)


def plot_global_ratio_curve(multi_question_rows: list[dict], output_path: Path) -> None:
    curves = [row["ratio_curve"] for row in multi_question_rows if row["ratio_curve"]]
    if not curves:
        return
    columns = list(zip(*curves))
    mean_curve = [average(list(column)) for column in columns]
    q25 = [percentile(list(column), 0.25) for column in columns]
    q75 = [percentile(list(column), 0.75) for column in columns]
    x = list(DENSE_PROGRESS)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_curve_with_band(ax, x, mean_curve, q25, q75, color="#4C78A8", label="Between/Within Ratio")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Progress")
    ax.set_ylabel("Ratio")
    ax.set_title("Correct Cluster Separation Ratio Curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_local_nn_curves(groups: list[tuple[str, list[dict], str]], output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = list(DENSE_PROGRESS)
    for label, rows, color in groups:
        agg = aggregate_curve(rows, "local_nn_curve")
        plot_curve_with_band(ax, x, agg["mean"], agg["q25"], agg["q75"], color=color, label=label)
    ax.set_xlabel("Progress")
    ax.set_ylabel("Local NN Dist")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_candidate_summary(candidate_rows: list[dict], output_path: Path) -> None:
    labels = [row["label"] for row in candidate_rows]
    corr_tokens = [row["corr_tokens"] for row in candidate_rows]
    multi_gap = [row["multi_minus_single_correct"] for row in candidate_rows]
    corr_ratio = [row["corr_question_ratio_midlate"] for row in candidate_rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(x, corr_tokens, color="#4C78A8")
    axes[0].axhline(0.0, color="black", linewidth=1.0)
    axes[0].set_title("corr(tokens, metric)")
    axes[1].bar(x, multi_gap, color="#54A24B")
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("Multi - Single (Correct)")
    axes[2].bar(x, corr_ratio, color="#F58518")
    axes[2].axhline(0.0, color="black", linewidth=1.0)
    axes[2].set_title("corr(metric, RatioMidLate)")
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_candidate_spread_summary(candidate_rows: list[dict], output_path: Path) -> None:
    labels = [row["label"] for row in candidate_rows]
    spread_corr = [row["std_corr_question_ratio_midlate"] for row in candidate_rows]
    spread_gap = [row["multi_minus_single_std"] for row in candidate_rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, spread_corr, color="#4C78A8")
    axes[0].axhline(0.0, color="black", linewidth=1.0)
    axes[0].set_title("corr(std_in_question, RatioMidLate)")
    axes[1].bar(x, spread_gap, color="#E45756")
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("Std: Multi - Single")
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_structure_buckets(
    high_rows: list[dict],
    low_rows: list[dict],
    prefix_lookup: dict[tuple[str, int], list[dict]],
    output_path: Path,
) -> None:
    metric_keys = ["effective_rank", "entropy", "anisotropy", "intrinsic_dimension"]
    high = average_prefix_metric(high_rows, prefix_lookup, metric_keys)
    low = average_prefix_metric(low_rows, prefix_lookup, metric_keys)
    if not high["progress"] or not low["progress"]:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()
    labels = [
        ("effective_rank", "ER"),
        ("entropy", "Entropy"),
        ("anisotropy", "Anisotropy"),
        ("intrinsic_dimension", "ID"),
    ]
    for axis, (metric_key, title) in zip(axes, labels):
        axis.plot(high["progress"], high[metric_key], color="#E45756", linewidth=2.0, label="High MidLate NN")
        axis.plot(low["progress"], low[metric_key], color="#4C78A8", linewidth=2.0, label="Low MidLate NN")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.set_xlabel("Progress")
    axes[0].legend()
    fig.suptitle("Raw Structure Curves by Within-Question Exploration Bucket", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_labeled_alignment_scatter(labeled_rows: list[dict], output_path: Path) -> None:
    if not labeled_rows:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for row in labeled_rows:
        family_count = int(row["family_count"])
        color = "#E45756" if family_count >= 2 else "#4C78A8"
        ax.scatter(
            float(row["ratio_midlate"]),
            float(row["alignment_score"]),
            s=35 + 20 * family_count,
            color=color,
            alpha=0.8,
        )
        ax.text(float(row["ratio_midlate"]), float(row["alignment_score"]), row["question_id"].replace("question_", "Q"), fontsize=7)
    ax.set_xlabel("RatioMidLate")
    ax.set_ylabel("Cluster-Family Alignment")
    ax.set_title("Selected 24: Semantic Alignment vs Sustained Separation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def copy_plot_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def plot_case_ratio_curve(case: dict, output_path: Path) -> None:
    x = list(DENSE_PROGRESS)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, case["ratio_curve"], color="#4C78A8", linewidth=2.0, label="Ratio")
    ax.plot(x, case["within_curve"], color="#54A24B", linewidth=1.5, linestyle="--", label="Within")
    ax.plot(x, case["between_curve"], color="#E45756", linewidth=1.5, linestyle="--", label="Between")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Progress")
    ax.set_ylabel("Distance / Ratio")
    ax.set_title(f"{case['question_id']} Ratio Curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_case_local_nn(case_rows: list[dict], output_path: Path, question_id: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = list(DENSE_PROGRESS)
    for row in case_rows:
        cluster_offset = max(0, ord(str(row["cluster_label"])[0]) - ord("A"))
        color = CLUSTER_COLORS[cluster_offset % len(CLUSTER_COLORS)] if row["correct"] else STATUS_COLORS["wrong"]
        linestyle = "-" if row["correct"] else "--"
        ax.plot(x, row["local_nn_curve"], color=color, linewidth=1.8, linestyle=linestyle, alpha=0.85, label=f"A{row['answer_index']} ({row['cluster_label']})")
    ax.set_xlabel("Progress")
    ax.set_ylabel("Local NN Dist")
    ax.set_title(f"{question_id} Local NN Curves")
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        if label not in unique:
            unique[label] = handle
    ax.legend(unique.values(), unique.keys(), fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_case_cluster_structure(
    case_rows: list[dict],
    prefix_lookup: dict[tuple[str, int], list[dict]],
    output_path: Path,
    question_id: str,
) -> None:
    correct_rows = [row for row in case_rows if row["correct"]]
    if not correct_rows:
        return
    metric_labels = [
        ("effective_rank", "ER"),
        ("entropy", "Entropy"),
        ("anisotropy", "Anisotropy"),
        ("intrinsic_dimension", "ID"),
    ]
    clusters = sorted({row["cluster_label"] for row in correct_rows})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()
    for axis, (metric_key, title) in zip(axes, metric_labels):
        for cluster_label in clusters:
            cluster_rows = [row for row in correct_rows if row["cluster_label"] == cluster_label]
            agg = average_prefix_metric(cluster_rows, prefix_lookup, [metric_key])
            cluster_offset = max(0, ord(cluster_label[0]) - ord("A"))
            color = CLUSTER_COLORS[cluster_offset % len(CLUSTER_COLORS)]
            axis.plot(agg["progress"], agg[metric_key], color=color, linewidth=2.0, label=f"Group {cluster_label}")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.set_xlabel("Progress")
    axes[0].legend()
    fig.suptitle(f"{question_id} Raw Structure by Correct Cluster", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_case_trajectory(case_rows: list[dict], output_path: Path, question_id: str) -> None:
    hydrated = []
    for row in case_rows:
        equal_seq = load_equal_sequence_from_file(str(row["hidden_state_file"]), 20)
        hydrated.append({"answer_index": int(row["answer_index"]), "equal_seq": equal_seq})
    sequences = [row["equal_seq"] for row in hydrated if row["equal_seq"].size(0) > 0]
    if not sequences:
        return
    fit_source = torch.cat([seq.detach().to(torch.float32) for seq in sequences], dim=0)
    fig, ax = plt.subplots(figsize=(7, 7))
    for row, hydrated_row in zip(case_rows, hydrated):
        coords, _ = project_hidden_states_pca(hydrated_row["equal_seq"], fit_hidden_states=fit_source)
        coords = coords.numpy()
        cluster_offset = max(0, ord(str(row["cluster_label"])[0]) - ord("A"))
        color = CLUSTER_COLORS[cluster_offset % len(CLUSTER_COLORS)] if row["correct"] else STATUS_COLORS["wrong"]
        linestyle = "-" if row["correct"] else "--"
        ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=1.8, linestyle=linestyle, alpha=0.9)
        ax.scatter(coords[0, 0], coords[0, 1], s=28, color=color, marker="o", edgecolors="black", linewidths=0.3)
        ax.scatter(coords[-1, 0], coords[-1, 1], s=40, color=color, marker="X", edgecolors="black", linewidths=0.3)
        ax.text(coords[-1, 0], coords[-1, 1], f"A{row['answer_index']}", fontsize=8)
    ax.set_title(f"{question_id} Equal-Pool Shared PCA")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def summarize_case_text(case_meta: dict) -> str:
    family_count = int(case_meta.get("family_count", 0))
    ratio_midlate = float(case_meta.get("ratio_midlate", 0.0))
    area = float(case_meta.get("ratio_area_above1", 0.0))
    alignment = float(case_meta.get("alignment_score", 0.0))
    if family_count >= 2 and ratio_midlate > 1.15:
        return (
            "这题更像真正的方法探索。理由不是单看 `TrajRatio`，而是中后段 `RatioMidLate` 仍高于 1，"
            "并且 LLM 语义标签已经出现不止一个解法 family。也就是说，分叉不是只发生在开头措辞，而是延续到了求解后半段。"
        )
    if family_count <= 1 and ratio_midlate > 1.10:
        return (
            "这题更像伪分叉。轨迹比值确实不低，但 LLM 标签基本还在同一解法 family 内，"
            "所以这里的 hidden-state 分开更可能是写法、组织顺序、符号化习惯或展开力度，而不是方法真的变了。"
        )
    if area <= 0.02:
        return (
            "这题几乎没有稳定分叉。即便答案文本略有不同，hidden trajectory 仍很快回到同一路线上。"
            "它更适合当作 collapse / 单一路径基线，而不是探索正例。"
        )
    return (
        "这题属于中间态：有一定分叉，但语义 family 和 trajectory 分离并没有完全一一对应。"
        "它说明 hidden-state 探索不是离散标签，而更像“在同题空间内走出一条不完全重复的路径”。"
    )


def write_case_page(
    paths: OutputPaths,
    run_dir: Path,
    case_meta: dict,
    case_rows: list[dict],
    prefix_lookup: dict[tuple[str, int], list[dict]],
    label_block: dict | None,
) -> None:
    question_id = case_meta["question_id"]
    question_path = paths.cases / f"{question_id}.md"
    trajectory_plot = paths.plots / f"{question_id}_trajectory.png"
    ratio_plot = paths.plots / f"{question_id}_ratio_curve.png"
    local_plot = paths.plots / f"{question_id}_local_nn_curve.png"
    structure_plot = paths.plots / f"{question_id}_cluster_structure.png"

    plot_case_trajectory(case_rows, trajectory_plot, question_id)
    plot_case_ratio_curve(case_meta, ratio_plot)
    plot_case_local_nn(case_rows, local_plot, question_id)
    plot_case_cluster_structure(case_rows, prefix_lookup, structure_plot, question_id)

    question_record = load_question_record(run_dir, question_id)
    label_map = {int(row["answer_index"]): row for row in (label_block["labels"] if label_block else [])}

    family_rows = []
    if label_block:
        for family, count in Counter(row["method_family"] for row in label_block["labels"]).most_common():
            family_rows.append([escape_md(family), fmt(count)])
    answer_table_rows = []
    for row in case_rows:
        label = label_map.get(int(row["answer_index"]), {})
        answer_table_rows.append(
            [
                escape_md(f"A{row['answer_index']}"),
                "对" if row["correct"] else "错",
                escape_md(str(row["cluster_label"])),
                escape_md(str(label.get("method_family", "-"))),
                escape_md(str(label.get("style_label", "-"))),
                fmt(row["response_token_count"]),
                fmt(row["nn_traj_novelty_all"]),
                fmt(row["local_nn_midlate"]),
                fmt(row["local_nn_late"]),
                fmt(row["nn_endpoint_novelty_all"]),
                escape_md(str(label.get("notes_zh", row["text_excerpt"]))),
            ]
        )

    explanation = summarize_case_text(case_meta)

    text = f"""# {question_id}

## 1. 题目与判读结论

> {question_record['question']}

- 正确 rollout：`{case_meta['correct_count']}`
- 错误 rollout：`{case_meta['wrong_count']}`
- 自动正确簇数：`{fmt(case_meta['cluster_count'])}`
- LLM 解法 family 数：`{fmt(case_meta.get('family_count', 0))}`
- `TrajRatio`：`{fmt(case_meta['traj_ratio'])}`
- `LateRatio`：`{fmt(case_meta['late_ratio'])}`
- `EndpointRatio`：`{fmt(case_meta['endpoint_ratio'])}`
- `RatioMidLate`：`{fmt(case_meta['ratio_midlate'])}`
- `Area(max(ratio-1,0))`：`{fmt(case_meta['ratio_area_above1'])}`
- `Cluster-Family Alignment`：`{fmt(case_meta.get('alignment_score', 0.0))}`

{explanation}

## 2. 证据图

### Shared Trajectory

![trajectory]({escape_md(relpath(trajectory_plot, question_path))})

### Pairwise Ratio Curve

![ratio_curve]({escape_md(relpath(ratio_plot, question_path))})

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve]({escape_md(relpath(local_plot, question_path))})

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure]({escape_md(relpath(structure_plot, question_path))})

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

{md_table(['Family', 'Count'], family_rows or [['-', '-']])}

## 4. rollout 证据表

{md_table(['Answer', '对错', '组', 'LLMFamily', 'LLMStyle', 'Tok', 'WholeNN', 'MidLateNN', 'LateNN', 'EndpointNN', '说明'], answer_table_rows)}

## 5. 这题说明了什么

- 如果 `RatioMidLate` 仍持续高于 1，并且 `Cluster-Family Alignment` 也不低，这更像真正的多方法探索。
- 如果 `TrajRatio` 高，但 `family` 基本不变，说明 hidden state 可以因为写法组织而分开；这时不该把它直接当成“方法探索”。
- `Local NN` 比整条 `WholeNN` 更细。它能告诉你分开是发生在前段、还是中后段，还是只在局部尖一下又并回去。
"""
    write_text(question_path, text)


def write_readme(paths: OutputPaths) -> None:
    text = """# Hidden State Talks Report

- [00_overview.md](00_overview.md)
- [01_metric_and_signal_definitions.md](01_metric_and_signal_definitions.md)
- [02_hidden_state_talks.md](02_hidden_state_talks.md)
- [03_segmented_novelty_evidence.md](03_segmented_novelty_evidence.md)
- [04_reward_design.md](04_reward_design.md)
- [05_case_index.md](05_case_index.md)
"""
    write_text(paths.root / "README.md", text)


def write_metric_doc(paths: OutputPaths) -> None:
    text = """# 指标与信号定义

## 1. 原始结构指标

- `ER / Effective Rank`：对当前 prefix hidden state 矩阵的谱做归一化后得到的有效维度数。值越高，说明表示质量没有只压在极少数方向上。
- `Entropy`：同样来自谱分布，表示能量分散程度。
- `Anisotropy`：表示 hidden state 是否朝少数共同方向塌缩。值越高，方向越集中。
- `ID / Intrinsic Dimension`：局部内在维度估计，想看的是“prefix 表示需要多少自由度来展开”。

## 2. 路径指标

- `CosDistSum`：相邻 hidden state 余弦距离的累计和。
- `AvgCosDistSum`：`CosDistSum / 点数`。如果要排除“只是更长”带来的影响，要优先看平均版。
- `EndpointDist / Endpoint NN`：只看最终 hidden state 的距离。

## 3. 旧的整条轨迹 novelty

对一条 rollout `i` 和另一条 rollout `j`，先在 21 个 shared progress 点上算距离，再取平均：

$$
d_{traj}(i,j)=\\frac{1}{21}\\sum_{p\\in\\{0,0.05,\\dots,1\\}} \\left(1-\\cos(h_i(p), h_j(p))\\right)
$$

旧的 `NN Trajectory Novelty` 是：

$$
n^{whole}_{NN}(i)=\\min_{j\\neq i} d_{traj}(i,j)
$$

它的优点是直观，缺点是粒度粗，因为它要求“同一个最近邻”覆盖整条轨迹。

## 4. 这次新增的局部 novelty

在每个 shared progress 点 `p` 上，允许最近邻改变：

$$
n_{local}(i,p)=\\min_{j\\neq i} \\left(1-\\cos(h_i(p), h_j(p))\\right)
$$

然后再做分段平均：

$$
n^{early}(i)=\\mathrm{mean}_{p\\le 0.30} n_{local}(i,p)
$$

$$
n^{mid}(i)=\\mathrm{mean}_{0.35\\le p\\le 0.65} n_{local}(i,p)
$$

$$
n^{late}(i)=\\mathrm{mean}_{p\\ge 0.70} n_{local}(i,p)
$$

$$
n^{midlate}(i)=\\mathrm{mean}_{0.35\\le p\\le 1.00} n_{local}(i,p)
$$

这样做的意义是：探索不一定表现为“整条都换了一个最近邻”，也可能是中后段才真正分叉。

如果你担心最近邻只是同簇复制品，还可以看第二近邻版本：

$$
n^{midlate,2}(i)=\\mathrm{mean}_{0.35\\le p\\le 1.00} \\operatorname{2ndMin}_{j\\neq i} d_p(i,j)
$$

它的作用是排除掉那个最近的复制答案，去看“第二近的备选路线”是否仍然离得够远。

## 5. 正确簇的 pairwise ratio curve

对同一道题，在正确 rollout 自动聚类之后，按每个 progress 点分别算：

$$
\\mathrm{Within}(p)=\\mathrm{mean}\\{d_p(i,j): i,j \\text{ 在同一正确簇}\\}
$$

$$
\\mathrm{Between}(p)=\\mathrm{mean}\\{d_p(i,j): i,j \\text{ 在不同正确簇}\\}
$$

$$
\\mathrm{Ratio}(p)=\\frac{\\mathrm{Between}(p)}{\\mathrm{Within}(p)}
$$

这里的 `1` 不是绝对阈值，只是中性参照线。`Ratio(p)>1` 只表示在这个 progress 点上，组间比组内更远。

## 6. 为什么这次同时看 `whole` 和 `local`

- `whole NN` 更适合做组内 anti-collapse，因为它奖励“整条路线不重复”。
- `local NN` 更适合解释探索发生在什么阶段。
- `local 2NN` 更适合在存在簇内复制品时，衡量“排除最近复制品后的真实分离”。
- `Ratio curve` 不是 answer-level 奖励，而是 question-level 证据：它告诉我们“这道题的正确解法分叉到底是否持续存在”。 
"""
    write_text(paths.root / "01_metric_and_signal_definitions.md", text)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or (args.run_dir / "hidden_state_talks_report_20260407")
    paths = ensure_dirs(output_dir)

    bundle_dir = args.bundle_dir
    answer_features_path = bundle_dir / "report_data" / "answer_features.csv"
    prefix_features_path = bundle_dir / "report_data" / "prefix_features.csv"
    question_features_path = bundle_dir / "report_data" / "question_features.csv"
    global_summary_path = bundle_dir / "report_data" / "global_summary.json"
    labels_path = bundle_dir / "report_data" / "llm_labels_selected_24.json"

    answer_rows_raw = read_csv(answer_features_path)
    prefix_rows_raw = [row for row in read_csv(prefix_features_path) if row["split"] == "raw"]
    question_rows_raw = read_csv(question_features_path)
    global_summary = load_json(global_summary_path)
    label_blocks = {row["question_id"]: row for row in load_json(labels_path)} if labels_path.exists() else {}

    answer_rows = []
    for row in answer_rows_raw:
        answer_rows.append(
            {
                **row,
                "answer_index": maybe_int(row["answer_index"]),
                "correct": row_bool(row["correct"]),
                "cluster_count": maybe_int(row["cluster_count"]),
                "response_token_count": maybe_int(row["response_token_count"]),
                "raw_erank": maybe_float(row["raw_erank"]),
                "raw_entropy": maybe_float(row["raw_entropy"]),
                "raw_anisotropy": maybe_float(row["raw_anisotropy"]),
                "raw_id": maybe_float(row["raw_id"]),
                "raw_cosdistsum": maybe_float(row["raw_cosdistsum"]),
                "raw_avgcosdistsum": maybe_float(row["raw_avgcosdistsum"]),
                "raw_endpoint_peer_all": maybe_float(row["raw_endpoint_peer_all"]),
                "nn_traj_novelty_all": maybe_float(row["nn_traj_novelty_all"]),
                "mean_traj_novelty_all": maybe_float(row["mean_traj_novelty_all"]),
                "nn_late_traj_novelty_all": maybe_float(row["nn_late_traj_novelty_all"]),
                "nn_endpoint_novelty_all": maybe_float(row["nn_endpoint_novelty_all"]),
                "style_score": maybe_float(row["style_score"]),
            }
        )

    prefix_rows = []
    for row in prefix_rows_raw:
        prefix_rows.append(
            {
                **row,
                "answer_index": maybe_int(row["answer_index"]),
                "progress": maybe_float(row["progress"]),
                "effective_rank": maybe_float(row["effective_rank"]),
                "entropy": maybe_float(row["entropy"]),
                "anisotropy": maybe_float(row["anisotropy"]),
                "intrinsic_dimension": maybe_float(row["intrinsic_dimension"]),
                "avgcosdistsum": maybe_float(row["avgcosdistsum"]),
                "cosdistsum": maybe_float(row["cosdistsum"]),
                "peer_all_dist": maybe_float(row["peer_all_dist"]),
            }
        )

    question_rows = []
    for row in question_rows_raw:
        question_rows.append(
            {
                **row,
                "cluster_count": maybe_int(row["cluster_count"]),
                "correct_count": maybe_int(row["correct_count"]),
                "wrong_count": maybe_int(row["wrong_count"]),
                "traj_ratio": maybe_float(row["traj_ratio"]),
                "late_ratio": maybe_float(row["late_ratio"]),
                "endpoint_ratio": maybe_float(row["endpoint_ratio"]),
                "cluster_silhouette": maybe_float(row["cluster_silhouette"]),
            }
        )
    question_row_by_id = {row["question_id"]: row for row in question_rows}
    answer_by_question = group_answer_rows(answer_rows)
    prefix_lookup = group_prefix_rows(prefix_rows)

    derived_answer_rows = []
    derived_question_rows = []
    for q_idx, question_id in enumerate(sorted(answer_by_question.keys()), start=1):
        if q_idx % 20 == 0:
            print(f"[hidden_state_talks] local curves {q_idx}/{len(answer_by_question)}", flush=True)
        per_answer, local_question = question_progress_pairwise(answer_by_question[question_id])
        question_info = dict(question_row_by_id[question_id])
        question_info.update(local_question)
        question_info["question_id"] = question_id
        label_block = label_blocks.get(question_id)
        question_info["family_count"] = llm_family_count(label_block)
        if label_block:
            label_by_answer = {int(row["answer_index"]): row for row in label_block["labels"]}
            cluster_labels = []
            family_labels = []
            for row in per_answer:
                if row["correct"]:
                    cluster_labels.append(str(row["cluster_label"]))
                    family_labels.append(str(label_by_answer.get(int(row["answer_index"]), {}).get("method_family", "-")))
            question_info.update(compute_family_alignment(cluster_labels, family_labels))
        else:
            question_info.update(
                {
                    "cluster_family_purity": 0.0,
                    "within_same_family_rate": 0.0,
                    "between_diff_family_rate": 0.0,
                    "alignment_score": 0.0,
                }
            )
        derived_question_rows.append(question_info)
        derived_answer_rows.extend(per_answer)

    zscore_by_question([row for row in derived_answer_rows if row["correct"]], "local_nn_midlate")

    multi_correct_answers = [row for row in derived_answer_rows if row["correct"] and question_row_by_id[row["question_id"]]["cluster_count"] > 1]
    single_correct_answers = [row for row in derived_answer_rows if row["correct"] and question_row_by_id[row["question_id"]]["cluster_count"] <= 1]
    wrong_answers = [row for row in derived_answer_rows if not row["correct"]]
    high_novelty_rows, low_novelty_rows = bucket_by_local_novelty(derived_answer_rows)
    structure_metric_keys = ["effective_rank", "entropy", "anisotropy", "intrinsic_dimension"]
    high_structure = average_prefix_metric(high_novelty_rows, prefix_lookup, structure_metric_keys)
    low_structure = average_prefix_metric(low_novelty_rows, prefix_lookup, structure_metric_keys)

    candidate_specs = [
        ("nn_traj_novelty_all", "Whole NN"),
        ("mean_traj_novelty_all", "Whole MeanPeer"),
        ("nn_late_traj_novelty_all", "Whole Late NN"),
        ("local_nn_mean", "Local Mean NN"),
        ("local_nn_midlate", "Local MidLate NN"),
        ("local_k2_midlate", "Local MidLate 2NN"),
        ("local_mean_peer_midlate", "Local MidLate MeanPeer"),
        ("local_nn_late", "Local Late NN"),
        ("local_nn_peak", "Local Peak NN"),
        ("nn_endpoint_novelty_all", "Endpoint NN"),
    ]

    question_metric_values = defaultdict(list)
    for row in derived_answer_rows:
        if row["correct"]:
            for metric_key, _label in candidate_specs:
                question_metric_values[(row["question_id"], metric_key)].append(float(row[metric_key]))

    candidate_rows = []
    tokens = [float(row["response_token_count"]) for row in derived_answer_rows]
    ratio_midlate_values = []
    for row in derived_question_rows:
        ratio_midlate_values.append((row["question_id"], float(row["ratio_midlate"])))
    for metric_key, label in candidate_specs:
        values = [float(row[metric_key]) for row in derived_answer_rows]
        question_metric_means = []
        question_ratios = []
        for question_id, ratio_value in ratio_midlate_values:
            bucket = question_metric_values.get((question_id, metric_key), [])
            if bucket:
                question_metric_means.append(average(bucket))
                question_ratios.append(ratio_value)
        candidate_rows.append(
            {
                "metric_key": metric_key,
                "label": label,
                "corr_tokens": corrcoef(tokens, values),
                "multi_minus_single_correct": average([float(row[metric_key]) for row in multi_correct_answers])
                - average([float(row[metric_key]) for row in single_correct_answers]),
                "corr_question_ratio_midlate": corrcoef(question_metric_means, question_ratios),
            }
        )

    correct_by_question = defaultdict(list)
    for row in derived_answer_rows:
        if row["correct"]:
            correct_by_question[row["question_id"]].append(row)
    spread_candidate_rows = []
    for metric_key, label in candidate_specs:
        spreads = []
        ratios = []
        multi_spreads = []
        single_spreads = []
        for question_id, rows in correct_by_question.items():
            values = [float(row[metric_key]) for row in rows]
            if not values:
                continue
            mu = average(values)
            spread = (sum((value - mu) ** 2 for value in values) / len(values)) ** 0.5
            spreads.append(spread)
            ratios.append(float(next(row["ratio_midlate"] for row in derived_question_rows if row["question_id"] == question_id)))
            if int(question_row_by_id[question_id]["cluster_count"]) > 1:
                multi_spreads.append(spread)
            else:
                single_spreads.append(spread)
        spread_candidate_rows.append(
            {
                "metric_key": metric_key,
                "label": label,
                "std_corr_question_ratio_midlate": corrcoef(spreads, ratios),
                "multi_minus_single_std": average(multi_spreads) - average(single_spreads),
            }
        )

    plot_global_ratio_curve(
        [row for row in derived_question_rows if int(row["cluster_count"]) > 1],
        paths.plots / "global_ratio_curve_quantiles.png",
    )
    plot_local_nn_curves(
        [
            ("Correct", [row for row in derived_answer_rows if row["correct"]], STATUS_COLORS["correct"]),
            ("Wrong", wrong_answers, STATUS_COLORS["wrong"]),
        ],
        paths.plots / "global_local_nn_by_status.png",
        "Local NN Curves by Correctness",
    )
    plot_local_nn_curves(
        [
            ("Correct Single-Route", single_correct_answers, "#4C78A8"),
            ("Correct Multi-Route", multi_correct_answers, "#E45756"),
        ],
        paths.plots / "global_local_nn_single_vs_multi.png",
        "Correct Answers: Single-Route vs Multi-Route Questions",
    )
    plot_local_nn_curves(
        [
            ("High MidLate NN", high_novelty_rows, "#E45756"),
            ("Low MidLate NN", low_novelty_rows, "#4C78A8"),
        ],
        paths.plots / "global_local_nn_high_vs_low.png",
        "Correct Answers: High vs Low MidLate NN",
    )
    plot_candidate_summary(candidate_rows, paths.plots / "global_candidate_metric_evidence.png")
    plot_candidate_spread_summary(spread_candidate_rows, paths.plots / "global_candidate_spread_evidence.png")
    plot_structure_buckets(high_novelty_rows, low_novelty_rows, prefix_lookup, paths.plots / "global_structure_high_vs_low_midlate_nn.png")
    plot_labeled_alignment_scatter(
        [row for row in derived_question_rows if row["question_id"] in label_blocks],
        paths.plots / "selected24_alignment_vs_ratio_midlate.png",
    )

    case_ids = []
    for qid in CASE_POSITIVE_IDS + CASE_PSEUDO_IDS + CASE_COLLAPSE_IDS:
        if qid in answer_by_question and qid not in case_ids:
            case_ids.append(qid)
    case_index_rows = []
    for question_id in case_ids:
        case_meta = next(row for row in derived_question_rows if row["question_id"] == question_id)
        case_rows = [row for row in derived_answer_rows if row["question_id"] == question_id]
        write_case_page(paths, args.run_dir, case_meta, case_rows, prefix_lookup, label_blocks.get(question_id))
        case_index_rows.append(
            [
                f"[{question_id}](cases/{question_id}.md)",
                fmt(case_meta["cluster_count"]),
                fmt(case_meta.get("family_count", 0)),
                fmt(case_meta["traj_ratio"]),
                fmt(case_meta["ratio_midlate"]),
                fmt(case_meta.get("alignment_score", 0.0)),
            ]
        )

    candidate_json = {row["metric_key"]: row for row in candidate_rows}
    write_text(paths.report_data / "candidate_metric_evidence.json", json.dumps(candidate_json, ensure_ascii=False, indent=2))
    spread_json = {row["metric_key"]: row for row in spread_candidate_rows}
    write_text(paths.report_data / "candidate_metric_spread_evidence.json", json.dumps(spread_json, ensure_ascii=False, indent=2))
    write_text(paths.report_data / "derived_question_metrics.json", json.dumps(derived_question_rows, ensure_ascii=False, indent=2))

    with (paths.report_data / "derived_answer_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "question_id",
                "answer_index",
                "correct",
                "cluster_label",
                "response_token_count",
                "nn_traj_novelty_all",
                "mean_traj_novelty_all",
                "nn_late_traj_novelty_all",
                "nn_endpoint_novelty_all",
                "local_nn_mean",
                "local_nn_early",
                "local_nn_mid",
                "local_nn_late",
                "local_nn_midlate",
                "local_nn_peak",
                "local_k2_mean",
                "local_k2_midlate",
                "local_mean_peer",
                "local_mean_peer_midlate",
                "raw_erank",
                "raw_entropy",
                "raw_anisotropy",
                "raw_id",
            ]
        )
        for row in derived_answer_rows:
            writer.writerow(
                [
                    row["question_id"],
                    row["answer_index"],
                    int(row["correct"]),
                    row["cluster_label"],
                    row["response_token_count"],
                    row["nn_traj_novelty_all"],
                    row["mean_traj_novelty_all"],
                    row["nn_late_traj_novelty_all"],
                    row["nn_endpoint_novelty_all"],
                    row["local_nn_mean"],
                    row["local_nn_early"],
                    row["local_nn_mid"],
                    row["local_nn_late"],
                    row["local_nn_midlate"],
                    row["local_nn_peak"],
                    row["local_k2_mean"],
                    row["local_k2_midlate"],
                    row["local_mean_peer"],
                    row["local_mean_peer_midlate"],
                    row["raw_erank"],
                    row["raw_entropy"],
                    row["raw_anisotropy"],
                    row["raw_id"],
                ]
            )

    overview_path = paths.root / "00_overview.md"
    ratio_curve_plot = paths.plots / "global_ratio_curve_quantiles.png"
    local_status_plot = paths.plots / "global_local_nn_by_status.png"
    local_multi_plot = paths.plots / "global_local_nn_single_vs_multi.png"
    local_high_plot = paths.plots / "global_local_nn_high_vs_low.png"
    candidate_plot = paths.plots / "global_candidate_metric_evidence.png"
    spread_plot = paths.plots / "global_candidate_spread_evidence.png"
    structure_plot = paths.plots / "global_structure_high_vs_low_midlate_nn.png"
    align_plot = paths.plots / "selected24_alignment_vs_ratio_midlate.png"

    top_positive = sorted(
        [row for row in derived_question_rows if row["question_id"] in CASE_POSITIVE_IDS],
        key=lambda item: float(item["ratio_midlate"]),
        reverse=True,
    )
    top_pseudo = sorted(
        [row for row in derived_question_rows if row["question_id"] in CASE_PSEUDO_IDS],
        key=lambda item: float(item["traj_ratio"]),
        reverse=True,
    )

    overview_text = f"""# 500Q Hidden State Talks 总览

## 1. 这次到底在补什么

上一轮的问题不是没有数字，而是数字没有真正解释“探索发生在哪里”。这次改成两条线并行：

1. 继续保留整条 `NN Trajectory`，因为它是组内 anti-collapse 的好基线。
2. 新增 **局部 prefix-level novelty** 和 **correct-cluster ratio curve**，去看分叉到底发生在前段、中段还是后段。

## 2. 数据规模

- 题目数：`{global_summary['question_count']}`
- rollout 数：`{global_summary['answer_count']}`
- 正确 rollout：`{global_summary['correct_answer_count']}`
- 错误 rollout：`{global_summary['wrong_answer_count']}`
- 正确自动成多簇的题数：`{global_summary['multi_cluster_correct_questions']}`

## 3. 全局证据图

### 3.1 正确簇的 ratio curve

![ratio_curve]({escape_md(relpath(ratio_curve_plot, overview_path))})

这张图直接回答“代表性多解题到底怎样算探索”。如果只是开头换一种写法，`Ratio(p)` 会在前段抬一下，后面很快回落。真正的方法探索更像中后段仍持续高于 1。  
在 500 题里，自动多簇正确题的中位分离并不是只出现在起点，`RatioMidLate` 仍然稳定高于 1。

### 3.2 Local NN：正确/错误

![local_nn_status]({escape_md(relpath(local_status_plot, overview_path))})

这张图看的是每个 progress 点上离最近邻还有多远。它比整条 `Whole NN` 更细，因为最近邻允许随着 progress 改变。  
如果一条轨迹只是在开头换了句式，后面又并回去，这条曲线会在前面有尖峰，后面回落；如果真在解法空间里持续分开，中后段也会保持较高。

### 3.3 Local NN：单路线题 vs 多路线题

![local_nn_multi]({escape_md(relpath(local_multi_plot, overview_path))})

这张图比正确/错误更重要。它把正确 rollout 再按“这道题是否存在多簇正确轨迹”切开。  
如果一个指标想衡量探索，它应该更接近“多路线正确题 > 单路线正确题”，而不是单纯“正确 > 错误”。

### 3.4 High vs Low MidLate NN 的结构差异

![local_nn_high]({escape_md(relpath(local_high_plot, overview_path))})

![structure_high_low]({escape_md(relpath(structure_plot, overview_path))})

这里把正确 rollout 按题内 `Local MidLate NN` 做 z-score，再取高低两端。  
这样可以看“在同一道题里，更探索的正确轨迹”到底伴随什么结构变化，而不是把所有题粗暴混到一起。

### 3.5 候选指标证据对比

![candidate_evidence]({escape_md(relpath(candidate_plot, overview_path))})

![candidate_spread]({escape_md(relpath(spread_plot, overview_path))})

这两张图要一起看。

第一张看的是 answer-level 原始值，主要看三件事：

- 长度相关性是不是太强。
- 在正确集合内，能不能把多路线题和单路线题拉开。
- 和 `RatioMidLate` 的相关性强不强。

第二张看的是 **题内 spread**，也就是同一道题里 8 条 rollout 的这个指标到底有没有被拉开。  
这一步非常关键，因为探索 reward 真正要用的是**组内相对差异**，不是跨题绝对均值。

### 3.6 24 道语义标注题的对照

![alignment]({escape_md(relpath(align_plot, overview_path))})

这里把 trajectory 分离和 LLM family 对齐放到一起看。  
它说明一件关键事实：**hidden trajectory 的分开，不总是等于语义解法 family 变化。**  
所以 reward 不能把“任何分开”都奖励成方法探索。

## 4. 这轮最核心的结论

### 4.1 整条 `NN Trajectory` 仍然有价值，但它太粗

- 它适合做组内 anti-collapse。
- 但它要求“同一个最近邻覆盖整条轨迹”，因此会把很多局部变化压扁。
- 这就是为什么这次新增 `Local NN`：它更像“prefix 这一段是否走出了非重复轨迹”。
- 同时，这次 500 题还说明：**最近邻的原始均值会被“簇内复制品”压低**。所以不能只看原始均值，更要看题内 z-score 或题内 spread。

### 4.2 真探索更像“中后段持续分开”，不是“前段抖一下”

- 代表正例里，`question_00405 / question_00384 / question_00161` 的 `RatioMidLate` 都不低，而且 LLM family 也出现分化。
- 伪分叉题里，`question_00442 / question_00387 / question_00488` 即便 `TrajRatio` 很高，语义 family 还是基本单一，更像组织顺序、记号处理、展开力度差异。
- 因此 **方法探索的 hidden-state 证据，应该更看中后段持续分离，而不是只看整条均值。**

### 4.3 `ER / Entropy / ID / Anisotropy` 不是主 reward，但也不是没用

- 它们更像“结构状态”而不是“探索本身”。
- 在题内按 `Local MidLate NN` 分桶后，这些结构指标会呈现出稳定差异，但这种差异主要适合喂给 classifier，去判断“这条 prefix 的探索是否还有效”。
- 具体到终点，`High MidLate NN` 相比 `Low MidLate NN` 呈现：`ER +{fmt(high_structure['effective_rank'][-1] - low_structure['effective_rank'][-1])}`、`Entropy +{fmt(high_structure['entropy'][-1] - low_structure['entropy'][-1])}`、`Anisotropy {fmt(high_structure['anisotropy'][-1] - low_structure['anisotropy'][-1])}`、`ID {fmt(high_structure['intrinsic_dimension'][-1] - low_structure['intrinsic_dimension'][-1])}`。
- 换句话说：**探索由 trajectory 量化，有效性由结构与 classifier 量化。**

## 5. 代表题入口

### 真正的多方法探索

{md_table(['Question', 'Clusters', 'Families', 'TrajRatio', 'RatioMidLate', 'Alignment'], [[f"[{row['question_id']}](cases/{row['question_id']}.md)", fmt(row['cluster_count']), fmt(row.get('family_count', 0)), fmt(row['traj_ratio']), fmt(row['ratio_midlate']), fmt(row.get('alignment_score', 0.0))] for row in top_positive])}

### 伪分叉 / 风格分叉

{md_table(['Question', 'Clusters', 'Families', 'TrajRatio', 'RatioMidLate', 'Alignment'], [[f"[{row['question_id']}](cases/{row['question_id']}.md)", fmt(row['cluster_count']), fmt(row.get('family_count', 0)), fmt(row['traj_ratio']), fmt(row['ratio_midlate']), fmt(row.get('alignment_score', 0.0))] for row in top_pseudo])}

## 6. 下一步 reward 方向

这次更合理的主候选已经分成两层：

1. `Whole NN`：继续做 anti-collapse baseline，但要在 **题内 z-score** 后再用；它的题内 spread 与 `RatioMidLate` 的相关系数达到 `{fmt(next(row['std_corr_question_ratio_midlate'] for row in spread_candidate_rows if row['metric_key'] == 'nn_traj_novelty_all'))}`。
2. `Local MidLate 2NN`：作为更细的 route-exploration 候选，避免最近邻被簇内复制品完全吃掉；它的长度相关性只有 `{fmt(next(row['corr_tokens'] for row in candidate_rows if row['metric_key'] == 'local_k2_midlate'))}`，题内 spread 与 `RatioMidLate` 的相关系数是 `{fmt(next(row['std_corr_question_ratio_midlate'] for row in spread_candidate_rows if row['metric_key'] == 'local_k2_midlate'))}`。
3. `classifier(prefix)`：不去定义探索，而是判断这种探索有没有继续通向正确答案的潜力。
"""
    write_text(overview_path, overview_text)

    talks_text = f"""# Hidden State Talks：从 500 题里读出什么性质算探索

## 1. 这次“探索”的定义不是文本差异，而是 hidden trajectory 的性质

基于这 500 题，我现在更倾向于把探索拆成三层：

1. **非重复**：这条 rollout 在组内不是最近邻复制品。
2. **持续分叉**：这种非重复不是只出现在前 10% 的开头，而是延续到中后段。
3. **有效性**：这种分叉不是纯飘走，而是仍有通向正确答案的潜力。

其中：

- 第 1 层主要看 `Whole NN` 和 `Local NN`。
- 第 2 层主要看 `RatioMidLate` 和 `Local Late NN`。
- 第 3 层主要看 `ER / Entropy / ID / Anisotropy + classifier(prefix)`。

## 2. 真探索、伪分叉、塌缩三类现象

### 2.1 真探索

代表题：`question_00405`、`question_00384`、`question_00161`

- 这些题的共同点不是答案写得长，而是正确轨迹在中后段也没有并回去。
- `RatioMidLate` 保持较高，说明不同正确簇在“求解后半段”仍然更远。
- LLM family 也出现不止一个，因此 hidden-state 分叉和文本方法分化在这里是相互印证的。

### 2.2 伪分叉

代表题：`question_00442`、`question_00387`、`question_00488`

- 这些题的 `TrajRatio` 很高，看上去像探索。
- 但 LLM family 基本单一，说明语义上仍在同一解法。
- hidden state 的分开更多来自：列式顺序、解释力度、是否插入中间规则、符号化表达方式。

这类题说明：**单看整条轨迹距离，容易把“组织形式差异”误判成“方法探索”。**

### 2.3 塌缩 / 单路线

代表题：`question_00037`、`question_00087`

- 文本上可以有少量不同，但 ratio curve 基本不抬。
- 这类题更像“模型已经知道唯一稳定路线”，组内采样只是表面波动。

## 3. 为什么这次要把 `Whole NN` 和 `Local MidLate 2NN` 分开用

`Whole NN` 的问题是，它把整条轨迹压成一个数。  
如果一条 rollout 在前半段很不一样，但后半段又回到公共路线，它仍然可能得到不低的整条 novelty。

更关键的是，500 题这次还暴露出一个现象：  
在多路线题里，每条答案通常都会先有一个很近的同簇邻居，所以 **最近邻原始均值本身反而会被压低**。  
这就是为什么 reward 不能直接吃原始 `NN`，而要用题内 z-score / 题内 spread。

这次更合适的细粒度量是 `Local MidLate 2NN`：

$$
n^{{midlate,2}}(i)=\\mathrm{{mean}}_{{0.35\\le p\\le 1.0}} \\operatorname{{2ndMin}}_{{j\\neq i}} d_p(i,j)
$$

它的意思不是“离最近邻有多远”，而是“在排除掉那个最近的同簇复制品之后，第二近的替代路线还有多远”。  
这更接近你真正想奖励的东西：**在解题已经展开以后，是否仍和其他主要路线保持分离。**

## 4. 结构指标在这里到底扮演什么角色

这次看下来，我不建议把 `ER / Entropy / ID / Anisotropy` 直接塞成主 intrinsic reward。

原因不是它们没信息，而是它们更像“状态描述”：

- `Entropy / ER` 更像当前 prefix 是否仍然保留了展开空间。
- `Anisotropy` 更像是否往单一方向塌缩。
- `ID` 更像当前 prefix 的自由度是否还够。

它们更适合回答：**这条探索轨迹还有效吗？**  
这正是 prefix classifier 应该做的事。

这次题内高低探索分桶后的结构差异也比较一致：

- 终点 `ER`：高探索组比低探索组高 `+{fmt(high_structure['effective_rank'][-1] - low_structure['effective_rank'][-1])}`
- 终点 `Entropy`：高探索组高 `+{fmt(high_structure['entropy'][-1] - low_structure['entropy'][-1])}`
- 终点 `Anisotropy`：高探索组低 `{fmt(high_structure['anisotropy'][-1] - low_structure['anisotropy'][-1])}`
- 终点 `ID`：高探索组低 `{fmt(high_structure['intrinsic_dimension'][-1] - low_structure['intrinsic_dimension'][-1])}`

## 5. 更准确的 hidden-state 口径

如果只用一句话概括这 500 题的 hidden-state talks，我会写成：

> 探索不是“写得更长”，也不是“终点离得更远”；探索更像是在同题 rollout 组内，hidden trajectory 在中后段持续保持非重复，而且这种非重复在排除最近复制品之后仍然存在。
"""
    write_text(paths.root / "02_hidden_state_talks.md", talks_text)

    seg_text = f"""# 分段 novelty 与 ratio 证据

## 1. 为什么新增分段视角

旧的 `NN Trajectory` 取的是整条轨迹均值，适合粗粒度 anti-collapse。  
但你现在真正关心的是 prefix reward，所以这次必须把粒度下放到 progress。

## 2. 全局图

### 2.1 Ratio curve

![ratio_curve]({escape_md(relpath(ratio_curve_plot, paths.root / '03_segmented_novelty_evidence.md'))})

### 2.2 Local NN by Correctness

![local_nn_status]({escape_md(relpath(local_status_plot, paths.root / '03_segmented_novelty_evidence.md'))})

### 2.3 Local NN: Single vs Multi

![local_nn_multi]({escape_md(relpath(local_multi_plot, paths.root / '03_segmented_novelty_evidence.md'))})

### 2.4 Candidate Spread Evidence

![candidate_spread]({escape_md(relpath(spread_plot, paths.root / '03_segmented_novelty_evidence.md'))})

## 3. 候选指标证据表

{md_table(['Metric', 'corr(tokens, x)', 'Multi-Single(Correct)', 'corr(x, RatioMidLate)'], [[row['label'], fmt(row['corr_tokens']), fmt(row['multi_minus_single_correct']), fmt(row['corr_question_ratio_midlate'])] for row in candidate_rows])}

## 4. 为什么还要再看 spread

如果直接看最近邻的原始均值，很多指标会出现负号。  
这不是因为它们没用，而是因为多路线题里每条答案常常都先有一个很近的同簇邻居，最近邻会被簇内复制品“吃掉”。

因此还必须看 **题内 spread**：

{md_table(['Metric', 'corr(std_in_question, RatioMidLate)', 'Std: Multi-Single'], [[row['label'], fmt(row['std_corr_question_ratio_midlate']), fmt(row['multi_minus_single_std'])] for row in spread_candidate_rows])}

## 5. 这张表该怎么读

- `corr(tokens, x)` 太高，说明这个量会吸附长度。
- `Multi-Single(Correct)` 高，说明它更能把“多路线正确题”从“单路线正确题”里拉出来。
- `corr(x, RatioMidLate)` 高，说明它更贴近持续分叉，而不是只贴近开头措辞差异。
- `corr(std_in_question, RatioMidLate)` 高，说明这个指标在题内被拉开的程度，确实和多方法分离一起上升。

这三列合起来，比只看 `Correct-Wrong` 更符合你要的探索定义。

## 6. 这轮筛选后的判断

- `Whole NN`：绝对值不该直接解释成多方法，但它的题内 spread 很强，适合做组内 anti-collapse baseline。
- `Local MidLate 2NN`：比最近邻更不容易被簇内复制品吃掉，更适合做 prefix-level exploration 候选。
- `Endpoint NN`：只能做很小的辅助。
- `ER / Entropy / ID / Anisotropy`：更适合作为有效性特征，不宜直接做主 reward。
"""
    write_text(paths.root / "03_segmented_novelty_evidence.md", seg_text)

    reward_text = """# 基于 hidden-state talks 的 reward 设计

## 1. 目标

你要解决的不是“让模型更长”，而是：

1. 组内不要塌到唯一路径。
2. 新路径最好发生在真正的解题中后段。
3. 这种新路径最好仍然有效，而不是纯乱走。

## 2. 不再推荐的做法

- 直接奖励 `Raw ER`
- 直接奖励 `Raw CosDistSum`
- 直接奖励 `EndpointDist`
- 把很多结构量线性硬加

这些做法的问题是：要么太像长度代理，要么太像终点快照，要么解释不清。

## 3. 当前更合理的三层方案

### 3.1 主探索量：groupwise route novelty

保留整条 anti-collapse 基线，但要做题内标准化：

$$
r^{whole}_i = z_{\\mathrm{group}}\\left(\\min_{j\\neq i} d_{traj}(i,j)\\right)
$$

再加入更细的 prefix exploration，并且排除掉最近复制品：

$$
r^{route}_i = z_{\\mathrm{group}}\\left(\\mathrm{mean}_{0.35\\le p\\le 1.0} \\operatorname{2ndMin}_{j\\neq i} d_p(i,j)\\right)
$$

### 3.2 有效性 gate：prefix classifier

训练 classifier 估计：

$$
g_i(p)=P(\\text{最终正确}\\mid \\text{当前 prefix})
$$

然后对每条 rollout 汇总成：

$$
G_i = \\mathrm{mean}_{0.35\\le p\\le 1.0} g_i(p)
$$

### 3.3 最终 intrinsic reward

建议从最小版本开始：

$$ 
r^{int}_i = r^{route}_i \\cdot \\mathrm{stopgrad}(G_i)
$$

如果你担心组内完全复制，再保留一个很小的 baseline：

$$ 
r^{int}_i = r^{route}_i \\cdot \\mathrm{stopgrad}(G_i) + \\lambda r^{whole}_i
$$

其中 `\\lambda` 应该很小，只让 `Whole NN` 负责 anti-collapse，不让它把 reward 拉回粗粒度。

## 4. 为什么不是直接奖励 endpoint

endpoint 有用，但它只告诉你“最后站在不一样的位置”。  
探索真正需要的是“在中后段一直没走回公共路线”。  
所以 endpoint 最多只能做 confirmation bonus，不能做主项。

## 5. 为什么 classifier 主要做有效性，不做探索

classifier 的强项是判断“这条 prefix 还有没有通向正确答案的潜力”。  
它不适合定义组内多样性，因为多样性必须用组内 pairwise hidden trajectory 来量化。

所以更自然的分工是：

- trajectory family / novelty：定义探索
- classifier(prefix)：判断这种探索是否有效

## 6. 实际训练顺序

1. 先用 `prefix_features.csv + derived_answer_metrics.csv` 训练轻量 classifier。
2. 先试 `z_group(Whole NN)` vs `z_group(Local MidLate 2NN)` 两个最小 ablation。
3. 再试 `z_group(Local MidLate 2NN) * classifier_gate`。
4. endpoint 只在最后做很小的附加实验，不要一开始就堆进去。 
"""
    write_text(paths.root / "04_reward_design.md", reward_text)

    case_index_text = f"""# 代表题索引

## 真探索

{md_table(['Question', 'Clusters', 'Families', 'TrajRatio', 'RatioMidLate', 'Alignment'], [row for row in case_index_rows if any(tag in row[0] for tag in ['00405', '00384', '00161'])])}

## 伪分叉

{md_table(['Question', 'Clusters', 'Families', 'TrajRatio', 'RatioMidLate', 'Alignment'], [row for row in case_index_rows if any(tag in row[0] for tag in ['00442', '00387', '00488'])])}

## 单路线 / 塌缩基线

{md_table(['Question', 'Clusters', 'Families', 'TrajRatio', 'RatioMidLate', 'Alignment'], [row for row in case_index_rows if any(tag in row[0] for tag in ['00037', '00087'])])}
"""
    write_text(paths.root / "05_case_index.md", case_index_text)

    write_metric_doc(paths)
    write_readme(paths)

    shutil.copy2(Path(__file__), paths.scripts / Path(__file__).name)
    bundle_script = bundle_dir / "scripts" / "analyze_rollout_hidden_exploration.py"
    if bundle_script.exists():
        shutil.copy2(bundle_script, paths.scripts / bundle_script.name)


if __name__ == "__main__":
    main()
