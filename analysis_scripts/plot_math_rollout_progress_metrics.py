from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gsm8k_analysis.analysis import mean_pool_sequence, summarize_hidden_state_structure_metrics
from gsm8k_analysis.prompting import normalize_prediction, normalize_reference


GROUPS = ("correct", "wrong")
METRIC_SPECS = {
    "entropy": {"title": "Entropy", "ylabel": "Entropy"},
    "effective_rank": {"title": "Effective Rank", "ylabel": "Effective Rank"},
    "anisotropy": {"title": "Anisotropy", "ylabel": "Anisotropy"},
    "intrinsic_dimension": {"title": "Intrinsic Dimension", "ylabel": "Intrinsic Dimension"},
}
GROUP_COLORS = {
    "correct": "#1b9e77",
    "wrong": "#d95f02",
}


@dataclass
class ReservoirBucket:
    max_items: int
    rng: random.Random

    def __post_init__(self) -> None:
        self.total_seen = 0
        self.items: list[torch.Tensor] = []

    def add(self, item: torch.Tensor) -> None:
        self.total_seen += 1
        item = item.detach().to(torch.float16).cpu()
        if self.max_items <= 0:
            self.items.append(item)
            return
        if len(self.items) < self.max_items:
            self.items.append(item)
            return
        replace_index = self.rng.randrange(self.total_seen)
        if replace_index < self.max_items:
            self.items[replace_index] = item

    @property
    def sample_count(self) -> int:
        return len(self.items)

    def as_tensor(self) -> torch.Tensor:
        if not self.items:
            return torch.zeros((0, 0), dtype=torch.float32)
        return torch.stack(self.items, dim=0).to(torch.float32)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _progress_grid(progress_points: int) -> list[float]:
    if progress_points <= 1:
        return [0.0]
    return [float(value) for value in np.linspace(0.0, 1.0, progress_points)]


def _progress_index(progress: float, token_count: int) -> int:
    if token_count <= 1:
        return 0
    return min(token_count - 1, max(0, int(round(progress * (token_count - 1)))))


def _load_hidden_state_file(path: Path) -> torch.Tensor:
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected tensor at {path}, got {type(tensor)!r}")
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D response hidden states at {path}, got shape={tuple(tensor.shape)}")
    return tensor.detach().to(torch.float32).cpu()


def _preprocess_hidden_states(
    hidden_states: torch.Tensor,
    pre_pool_segment_size: int,
) -> torch.Tensor:
    if pre_pool_segment_size <= 1:
        return hidden_states
    pooled_hidden_states, _ = mean_pool_sequence(hidden_states, pre_pool_segment_size)
    return pooled_hidden_states


def _recompute_correctness(question_record: dict[str, Any], answer_record: dict[str, Any], dataset_type: str) -> tuple[bool, str, str]:
    response_text = str(answer_record.get("trimmed_response_text", ""))
    prediction = normalize_prediction(response_text, dataset_type)
    reference = normalize_reference(
        str(question_record.get("reference_text", "")),
        dataset_type,
        solution_text=question_record.get("solution_text"),
    )
    return prediction == reference, prediction, reference


def _build_buckets(
    summary_payload: dict[str, Any],
    progress_values: list[float],
    max_rollouts_per_group: int,
    label_source: str,
    seed: int,
    pre_pool_segment_size: int,
) -> tuple[dict[str, list[ReservoirBucket]], dict[str, int], dict[str, int], dict[str, float]]:
    rng = random.Random(seed)
    buckets = {
        group: [ReservoirBucket(max_rollouts_per_group, rng) for _ in progress_values]
        for group in GROUPS
    }
    answer_totals = {group: 0 for group in GROUPS}
    label_disagreements = {"count": 0}
    pooled_point_totals = {group: 0.0 for group in GROUPS}
    dataset_type = str(summary_payload["summary"]["dataset_type"])

    for question_record in summary_payload["questions"]:
        for answer_record in question_record["answers"]:
            if label_source == "recompute":
                is_correct, recomputed_prediction, recomputed_reference = _recompute_correctness(
                    question_record,
                    answer_record,
                    dataset_type,
                )
                if bool(answer_record.get("correct")) != bool(is_correct):
                    label_disagreements["count"] += 1
                answer_record["recomputed_prediction"] = recomputed_prediction
                answer_record["recomputed_reference"] = recomputed_reference
            else:
                is_correct = bool(answer_record["correct"])

            group = "correct" if is_correct else "wrong"
            hidden_path = Path(answer_record["hidden_state_artifacts"]["response_hidden_state_file"])
            if not hidden_path.exists():
                continue

            hidden_states = _load_hidden_state_file(hidden_path)
            hidden_states = _preprocess_hidden_states(hidden_states, pre_pool_segment_size=pre_pool_segment_size)
            token_count = int(hidden_states.size(0))
            if token_count <= 0:
                continue

            answer_totals[group] += 1
            pooled_point_totals[group] += float(token_count)
            for progress_index, progress in enumerate(progress_values):
                token_index = _progress_index(progress, token_count)
                buckets[group][progress_index].add(hidden_states[token_index])

    average_pooled_point_count = {
        group: (pooled_point_totals[group] / answer_totals[group]) if answer_totals[group] else 0.0
        for group in GROUPS
    }
    return buckets, answer_totals, label_disagreements, average_pooled_point_count


def _compute_metric_curves(
    buckets: dict[str, list[ReservoirBucket]],
    progress_values: list[float],
) -> dict[str, dict[str, Any]]:
    curves: dict[str, dict[str, Any]] = {}
    for group in GROUPS:
        metrics = {metric_name: [] for metric_name in METRIC_SPECS}
        total_counts: list[int] = []
        sampled_counts: list[int] = []
        hidden_size = 0
        for bucket in buckets[group]:
            stacked = bucket.as_tensor()
            if stacked.numel() == 0:
                summary = {
                    "point_count": 0,
                    "hidden_size": 0,
                    "entropy": 0.0,
                    "effective_rank": 0.0,
                    "anisotropy": 0.0,
                    "intrinsic_dimension": 0.0,
                }
            else:
                summary = summarize_hidden_state_structure_metrics(stacked)
                hidden_size = max(hidden_size, int(summary["hidden_size"]))
            for metric_name in METRIC_SPECS:
                value = float(summary[metric_name])
                if math.isnan(value) or math.isinf(value):
                    value = 0.0
                metrics[metric_name].append(value)
            total_counts.append(int(bucket.total_seen))
            sampled_counts.append(int(bucket.sample_count))
        curves[group] = {
            "hidden_size": hidden_size,
            "available_rollout_count_per_progress": total_counts,
            "sampled_rollout_count_per_progress": sampled_counts,
            "metrics": metrics,
        }
    return curves


def _plot_single_metric(
    output_path: Path,
    progress_values: list[float],
    curves: dict[str, dict[str, Any]],
    metric_name: str,
) -> None:
    spec = METRIC_SPECS[metric_name]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for group in GROUPS:
        values = curves[group]["metrics"][metric_name]
        ax.plot(
            progress_values,
            values,
            color=GROUP_COLORS[group],
            linewidth=2.2,
            label=group,
        )
    ax.set_title(f"Math Rollout {spec['title']} by Normalized Progress")
    ax.set_xlabel("Normalized token position")
    ax.set_ylabel(spec["ylabel"])
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_metric_grid(
    output_path: Path,
    progress_values: list[float],
    curves: dict[str, dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric_name in zip(axes.flat, METRIC_SPECS):
        spec = METRIC_SPECS[metric_name]
        for group in GROUPS:
            ax.plot(
                progress_values,
                curves[group]["metrics"][metric_name],
                color=GROUP_COLORS[group],
                linewidth=2.0,
                label=group,
            )
        ax.set_title(spec["title"])
        ax.set_xlabel("Normalized token position")
        ax.set_ylabel(spec["ylabel"])
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot math rollout hidden-state structure metrics over normalized token progress."
    )
    parser.add_argument("--summary_json", type=str, required=True, help="Path to rollout summary.json.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for JSON and plot outputs.")
    parser.add_argument("--progress_points", type=int, default=41, help="Number of normalized progress points in [0,1].")
    parser.add_argument(
        "--max_rollouts_per_group",
        type=int,
        default=256,
        help="Reservoir size per group per progress point; use 0 to keep all rollouts in memory.",
    )
    parser.add_argument(
        "--label_source",
        type=str,
        default="recompute",
        choices=["recompute", "summary"],
        help="Whether to recompute correct/wrong labels with the fixed boxed-answer logic.",
    )
    parser.add_argument("--seed", type=int, default=20260406)
    parser.add_argument(
        "--pre_pool_segment_size",
        type=int,
        default=1,
        help="If >1, mean-pool each rollout into fixed-size contiguous segments before mapping progress to [0,1].",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_json = Path(args.summary_json).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else summary_json.parent / "progress_metric_plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = _read_json(summary_json)
    progress_values = _progress_grid(args.progress_points)
    buckets, answer_totals, label_disagreements, average_pooled_point_count = _build_buckets(
        summary_payload=summary_payload,
        progress_values=progress_values,
        max_rollouts_per_group=args.max_rollouts_per_group,
        label_source=args.label_source,
        seed=args.seed,
        pre_pool_segment_size=args.pre_pool_segment_size,
    )
    curves = _compute_metric_curves(buckets, progress_values)

    output_payload = {
        "summary_json": str(summary_json),
        "output_dir": str(output_dir),
        "dataset_type": str(summary_payload["summary"]["dataset_type"]),
        "label_source": args.label_source,
        "progress_points": int(args.progress_points),
        "progress_values": progress_values,
        "max_rollouts_per_group": int(args.max_rollouts_per_group),
        "pre_pool_segment_size": int(args.pre_pool_segment_size),
        "answer_totals": answer_totals,
        "average_pooled_point_count": average_pooled_point_count,
        "label_disagreements_against_summary": int(label_disagreements["count"]),
        "groups": curves,
    }
    _write_json(output_dir / "progress_metric_curves.json", output_payload)

    for metric_name in METRIC_SPECS:
        _plot_single_metric(
            output_dir / f"{metric_name}_correct_vs_wrong.png",
            progress_values=progress_values,
            curves=curves,
            metric_name=metric_name,
        )
    _plot_metric_grid(
        output_dir / "metric_grid_correct_vs_wrong.png",
        progress_values=progress_values,
        curves=curves,
    )

    print(f"[done] summary_json={summary_json}")
    print(f"[done] output_dir={output_dir}")
    print(f"[done] answer_totals={answer_totals}")
    print(f"[done] label_disagreements_against_summary={label_disagreements['count']}")


if __name__ == "__main__":
    main()
