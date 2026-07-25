from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from torch.utils.data import Dataset


REPO_ROOT = Path("/root/autodl-tmp/HRPO")
DEFAULT_RUN_DIR = REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031"
DEFAULT_REPORT_DIR = DEFAULT_RUN_DIR / "hidden_state_action_composition_report_20260407"
DEFAULT_ANSWER_METRICS_PATH = DEFAULT_REPORT_DIR / "report_data" / "derived_answer_metrics.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select_question_subset(
    answer_rows: list[dict[str, str]],
    max_questions: int | None,
    seed: int,
) -> list[dict[str, str]]:
    if max_questions is None:
        return answer_rows
    unique_ids = sorted({row["question_id"] for row in answer_rows})
    if int(max_questions) <= 0:
        raise ValueError("max_questions must be positive when provided.")
    rng = random.Random(seed)
    rng.shuffle(unique_ids)
    allowed_question_ids = set(unique_ids[: int(max_questions)])
    return [row for row in answer_rows if row["question_id"] in allowed_question_ids]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_torch_object(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_tensor(path: Path) -> torch.Tensor:
    tensor = load_torch_object(path)
    return tensor.detach().to(torch.float32)


def build_equal_count_spans(length: int, target_segments: int) -> list[tuple[int, int]]:
    if length <= 0:
        return []
    segments = max(1, min(int(target_segments), int(length)))
    boundaries = [0]
    for index in range(1, segments):
        boundaries.append(int(round(index * float(length) / float(segments))))
    boundaries.append(length)
    spans = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end <= start:
            continue
        spans.append((start, end))
    if not spans:
        return [(0, length)]
    if spans[-1][1] != length:
        spans[-1] = (spans[-1][0], length)
    return spans


def build_prefix_end_positions(length: int, segments: int) -> list[int]:
    spans = build_equal_count_spans(length, segments)
    if not spans:
        raise ValueError("Cannot build prefix end positions from an empty sequence.")
    ends = [end for _start, end in spans]
    while len(ends) < int(segments):
        ends.append(ends[-1])
    if len(ends) != int(segments):
        raise ValueError(f"Expected {segments} prefix end positions, got {len(ends)}")
    return ends


def prefix_mean_pooled_states(sequence: torch.Tensor, segments: int) -> torch.Tensor:
    sequence = sequence.detach().to(torch.float32)
    prefix_states = []
    for end in build_prefix_end_positions(int(sequence.size(0)), int(segments)):
        prefix_states.append(sequence[:end].mean(dim=0))
    if not prefix_states:
        raise ValueError("Cannot build prefix states from an empty hidden-state sequence.")
    stacked = torch.stack(prefix_states, dim=0)
    if int(stacked.size(0)) != int(segments):
        raise ValueError(f"Expected {segments} prefix states, got {int(stacked.size(0))}")
    return stacked


def segment_mean_pooled_states(sequence: torch.Tensor, segments: int) -> torch.Tensor:
    sequence = sequence.detach().to(torch.float32)
    spans = build_equal_count_spans(int(sequence.size(0)), int(segments))
    segment_states = []
    for start, end in spans:
        segment_states.append(sequence[start:end].mean(dim=0))
    if not segment_states:
        raise ValueError("Cannot build segment states from an empty hidden-state sequence.")
    while len(segment_states) < int(segments):
        segment_states.append(segment_states[-1].clone())
    stacked = torch.stack(segment_states, dim=0)
    if int(stacked.size(0)) != int(segments):
        raise ValueError(f"Expected {segments} segment states, got {int(stacked.size(0))}")
    return stacked


def load_question_record(run_dir: Path, question_id: str) -> dict:
    return load_json(run_dir / "questions" / question_id / "question_record.json")


def response_hidden_state_path(run_dir: Path, question_id: str, answer_index: int) -> Path:
    record = load_question_record(run_dir, question_id)
    for answer in record["answers"]:
        if int(answer["answer_index"]) == int(answer_index):
            return Path(answer["hidden_state_artifacts"]["response_hidden_state_file"])
    raise KeyError(f"Missing response hidden state file for {question_id} answer {answer_index}")


@dataclass(slots=True)
class PrefixIndexRecord:
    question_id: str
    answer_index: int
    hidden_state_path: str
    prefix_index: int
    progress_end: float
    label: int


class PrefixHiddenStateDataset(Dataset):
    def __init__(self, samples: list[PrefixIndexRecord], segments: int) -> None:
        self.samples = samples
        self.segments = int(segments)
        self._prefix_cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _get_prefix_states(self, hidden_state_path: str) -> torch.Tensor:
        cached = self._prefix_cache.get(hidden_state_path)
        if cached is not None:
            return cached
        raw_sequence = load_tensor(Path(hidden_state_path))
        prefix_states = prefix_mean_pooled_states(raw_sequence, segments=self.segments)
        self._prefix_cache[hidden_state_path] = prefix_states
        return prefix_states

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | float | str]:
        sample = self.samples[index]
        prefix_states = self._get_prefix_states(sample.hidden_state_path)
        return {
            "hidden_state": prefix_states[sample.prefix_index],
            "label": torch.tensor(float(sample.label), dtype=torch.float32),
            "question_id": sample.question_id,
            "answer_index": sample.answer_index,
            "prefix_index": sample.prefix_index,
            "progress_end": sample.progress_end,
        }


class SegmentHiddenStateDataset(Dataset):
    def __init__(self, samples: list[PrefixIndexRecord], segments: int) -> None:
        self.samples = samples
        self.segments = int(segments)
        self._segment_cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _get_segment_states(self, hidden_state_path: str) -> torch.Tensor:
        cached = self._segment_cache.get(hidden_state_path)
        if cached is not None:
            return cached
        raw_sequence = load_tensor(Path(hidden_state_path))
        segment_states = segment_mean_pooled_states(raw_sequence, segments=self.segments)
        self._segment_cache[hidden_state_path] = segment_states
        return segment_states

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | float | str]:
        sample = self.samples[index]
        segment_states = self._get_segment_states(sample.hidden_state_path)
        return {
            "hidden_state": segment_states[sample.prefix_index],
            "label": torch.tensor(float(sample.label), dtype=torch.float32),
            "question_id": sample.question_id,
            "answer_index": sample.answer_index,
            "prefix_index": sample.prefix_index,
            "progress_end": sample.progress_end,
        }


def collate_batch(batch: list[dict]) -> dict[str, torch.Tensor | list]:
    return {
        "hidden_state": torch.stack([item["hidden_state"] for item in batch], dim=0),
        "label": torch.stack([item["label"] for item in batch], dim=0),
        "question_id": [item["question_id"] for item in batch],
        "answer_index": [item["answer_index"] for item in batch],
        "prefix_index": [item["prefix_index"] for item in batch],
        "progress_end": [item["progress_end"] for item in batch],
    }


class PrefixMLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [1]
        layers: list[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-2], dims[1:-1]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.net(hidden_state).squeeze(-1)


def split_question_ids(question_ids: list[str], train_fraction: float, val_fraction: float, seed: int) -> dict[str, set[str]]:
    unique_ids = sorted(set(question_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_ids)
    total = len(unique_ids)
    train_end = int(total * train_fraction)
    val_end = train_end + int(total * val_fraction)
    train_ids = set(unique_ids[:train_end])
    val_ids = set(unique_ids[train_end:val_end])
    test_ids = set(unique_ids[val_end:])
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def build_prefix_index_records(
    run_dir: Path,
    answer_rows: list[dict[str, str]],
    segments: int,
) -> list[PrefixIndexRecord]:
    answer_path_cache: dict[tuple[str, int], str] = {}
    records: list[PrefixIndexRecord] = []
    for row in answer_rows:
        question_id = row["question_id"]
        answer_index = int(row["answer_index"])
        label = int(row["correct"])
        key = (question_id, answer_index)
        hidden_state_path = answer_path_cache.get(key)
        if hidden_state_path is None:
            hidden_state_path = str(response_hidden_state_path(run_dir, question_id, answer_index))
            answer_path_cache[key] = hidden_state_path
        for prefix_index in range(int(segments)):
            records.append(
                PrefixIndexRecord(
                    question_id=question_id,
                    answer_index=answer_index,
                    hidden_state_path=hidden_state_path,
                    prefix_index=prefix_index,
                    progress_end=float(prefix_index + 1) / float(segments),
                    label=label,
                )
            )
    return records


def subset_index_records(samples: Iterable[PrefixIndexRecord], allowed_question_ids: set[str]) -> list[PrefixIndexRecord]:
    return [sample for sample in samples if sample.question_id in allowed_question_ids]


def compute_binary_metrics_from_predictions(preds: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    preds = preds.to(torch.float32)
    labels = labels.to(torch.float32)
    accuracy = float((preds == labels).float().mean().item()) if labels.numel() > 0 else 0.0
    pos_pred = float(preds.sum().item())
    pos_true = float(labels.sum().item())
    tp = float(((preds == 1) & (labels == 1)).sum().item())
    precision = tp / pos_pred if pos_pred > 0 else 0.0
    recall = tp / pos_true if pos_true > 0 else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall}


def compute_binary_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).to(labels.dtype)
    metrics = compute_binary_metrics_from_predictions(preds, labels)
    metrics["positive_rate"] = float(preds.float().mean().item()) if preds.numel() > 0 else 0.0
    return metrics


def compute_per_prefix_metrics(logits: torch.Tensor, labels: torch.Tensor, prefix_indices: torch.Tensor, segments: int) -> list[dict[str, float | int]]:
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).to(labels.dtype)
    rows = []
    for prefix_index in range(int(segments)):
        mask = prefix_indices == prefix_index
        count = int(mask.sum().item())
        if count == 0:
            rows.append(
                {
                    "prefix_index": prefix_index,
                    "progress_end": float(prefix_index + 1) / float(segments),
                    "count": 0,
                    "loss": 0.0,
                    "accuracy": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "positive_rate": 0.0,
                }
            )
            continue
        selected_logits = logits[mask]
        selected_labels = labels[mask]
        selected_preds = preds[mask]
        metrics = compute_binary_metrics_from_predictions(selected_preds, selected_labels)
        loss = float(nn.functional.binary_cross_entropy_with_logits(selected_logits, selected_labels).item())
        rows.append(
            {
                "prefix_index": prefix_index,
                "progress_end": float(prefix_index + 1) / float(segments),
                "count": count,
                "loss": loss,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "positive_rate": float(selected_preds.float().mean().item()),
            }
        )
    return rows


def plot_per_prefix_metric_curves(
    series_map: dict[str, list[dict[str, float | int]]],
    output_path: Path,
    title: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not series_map:
        raise ValueError("series_map cannot be empty.")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    if title is not None:
        fig.suptitle(title)

    series_items = list(series_map.items())
    for metric_name, ax in zip(["loss", "accuracy"], axes):
        for label, rows in series_items:
            x = [float(row["progress_end"]) for row in rows]
            y = [float(row[metric_name]) for row in rows]
            ax.plot(x, y, marker="o", linewidth=2.0, label=label)
        ax.set_xlabel("progress_end")
        ax.set_ylabel(metric_name)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        ax.set_title(f"Prefix {metric_name.capitalize()}")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_step_metric_curves(
    step_history: list[dict[str, float | int]],
    output_path: Path,
    title: str | None = None,
    smooth_window: int = 1,
    include_raw: bool = False,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not step_history:
        raise ValueError("step_history cannot be empty.")

    window = max(1, int(smooth_window))

    def _moving_average(values: list[float], w: int) -> list[float]:
        if w <= 1:
            return list(values)
        running_sum = 0.0
        out: list[float] = []
        for idx, value in enumerate(values):
            running_sum += value
            if idx >= w:
                running_sum -= values[idx - w]
            denom = min(idx + 1, w)
            out.append(running_sum / float(denom))
        return out

    x = [int(row["global_step"]) for row in step_history]
    raw_loss = [float(row["loss"]) for row in step_history]
    raw_acc = [float(row["accuracy"]) for row in step_history]
    loss = _moving_average(raw_loss, window)
    acc = _moving_average(raw_acc, window)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    if title is not None:
        fig.suptitle(title)

    ax = axes[0]
    if include_raw and window > 1:
        ax.plot(x, raw_loss, linewidth=1.0, alpha=0.25, label="raw")
    ax.plot(x, loss, linewidth=1.8, label="smoothed" if window > 1 else "loss")
    ax.set_xlabel("global_step")
    ax.set_ylabel("loss")
    ax.set_title("Step Loss")
    ax.grid(alpha=0.25)
    if include_raw and window > 1:
        ax.legend(frameon=False)

    ax = axes[1]
    if include_raw and window > 1:
        ax.plot(x, raw_acc, linewidth=1.0, alpha=0.25, label="raw")
    ax.plot(x, acc, linewidth=1.8, label="smoothed" if window > 1 else "accuracy")
    ax.set_xlabel("global_step")
    ax.set_ylabel("accuracy")
    ax.set_title("Step Accuracy")
    ax.grid(alpha=0.25)
    if include_raw and window > 1:
        ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def infer_input_dim(run_dir: Path, samples: list[PrefixIndexRecord], segments: int) -> int:
    if not samples:
        raise ValueError("No prefix samples found.")
    prefix_states = prefix_mean_pooled_states(load_tensor(Path(samples[0].hidden_state_path)), segments=segments)
    return int(prefix_states.size(1))


def infer_segment_input_dim(run_dir: Path, samples: list[PrefixIndexRecord], segments: int) -> int:
    if not samples:
        raise ValueError("No segment samples found.")
    segment_states = segment_mean_pooled_states(load_tensor(Path(samples[0].hidden_state_path)), segments=segments)
    return int(segment_states.size(1))


def summarize_split_records(split_ids: dict[str, set[str]], samples: list[PrefixIndexRecord]) -> dict[str, int]:
    return {split_name: len(subset_index_records(samples, question_ids)) for split_name, question_ids in split_ids.items()}


def load_split_question_ids(path: Path) -> dict[str, set[str]]:
    raw = load_json(path)
    return {key: set(value) for key, value in raw.items()}


def save_split_question_ids(path: Path, split_ids: dict[str, set[str]]) -> None:
    save_json(path, {key: sorted(value) for key, value in split_ids.items()})


def format_epoch_log(epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]) -> str:
    return (
        f"epoch={epoch} "
        f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
        f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
    )


def format_per_prefix_accuracy_lines(
    per_prefix: list[dict[str, float | int]],
    label: str,
    values_per_line: int = 5,
) -> list[str]:
    parts = [
        f"{float(row['progress_end']):.2f}={float(row['accuracy']):.4f}"
        f"(n={int(row['count'])})"
        for row in per_prefix
    ]
    lines = []
    for start in range(0, len(parts), values_per_line):
        chunk = " ".join(parts[start : start + values_per_line])
        prefix = label if start == 0 else " " * len(label)
        lines.append(f"{prefix} {chunk}")
    return lines


def build_experiment_config(
    *,
    run_dir: Path,
    answer_metrics_path: Path,
    output_dir: Path,
    segments: int,
    hidden_dims: list[int],
    dropout: float,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: str,
    input_dim: int,
) -> dict:
    return {
        "run_dir": str(run_dir),
        "answer_metrics_path": str(answer_metrics_path),
        "output_dir": str(output_dir),
        "segments": segments,
        "hidden_dims": hidden_dims,
        "dropout": dropout,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "device": device,
        "input_dim": input_dim,
    }
