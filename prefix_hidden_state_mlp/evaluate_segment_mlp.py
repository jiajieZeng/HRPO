from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prefix_hidden_state_mlp.common import (
    DEFAULT_ANSWER_METRICS_PATH,
    DEFAULT_RUN_DIR,
    PrefixMLPClassifier,
    SegmentHiddenStateDataset,
    build_prefix_index_records,
    collate_batch,
    compute_binary_metrics,
    compute_per_prefix_metrics,
    format_per_prefix_accuracy_lines,
    load_json,
    load_torch_object,
    load_split_question_ids,
    plot_per_prefix_metric_curves,
    read_csv,
    save_json,
    subset_index_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained non-cumulative segment-MLP and report overall and per-segment metrics.",
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--answer-metrics-path", type=Path, default=DEFAULT_ANSWER_METRICS_PATH)
    parser.add_argument("--experiment-dir", type=Path, required=True, help="Directory containing best_model.pt and model_config.json")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test", "all"],
        help="Which question split to evaluate.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def run_evaluation(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    segments: int,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_logits = []
    all_labels = []
    all_segment_indices = []
    with torch.no_grad():
        for batch in dataloader:
            hidden_state = batch["hidden_state"].to(device)
            labels = batch["label"].to(device)
            logits = model(hidden_state)
            loss = criterion(logits, labels)
            batch_size = int(labels.size(0))
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
            all_segment_indices.append(torch.tensor(batch["prefix_index"], dtype=torch.long))

    merged_logits = torch.cat(all_logits, dim=0) if all_logits else torch.zeros(0)
    merged_labels = torch.cat(all_labels, dim=0) if all_labels else torch.zeros(0)
    merged_segment_indices = torch.cat(all_segment_indices, dim=0) if all_segment_indices else torch.zeros(0, dtype=torch.long)
    overall = compute_binary_metrics(merged_logits, merged_labels) if total_count > 0 else {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "positive_rate": 0.0,
    }
    overall["loss"] = total_loss / total_count if total_count > 0 else 0.0
    return {
        "overall": overall,
        "per_segment": compute_per_prefix_metrics(merged_logits, merged_labels, merged_segment_indices, segments=segments),
    }


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    answer_metrics_path = args.answer_metrics_path.resolve()
    experiment_dir = args.experiment_dir.resolve()

    model_config = load_json(experiment_dir / "model_config.json")
    checkpoint = load_torch_object(experiment_dir / "best_model.pt")
    segments = int(model_config["segments"])

    answer_rows = read_csv(answer_metrics_path)
    all_records = build_prefix_index_records(run_dir=run_dir, answer_rows=answer_rows, segments=segments)
    if args.split == "all":
        eval_records = all_records
    else:
        split_ids = load_split_question_ids(experiment_dir / "split_question_ids.json")
        eval_records = subset_index_records(all_records, split_ids[args.split])

    dataset = SegmentHiddenStateDataset(eval_records, segments=segments)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )

    device = torch.device(args.device)
    model = PrefixMLPClassifier(
        input_dim=int(model_config["input_dim"]),
        hidden_dims=list(model_config["hidden_dims"]),
        dropout=float(model_config["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    result = run_evaluation(model, dataloader, nn.BCEWithLogitsLoss(), device, segments=segments)
    payload = {
        "experiment_dir": str(experiment_dir),
        "run_dir": str(run_dir),
        "answer_metrics_path": str(answer_metrics_path),
        "split": args.split,
        "record_count": len(eval_records),
        "overall": result["overall"],
        "per_segment": result["per_segment"],
    }
    output_path = experiment_dir / f"eval_{args.split}.json"
    save_json(output_path, payload)

    print(
        f"split={args.split} "
        f"loss={result['overall']['loss']:.4f} "
        f"acc={result['overall']['accuracy']:.4f} "
        f"precision={result['overall']['precision']:.4f} "
        f"recall={result['overall']['recall']:.4f}"
    )
    for line in format_per_prefix_accuracy_lines(
        result["per_segment"],
        label=f"{args.split}_segment_acc:",
    ):
        print(line)
    plot_path = experiment_dir / f"segment_metric_curves_{args.split}.png"
    plot_per_prefix_metric_curves({args.split: result["per_segment"]}, plot_path, title=f"Segment Metric Curves ({args.split})")
    print(f"saved={output_path}")
    print(f"segment_curve={plot_path}")


if __name__ == "__main__":
    main()
