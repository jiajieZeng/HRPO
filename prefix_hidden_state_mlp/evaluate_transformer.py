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
    compute_binary_metrics,
    compute_per_prefix_metrics,
    format_per_prefix_accuracy_lines,
    load_json,
    load_torch_object,
    load_split_question_ids,
    read_csv,
    plot_per_prefix_metric_curves,
    save_json,
)
from prefix_hidden_state_mlp.sequence_transformer import (
    PrefixSequenceDataset,
    PrefixSequenceTransformerClassifier,
    build_answer_records,
    collate_prefix_sequence_batch,
    subset_answer_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained prefix-sequence transformer and report overall and per-prefix metrics.",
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
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size measured in answers before expanding to prefixes.")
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
    all_prefix_indices = []

    with torch.no_grad():
        for batch in dataloader:
            hidden_state = batch["hidden_state"].to(device=device, dtype=torch.float32)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits = model(hidden_state, attention_mask)
            loss = criterion(logits, labels)

            batch_size = int(labels.size(0))
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
            all_prefix_indices.append(torch.tensor(batch["prefix_index"], dtype=torch.long))

    merged_logits = torch.cat(all_logits, dim=0) if all_logits else torch.zeros(0)
    merged_labels = torch.cat(all_labels, dim=0) if all_labels else torch.zeros(0)
    merged_prefix_indices = torch.cat(all_prefix_indices, dim=0) if all_prefix_indices else torch.zeros(0, dtype=torch.long)
    overall = compute_binary_metrics(merged_logits, merged_labels) if total_count > 0 else {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "positive_rate": 0.0,
    }
    overall["loss"] = total_loss / total_count if total_count > 0 else 0.0
    return {
        "overall": overall,
        "per_prefix": compute_per_prefix_metrics(merged_logits, merged_labels, merged_prefix_indices, segments=segments),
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
    all_records = build_answer_records(run_dir=run_dir, answer_rows=answer_rows)
    if args.split == "all":
        eval_records = all_records
    else:
        split_ids = load_split_question_ids(experiment_dir / "split_question_ids.json")
        eval_records = subset_answer_records(all_records, split_ids[args.split])

    dataset = PrefixSequenceDataset(eval_records, segments=segments)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_prefix_sequence_batch,
    )

    device = torch.device(args.device)
    model = PrefixSequenceTransformerClassifier(
        input_dim=int(model_config["input_dim"]),
        model_dim=int(model_config["model_dim"]),
        num_heads=int(model_config["num_heads"]),
        feedforward_dim=int(model_config["feedforward_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        max_positions=int(model_config["max_positions"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    result = run_evaluation(model, dataloader, nn.BCEWithLogitsLoss(), device, segments=segments)
    payload = {
        "experiment_dir": str(experiment_dir),
        "run_dir": str(run_dir),
        "answer_metrics_path": str(answer_metrics_path),
        "split": args.split,
        "answer_count": len(eval_records),
        "prefix_record_count": len(eval_records) * segments,
        "overall": result["overall"],
        "per_prefix": result["per_prefix"],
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
        result["per_prefix"],
        label=f"{args.split}_prefix_acc:",
    ):
        print(line)
    plot_path = experiment_dir / f"prefix_metric_curves_{args.split}.png"
    plot_per_prefix_metric_curves({args.split: result["per_prefix"]}, plot_path, title=f"Prefix Metric Curves ({args.split})")
    print(f"saved={output_path}")
    print(f"prefix_curve={plot_path}")


if __name__ == "__main__":
    main()
