from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prefix_hidden_state_mlp.common import (
    DEFAULT_ANSWER_METRICS_PATH,
    DEFAULT_RUN_DIR,
    PrefixHiddenStateDataset,
    PrefixMLPClassifier,
    build_experiment_config,
    build_prefix_index_records,
    collate_batch,
    compute_binary_metrics,
    compute_per_prefix_metrics,
    ensure_dir,
    format_per_prefix_accuracy_lines,
    format_epoch_log,
    infer_input_dim,
    plot_per_prefix_metric_curves,
    plot_step_metric_curves,
    read_csv,
    save_json,
    save_split_question_ids,
    select_question_subset,
    split_question_ids,
    subset_index_records,
    summarize_split_records,
)

DEFAULT_PROJECT_OUTPUT_DIR = PROJECT_DIR / "outputs" / DEFAULT_RUN_DIR.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an MLP on cumulative prefix mean-pooled hidden states to predict rollout correctness.",
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--answer-metrics-path", type=Path, default=DEFAULT_ANSWER_METRICS_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--segments", type=int, default=20)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[1024, 256])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-questions", type=int, default=None, help="Optional cap on the number of questions used for this run.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--step-log-every", type=int, default=1, help="Record one training step every N optimizer steps.")
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable tqdm progress bars for train/val/test dataloaders.",
    )
    return parser.parse_args()


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    segments: int,
    epoch: int,
    split_name: str,
    show_progress: bool,
    global_step_start: int,
    step_log_every: int,
    record_step_history: bool,
) -> dict:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_count = 0
    all_logits = []
    all_labels = []
    all_prefix_indices = []
    step_history = []
    global_step = int(global_step_start)

    iterator = dataloader
    progress = None
    if show_progress and tqdm is not None:
        progress = tqdm(dataloader, desc=f"{split_name} epoch {epoch}", leave=False)
        iterator = progress

    for batch in iterator:
        hidden_state = batch["hidden_state"].to(device)
        labels = batch["label"].to(device)
        logits = model(hidden_state)
        loss = criterion(logits, labels)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            global_step += 1
        batch_size = int(labels.size(0))
        total_loss += float(loss.item()) * batch_size
        total_count += batch_size
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())
        all_prefix_indices.append(torch.tensor(batch["prefix_index"], dtype=torch.long))

        probs = torch.sigmoid(logits.detach())
        preds = (probs >= 0.5).to(labels.dtype)
        batch_acc = float((preds == labels).float().mean().item())
        if is_train and record_step_history and global_step % int(step_log_every) == 0:
            step_history.append(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "split": split_name,
                    "loss": float(loss.item()),
                    "accuracy": batch_acc,
                    "batch_size": batch_size,
                }
            )

        if progress is not None:
            running_loss = total_loss / max(total_count, 1)
            progress.set_postfix(loss=f"{running_loss:.4f}", acc=f"{batch_acc:.4f}")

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
        "step_history": step_history,
        "next_global_step": global_step,
    }


def plot_training_curves(history: list[dict], output_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_overall"]["loss"] for row in history]
    val_loss = [row["val_overall"]["loss"] for row in history]
    train_acc = [row["train_overall"]["accuracy"] for row in history]
    val_acc = [row["val_overall"]["accuracy"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    ax.plot(epochs, train_loss, marker="o", linewidth=2.0, label="train loss")
    ax.plot(epochs, val_loss, marker="o", linewidth=2.0, label="val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Loss Curve")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(epochs, train_acc, marker="o", linewidth=2.0, label="train acc")
    ax.plot(epochs, val_acc, marker="o", linewidth=2.0, label="val acc")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy Curve")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    answer_metrics_path = args.answer_metrics_path.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir is not None else DEFAULT_PROJECT_OUTPUT_DIR
    ensure_dir(output_dir)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    answer_rows = select_question_subset(read_csv(answer_metrics_path), args.max_questions, args.seed)
    question_ids = [row["question_id"] for row in answer_rows]
    split_ids = split_question_ids(question_ids, args.train_fraction, args.val_fraction, args.seed)
    save_split_question_ids(output_dir / "split_question_ids.json", split_ids)

    all_records = build_prefix_index_records(run_dir=run_dir, answer_rows=answer_rows, segments=args.segments)
    train_records = subset_index_records(all_records, split_ids["train"])
    val_records = subset_index_records(all_records, split_ids["val"])
    test_records = subset_index_records(all_records, split_ids["test"])

    train_dataset = PrefixHiddenStateDataset(train_records, segments=args.segments)
    val_dataset = PrefixHiddenStateDataset(val_records, segments=args.segments)
    test_dataset = PrefixHiddenStateDataset(test_records, segments=args.segments)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )

    input_dim = infer_input_dim(run_dir, all_records, segments=args.segments)
    device = torch.device(args.device)
    model = PrefixMLPClassifier(input_dim=input_dim, hidden_dims=args.hidden_dims, dropout=args.dropout).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_val_loss = math.inf
    best_epoch = 0
    best_state_dict = None
    best_val_result = None
    show_progress = not args.no_progress_bar
    global_step = 0
    step_history = []

    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            segments=args.segments,
            epoch=epoch,
            split_name="train",
            show_progress=show_progress,
            global_step_start=global_step,
            step_log_every=args.step_log_every,
            record_step_history=True,
        )
        global_step = int(train_result["next_global_step"])
        step_history.extend(train_result["step_history"])
        val_result = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            segments=args.segments,
            epoch=epoch,
            split_name="val",
            show_progress=show_progress,
            global_step_start=global_step,
            step_log_every=args.step_log_every,
            record_step_history=False,
        )
        history.append(
            {
                "epoch": epoch,
                "train_overall": train_result["overall"],
                "train_per_prefix": train_result["per_prefix"],
                "val_overall": val_result["overall"],
                "val_per_prefix": val_result["per_prefix"],
            }
        )
        print(format_epoch_log(epoch, train_result["overall"], val_result["overall"]))
        for line in format_per_prefix_accuracy_lines(
            val_result["per_prefix"],
            label=f"val_prefix_acc epoch={epoch}:",
        ):
            print(line)
        if val_result["overall"]["loss"] < best_val_loss:
            best_val_loss = float(val_result["overall"]["loss"])
            best_epoch = epoch
            best_state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            best_val_result = val_result

    if best_state_dict is None or best_val_result is None:
        raise RuntimeError("Training did not produce a best checkpoint.")

    model.load_state_dict(best_state_dict)
    model.to(device)
    test_result = run_epoch(
        model,
        test_loader,
        criterion,
        device,
        optimizer=None,
        segments=args.segments,
        epoch=best_epoch,
        split_name="test",
        show_progress=show_progress,
        global_step_start=global_step,
        step_log_every=args.step_log_every,
        record_step_history=False,
    )

    checkpoint_payload = {
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "hidden_dims": args.hidden_dims,
        "dropout": args.dropout,
        "segments": args.segments,
        "best_epoch": best_epoch,
        "best_val_overall": best_val_result["overall"],
        "test_overall": test_result["overall"],
    }
    torch.save(checkpoint_payload, output_dir / "best_model.pt")
    plot_training_curves(history, output_dir / "training_curves.png")
    plot_per_prefix_metric_curves(
        {
            "train": train_result["per_prefix"],
            "val": val_result["per_prefix"],
            "test": test_result["per_prefix"],
        },
        output_dir / "prefix_metric_curves.png",
        title="Prefix Metric Curves",
    )
    save_json(
        output_dir / "step_history.json",
        {
            "step_log_every": args.step_log_every,
            "records": step_history,
        },
    )
    step_curve_path = output_dir / "step_training_curves.png"
    if step_history:
        plot_step_metric_curves(
            step_history,
            step_curve_path,
            title="Step Training Curves",
        )

    save_json(
        output_dir / "model_config.json",
        {
            "model_class": "PrefixMLPClassifier",
            "input_dim": input_dim,
            "hidden_dims": args.hidden_dims,
            "dropout": args.dropout,
            "segments": args.segments,
            "task": "binary correctness prediction from cumulative prefix mean-pooled hidden states",
        },
    )

    summary = build_experiment_config(
        run_dir=run_dir,
        answer_metrics_path=answer_metrics_path,
        output_dir=output_dir,
        segments=args.segments,
        hidden_dims=args.hidden_dims,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=str(device),
        input_dim=input_dim,
    )
    summary["max_questions"] = args.max_questions
    summary.update(
        {
            "split_question_counts": {key: len(value) for key, value in split_ids.items()},
            "split_sample_counts": summarize_split_records(split_ids, all_records),
            "best_epoch": best_epoch,
            "best_val": best_val_result,
            "test": test_result,
            "history": history,
            "progress_bar": show_progress,
            "training_curves_path": str(output_dir / "training_curves.png"),
            "prefix_metric_curves_path": str(output_dir / "prefix_metric_curves.png"),
            "step_log_every": args.step_log_every,
            "step_history_path": str(output_dir / "step_history.json"),
            "step_training_curves_path": str(step_curve_path) if step_history else None,
            "step_points": len(step_history),
        }
    )
    save_json(output_dir / "train_summary.json", summary)


if __name__ == "__main__":
    main()
