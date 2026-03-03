import argparse
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/root/autodl-tmp/datasets/gsm8k",
        help="Directory to save GSM8K files.",
    )
    parser.add_argument("--repo_id", type=str, default="openai/gsm8k")
    parser.add_argument("--config", type=str, default="main")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.repo_id, args.config)
    dataset["train"].to_json(str(out_dir / "train.jsonl"))
    dataset["test"].to_json(str(out_dir / "test.jsonl"))

    # Optional: keep a HuggingFace native copy for load_from_disk.
    dataset.save_to_disk(str(out_dir / "hf_disk"))

    print(f"Saved train/test to: {out_dir}")
    print(f"Train: {len(dataset['train'])}, Test: {len(dataset['test'])}")


if __name__ == "__main__":
    main()
