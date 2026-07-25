"""Export a compact MATH dataset manifest from a completed rollout run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=500)
    return parser.parse_args()


def build_manifest_row(record: dict) -> dict:
    metadata = record.get("metadata") or {}
    question = str(record.get("question", "")).strip()
    reference_answer = str(record.get("reference_answer") or record.get("reference_text") or "").strip()
    solution = str(record.get("solution_text") or "").strip()
    if not question:
        raise ValueError(f"Missing question text for question_index={record.get('question_index')}")
    if not reference_answer:
        raise ValueError(f"Missing reference answer for question_index={record.get('question_index')}")

    return {
        "problem": question,
        "answer": reference_answer,
        "solution": solution,
        "subject": metadata.get("subject"),
        "level": metadata.get("level"),
        "unique_id": metadata.get("unique_id"),
        "original_question_index": int(record["question_index"]),
        "original_dataset_index": int(record["dataset_index"]),
    }


def main() -> None:
    args = parse_args()
    record_paths = sorted((args.run_dir / "questions").glob("question_*/question_record.json"))
    if len(record_paths) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} question records, found {len(record_paths)}")

    rows = [build_manifest_row(json.loads(path.read_text(encoding="utf-8"))) for path in record_paths]
    question_indices = [row["original_question_index"] for row in rows]
    expected_indices = list(range(args.expected_count))
    if question_indices != expected_indices:
        raise ValueError("Question records are not a contiguous, ordered question_index sequence")

    unique_ids = [row["unique_id"] for row in rows if row["unique_id"]]
    if len(unique_ids) != len(set(unique_ids)):
        raise ValueError("Duplicate non-empty unique_id values found")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"output_file": str(args.output_file), "question_count": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

