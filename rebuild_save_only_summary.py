#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _answer_dir(question_dir: Path, answer_index: int) -> Path:
    return question_dir / "answers" / f"answer_{answer_index:02d}"


def _load_complete_question(question_dir: Path, answers_per_question: int) -> dict[str, Any] | None:
    question_record_path = question_dir / "question_record.json"
    if not question_record_path.exists():
        return None

    answer_records: list[dict[str, Any]] = []
    for answer_index in range(answers_per_question):
        answer_record_path = _answer_dir(question_dir, answer_index) / "answer_record.json"
        if not answer_record_path.exists():
            return None
        answer_records.append(_read_json(answer_record_path))

    question_record = _read_json(question_record_path)
    question_record["answers"] = sorted(answer_records, key=lambda item: int(item["answer_index"]))
    question_record["correct_answer_count"] = int(sum(1 for answer in question_record["answers"] if answer.get("correct")))
    question_record["has_any_correct_answer"] = question_record["correct_answer_count"] > 0
    question_record.setdefault("aggregate_token_metrics", {})
    question_record.setdefault("aggregate_hidden_state_metrics", {})
    question_record.setdefault("question_artifacts", {})

    prompt_hidden_state_file = str((question_dir / "prompt_hidden_states.pt").resolve())
    question_record["question_artifacts"]["prompt_hidden_state_file"] = prompt_hidden_state_file
    _write_json(question_record_path, question_record)
    return question_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild summary.json for compact save-only rollout outputs.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--answers_per_question", type=int, default=8)
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--dataset_type", type=str, default="math")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--dataset_config_name", type=str, default="")
    parser.add_argument("--dataset_split", type=str, default="test")
    parser.add_argument("--question_sample_seed", type=int, default=20260406)
    parser.add_argument("--mean_pool_size", type=int, default=16)
    parser.add_argument("--stride_k", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    questions_dir = output_dir / "questions"
    if not questions_dir.exists():
        raise FileNotFoundError(f"Missing questions dir: {questions_dir}")

    question_results: list[dict[str, Any]] = []
    for question_dir in sorted(path for path in questions_dir.glob("question_*") if path.is_dir()):
        question_record = _load_complete_question(question_dir, args.answers_per_question)
        if question_record is not None:
            question_results.append(question_record)

    total_answer_count = sum(len(question_record["answers"]) for question_record in question_results)
    total_correct_answers = sum(
        int(answer["correct"])
        for question_record in question_results
        for answer in question_record["answers"]
    )
    questions_with_any_correct = sum(int(question_record["has_any_correct_answer"]) for question_record in question_results)

    summary = {
        "model_name_or_path": args.model_name_or_path,
        "dataset_type": args.dataset_type,
        "dataset_name": args.dataset_name,
        "dataset_config_name": args.dataset_config_name,
        "dataset_split": args.dataset_split,
        "sampled_question_count": len(question_results),
        "answers_per_question": args.answers_per_question,
        "total_answers": total_answer_count,
        "correct_answers": total_correct_answers,
        "answer_accuracy": (total_correct_answers / total_answer_count) if total_answer_count else 0.0,
        "questions_with_any_correct": questions_with_any_correct,
        "question_any_correct_rate": (questions_with_any_correct / len(question_results)) if question_results else 0.0,
        "question_sample_seed": args.question_sample_seed,
        "sampled_dataset_indices": [int(question_record["dataset_index"]) for question_record in question_results],
        "output_dir": str(output_dir),
        "generation": question_results[0]["answers"][0]["generation"] if question_results and question_results[0]["answers"] else {},
        "save_only": True,
        "trajectory_variants": [],
        "trajectory_processing": {
            "mean_pool_size": args.mean_pool_size,
            "stride_k": args.stride_k,
        },
        "aggregate_token_metrics": {},
        "aggregate_hidden_state_metrics": {},
    }
    summary_path = output_dir / "summary.json"
    _write_json(summary_path, {"summary": summary, "questions": question_results})
    print(f"[done] summary={summary_path}")
    print(f"[done] sampled_question_count={len(question_results)}")
    print(f"[done] answer_accuracy={summary['answer_accuracy']:.4f}")


if __name__ == "__main__":
    main()
