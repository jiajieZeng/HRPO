#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _answer_dir(question_dir: Path, answer_index: int) -> Path:
    return question_dir / "answers" / f"answer_{answer_index:02d}"


def _is_complete_answer(answer_dir: Path) -> bool:
    required = (
        answer_dir / "answer_record.json",
        answer_dir / "response_hidden_states.pt",
        answer_dir / "raw_response.txt",
        answer_dir / "trimmed_response.txt",
        answer_dir / "raw_state_mapping.json",
    )
    return all(path.exists() for path in required)


def _is_complete_question(question_dir: Path, answers_per_question: int) -> bool:
    question_record_path = question_dir / "question_record.json"
    if not question_record_path.exists():
        return False
    return all(_is_complete_answer(_answer_dir(question_dir, answer_index)) for answer_index in range(answers_per_question))


def _find_prompt_source(question_dir: Path, answers_per_question: int) -> Path | None:
    question_level = question_dir / "prompt_hidden_states.pt"
    if question_level.exists():
        return question_level
    for answer_index in range(answers_per_question):
        candidate = _answer_dir(question_dir, answer_index) / "prompt_hidden_states.pt"
        if candidate.exists():
            return candidate
    return None


def _migrate_complete_question(question_dir: Path, answers_per_question: int) -> dict[str, int]:
    stats = {
        "deleted_full_hidden_state_files": 0,
        "deleted_prompt_hidden_state_files": 0,
        "bytes_freed": 0,
    }

    prompt_source = _find_prompt_source(question_dir, answers_per_question)
    if prompt_source is None:
        raise FileNotFoundError(f"Missing prompt hidden state source under {question_dir}")

    question_prompt_path = question_dir / "prompt_hidden_states.pt"
    if prompt_source != question_prompt_path:
        question_prompt_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(prompt_source), str(question_prompt_path))

    question_record_path = question_dir / "question_record.json"
    question_record = _read_json(question_record_path)
    question_record.setdefault("question_artifacts", {})
    question_record["question_artifacts"]["prompt_hidden_state_file"] = str(question_prompt_path.resolve())

    answer_record_by_index: dict[int, dict[str, Any]] = {}
    for answer_index in range(answers_per_question):
        answer_dir = _answer_dir(question_dir, answer_index)
        answer_record_path = answer_dir / "answer_record.json"
        answer_record = _read_json(answer_record_path)
        answer_record_by_index[answer_index] = answer_record

        hidden_state_artifacts = answer_record.setdefault("hidden_state_artifacts", {})
        hidden_state_artifacts["full_hidden_state_file"] = None
        hidden_state_artifacts["prompt_hidden_state_file"] = str(question_prompt_path.resolve())
        hidden_state_artifacts["response_hidden_state_file"] = str((answer_dir / "response_hidden_states.pt").resolve())
        hidden_state_artifacts["raw_state_mapping_file"] = str((answer_dir / "raw_state_mapping.json").resolve())
        hidden_state_artifacts.setdefault("trajectory_projection_files", {})
        hidden_state_artifacts.setdefault("trajectory_projection_summaries", {})
        _write_json(answer_record_path, answer_record)

        full_hidden_path = answer_dir / "full_hidden_states.pt"
        if full_hidden_path.exists():
            stats["bytes_freed"] += full_hidden_path.stat().st_size
            full_hidden_path.unlink()
            stats["deleted_full_hidden_state_files"] += 1

        prompt_hidden_path = answer_dir / "prompt_hidden_states.pt"
        if prompt_hidden_path.exists():
            stats["bytes_freed"] += prompt_hidden_path.stat().st_size
            prompt_hidden_path.unlink()
            stats["deleted_prompt_hidden_state_files"] += 1

    if isinstance(question_record.get("answers"), list):
        rewritten_answers: list[dict[str, Any]] = []
        for answer in sorted(question_record["answers"], key=lambda item: int(item["answer_index"])):
            answer_index = int(answer["answer_index"])
            if answer_index in answer_record_by_index:
                rewritten_answers.append(answer_record_by_index[answer_index])
        question_record["answers"] = rewritten_answers
    _write_json(question_record_path, question_record)
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate old rollout outputs to the compact save-only layout.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--answers_per_question", type=int, default=8)
    parser.add_argument("--keep_incomplete_questions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    questions_dir = output_dir / "questions"
    if not questions_dir.exists():
        raise FileNotFoundError(f"Missing questions dir: {questions_dir}")

    totals = {
        "complete_questions_migrated": 0,
        "incomplete_questions_removed": 0,
        "deleted_full_hidden_state_files": 0,
        "deleted_prompt_hidden_state_files": 0,
        "bytes_freed": 0,
    }

    for question_dir in sorted(path for path in questions_dir.glob("question_*") if path.is_dir()):
        if _is_complete_question(question_dir, args.answers_per_question):
            stats = _migrate_complete_question(question_dir, args.answers_per_question)
            totals["complete_questions_migrated"] += 1
            for key, value in stats.items():
                totals[key] += value
            continue

        if args.keep_incomplete_questions:
            continue
        shutil.rmtree(question_dir)
        totals["incomplete_questions_removed"] += 1

    print(json.dumps(totals, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
