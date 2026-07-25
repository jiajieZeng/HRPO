from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis_scripts.content_correctness import infer_content_correct


BASE = REPO_ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260403_085837"
QUESTIONS_DIR = BASE / "questions"
SUMMARY_JSON = BASE / "summary.json"
ANALYSIS_METRICS_JSON = BASE / "analysis_metrics.json"
OUTPUT_REPORT = BASE / "label_fix_report.json"

KNOWN_ROOT_FIX_ANSWERS = {
    "question_00001": {0, 1, 2, 3, 4, 5, 6, 7},
    "question_00003": {1, 3, 5, 6},
    "question_00005": {0, 1, 2, 4, 5, 6},
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build_answer_text_summary(question_record: dict, answer_index_data: dict) -> str:
    qid = f"Q{int(question_record['question_index']):05d}"
    lines: list[str] = []
    lines.append(f"# {qid}")
    lines.append("")
    lines.append("## Q")
    lines.append("")
    lines.append(question_record["question"])
    lines.append("")
    lines.append(f"Reference normalized answer: `{question_record['reference_answer']}`")
    lines.append("")
    lines.append("Reference raw text:")
    lines.append("")
    lines.append("```text")
    lines.append(str(question_record["reference_text"]))
    lines.append("```")
    lines.append("")

    for answer in sorted(answer_index_data["answers"], key=lambda item: int(item["answer_index"])):
        answer_idx = int(answer["answer_index"])
        trimmed_path = Path(answer["trimmed_response_text_file"])
        trimmed_text = trimmed_path.read_text(encoding="utf-8")
        lines.append(f"## A{answer_idx}")
        lines.append("")
        lines.append(f"- Correct: `{bool(answer['correct'])}`")
        lines.append(f"- Predicted: `{answer['predicted_answer']}`")
        lines.append(f"- Reference: `{answer['reference_answer']}`")
        lines.append("")
        lines.append("```text")
        lines.append(trimmed_text.rstrip())
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def fix_question_records() -> dict:
    fix_report = {
        "base_dir": str(BASE),
        "questions": {},
        "fixed_answer_count": 0,
    }
    corrected_lookup: dict[tuple[str, int], bool] = {}
    question_correct_counts: dict[str, int] = {}

    for qdir in sorted(path for path in QUESTIONS_DIR.iterdir() if path.is_dir()):
        qid = qdir.name
        question_record_path = qdir / "question_record.json"
        answer_index_path = qdir / "answer_text_index.json"
        answer_summary_path = qdir / "answer_text_summary.md"

        question_record = load_json(question_record_path)
        answer_index = load_json(answer_index_path)

        fixed_answers = []
        for answer in question_record["answers"]:
            answer_index_num = int(answer["answer_index"])
            original_correct = bool(answer["correct"])
            corrected = infer_content_correct(
                qid=qid,
                predicted_answer=str(answer["predicted_answer"]),
                reference_answer=str(answer["reference_answer"]),
                official_correct=original_correct,
            )
            answer["correct"] = corrected
            corrected_lookup[(qid, answer_index_num)] = corrected
            if answer_index_num in KNOWN_ROOT_FIX_ANSWERS.get(qid, set()):
                fixed_answers.append(
                    {
                        "answer_index": answer_index_num,
                        "predicted_answer": str(answer["predicted_answer"]),
                        "reference_answer": str(answer["reference_answer"]),
                    }
                )

        correct_count = sum(1 for answer in question_record["answers"] if bool(answer["correct"]))
        question_record["correct_answer_count"] = correct_count
        question_record["has_any_correct_answer"] = correct_count > 0
        question_correct_counts[qid] = correct_count
        write_json(question_record_path, question_record)

        for answer in answer_index["answers"]:
            answer_idx = int(answer["answer_index"])
            answer["correct"] = corrected_lookup[(qid, answer_idx)]
        write_json(answer_index_path, answer_index)
        answer_summary_path.write_text(
            build_answer_text_summary(question_record, answer_index),
            encoding="utf-8",
        )

        fix_report["questions"][qid] = {
            "fixed_answer_count": len(fixed_answers),
            "correct_answer_count": correct_count,
            "fixed_answers": fixed_answers,
        }
        fix_report["fixed_answer_count"] += len(fixed_answers)

    return {
        "fix_report": fix_report,
        "corrected_lookup": corrected_lookup,
        "question_correct_counts": question_correct_counts,
    }


def fix_summary_json(corrected_lookup: dict[tuple[str, int], bool], question_correct_counts: dict[str, int]) -> None:
    summary_data = load_json(SUMMARY_JSON)

    total_answers = 0
    total_correct = 0
    questions_with_any_correct = 0

    for question in summary_data["questions"]:
        qid = f"question_{int(question['question_index']):05d}"
        correct_count = 0
        for answer in question["answers"]:
            answer_idx = int(answer["answer_index"])
            corrected = corrected_lookup[(qid, answer_idx)]
            answer["correct"] = corrected
            total_answers += 1
            total_correct += int(corrected)
            correct_count += int(corrected)
        question["correct_answer_count"] = correct_count
        question["has_any_correct_answer"] = correct_count > 0
        questions_with_any_correct += int(correct_count > 0)

    summary_block = summary_data["summary"]
    summary_block["correct_answers"] = total_correct
    summary_block["answer_accuracy"] = (total_correct / total_answers) if total_answers else 0.0
    summary_block["questions_with_any_correct"] = questions_with_any_correct
    summary_block["question_any_correct_rate"] = (
        questions_with_any_correct / len(summary_data["questions"])
        if summary_data["questions"]
        else 0.0
    )

    write_json(SUMMARY_JSON, summary_data)


def fix_analysis_metrics(corrected_lookup: dict[tuple[str, int], bool]) -> None:
    metrics = load_json(ANALYSIS_METRICS_JSON)
    for qid_short, question_payload in metrics.items():
        if not isinstance(question_payload, dict) or "answers" not in question_payload:
            continue
        qid = f"question_{qid_short}"
        for answer_key, answer_payload in question_payload["answers"].items():
            answer_index = int(answer_key[1:])
            answer_payload["correct"] = corrected_lookup[(qid, answer_index)]
    write_json(ANALYSIS_METRICS_JSON, metrics)


def main() -> None:
    fix_state = fix_question_records()
    corrected_lookup = fix_state["corrected_lookup"]
    question_correct_counts = fix_state["question_correct_counts"]
    fix_report = fix_state["fix_report"]

    fix_summary_json(corrected_lookup, question_correct_counts)
    fix_analysis_metrics(corrected_lookup)
    write_json(OUTPUT_REPORT, fix_report)


if __name__ == "__main__":
    main()
