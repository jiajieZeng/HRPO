"""Export per-question answer text summaries from saved analysis outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export per-question answer text markdown summaries.")
    parser.add_argument("--analysis_dir", type=str, required=True)
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text_if_exists(path_str: str | None) -> str:
    if not path_str:
        return ""
    path = Path(path_str)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _build_question_markdown(question_record: dict) -> str:
    lines: list[str] = []
    lines.append(f"# Q{int(question_record['question_index']):05d}")
    lines.append("")
    lines.append("## Q")
    lines.append("")
    lines.append(question_record["question"].strip())
    lines.append("")
    lines.append(f"Reference normalized answer: `{question_record['reference_answer']}`")
    if question_record.get("reference_text"):
        lines.append("")
        lines.append("Reference raw text:")
        lines.append("")
        lines.append("```text")
        lines.append(str(question_record["reference_text"]).strip())
        lines.append("```")

    for answer_record in sorted(question_record["answers"], key=lambda item: int(item["answer_index"])):
        answer_index = int(answer_record["answer_index"])
        correct = bool(answer_record["correct"])
        text_artifacts = answer_record.get("text_artifacts", {})
        trimmed_response_text = _read_text_if_exists(text_artifacts.get("trimmed_response_text_file"))
        lines.append("")
        lines.append(f"## A{answer_index}")
        lines.append("")
        lines.append(f"- Correct: `{correct}`")
        lines.append(f"- Predicted: `{answer_record['predicted_answer']}`")
        lines.append(f"- Reference: `{answer_record['reference_answer']}`")
        lines.append("")
        lines.append("```text")
        lines.append(trimmed_response_text)
        lines.append("```")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir)
    summary = _load_json(analysis_dir / "summary.json")
    question_outputs: list[dict[str, str]] = []

    for question_record in summary["questions"]:
        question_dir = Path(question_record["question_dir"])
        output_path = question_dir / "answer_text_summary.md"
        output_path.write_text(_build_question_markdown(question_record), encoding="utf-8")
        question_outputs.append(
            {
                "question_index": str(question_record["question_index"]),
                "path": str(output_path),
            }
        )

    manifest_path = analysis_dir / "answer_text_summary_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "analysis_dir": str(analysis_dir),
                "question_count": len(question_outputs),
                "summaries": question_outputs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[done] summaries={len(question_outputs)} manifest={manifest_path}")


if __name__ == "__main__":
    main()
