from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import requests


HARDCODED_BASE_URL = "https://api.openai.com/v1"
HARDCODED_MODEL = "gpt-4.1-mini"
HARDCODED_API_KEY = ""


SYSTEM_PROMPT = """你是一个数学推理分析助手。你的任务不是判断答案对错，而是给同一道题的多个 rollout 回答打上稳定的文本标签。

你必须输出 JSON，不能输出额外解释。JSON schema:
{
  "question_id": str,
  "question_text": str,
  "labels": [
    {
      "answer_index": int,
      "method_family": str,
      "method_summary_zh": str,
      "style_label": "concise" | "standard" | "detailed",
      "detail_score": int,
      "same_as_answer": int | null,
      "notes_zh": str
    }
  ]
}

要求:
1. method_family 要稳定、简短、可复用，例如 factor_listing / factorization / direct_counting / algebraic_equation。
2. style_label 只看表达展开程度，不看答案对错。detail_score 范围 1-5。
3. 如果某条回答和另一条回答本质同方法，只是细节多少不同，same_as_answer 填对应 answer_index；否则填 null。
4. notes_zh 必须用中文，说明你为什么这样分。
5. 不要发明题外信息。"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optional LLM labeling for rollout method/style families.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--base-url", default=HARDCODED_BASE_URL)
    parser.add_argument("--api-key", default=HARDCODED_API_KEY or os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--model", default=HARDCODED_MODEL)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--question-indexes", nargs="*", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-sleep-seconds", type=float, default=3.0)
    return parser.parse_args()


def load_question_records(run_dir: Path) -> list[dict]:
    paths = sorted((run_dir / "questions").glob("question_*/question_record.json"))
    records = []
    for path in paths:
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def build_user_prompt(question_record: dict) -> str:
    question_id = f"question_{int(question_record['question_index']):05d}"
    parts = [f"question_id: {question_id}", f"question_text: {question_record['question']}", "", "answers:"]
    for answer in question_record["answers"]:
        parts.append(
            "\n".join(
                [
                    f"- answer_index: {int(answer['answer_index'])}",
                    f"  predicted_answer: {answer.get('predicted_answer', '')}",
                    f"  text:",
                    str(answer.get("trimmed_response_text", "")).strip(),
                    "",
                ]
            )
        )
    return "\n".join(parts)


def call_chat_completions(base_url: str, api_key: str, model: str, user_prompt: str) -> str:
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required to call the API.")
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=180,
    )
    response.raise_for_status()
    body = response.json()
    return str(body["choices"][0]["message"]["content"])


def parse_json_payload(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_+-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return json.loads(text)


def load_existing_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Existing output is not a list: {path}")
    return payload


def save_results(path: Path, results: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_file = args.output_file.resolve()
    existing_results = [] if args.overwrite else load_existing_results(output_file)
    existing_ids = {
        str(item.get("question_id", ""))
        for item in existing_results
        if isinstance(item, dict) and item.get("question_id")
    }

    records = load_question_records(args.run_dir.resolve())
    if args.question_indexes:
        wanted = set(int(index) for index in args.question_indexes)
        records = [record for record in records if int(record["question_index"]) in wanted]
    if args.max_questions is not None:
        records = records[: int(args.max_questions)]

    results = list(existing_results)
    pending_records = []
    for record in records:
        question_id = f"question_{int(record['question_index']):05d}"
        if question_id in existing_ids:
            continue
        pending_records.append(record)

    total = len(records)
    done = len(results)
    for local_index, record in enumerate(pending_records, start=1):
        question_id = f"question_{int(record['question_index']):05d}"
        prompt = build_user_prompt(record)
        attempt = 0
        while True:
            attempt += 1
            try:
                content = call_chat_completions(args.base_url, args.api_key, args.model, prompt)
                payload = parse_json_payload(content)
                break
            except Exception as exc:
                if attempt >= args.max_retries:
                    raise RuntimeError(f"Failed to label {question_id} after {attempt} attempts") from exc
                sleep_seconds = args.retry_sleep_seconds * attempt
                print(
                    f"[retry {attempt}/{args.max_retries}] {question_id} failed: {exc}. "
                    f"sleep {sleep_seconds:.1f}s",
                    flush=True,
                )
                time.sleep(sleep_seconds)
        results.append(payload)
        done += 1
        save_results(output_file, results)
        print(f"[{done}/{total}] labeled {question_id}", flush=True)


if __name__ == "__main__":
    main()
