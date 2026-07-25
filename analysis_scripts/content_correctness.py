from __future__ import annotations

import re


QUESTION_DATA_NOTES = {
    "question_00001": "原始 `reference_answer` 只保留了 `\\frac{\\pi}{2}`，所以 `(3,\\frac{\\pi}{2})` 被官方统一判错；本报告改用“内容正确性”口径修正。",
    "question_00003": "这题存在明显的格式型误判：`2516` 在数学内容上等于 `2516_8`，但官方抽取要求必须保留 `_8`。",
    "question_00005": "这题官方只接受 `12`，而 `12th` / `12th grade` 也都表达了同一个年级；本报告按内容等价修正。",
}


def _normalize_basic(text: str) -> str:
    text = str(text).strip().lower()
    for old, new in [
        ("\\left", ""),
        ("\\right", ""),
        (" ", ""),
        ("\n", ""),
        ("\t", ""),
    ]:
        text = text.replace(old, new)
    return text


def _normalize_base_eight(text: str) -> str:
    text = _normalize_basic(text)
    for token in ["_{8}", "_8", "(base8)", "base8", "octal"]:
        text = text.replace(token, "")
    text = text.replace("{", "").replace("}", "")
    return text


def _normalize_grade(text: str) -> str:
    text = _normalize_basic(text)
    text = text.replace("grade", "")
    match = re.search(r"\d+", text)
    return match.group(0) if match else text


def _is_polar_tuple_three_pi_over_two(text: str) -> bool:
    text = _normalize_basic(text)
    acceptable = {
        "(3,\\frac{\\pi}{2})",
        "(3,\\pi/2)",
        "(3,pi/2)",
        "(3,π/2)",
    }
    return text in acceptable


def infer_content_correct(
    qid: str,
    predicted_answer: str,
    reference_answer: str,
    official_correct: bool,
) -> bool:
    if bool(official_correct):
        return True

    predicted = str(predicted_answer)
    reference = str(reference_answer)

    if qid == "question_00001":
        return _is_polar_tuple_three_pi_over_two(predicted)

    if qid == "question_00003":
        return _normalize_base_eight(predicted) == _normalize_base_eight(reference) == "2516"

    if qid == "question_00005":
        return _normalize_grade(predicted) == _normalize_grade(reference) == "12"

    return False


def content_status_bucket(content_correct: bool, official_correct: bool) -> str:
    if content_correct and official_correct:
        return "content_correct_official_correct"
    if content_correct and not official_correct:
        return "content_correct_official_wrong"
    return "content_wrong"

