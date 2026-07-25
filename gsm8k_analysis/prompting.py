"""Prompt construction and answer normalization for GSM8K/MATH trajectory analysis."""

from __future__ import annotations

from typing import Sequence

from utils import extract_boxed_answer, extract_hash_answer, process_gsm8k_answer, process_math_answer


TRAJECTORY_PROMPT_SUFFIX = (
    "Solve the problem step by step.\n"
    "Separate each reasoning step with exactly two newlines (\\n\\n).\n"
    "The final line must be exactly in the format: Therefore, the answer is \\boxed{final_answer}."
)


def build_messages(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": f"{question.strip()}\n\n{TRAJECTORY_PROMPT_SUFFIX}",
        }
    ]


def format_chat_prompts(
    tokenizer,
    prompts: Sequence[list[dict[str, str]]],
) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]


def normalize_prediction(response_text: str, dataset_type: str) -> str:
    boxed_answer = extract_boxed_answer(response_text)
    if dataset_type == "math":
        if boxed_answer is not None:
            return process_math_answer(boxed_answer)
        return process_math_answer(response_text)
    if boxed_answer is not None:
        return process_gsm8k_answer(boxed_answer)
    return process_gsm8k_answer(response_text)


def normalize_reference(reference_text: str, dataset_type: str, solution_text: str | None = None) -> str:
    if dataset_type == "math":
        source_text = solution_text if solution_text and extract_boxed_answer(solution_text) is not None else reference_text
        boxed_answer = extract_boxed_answer(source_text)
        if boxed_answer is not None:
            return process_math_answer(boxed_answer)
        return process_math_answer(source_text)
    return process_gsm8k_answer(extract_hash_answer(reference_text) or "")
