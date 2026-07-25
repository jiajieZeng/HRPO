"""Dataset loading helpers and task adapters for math-word-problem benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from datasets import Dataset, load_dataset


DatasetType = Literal["auto", "gsm8k", "math"]


@dataclass(slots=True)
class DatasetAdapter:
    dataset_type: Literal["gsm8k", "math"]
    question_field: str
    answer_field: str
    solution_field: str | None
    metadata_fields: tuple[str, ...]


def load_analysis_dataset(
    dataset_name: str,
    dataset_config_name: str,
    split: str,
    max_samples: int | None = None,
) -> Dataset:
    dataset_path = Path(dataset_name)
    if dataset_path.exists():
        if dataset_path.is_file():
            suffix = dataset_path.suffix.lower()
            if suffix == ".json":
                dataset = load_dataset("json", data_files={split: str(dataset_path)})[split]
            elif suffix == ".jsonl":
                dataset = load_dataset("json", data_files={split: str(dataset_path)})[split]
            elif suffix == ".csv":
                dataset = load_dataset("csv", data_files={split: str(dataset_path)})[split]
            elif suffix in {".parquet", ".pq"}:
                dataset = load_dataset("parquet", data_files={split: str(dataset_path)})[split]
            else:
                raise ValueError(f"Unsupported local dataset file format: {dataset_path}")
        else:
            train_jsonl = dataset_path / "train.jsonl"
            test_jsonl = dataset_path / "test.jsonl"
            train_json = dataset_path / "train.json"
            test_json = dataset_path / "test.json"

            if train_jsonl.exists() or test_jsonl.exists() or train_json.exists() or test_json.exists():
                data_files: dict[str, str] = {}
                if train_jsonl.exists():
                    data_files["train"] = str(train_jsonl)
                elif train_json.exists():
                    data_files["train"] = str(train_json)

                if test_jsonl.exists():
                    data_files["test"] = str(test_jsonl)
                elif test_json.exists():
                    data_files["test"] = str(test_json)

                if split not in data_files:
                    raise ValueError(
                        f"Requested split '{split}' not found under local dataset directory {dataset_path}. "
                        f"Available splits: {sorted(data_files.keys())}"
                    )
                dataset = load_dataset("json", data_files=data_files)[split]
            else:
                try:
                    dataset = load_dataset(str(dataset_path), dataset_config_name if dataset_config_name else None)[split]
                except ValueError as exc:
                    if dataset_config_name and "BuilderConfig" in str(exc):
                        dataset = load_dataset(str(dataset_path))[split]
                    else:
                        raise
    else:
        try:
            dataset = load_dataset(dataset_name, dataset_config_name)[split]
        except ValueError as exc:
            if dataset_config_name and "BuilderConfig" in str(exc):
                dataset = load_dataset(dataset_name)[split]
            else:
                raise
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    return dataset


def infer_dataset_adapter(
    dataset_name: str,
    dataset_type: DatasetType,
    dataset: Dataset,
) -> DatasetAdapter:
    if dataset_type == "gsm8k":
        return DatasetAdapter(
            dataset_type="gsm8k",
            question_field="question",
            answer_field="answer",
            solution_field=None,
            metadata_fields=(),
        )
    if dataset_type == "math":
        return DatasetAdapter(
            dataset_type="math",
            question_field="problem",
            answer_field="answer",
            solution_field="solution",
            metadata_fields=("subject", "level", "unique_id"),
        )

    columns = set(dataset.column_names)
    dataset_name_lower = dataset_name.lower()
    if {"problem", "solution", "answer"}.issubset(columns) or "hendrycks-math" in dataset_name_lower:
        return DatasetAdapter(
            dataset_type="math",
            question_field="problem",
            answer_field="answer",
            solution_field="solution",
            metadata_fields=("subject", "level", "unique_id"),
        )
    if {"question", "answer"}.issubset(columns):
        return DatasetAdapter(
            dataset_type="gsm8k",
            question_field="question",
            answer_field="answer",
            solution_field=None,
            metadata_fields=(),
        )
    raise ValueError(
        f"Unable to infer dataset type for dataset_name={dataset_name!r} with columns={sorted(columns)}. "
        "Pass --dataset_type explicitly."
    )


def build_batch_examples(
    batch: dict[str, list[Any]],
    adapter: DatasetAdapter,
) -> list[dict[str, Any]]:
    question_values = batch[adapter.question_field]
    answer_values = batch[adapter.answer_field]
    examples: list[dict[str, Any]] = []
    for index, question_text in enumerate(question_values):
        metadata = {field: batch[field][index] for field in adapter.metadata_fields if field in batch}
        solution_text = batch[adapter.solution_field][index] if adapter.solution_field and adapter.solution_field in batch else None
        examples.append(
            {
                "question_text": question_text,
                "reference_text": answer_values[index],
                "solution_text": solution_text,
                "metadata": metadata,
            }
        )
    return examples


def slice_batch(dataset: Dataset, start: int, batch_size: int) -> dict[str, list[Any]]:
    return dataset[start : start + batch_size]
