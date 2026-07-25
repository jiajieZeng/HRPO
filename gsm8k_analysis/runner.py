"""Top-level trajectory analysis pipeline for GSM8K/MATH-style datasets."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .analysis import (
    ALL_TRAJECTORY_VARIANTS,
    TRAJECTORY_GROUP_MEAN_POOL_BEFORE,
    TRAJECTORY_VARIANT_QUESTION_SHARED_NEWLINE_POOL_BEFORE_PCA,
    TRAJECTORY_VARIANT_QUESTION_SHARED_POOL_BEFORE_PCA,
    build_question_shared_mean_pool_before_pca_payload,
    build_question_shared_newline_mean_pool_before_pca_payload,
    mean_pool_sequence,
    save_answer_artifacts,
    summarize_response_hidden_state_metrics,
    summarize_token_dynamics,
)
from .config import AnalysisConfig
from .dataset import build_batch_examples, infer_dataset_adapter, load_analysis_dataset, slice_batch
from .modeling import build_generation_config, load_model_and_tokenizer
from .prompting import build_messages, format_chat_prompts, normalize_prediction, normalize_reference


def _prepare_output_dirs(base_dir: Path) -> dict[str, Path]:
    paths = {
        "root": base_dir,
        "questions": base_dir / "questions",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _save_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _save_hidden_state_tensor(path: Path, tensor: torch.Tensor, dtype_name: str) -> str:
    if dtype_name == "float32":
        save_tensor = tensor.detach().cpu().to(torch.float32)
    elif dtype_name == "float16":
        save_tensor = tensor.detach().cpu().to(torch.float16)
    elif dtype_name == "bfloat16":
        save_tensor = tensor.detach().cpu().to(torch.bfloat16)
    else:
        raise ValueError(f"Unsupported hidden-state save dtype: {dtype_name}")
    torch.save(save_tensor, path)
    return str(path)


def _decode_response(tokenizer, token_ids: torch.Tensor) -> str:
    return tokenizer.decode(token_ids, skip_special_tokens=False)


def _trim_at_eos(text: str, eos_token: str | None) -> str:
    if eos_token and eos_token in text:
        return text.split(eos_token)[0]
    return text


def _trim_generated_token_ids(tokenizer, token_ids: torch.Tensor) -> torch.Tensor:
    eos_token_id = tokenizer.eos_token_id
    if token_ids.numel() == 0:
        return token_ids

    if eos_token_id is not None:
        eos_matches = (token_ids == eos_token_id).nonzero(as_tuple=False)
        if eos_matches.numel() > 0:
            first_eos_index = int(eos_matches[0].item())
            return token_ids[:first_eos_index]

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is not None:
        valid_length = int(token_ids.numel())
        while valid_length > 0 and int(token_ids[valid_length - 1].item()) == pad_token_id:
            valid_length -= 1
        return token_ids[:valid_length]

    return token_ids


def _token_strings(tokenizer, token_ids: torch.Tensor) -> list[str]:
    return tokenizer.convert_ids_to_tokens(token_ids.tolist())


def _decoded_token_text_pieces(tokenizer, token_ids: torch.Tensor) -> list[str]:
    return [
        tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for token_id in token_ids.tolist()
    ]


def _model_input_device(model) -> torch.device:
    return next(model.parameters()).device


def _token_logprobs_from_nll(nll_values: list[float]) -> list[float]:
    return [-value for value in nll_values]


def _mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _extract_token_metric_summary(answer_record: dict[str, Any]) -> dict[str, float]:
    token_metrics = answer_record["token_metrics"]
    return {
        "entropy_mean": float(token_metrics["entropy_mean"]),
        "top5_entropy_mean": float(token_metrics["top5_entropy_mean"]),
        "nll_mean": float(token_metrics["nll_mean"]),
        "perplexity": float(token_metrics["perplexity"]),
        "l2_mean": float(token_metrics["l2_mean"]),
        "cosine_mean": float(token_metrics["cosine_mean"]),
        "js_divergence_mean": float(token_metrics["js_divergence_mean"]),
    }


def _aggregate_answer_token_metrics(answer_records: list[dict[str, Any]]) -> dict[str, float]:
    metric_names = (
        "entropy_mean",
        "top5_entropy_mean",
        "nll_mean",
        "perplexity",
        "l2_mean",
        "cosine_mean",
        "js_divergence_mean",
    )
    return {
        metric_name: _mean_or_zero(
            [float(answer_record["token_metrics"][metric_name]) for answer_record in answer_records]
        )
        for metric_name in metric_names
    }


def _aggregate_answer_hidden_state_metrics(answer_records: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    metric_names = ("entropy", "effective_rank", "anisotropy", "intrinsic_dimension")
    aggregated: dict[str, dict[str, float | int]] = {}
    for scope in ("raw", "mean_pool"):
        point_counts = [
            int(answer_record["hidden_state_metrics"][scope]["point_count"])
            for answer_record in answer_records
        ]
        scope_payload: dict[str, float | int] = {
            metric_name: _mean_or_zero(
                [float(answer_record["hidden_state_metrics"][scope][metric_name]) for answer_record in answer_records]
            )
            for metric_name in metric_names
        }
        scope_payload["point_count_mean"] = _mean_or_zero([float(value) for value in point_counts])
        scope_payload["point_count_min"] = min(point_counts) if point_counts else 0
        scope_payload["point_count_max"] = max(point_counts) if point_counts else 0
        if scope == "mean_pool":
            scope_payload["segment_size"] = int(answer_records[0]["hidden_state_metrics"][scope]["segment_size"])
            scope_payload["consecutive_cosine_distance_sum_mean"] = _mean_or_zero(
                [
                    float(answer_record["hidden_state_metrics"][scope]["consecutive_cosine_distance_sum"])
                    for answer_record in answer_records
                ]
            )
            scope_payload["endpoint_mean_cosine_distance_to_other_answers_mean"] = _mean_or_zero(
                [
                    float(answer_record["hidden_state_metrics"][scope]["endpoint_mean_cosine_distance_to_other_answers"])
                    for answer_record in answer_records
                ]
            )
        aggregated[scope] = scope_payload
    return aggregated


def _attach_mean_pool_cross_answer_metrics(
    question_record: dict[str, Any],
    question_shared_entries: list[dict[str, Any]],
    mean_pool_size: int,
) -> None:
    endpoint_by_answer_index: dict[int, torch.Tensor | None] = {}
    for entry in question_shared_entries:
        answer_index = int(entry["answer_index"])
        pooled_hidden_states, _ = mean_pool_sequence(entry["response_hidden_states"], mean_pool_size)
        if pooled_hidden_states.size(0) == 0:
            endpoint_by_answer_index[answer_index] = None
        else:
            endpoint_by_answer_index[answer_index] = pooled_hidden_states[-1].detach().to(torch.float32)

    for answer_record in question_record["answers"]:
        answer_index = int(answer_record["answer_index"])
        endpoint = endpoint_by_answer_index.get(answer_index)
        mean_distance = 0.0
        other_distances: list[float] = []
        if endpoint is not None:
            for other_answer_index, other_endpoint in endpoint_by_answer_index.items():
                if other_answer_index == answer_index or other_endpoint is None:
                    continue
                cosine_similarity = F.cosine_similarity(
                    endpoint.unsqueeze(0),
                    other_endpoint.unsqueeze(0),
                    dim=-1,
                )
                other_distances.append(float((1.0 - cosine_similarity).item()))
        if other_distances:
            mean_distance = _mean_or_zero(other_distances)
        answer_record["hidden_state_metrics"]["mean_pool"][
            "endpoint_mean_cosine_distance_to_other_answers"
        ] = mean_distance


def _build_analysis_metrics_manifest(
    output_dir: Path,
    question_results: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    manifest: dict[str, Any] = {}
    for question_record in question_results:
        question_id = f"{int(question_record['question_index']):05d}"
        answers_payload: dict[str, Any] = {}
        for answer_record in sorted(question_record["answers"], key=lambda item: int(item["answer_index"])):
            answer_label = f"A{int(answer_record['answer_index'])}"
            answers_payload[answer_label] = {
                "correct": bool(answer_record["correct"]),
                "predicted_answer": answer_record["predicted_answer"],
                "reference_answer": answer_record["reference_answer"],
                "response_tokens": int(answer_record["sequence_lengths"]["response_tokens"]),
                "token_metrics": _extract_token_metric_summary(answer_record),
                "hidden_state_metrics": answer_record["hidden_state_metrics"],
            }
        manifest[question_id] = {
            "question_index": int(question_record["question_index"]),
            "dataset_index": int(question_record["dataset_index"]),
            "question": question_record["question"],
            "reference_answer": question_record["reference_answer"],
            "root": str(output_dir),
            "aggregate_token_metrics": question_record["aggregate_token_metrics"],
            "aggregate_hidden_state_metrics": question_record["aggregate_hidden_state_metrics"],
            "question_projection_files": question_record["question_artifacts"]["trajectory_projection_files"],
            "answers": answers_payload,
        }
    manifest["_meta"] = {
        "output_dir": str(output_dir),
        "sampled_question_count": int(summary["sampled_question_count"]),
        "answers_per_question": int(summary["answers_per_question"]),
        "trajectory_variants": list(summary["trajectory_variants"]),
        "trajectory_processing": dict(summary["trajectory_processing"]),
        "aggregate_token_metrics": dict(summary["aggregate_token_metrics"]),
        "aggregate_hidden_state_metrics": dict(summary["aggregate_hidden_state_metrics"]),
    }
    return manifest


def _format_metric_value(value: Any) -> str:
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _display_prediction(value: Any, max_length: int = 48) -> str:
    text = str(value).replace("\\n", " ").replace("\n", " ").strip()
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def _mean_numeric_column(answer_records: list[dict[str, Any]], extractor) -> float:
    values = [float(extractor(answer_record)) for answer_record in answer_records]
    return _mean_or_zero(values)


def _build_markdown_table(
    answer_records: list[dict[str, Any]],
    columns: list[tuple[str, Any]],
    mean_columns: set[str],
) -> list[str]:
    lines: list[str] = []
    lines.append("| " + " | ".join(label for label, _ in columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for answer_record in answer_records:
        row = [_format_metric_value(extractor(answer_record)) for _, extractor in columns]
        lines.append("| " + " | ".join(row) + " |")
    if mean_columns:
        mean_row: list[str] = []
        for index, (label, extractor) in enumerate(columns):
            if index == 0:
                mean_row.append("Mean")
            elif label in mean_columns:
                mean_row.append(_format_metric_value(_mean_numeric_column(answer_records, extractor)))
            else:
                mean_row.append("-")
        lines.append("| " + " | ".join(mean_row) + " |")
    return lines


def _build_rollout_metric_tables_markdown(question_results: list[dict[str, Any]]) -> str:
    overview_columns = [
        ("Answer", lambda answer: f"A{int(answer['answer_index'])}"),
        ("Correct", lambda answer: bool(answer["correct"])),
        ("Pred", lambda answer: _display_prediction(answer["predicted_answer"])),
        ("RespTokens", lambda answer: int(answer["sequence_lengths"]["response_tokens"])),
        ("MeanPoolPts", lambda answer: int(answer["hidden_state_metrics"]["mean_pool"]["point_count"])),
    ]
    token_raw_columns = [
        ("Answer", lambda answer: f"A{int(answer['answer_index'])}"),
        ("L2Mean", lambda answer: float(answer["token_metrics"]["l2_mean"])),
        ("CosineMean", lambda answer: float(answer["token_metrics"]["cosine_mean"])),
        ("JSMean", lambda answer: float(answer["token_metrics"]["js_divergence_mean"])),
        ("RawEntropy", lambda answer: float(answer["hidden_state_metrics"]["raw"]["entropy"])),
        ("RawERank", lambda answer: float(answer["hidden_state_metrics"]["raw"]["effective_rank"])),
        ("RawAnisotropy", lambda answer: float(answer["hidden_state_metrics"]["raw"]["anisotropy"])),
        ("RawID", lambda answer: float(answer["hidden_state_metrics"]["raw"]["intrinsic_dimension"])),
    ]
    mean_pool_columns = [
        ("Answer", lambda answer: f"A{int(answer['answer_index'])}"),
        ("MeanPoolEntropy", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["entropy"])),
        ("MeanPoolERank", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["effective_rank"])),
        ("MeanPoolAnisotropy", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["anisotropy"])),
        ("MeanPoolID", lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["intrinsic_dimension"])),
        (
            "MeanPoolCosDistSum",
            lambda answer: float(answer["hidden_state_metrics"]["mean_pool"]["consecutive_cosine_distance_sum"]),
        ),
        (
            "EndpointMeanCosDist",
            lambda answer: float(
                answer["hidden_state_metrics"]["mean_pool"]["endpoint_mean_cosine_distance_to_other_answers"]
            ),
        ),
    ]

    lines: list[str] = []
    lines.append("# Rollout Metric Tables")
    lines.append("")
    lines.append("每道题分成概览、Token/Raw 指标、MeanPool 指标三张表；每张表末尾带该题的均值行。")
    lines.append("")
    lines.append("## 指标说明")
    lines.append("")
    lines.append("- `Answer`: 第几条 rollout，`A0/A1/...`。")
    lines.append("- `Correct`: 这一条 rollout 的最终答案是否判对。")
    lines.append("- `Pred`: 模型抽取出的最终答案文本，表里会截断显示。")
    lines.append("- `RespTokens`: 这条 rollout 的 response token 数。")
    lines.append("- `MeanPoolPts`: 这条 rollout 在 `mean_pool` 之后的轨迹点数。")
    lines.append("- `L2Mean`: 相邻 token hidden state 的平均 L2 距离。")
    lines.append("- `CosineMean`: 相邻 token hidden state 的平均 cosine distance，也就是 `1 - cosine similarity`。")
    lines.append("- `JSMean`: 相邻 token 预测分布的平均 Jensen-Shannon divergence。")
    lines.append("- `RawEntropy`: 直接用整条 hidden-state 轨迹矩阵计算的谱熵。")
    lines.append("- `RawERank`: 直接用整条 hidden-state 轨迹矩阵计算的 effective rank。")
    lines.append("- `RawAnisotropy`: 直接用整条 hidden-state 轨迹矩阵计算的各向异性。")
    lines.append("- `RawID`: 直接用整条 hidden-state 轨迹矩阵估计的 intrinsic dimension。")
    lines.append("- `MeanPoolEntropy`: 对 hidden states 做 `mean_pool` 后计算的谱熵。")
    lines.append("- `MeanPoolERank`: 对 hidden states 做 `mean_pool` 后计算的 effective rank。")
    lines.append("- `MeanPoolAnisotropy`: 对 hidden states 做 `mean_pool` 后计算的各向异性。")
    lines.append("- `MeanPoolID`: 对 hidden states 做 `mean_pool` 后估计的 intrinsic dimension。")
    lines.append("- `MeanPoolCosDistSum`: `mean_pool` 后相邻轨迹点的 cosine distance 之和。")
    lines.append("- `EndpointMeanCosDist`: 这条 rollout 的 `mean_pool` 终点向量，到同题其他 rollout 终点向量的平均 cosine distance。")
    lines.append("- `Mean` 行: 该题这一段表里所有 rollout 在对应数值列上的平均值。")
    lines.append("")
    for question_record in question_results:
        question_index = int(question_record["question_index"])
        dataset_index = int(question_record["dataset_index"])
        answer_records = sorted(question_record["answers"], key=lambda item: int(item["answer_index"]))
        lines.append(f"## Q{question_index:05d}")
        lines.append("")
        lines.append(f"- dataset_index: `{dataset_index}`")
        lines.append(f"- reference_answer: `{question_record['reference_answer']}`")
        lines.append(f"- question: {str(question_record['question']).replace('|', '\\|').replace(chr(10), ' ')}")
        lines.append("")
        lines.append("### Overview")
        lines.extend(
            _build_markdown_table(
                answer_records=answer_records,
                columns=overview_columns,
                mean_columns={"RespTokens", "MeanPoolPts"},
            )
        )
        lines.append("")
        lines.append("### Token And Raw")
        lines.extend(
            _build_markdown_table(
                answer_records=answer_records,
                columns=token_raw_columns,
                mean_columns={
                    "L2Mean",
                    "CosineMean",
                    "JSMean",
                    "RawEntropy",
                    "RawERank",
                    "RawAnisotropy",
                    "RawID",
                },
            )
        )
        lines.append("")
        lines.append("### MeanPool")
        lines.extend(
            _build_markdown_table(
                answer_records=answer_records,
                columns=mean_pool_columns,
                mean_columns={
                    "MeanPoolEntropy",
                    "MeanPoolERank",
                    "MeanPoolAnisotropy",
                    "MeanPoolID",
                    "MeanPoolCosDistSum",
                    "EndpointMeanCosDist",
                },
            )
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def _sample_dataset(dataset, num_questions: int, seed: int) -> tuple[Any, list[int]]:
    total = len(dataset)
    if total == 0 or num_questions <= 0:
        return dataset, []

    sample_size = min(num_questions, total)
    if sample_size >= total:
        return dataset, list(range(total))

    rng = random.Random(seed)
    sampled_indices = rng.sample(list(range(total)), sample_size)
    sampled_dataset = dataset.select(sampled_indices)
    return sampled_dataset, sampled_indices


def _slice_sampled_dataset(
    sampled_dataset,
    sampled_dataset_indices: list[int],
    question_index_start: int,
) -> tuple[Any, list[int], list[int]]:
    total = len(sampled_dataset_indices)
    start = max(0, int(question_index_start))
    if start >= total:
        empty_indices: list[int] = []
        return sampled_dataset.select(empty_indices), empty_indices, empty_indices

    selected_question_indices = list(range(start, total))
    sliced_dataset = sampled_dataset.select(selected_question_indices)
    sliced_dataset_indices = [sampled_dataset_indices[index] for index in selected_question_indices]
    return sliced_dataset, sliced_dataset_indices, selected_question_indices


def _build_reforward_batch(
    prompt_token_ids_list: list[torch.Tensor],
    generated_token_ids_list: list[torch.Tensor],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    combined_sequences: list[torch.Tensor] = []
    prompt_lengths: list[int] = []
    sequence_lengths: list[int] = []

    for prompt_token_ids, generated_token_ids in zip(prompt_token_ids_list, generated_token_ids_list):
        combined = torch.cat([prompt_token_ids, generated_token_ids], dim=0)
        combined_sequences.append(combined)
        prompt_lengths.append(int(prompt_token_ids.size(0)))
        sequence_lengths.append(int(combined.size(0)))

    max_length = max(sequence_lengths) if sequence_lengths else 0
    batch_size = len(combined_sequences)
    input_ids = torch.full((batch_size, max_length), pad_token_id, dtype=combined_sequences[0].dtype)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)

    for row, combined in enumerate(combined_sequences):
        cur_length = combined.size(0)
        input_ids[row, :cur_length] = combined
        attention_mask[row, :cur_length] = 1

    return input_ids, attention_mask, prompt_lengths, sequence_lengths


def run_analysis(config: AnalysisConfig) -> dict[str, Any]:
    if config.batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")
    if config.answers_per_question <= 0:
        raise ValueError("answers_per_question must be greater than 0.")

    output_dirs = _prepare_output_dirs(config.output_path)
    print(f"[setup] model={config.model_name_or_path}")
    print(f"[setup] dataset={config.dataset_name} split={config.dataset_split}")
    print(f"[setup] output_dir={config.output_path}")

    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        torch_dtype=config.torch_dtype,
        device_map=config.device_map,
        attn_implementation=config.attn_implementation,
    )
    dataset = load_analysis_dataset(
        dataset_name=config.dataset_name,
        dataset_config_name=config.dataset_config_name,
        split=config.dataset_split,
        max_samples=config.max_samples,
    )
    dataset_adapter = infer_dataset_adapter(
        dataset_name=config.dataset_name,
        dataset_type=config.dataset_type,
        dataset=dataset,
    )
    sampled_dataset, sampled_dataset_indices = _sample_dataset(
        dataset,
        num_questions=config.num_questions,
        seed=config.question_sample_seed,
    )
    sampled_dataset, sampled_dataset_indices, sampled_question_indices = _slice_sampled_dataset(
        sampled_dataset,
        sampled_dataset_indices,
        config.question_index_start,
    )
    generation_config = build_generation_config(
        max_new_tokens=config.max_new_tokens,
        do_sample=config.do_sample,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
    )

    model_input_device = _model_input_device(model)
    print(f"[setup] loaded_dataset_size={len(dataset)}")
    print(f"[setup] dataset_type={dataset_adapter.dataset_type}")
    print(f"[setup] sampled_question_count={len(sampled_dataset)}")
    print(f"[setup] question_index_start={config.question_index_start}")
    print(f"[setup] answers_per_question={config.answers_per_question}")
    print(f"[setup] model_input_device={model_input_device}")
    print(f"[setup] save_only={config.save_only}")

    question_results: list[dict[str, Any]] = []
    total_correct_answers = 0
    total_answer_count = 0
    questions_with_any_correct = 0
    aggregate_metric_lists: dict[str, list[float]] = {
        "entropy_mean": [],
        "top5_entropy_mean": [],
        "nll_mean": [],
        "perplexity": [],
        "l2_mean": [],
        "cosine_mean": [],
        "js_divergence_mean": [],
    } if not config.save_only else {}
    aggregate_hidden_state_metric_lists: dict[str, dict[str, list[float]]] = {
        "raw": {
            "entropy": [],
            "effective_rank": [],
            "anisotropy": [],
            "intrinsic_dimension": [],
            "point_count": [],
        },
        "mean_pool": {
            "entropy": [],
            "effective_rank": [],
            "anisotropy": [],
            "intrinsic_dimension": [],
            "point_count": [],
            "consecutive_cosine_distance_sum": [],
            "endpoint_mean_cosine_distance_to_other_answers": [],
        },
    } if not config.save_only else {}

    for start in tqdm(range(0, len(sampled_dataset), config.batch_size), desc="Running trajectory analysis"):
        batch = slice_batch(sampled_dataset, start, config.batch_size)
        batch_examples = build_batch_examples(batch, dataset_adapter)
        batch_question_count = len(batch_examples)
        if batch_question_count == 0:
            continue

        print(f"[batch] start={start} batch_questions={batch_question_count}")
        prompts = [build_messages(example["question_text"]) for example in batch_examples]
        formatted_prompts = format_chat_prompts(tokenizer, prompts)

        repeated_prompts: list[str] = []
        flat_question_offsets: list[int] = []
        flat_answer_indices: list[int] = []
        for question_offset, prompt_text in enumerate(formatted_prompts):
            for answer_index in range(config.answers_per_question):
                repeated_prompts.append(prompt_text)
                flat_question_offsets.append(question_offset)
                flat_answer_indices.append(answer_index)

        inputs = tokenizer(
            repeated_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.max_input_length,
            add_special_tokens=False,
        )
        inputs = {name: tensor.to(model_input_device) for name, tensor in inputs.items()}

        with torch.no_grad():
            print(f"[generate] batch_start={start}")
            generated = model.generate(
                **inputs,
                generation_config=generation_config,
            )

        batch_prompt_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        batch_prompt_pad = inputs["input_ids"].size(1)
        prompt_token_ids_list: list[torch.Tensor] = []
        generated_token_ids_list: list[torch.Tensor] = []
        raw_response_texts: list[str] = []
        trimmed_response_texts: list[str] = []
        predictions: list[str] = []
        references: list[str] = []
        correctness: list[bool] = []

        for flat_index, full_sequence in enumerate(generated):
            question_offset = flat_question_offsets[flat_index]
            prompt_token_count = int(batch_prompt_lengths[flat_index])
            prompt_slice_start = batch_prompt_pad - prompt_token_count
            prompt_token_ids = inputs["input_ids"][flat_index, prompt_slice_start:].detach().cpu()
            full_generated_token_ids = full_sequence[batch_prompt_pad:].detach().cpu()
            generated_token_ids = _trim_generated_token_ids(tokenizer, full_generated_token_ids)
            raw_response_text = _decode_response(tokenizer, full_generated_token_ids)
            response_text = _trim_at_eos(raw_response_text, tokenizer.eos_token)
            prediction = normalize_prediction(response_text, dataset_adapter.dataset_type)
            reference = normalize_reference(
                batch_examples[question_offset]["reference_text"],
                dataset_adapter.dataset_type,
                solution_text=batch_examples[question_offset]["solution_text"],
            )
            is_correct = prediction == reference

            prompt_token_ids_list.append(prompt_token_ids)
            generated_token_ids_list.append(generated_token_ids)
            raw_response_texts.append(raw_response_text)
            trimmed_response_texts.append(response_text)
            predictions.append(prediction)
            references.append(reference)
            correctness.append(is_correct)

        print(f"[forward] batch_start={start} mode=batch_reforward")
        reforward_input_ids, reforward_attention_mask, prompt_lengths, sequence_lengths = _build_reforward_batch(
            prompt_token_ids_list=prompt_token_ids_list,
            generated_token_ids_list=generated_token_ids_list,
            pad_token_id=tokenizer.pad_token_id,
        )
        reforward_input_ids = reforward_input_ids.to(model_input_device)
        reforward_attention_mask = reforward_attention_mask.to(model_input_device)

        with torch.no_grad():
            reforward_outputs = model(
                input_ids=reforward_input_ids,
                attention_mask=reforward_attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )

        batch_final_hidden = reforward_outputs.hidden_states[-1].detach()
        batch_logits = None if config.save_only else reforward_outputs.logits.detach()

        batch_question_records: list[dict[str, Any]] = []
        batch_question_shared_pca_inputs: list[list[dict[str, Any]]] = [[] for _ in range(batch_question_count)]
        for question_offset in range(batch_question_count):
            batch_position = start + question_offset
            question_index = sampled_question_indices[batch_position]
            dataset_index = sampled_dataset_indices[batch_position]
            question_dir = output_dirs["questions"] / f"question_{question_index:05d}"
            answers_dir = question_dir / "answers"
            answers_dir.mkdir(parents=True, exist_ok=True)

            reference_answer = normalize_reference(
                batch_examples[question_offset]["reference_text"],
                dataset_adapter.dataset_type,
                solution_text=batch_examples[question_offset]["solution_text"],
            )
            question_record = {
                "question_index": question_index,
                "dataset_index": dataset_index,
                "dataset_type": dataset_adapter.dataset_type,
                "question_dir": str(question_dir),
                "question": batch_examples[question_offset]["question_text"],
                "prompt_text": formatted_prompts[question_offset],
                "reference_text": batch_examples[question_offset]["reference_text"],
                "solution_text": batch_examples[question_offset]["solution_text"],
                "metadata": batch_examples[question_offset]["metadata"],
                "reference_answer": reference_answer,
                "answers_per_question": config.answers_per_question,
                "answers": [],
                "question_artifacts": {
                    "prompt_hidden_state_file": None,
                    "trajectory_projection_files": {},
                    "trajectory_projection_summaries": {},
                },
            }
            batch_question_records.append(question_record)

        for flat_index in range(len(generated)):
            question_offset = flat_question_offsets[flat_index]
            answer_index = flat_answer_indices[flat_index]
            question_record = batch_question_records[question_offset]
            question_index = int(question_record["question_index"])

            prompt_token_count = prompt_lengths[flat_index]
            sequence_length = sequence_lengths[flat_index]
            prompt_token_ids = prompt_token_ids_list[flat_index]
            generated_token_ids = generated_token_ids_list[flat_index]
            raw_response_text = raw_response_texts[flat_index]
            response_text = trimmed_response_texts[flat_index]
            prediction = predictions[flat_index]
            reference = references[flat_index]
            is_correct = correctness[flat_index]

            total_correct_answers += int(is_correct)
            total_answer_count += 1

            final_hidden = batch_final_hidden[flat_index, :sequence_length].cpu()

            prompt_hidden_states = final_hidden[:prompt_token_count]
            response_hidden_states = final_hidden[prompt_token_count:sequence_length]
            if config.save_only:
                response_metrics = {}
                hidden_state_metrics = {}
            else:
                logits = batch_logits[flat_index, :sequence_length].cpu()
                response_logits = logits[prompt_token_count:sequence_length]
                if generated_token_ids.numel() > 0:
                    response_target_logits = logits[prompt_token_count - 1 : sequence_length - 1]
                else:
                    response_target_logits = logits[0:0]

                response_metrics = summarize_token_dynamics(
                    response_hidden_states,
                    response_logits,
                    response_target_logits,
                    generated_token_ids.to(response_target_logits.device),
                )
                hidden_state_metrics = summarize_response_hidden_state_metrics(
                    response_hidden_states=response_hidden_states,
                    mean_pool_size=config.trajectory_processing.mean_pool_size,
                )
                for metric_name in aggregate_metric_lists:
                    aggregate_metric_lists[metric_name].append(float(response_metrics[metric_name]))
                for scope in ("raw", "mean_pool"):
                    for metric_name in ("entropy", "effective_rank", "anisotropy", "intrinsic_dimension"):
                        aggregate_hidden_state_metric_lists[scope][metric_name].append(
                            float(hidden_state_metrics[scope][metric_name])
                        )
                    aggregate_hidden_state_metric_lists[scope]["point_count"].append(
                        float(hidden_state_metrics[scope]["point_count"])
                    )
                aggregate_hidden_state_metric_lists["mean_pool"]["consecutive_cosine_distance_sum"].append(
                    float(hidden_state_metrics["mean_pool"]["consecutive_cosine_distance_sum"])
                )

            prompt_token_id_list = prompt_token_ids.cpu().tolist()
            response_token_id_list = generated_token_ids.cpu().tolist()
            full_sequence_token_id_list = torch.cat([prompt_token_ids.cpu(), generated_token_ids.cpu()], dim=0).tolist()
            prompt_tokens = _token_strings(tokenizer, prompt_token_ids.cpu())
            response_tokens = _token_strings(tokenizer, generated_token_ids.cpu())
            response_token_text_pieces = [] if config.save_only else _decoded_token_text_pieces(tokenizer, generated_token_ids.cpu())

            answer_dir = Path(question_record["question_dir"]) / "answers" / f"answer_{answer_index:02d}"
            answer_dir.mkdir(parents=True, exist_ok=True)
            prompt_text_file = answer_dir / "prompt.txt"
            raw_response_text_file = answer_dir / "raw_response.txt"
            trimmed_response_text_file = answer_dir / "trimmed_response.txt"
            _save_text(prompt_text_file, question_record["prompt_text"])
            _save_text(raw_response_text_file, raw_response_text)
            _save_text(trimmed_response_text_file, response_text)

            shared_prompt_hidden_state_file = question_record["question_artifacts"].get("prompt_hidden_state_file")
            if config.save_only and shared_prompt_hidden_state_file is None:
                question_prompt_hidden_path = Path(question_record["question_dir"]) / "prompt_hidden_states.pt"
                shared_prompt_hidden_state_file = _save_hidden_state_tensor(
                    question_prompt_hidden_path,
                    prompt_hidden_states,
                    config.save_hidden_states.dtype,
                )
                question_record["question_artifacts"]["prompt_hidden_state_file"] = shared_prompt_hidden_state_file

            artifacts = save_answer_artifacts(
                answer_dir=answer_dir,
                save_dtype=config.save_hidden_states.dtype,
                full_hidden_states=final_hidden,
                prompt_hidden_states=prompt_hidden_states,
                response_hidden_states=response_hidden_states,
                prompt_token_ids=prompt_token_id_list,
                response_token_ids=response_token_id_list,
                prompt_tokens=prompt_tokens,
                response_tokens=response_tokens,
                response_token_text_pieces=response_token_text_pieces,
                mean_pool_size=config.trajectory_processing.mean_pool_size,
                stride_k=config.trajectory_processing.stride_k,
                save_trajectory_projections=not config.save_only,
                save_full_hidden_state=not config.save_only,
                shared_prompt_hidden_state_file=shared_prompt_hidden_state_file if config.save_only else None,
            )

            answer_record = {
                "answer_index": answer_index,
                "question_index": question_index,
                "dataset_index": question_record["dataset_index"],
                "generation": {
                    "do_sample": config.do_sample,
                    "temperature": config.temperature,
                    "top_k": config.top_k,
                    "top_p": config.top_p,
                    "max_new_tokens": config.max_new_tokens,
                },
                "sequence_lengths": {
                    "prompt_tokens": len(prompt_token_id_list),
                    "response_tokens": len(response_token_id_list),
                    "full_sequence_tokens": len(full_sequence_token_id_list),
                },
                "prompt_token_ids": prompt_token_id_list,
                "response_token_ids": response_token_id_list,
                "full_sequence_token_ids": full_sequence_token_id_list,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "response_token_text_pieces": response_token_text_pieces,
                "raw_response_text": raw_response_text,
                "trimmed_response_text": response_text,
                "text_artifacts": {
                    "prompt_text_file": str(prompt_text_file),
                    "raw_response_text_file": str(raw_response_text_file),
                    "trimmed_response_text_file": str(trimmed_response_text_file),
                },
                "predicted_answer": prediction,
                "reference_answer": reference,
                "correct": is_correct,
                "token_metrics": response_metrics,
                "hidden_state_metrics": hidden_state_metrics,
                "response_token_scores": (
                    {
                        "token_nll": response_metrics["token_nll"],
                        "token_logprob": _token_logprobs_from_nll(response_metrics["token_nll"]),
                    }
                    if not config.save_only
                    else {}
                ),
                "hidden_state_artifacts": {
                    "full_hidden_state_file": artifacts.full_hidden_state_file,
                    "prompt_hidden_state_file": artifacts.prompt_hidden_state_file,
                    "response_hidden_state_file": artifacts.response_hidden_state_file,
                    "raw_state_mapping_file": artifacts.raw_state_mapping_file,
                    "trajectory_projection_files": artifacts.trajectory_projection_files,
                    "trajectory_projection_summaries": artifacts.trajectory_projection_summaries,
                },
            }
            question_record["answers"].append(answer_record)
            if not config.save_only:
                batch_question_shared_pca_inputs[question_offset].append(
                    {
                        "answer_index": answer_index,
                        "correct": is_correct,
                        "prompt_token_count": prompt_token_count,
                        "prompt_hidden_states": prompt_hidden_states,
                        "response_hidden_states": response_hidden_states,
                        "response_token_text_pieces": response_token_text_pieces,
                    }
                )

            if config.save_per_example_json:
                _save_json(answer_dir / "answer_record.json", answer_record)

        for question_offset, question_record in enumerate(batch_question_records):
            question_record["answers"].sort(key=lambda answer: int(answer["answer_index"]))
            if not config.save_only:
                _attach_mean_pool_cross_answer_metrics(
                    question_record=question_record,
                    question_shared_entries=batch_question_shared_pca_inputs[question_offset],
                    mean_pool_size=config.trajectory_processing.mean_pool_size,
                )
                for answer_record in question_record["answers"]:
                    aggregate_hidden_state_metric_lists["mean_pool"]["endpoint_mean_cosine_distance_to_other_answers"].append(
                        float(
                            answer_record["hidden_state_metrics"]["mean_pool"][
                                "endpoint_mean_cosine_distance_to_other_answers"
                            ]
                        )
                    )
                    if config.save_per_example_json:
                        answer_dir = (
                            Path(question_record["question_dir"])
                            / "answers"
                            / f"answer_{int(answer_record['answer_index']):02d}"
                        )
                        _save_json(answer_dir / "answer_record.json", answer_record)
                question_projection_root = Path(question_record["question_dir"]) / "trajectory_projections"
                question_before_dir = question_projection_root / TRAJECTORY_GROUP_MEAN_POOL_BEFORE
                for directory in (question_before_dir,):
                    directory.mkdir(parents=True, exist_ok=True)

                shared_payloads = {
                    TRAJECTORY_VARIANT_QUESTION_SHARED_POOL_BEFORE_PCA: (
                        build_question_shared_mean_pool_before_pca_payload(
                            batch_question_shared_pca_inputs[question_offset],
                            mean_pool_size=config.trajectory_processing.mean_pool_size,
                        ),
                        question_before_dir,
                    ),
                    TRAJECTORY_VARIANT_QUESTION_SHARED_NEWLINE_POOL_BEFORE_PCA: (
                        build_question_shared_newline_mean_pool_before_pca_payload(
                            batch_question_shared_pca_inputs[question_offset],
                        ),
                        question_before_dir,
                    ),
                }
                for variant_name, (payload, parent_dir) in shared_payloads.items():
                    payload_path = parent_dir / f"{variant_name}.json"
                    _save_json(payload_path, payload)
                    question_record["question_artifacts"]["trajectory_projection_files"][variant_name] = str(payload_path)
                    question_record["question_artifacts"]["trajectory_projection_summaries"][variant_name] = {
                        "explained_variance_ratio": payload.get("explained_variance_ratio", []),
                    }
                question_record["aggregate_token_metrics"] = _aggregate_answer_token_metrics(question_record["answers"])
                question_record["aggregate_hidden_state_metrics"] = _aggregate_answer_hidden_state_metrics(
                    question_record["answers"]
                )
            else:
                question_record["aggregate_token_metrics"] = {}
                question_record["aggregate_hidden_state_metrics"] = {}
            question_record["correct_answer_count"] = int(sum(1 for answer in question_record["answers"] if answer["correct"]))
            question_record["has_any_correct_answer"] = question_record["correct_answer_count"] > 0
            if question_record["has_any_correct_answer"]:
                questions_with_any_correct += 1

            answer_text_index = {
                "question_index": question_record["question_index"],
                "dataset_index": question_record["dataset_index"],
                "dataset_type": question_record["dataset_type"],
                "answers": [
                    {
                        "answer_index": answer["answer_index"],
                        "correct": answer["correct"],
                        "predicted_answer": answer["predicted_answer"],
                        "reference_answer": answer["reference_answer"],
                        "raw_response_text_file": answer["text_artifacts"]["raw_response_text_file"],
                        "trimmed_response_text_file": answer["text_artifacts"]["trimmed_response_text_file"],
                    }
                    for answer in question_record["answers"]
                ],
            }
            _save_json(Path(question_record["question_dir"]) / "answer_text_index.json", answer_text_index)

            if config.save_per_example_json:
                _save_json(Path(question_record["question_dir"]) / "question_record.json", question_record)
            question_results.append(question_record)

    summary = {
        "model_name_or_path": config.model_name_or_path,
        "dataset_type": dataset_adapter.dataset_type,
        "dataset_name": config.dataset_name,
        "dataset_config_name": config.dataset_config_name,
        "dataset_split": config.dataset_split,
        "sampled_question_count": len(question_results),
        "answers_per_question": config.answers_per_question,
        "total_answers": total_answer_count,
        "correct_answers": total_correct_answers,
        "answer_accuracy": (total_correct_answers / total_answer_count) if total_answer_count else 0.0,
        "questions_with_any_correct": questions_with_any_correct,
        "question_any_correct_rate": (questions_with_any_correct / len(question_results)) if question_results else 0.0,
        "question_sample_seed": config.question_sample_seed,
        "sampled_dataset_indices": sampled_dataset_indices,
        "output_dir": str(config.output_path),
        "generation": {
            "do_sample": config.do_sample,
            "temperature": config.temperature,
            "top_k": config.top_k,
            "top_p": config.top_p,
            "max_new_tokens": config.max_new_tokens,
        },
        "save_only": config.save_only,
        "trajectory_variants": [] if config.save_only else ALL_TRAJECTORY_VARIANTS,
        "trajectory_processing": {
            "mean_pool_size": config.trajectory_processing.mean_pool_size,
            "stride_k": config.trajectory_processing.stride_k,
        },
        "aggregate_token_metrics": (
            {
                metric_name: _mean_or_zero(values)
                for metric_name, values in aggregate_metric_lists.items()
            }
            if not config.save_only
            else {}
        ),
        "aggregate_hidden_state_metrics": (
            {
                scope: {
                    "entropy": _mean_or_zero(metric_lists["entropy"]),
                    "effective_rank": _mean_or_zero(metric_lists["effective_rank"]),
                    "anisotropy": _mean_or_zero(metric_lists["anisotropy"]),
                    "intrinsic_dimension": _mean_or_zero(metric_lists["intrinsic_dimension"]),
                    "point_count_mean": _mean_or_zero(metric_lists["point_count"]),
                    "point_count_min": int(min(metric_lists["point_count"])) if metric_lists["point_count"] else 0,
                    "point_count_max": int(max(metric_lists["point_count"])) if metric_lists["point_count"] else 0,
                    **(
                        {
                            "segment_size": int(config.trajectory_processing.mean_pool_size),
                            "consecutive_cosine_distance_sum_mean": _mean_or_zero(
                                metric_lists["consecutive_cosine_distance_sum"]
                            ),
                            "endpoint_mean_cosine_distance_to_other_answers_mean": _mean_or_zero(
                                metric_lists["endpoint_mean_cosine_distance_to_other_answers"]
                            ),
                        }
                        if scope == "mean_pool"
                        else {}
                    ),
                }
                for scope, metric_lists in aggregate_hidden_state_metric_lists.items()
            }
            if not config.save_only
            else {}
        ),
    }
    summary_path = output_dirs["root"] / "summary.json"
    _save_json(summary_path, {"summary": summary, "questions": question_results})
    print(f"[done] summary={summary_path}")
    if not config.save_only:
        analysis_metrics_path = output_dirs["root"] / "analysis_metrics.json"
        _save_json(
            analysis_metrics_path,
            _build_analysis_metrics_manifest(
                output_dir=output_dirs["root"],
                question_results=question_results,
                summary=summary,
            ),
        )
        metric_tables_path = output_dirs["root"] / "rollout_metric_tables.md"
        _save_text(metric_tables_path, _build_rollout_metric_tables_markdown(question_results))
        print(f"[done] analysis_metrics={analysis_metrics_path}")
        print(f"[done] rollout_metric_tables={metric_tables_path}")
    print(
        f"[done] answer_accuracy={summary['answer_accuracy']:.4f} "
        f"correct_answers={summary['correct_answers']}/{summary['total_answers']}"
    )
    return summary
