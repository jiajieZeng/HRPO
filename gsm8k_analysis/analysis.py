"""Hidden-state persistence, trajectory projection, and token-dynamics metrics."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


TRAJECTORY_VARIANT_POOL_BEFORE_PCA = "mean_pool_before_pca"
TRAJECTORY_VARIANT_PCA_BEFORE_POOL = "pca_before_mean_pool"
TRAJECTORY_VARIANT_NEWLINE_POOL_BEFORE_PCA = "newline_mean_pool_before_pca"
TRAJECTORY_VARIANT_PCA_BEFORE_NEWLINE_POOL = "pca_before_newline_mean_pool"
TRAJECTORY_VARIANT_STRIDE = "stride_k_after_pca"
TRAJECTORY_VARIANT_QUESTION_SHARED_PCA = "question_shared_pca"
TRAJECTORY_VARIANT_QUESTION_SHARED_POOL_BEFORE_PCA = "question_shared_mean_pool_before_pca"
TRAJECTORY_VARIANT_QUESTION_SHARED_PCA_BEFORE_POOL = "question_shared_pca_before_mean_pool"
TRAJECTORY_VARIANT_QUESTION_SHARED_NEWLINE_POOL_BEFORE_PCA = "question_shared_newline_mean_pool_before_pca"
TRAJECTORY_VARIANT_QUESTION_SHARED_PCA_BEFORE_NEWLINE_POOL = "question_shared_pca_before_newline_mean_pool"

TRAJECTORY_GROUP_MEAN_POOL_BEFORE = "mean_pool_before"
TRAJECTORY_GROUP_MEAN_POOL_AFTER = "mean_pool_after"
TRAJECTORY_GROUP_STRIDE = "stride_after"
TRAJECTORY_GROUP_SHARED_RAW = "shared_pca"

ANSWER_TRAJECTORY_VARIANTS = [
    TRAJECTORY_VARIANT_POOL_BEFORE_PCA,
    TRAJECTORY_VARIANT_NEWLINE_POOL_BEFORE_PCA,
]

QUESTION_TRAJECTORY_VARIANTS = [
    TRAJECTORY_VARIANT_QUESTION_SHARED_POOL_BEFORE_PCA,
    TRAJECTORY_VARIANT_QUESTION_SHARED_NEWLINE_POOL_BEFORE_PCA,
]

ALL_TRAJECTORY_VARIANTS = ANSWER_TRAJECTORY_VARIANTS + QUESTION_TRAJECTORY_VARIANTS


@dataclass(slots=True)
class AnswerArtifacts:
    """Paths to saved tensors and trajectory payloads for one sampled answer."""

    full_hidden_state_file: str | None
    prompt_hidden_state_file: str | None
    response_hidden_state_file: str
    raw_state_mapping_file: str
    trajectory_projection_files: dict[str, str]
    trajectory_projection_summaries: dict[str, dict[str, Any]]


def _convert_tensor_dtype(tensor: torch.Tensor, dtype_name: str) -> torch.Tensor:
    if dtype_name == "float32":
        return tensor.to(torch.float32)
    if dtype_name == "float16":
        return tensor.to(torch.float16)
    if dtype_name == "bfloat16":
        return tensor.to(torch.bfloat16)
    raise ValueError(f"Unsupported hidden-state save dtype: {dtype_name}")


def consecutive_l2_distances(hidden_states: torch.Tensor) -> list[float]:
    if hidden_states.size(0) < 2:
        return []
    deltas = hidden_states[1:] - hidden_states[:-1]
    return torch.norm(deltas, p=2, dim=-1).cpu().tolist()


def consecutive_cosine_distances(hidden_states: torch.Tensor) -> list[float]:
    if hidden_states.size(0) < 2:
        return []
    cosine_sim = F.cosine_similarity(hidden_states[1:], hidden_states[:-1], dim=-1)
    return (1.0 - cosine_sim).cpu().tolist()


def consecutive_js_divergences(logits: torch.Tensor) -> list[float]:
    if logits.size(0) < 2:
        return []
    probs = torch.softmax(logits, dim=-1)
    left = probs[:-1]
    right = probs[1:]
    midpoint = 0.5 * (left + right)
    js = 0.5 * (
        torch.sum(left * (torch.log(left + 1e-12) - torch.log(midpoint + 1e-12)), dim=-1)
        + torch.sum(right * (torch.log(right + 1e-12) - torch.log(midpoint + 1e-12)), dim=-1)
    )
    return js.cpu().tolist()


def token_entropies(logits: torch.Tensor) -> list[float]:
    if logits.size(0) == 0:
        return []
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    entropy = -(probs * log_probs).sum(dim=-1)
    return entropy.cpu().tolist()


def token_topk_entropies(logits: torch.Tensor, top_k: int = 5) -> list[float]:
    if logits.size(0) == 0:
        return []
    top_k = min(top_k, logits.size(-1))
    topk_logits, _ = torch.topk(logits, k=top_k, dim=-1)
    topk_log_probs = torch.log_softmax(topk_logits, dim=-1)
    topk_probs = torch.exp(topk_log_probs)
    entropy = -(topk_probs * topk_log_probs).sum(dim=-1)
    return entropy.cpu().tolist()


def next_token_nlls(logits: torch.Tensor, target_token_ids: torch.Tensor) -> list[float]:
    if logits.size(0) == 0 or target_token_ids.numel() == 0:
        return []
    log_probs = torch.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1)
    nll = -gathered
    return nll.cpu().tolist()


def perplexity_from_nlls(nll_values: list[float]) -> float:
    if not nll_values:
        return 0.0
    return float(np.exp(np.mean(nll_values)))


def _entropy_from_probability_weights(probabilities: torch.Tensor) -> float:
    if probabilities.numel() == 0:
        return 0.0
    clamped = probabilities[probabilities > 0]
    if clamped.numel() == 0:
        return 0.0
    return float((-(clamped * torch.log(clamped))).sum().item())


def hidden_state_entropy(hidden_states: torch.Tensor) -> float:
    hidden_states = hidden_states.detach().to(torch.float32)
    if hidden_states.ndim != 2 or hidden_states.size(0) == 0 or hidden_states.size(1) == 0:
        return 0.0
    singular_values = torch.linalg.svdvals(hidden_states)
    energy = singular_values.square()
    total_energy = energy.sum()
    if total_energy.item() <= 0:
        return 0.0
    return _entropy_from_probability_weights(energy / total_energy)


def hidden_state_effective_rank(hidden_states: torch.Tensor) -> float:
    hidden_states = hidden_states.detach().to(torch.float32)
    if hidden_states.ndim != 2 or hidden_states.size(0) == 0 or hidden_states.size(1) == 0:
        return 0.0
    singular_values = torch.linalg.svdvals(hidden_states)
    total = singular_values.sum()
    if total.item() <= 0:
        return 0.0
    spectral_weights = singular_values / total
    return float(math.exp(_entropy_from_probability_weights(spectral_weights)))


def hidden_state_anisotropy(hidden_states: torch.Tensor) -> float:
    hidden_states = hidden_states.detach().to(torch.float32)
    if hidden_states.ndim != 2 or hidden_states.size(0) == 0 or hidden_states.size(1) == 0:
        return 0.0
    singular_values = torch.linalg.svdvals(hidden_states)
    squared = singular_values.square()
    total_energy = squared.sum()
    if total_energy.item() <= 0:
        return 0.0
    return float((squared[0] / total_energy).item())


def hidden_state_intrinsic_dimension(
    hidden_states: torch.Tensor,
    trim_fraction: float = 0.1,
) -> float:
    hidden_states = hidden_states.detach().to(torch.float32)
    if hidden_states.ndim != 2 or hidden_states.size(0) < 3 or hidden_states.size(1) == 0:
        return 0.0

    pairwise_distances = torch.cdist(hidden_states, hidden_states)
    pairwise_distances.fill_diagonal_(float("inf"))
    nearest_distances, _ = torch.topk(pairwise_distances, k=2, largest=False, dim=1)
    r1 = nearest_distances[:, 0]
    r2 = nearest_distances[:, 1]

    eps = torch.finfo(torch.float32).eps
    valid_mask = torch.isfinite(r1) & torch.isfinite(r2) & (r1 > eps) & (r2 > eps) & (r2 > r1)
    if int(valid_mask.sum().item()) < 2:
        return 0.0

    mu = (r2[valid_mask] / r1[valid_mask]).cpu().numpy()
    mu.sort()
    total_points = int(mu.shape[0])
    keep_count = max(2, int(math.floor((1.0 - float(trim_fraction)) * total_points)))
    mu = mu[:keep_count]

    empirical_cdf = np.arange(1, keep_count + 1, dtype=np.float64) / float(total_points)
    x = np.log(mu)
    y = -np.log(np.maximum(1e-12, 1.0 - empirical_cdf))
    denominator = float(np.dot(x, x))
    if denominator <= 0.0:
        return 0.0
    slope = float(np.dot(x, y) / denominator)
    return max(0.0, slope)


def summarize_hidden_state_structure_metrics(hidden_states: torch.Tensor) -> dict[str, float | int]:
    hidden_states = hidden_states.detach().to(torch.float32)
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be a 2D tensor.")
    return {
        "point_count": int(hidden_states.size(0)),
        "hidden_size": int(hidden_states.size(1)) if hidden_states.numel() > 0 else 0,
        "entropy": hidden_state_entropy(hidden_states),
        "effective_rank": hidden_state_effective_rank(hidden_states),
        "anisotropy": hidden_state_anisotropy(hidden_states),
        "intrinsic_dimension": hidden_state_intrinsic_dimension(hidden_states),
    }


def summarize_response_hidden_state_metrics(
    response_hidden_states: torch.Tensor,
    mean_pool_size: int,
) -> dict[str, dict[str, float | int]]:
    pooled_hidden_states, _ = mean_pool_sequence(response_hidden_states, mean_pool_size)
    return {
        "raw": summarize_hidden_state_structure_metrics(response_hidden_states),
        "mean_pool": {
            **summarize_hidden_state_structure_metrics(pooled_hidden_states),
            "segment_size": max(1, int(mean_pool_size)),
            "raw_point_count": int(response_hidden_states.size(0)),
            "consecutive_cosine_distance_sum": float(sum(consecutive_cosine_distances(pooled_hidden_states))),
        },
    }


def summarize_token_dynamics(
    hidden_states: torch.Tensor,
    logits: torch.Tensor,
    next_token_logits: torch.Tensor,
    target_token_ids: torch.Tensor,
) -> dict[str, list[float] | float]:
    l2_values = consecutive_l2_distances(hidden_states)
    cosine_values = consecutive_cosine_distances(hidden_states)
    js_values = consecutive_js_divergences(logits)
    entropy_values = token_entropies(logits)
    topk_entropy_values = token_topk_entropies(logits, top_k=5)
    nll_values = next_token_nlls(next_token_logits, target_token_ids)
    return {
        "l2_consecutive": l2_values,
        "cosine_consecutive": cosine_values,
        "js_divergence_consecutive": js_values,
        "token_entropy": entropy_values,
        "token_top5_entropy": topk_entropy_values,
        "token_nll": nll_values,
        "l2_mean": float(np.mean(l2_values)) if l2_values else 0.0,
        "cosine_mean": float(np.mean(cosine_values)) if cosine_values else 0.0,
        "js_divergence_mean": float(np.mean(js_values)) if js_values else 0.0,
        "entropy_mean": float(np.mean(entropy_values)) if entropy_values else 0.0,
        "top5_entropy_mean": float(np.mean(topk_entropy_values)) if topk_entropy_values else 0.0,
        "nll_mean": float(np.mean(nll_values)) if nll_values else 0.0,
        "perplexity": perplexity_from_nlls(nll_values),
    }


def project_hidden_states_pca(
    hidden_states: torch.Tensor,
    fit_hidden_states: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Project hidden states into a 2D PCA space fit on `fit_hidden_states`."""

    hidden_states = hidden_states.detach().to(torch.float32)
    if hidden_states.size(0) == 0:
        return torch.zeros((0, 2), dtype=torch.float32), [0.0, 0.0]

    fit_source = hidden_states if fit_hidden_states is None else fit_hidden_states.detach().to(torch.float32)
    if fit_source.size(0) == 0:
        fit_source = hidden_states
    if fit_source.size(0) == 1:
        return torch.zeros((hidden_states.size(0), 2), dtype=torch.float32), [0.0, 0.0]

    fit_mean = fit_source.mean(dim=0, keepdim=True)
    centered_fit = fit_source - fit_mean
    q = min(2, centered_fit.size(0), centered_fit.size(1))
    _, singular_values, right_vectors = torch.pca_lowrank(centered_fit, q=q, center=False)
    basis = right_vectors[:, : min(2, right_vectors.size(1))]
    coordinates = (hidden_states - fit_mean) @ basis
    if coordinates.size(1) == 1:
        coordinates = torch.cat([coordinates, torch.zeros_like(coordinates)], dim=1)

    variance = singular_values.square()
    total_variance = centered_fit.square().sum()
    if total_variance.item() > 0:
        explained_variance_ratio = (variance[:2] / total_variance).cpu().numpy().tolist()
    else:
        explained_variance_ratio = [0.0, 0.0]
    if len(explained_variance_ratio) == 1:
        explained_variance_ratio.append(0.0)
    return coordinates.cpu(), explained_variance_ratio


def summarize_prompt_hidden_states(
    prompt_hidden_states: torch.Tensor | None,
    hidden_size: int,
) -> torch.Tensor:
    if prompt_hidden_states is None:
        return torch.zeros((0, hidden_size), dtype=torch.float32)

    prompt_hidden_states = prompt_hidden_states.detach().to(torch.float32)
    if prompt_hidden_states.ndim != 2:
        raise ValueError("prompt_hidden_states must be a 2D tensor.")
    if prompt_hidden_states.size(0) == 0:
        return torch.zeros((0, hidden_size), dtype=torch.float32)
    return prompt_hidden_states.mean(dim=0, keepdim=True)


def project_sequence_with_prompt_context(
    sequence_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    sequence_hidden_states = sequence_hidden_states.detach().to(torch.float32)
    hidden_size = int(sequence_hidden_states.size(-1)) if sequence_hidden_states.ndim == 2 else 0
    prompt_segment = summarize_prompt_hidden_states(prompt_hidden_states, hidden_size=hidden_size)
    if prompt_segment.size(0) == 0:
        coordinates, explained_variance_ratio = project_hidden_states_pca(sequence_hidden_states)
        return torch.zeros((0, 2), dtype=torch.float32), coordinates, explained_variance_ratio

    projection_input = torch.cat([prompt_segment, sequence_hidden_states], dim=0)
    projected, explained_variance_ratio = project_hidden_states_pca(projection_input)
    return projected[:1], projected[1:], explained_variance_ratio


def build_fixed_size_spans(length: int, segment_size: int) -> list[tuple[int, int]]:
    segment_size = max(1, int(segment_size))
    if length <= 0:
        return []
    return [
        (start, min(length, start + segment_size))
        for start in range(0, length, segment_size)
    ]


def build_equal_length_spans(length: int, segment_size: int) -> list[tuple[int, int]]:
    """Alias for contiguous fixed-size segmentation."""

    return build_fixed_size_spans(length, segment_size)


def build_newline_spans(token_text_pieces: list[str]) -> list[tuple[int, int]]:
    """Build token spans split by blank lines (`\\n\\n`) at token boundaries."""

    if not token_text_pieces:
        return []

    spans: list[tuple[int, int]] = []
    start = 0
    segment_text = ""
    for index, token_text in enumerate(token_text_pieces):
        segment_text += token_text
        if "\n\n" in segment_text:
            spans.append((start, index + 1))
            start = index + 1
            segment_text = ""
    if start < len(token_text_pieces):
        spans.append((start, len(token_text_pieces)))
    return spans


def mean_pool_sequence_by_spans(
    sequence: torch.Tensor,
    spans: list[tuple[int, int]],
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    if sequence.size(0) == 0:
        return sequence.new_zeros((0, sequence.size(-1))), []

    pooled_segments: list[torch.Tensor] = []
    valid_spans: list[tuple[int, int]] = []
    for start, end in spans:
        bounded_start = max(0, int(start))
        bounded_end = min(int(end), int(sequence.size(0)))
        if bounded_end <= bounded_start:
            continue
        pooled_segments.append(sequence[bounded_start:bounded_end].mean(dim=0))
        valid_spans.append((bounded_start, bounded_end))

    if not pooled_segments:
        return sequence.new_zeros((0, sequence.size(-1))), []
    return torch.stack(pooled_segments, dim=0), valid_spans


def mean_pool_sequence(sequence: torch.Tensor, segment_size: int) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Mean-pool a variable-length sequence into contiguous fixed-size segments."""

    return mean_pool_sequence_by_spans(
        sequence,
        build_fixed_size_spans(int(sequence.size(0)), segment_size),
    )


def take_stride_indices(length: int, stride_k: int) -> list[int]:
    """Select every k-th point and always keep the last point."""

    if length <= 0:
        return []
    stride_k = max(1, int(stride_k))
    indices = list(range(0, length, stride_k))
    if indices[-1] != length - 1:
        indices.append(length - 1)
    return indices


def _segment_mapping_payload(
    spans: list[tuple[int, int]],
    prompt_token_count: int,
) -> list[dict[str, int]]:
    return [
        {
            "projected_index": index,
            "raw_start_index": start,
            "raw_end_index_exclusive": end,
            "full_start_index": prompt_token_count + start,
            "full_end_index_exclusive": prompt_token_count + end,
        }
        for index, (start, end) in enumerate(spans)
    ]


def _token_mapping_payload(raw_length: int, prompt_token_count: int) -> list[dict[str, int]]:
    return [
        {
            "projected_index": index,
            "raw_index": index,
            "full_index": prompt_token_count + index,
        }
        for index in range(raw_length)
    ]


def _prompt_segment_payload(
    prompt_coordinates: torch.Tensor,
    prompt_token_count: int,
) -> dict[str, Any] | None:
    if prompt_coordinates.size(0) == 0:
        return None
    return {
        "coordinates": prompt_coordinates[0].numpy().tolist(),
        "full_start_index": 0,
        "full_end_index_exclusive": int(prompt_token_count),
        "token_count": int(prompt_token_count),
    }


def build_mean_pool_before_pca_payload(
    response_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor | None,
    prompt_token_count: int,
    mean_pool_size: int,
) -> dict[str, Any]:
    spans = build_fixed_size_spans(int(response_hidden_states.size(0)), mean_pool_size)
    pooled_hidden_states, spans = mean_pool_sequence_by_spans(response_hidden_states, spans)
    prompt_coordinates, coordinates, explained_variance_ratio = project_sequence_with_prompt_context(
        pooled_hidden_states,
        prompt_hidden_states,
    )
    prompt_segment = _prompt_segment_payload(prompt_coordinates, prompt_token_count)
    return {
        "variant": TRAJECTORY_VARIANT_POOL_BEFORE_PCA,
        "raw_point_count": int(response_hidden_states.size(0)),
        "pooled_point_count": int(pooled_hidden_states.size(0)),
        "display_point_count": int(pooled_hidden_states.size(0)) + int(prompt_segment is not None),
        "segment_mode": "fixed_size",
        "segment_size": max(1, int(mean_pool_size)),
        "coordinates": coordinates.numpy().tolist(),
        "prompt_segment": prompt_segment,
        "explained_variance_ratio": explained_variance_ratio,
        "point_mapping": _segment_mapping_payload(spans, prompt_token_count),
    }


def build_pca_before_mean_pool_payload(
    response_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor | None,
    prompt_token_count: int,
    mean_pool_size: int,
) -> dict[str, Any]:
    prompt_coordinates, raw_coordinates, explained_variance_ratio = project_sequence_with_prompt_context(
        response_hidden_states,
        prompt_hidden_states,
    )
    spans = build_fixed_size_spans(int(response_hidden_states.size(0)), mean_pool_size)
    pooled_coordinates, spans = mean_pool_sequence_by_spans(raw_coordinates, spans)
    prompt_segment = _prompt_segment_payload(prompt_coordinates, prompt_token_count)
    return {
        "variant": TRAJECTORY_VARIANT_PCA_BEFORE_POOL,
        "raw_point_count": int(response_hidden_states.size(0)),
        "pooled_point_count": int(pooled_coordinates.size(0)),
        "display_point_count": int(pooled_coordinates.size(0)) + int(prompt_segment is not None),
        "segment_mode": "fixed_size",
        "segment_size": max(1, int(mean_pool_size)),
        "raw_coordinates": raw_coordinates.numpy().tolist(),
        "coordinates": pooled_coordinates.numpy().tolist(),
        "prompt_segment": prompt_segment,
        "explained_variance_ratio": explained_variance_ratio,
        "point_mapping": _segment_mapping_payload(spans, prompt_token_count),
    }


def build_newline_mean_pool_before_pca_payload(
    response_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor | None,
    prompt_token_count: int,
    response_token_text_pieces: list[str],
) -> dict[str, Any]:
    spans = build_newline_spans(response_token_text_pieces)
    pooled_hidden_states, spans = mean_pool_sequence_by_spans(response_hidden_states, spans)
    prompt_coordinates, coordinates, explained_variance_ratio = project_sequence_with_prompt_context(
        pooled_hidden_states,
        prompt_hidden_states,
    )
    prompt_segment = _prompt_segment_payload(prompt_coordinates, prompt_token_count)
    return {
        "variant": TRAJECTORY_VARIANT_NEWLINE_POOL_BEFORE_PCA,
        "raw_point_count": int(response_hidden_states.size(0)),
        "pooled_point_count": int(pooled_hidden_states.size(0)),
        "display_point_count": int(pooled_hidden_states.size(0)) + int(prompt_segment is not None),
        "segment_mode": "newline",
        "coordinates": coordinates.numpy().tolist(),
        "prompt_segment": prompt_segment,
        "explained_variance_ratio": explained_variance_ratio,
        "point_mapping": _segment_mapping_payload(spans, prompt_token_count),
    }


def build_pca_before_newline_mean_pool_payload(
    response_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor | None,
    prompt_token_count: int,
    response_token_text_pieces: list[str],
) -> dict[str, Any]:
    prompt_coordinates, raw_coordinates, explained_variance_ratio = project_sequence_with_prompt_context(
        response_hidden_states,
        prompt_hidden_states,
    )
    spans = build_newline_spans(response_token_text_pieces)
    pooled_coordinates, spans = mean_pool_sequence_by_spans(raw_coordinates, spans)
    prompt_segment = _prompt_segment_payload(prompt_coordinates, prompt_token_count)
    return {
        "variant": TRAJECTORY_VARIANT_PCA_BEFORE_NEWLINE_POOL,
        "raw_point_count": int(response_hidden_states.size(0)),
        "pooled_point_count": int(pooled_coordinates.size(0)),
        "display_point_count": int(pooled_coordinates.size(0)) + int(prompt_segment is not None),
        "segment_mode": "newline",
        "raw_coordinates": raw_coordinates.numpy().tolist(),
        "coordinates": pooled_coordinates.numpy().tolist(),
        "prompt_segment": prompt_segment,
        "explained_variance_ratio": explained_variance_ratio,
        "point_mapping": _segment_mapping_payload(spans, prompt_token_count),
    }


def build_stride_after_pca_payload(
    response_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor | None,
    prompt_token_count: int,
    stride_k: int,
) -> dict[str, Any]:
    prompt_coordinates, raw_coordinates, explained_variance_ratio = project_sequence_with_prompt_context(
        response_hidden_states,
        prompt_hidden_states,
    )
    selected_indices = take_stride_indices(int(response_hidden_states.size(0)), stride_k)
    if selected_indices:
        coordinates = raw_coordinates[selected_indices]
    else:
        coordinates = raw_coordinates
    prompt_segment = _prompt_segment_payload(prompt_coordinates, prompt_token_count)
    return {
        "variant": TRAJECTORY_VARIANT_STRIDE,
        "raw_point_count": int(response_hidden_states.size(0)),
        "selected_point_count": int(coordinates.size(0)),
        "display_point_count": int(coordinates.size(0)) + int(prompt_segment is not None),
        "stride_k": max(1, int(stride_k)),
        "raw_coordinates": raw_coordinates.numpy().tolist(),
        "coordinates": coordinates.numpy().tolist(),
        "prompt_segment": prompt_segment,
        "selected_raw_indices": selected_indices,
        "selected_full_indices": [prompt_token_count + index for index in selected_indices],
        "explained_variance_ratio": explained_variance_ratio,
        "point_mapping": [
            {
                "projected_index": projected_index,
                "raw_index": raw_index,
                "full_index": prompt_token_count + raw_index,
            }
            for projected_index, raw_index in enumerate(selected_indices)
        ],
    }


def _prepare_question_shared_entries(answer_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared_entries: list[dict[str, Any]] = []
    for answer_entry in sorted(answer_entries, key=lambda item: int(item["answer_index"])):
        response_hidden_states = answer_entry["response_hidden_states"].detach().to(torch.float32)
        if response_hidden_states.ndim != 2 or response_hidden_states.size(0) == 0:
            continue
        prompt_hidden_states = summarize_prompt_hidden_states(
            answer_entry.get("prompt_hidden_states"),
            hidden_size=int(response_hidden_states.size(-1)),
        )
        prepared_entry = dict(answer_entry)
        prepared_entry["response_hidden_states"] = response_hidden_states
        prepared_entry["prompt_hidden_states"] = prompt_hidden_states
        prepared_entries.append(prepared_entry)
    return prepared_entries


def _project_shared_sequences(
    sequences: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[float]]:
    if not sequences:
        return [], [0.0, 0.0]

    stacked = torch.cat(sequences, dim=0)
    projected, explained_variance_ratio = project_hidden_states_pca(stacked)

    projected_sequences: list[torch.Tensor] = []
    start = 0
    for sequence in sequences:
        end = start + int(sequence.size(0))
        projected_sequences.append(projected[start:end])
        start = end
    return projected_sequences, explained_variance_ratio


def _project_shared_sequences_with_prompt_context(
    sequences: list[torch.Tensor],
    prompt_hidden_states_list: list[torch.Tensor | None],
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float]]:
    if not sequences:
        return [], [], [0.0, 0.0]

    combined_sequences: list[torch.Tensor] = []
    has_prompt_segment: list[bool] = []
    for sequence, prompt_hidden_states in zip(sequences, prompt_hidden_states_list):
        sequence = sequence.detach().to(torch.float32)
        prompt_segment = summarize_prompt_hidden_states(
            prompt_hidden_states,
            hidden_size=int(sequence.size(-1)),
        )
        if prompt_segment.size(0) > 0:
            combined_sequences.append(torch.cat([prompt_segment, sequence], dim=0))
            has_prompt_segment.append(True)
        else:
            combined_sequences.append(sequence)
            has_prompt_segment.append(False)

    projected_combined_sequences, explained_variance_ratio = _project_shared_sequences(combined_sequences)
    prompt_coordinates_per_sequence: list[torch.Tensor] = []
    projected_sequences: list[torch.Tensor] = []
    for combined_projected, has_prompt in zip(projected_combined_sequences, has_prompt_segment):
        if has_prompt:
            prompt_coordinates_per_sequence.append(combined_projected[:1])
            projected_sequences.append(combined_projected[1:])
        else:
            prompt_coordinates_per_sequence.append(torch.zeros((0, 2), dtype=torch.float32))
            projected_sequences.append(combined_projected)
    return prompt_coordinates_per_sequence, projected_sequences, explained_variance_ratio


def build_question_shared_pca_payload(answer_entries: list[dict[str, Any]]) -> dict[str, Any]:
    prepared_entries = _prepare_question_shared_entries(answer_entries)
    prompt_coordinates_per_answer, projected_sequences, explained_variance_ratio = _project_shared_sequences_with_prompt_context(
        [entry["response_hidden_states"] for entry in prepared_entries],
        [entry["prompt_hidden_states"] for entry in prepared_entries],
    )
    answers_payload: list[dict[str, Any]] = []
    for answer_entry, prompt_coordinates, projected in zip(
        prepared_entries,
        prompt_coordinates_per_answer,
        projected_sequences,
    ):
        prompt_token_count = int(answer_entry["prompt_token_count"])
        prompt_segment = _prompt_segment_payload(prompt_coordinates, prompt_token_count)
        answers_payload.append(
            {
                "answer_index": int(answer_entry["answer_index"]),
                "correct": bool(answer_entry["correct"]),
                "response_point_count": int(projected.size(0)),
                "display_point_count": int(projected.size(0)) + int(prompt_segment is not None),
                "coordinates": projected.numpy().tolist(),
                "prompt_segment": prompt_segment,
                "point_mapping": _token_mapping_payload(int(projected.size(0)), prompt_token_count),
            }
        )
    return {
        "variant": TRAJECTORY_VARIANT_QUESTION_SHARED_PCA,
        "explained_variance_ratio": explained_variance_ratio,
        "answers": answers_payload,
    }


def build_question_shared_mean_pool_before_pca_payload(
    answer_entries: list[dict[str, Any]],
    mean_pool_size: int,
) -> dict[str, Any]:
    prepared_entries = _prepare_question_shared_entries(answer_entries)
    pooled_sequences: list[torch.Tensor] = []
    pooled_spans_per_answer: list[list[tuple[int, int]]] = []
    for answer_entry in prepared_entries:
        spans = build_fixed_size_spans(int(answer_entry["response_hidden_states"].size(0)), mean_pool_size)
        pooled_hidden_states, spans = mean_pool_sequence_by_spans(answer_entry["response_hidden_states"], spans)
        pooled_sequences.append(pooled_hidden_states)
        pooled_spans_per_answer.append(spans)
    prompt_coordinates_per_answer, projected_sequences, explained_variance_ratio = _project_shared_sequences_with_prompt_context(
        pooled_sequences,
        [entry["prompt_hidden_states"] for entry in prepared_entries],
    )
    answers_payload: list[dict[str, Any]] = []
    for answer_entry, spans, prompt_coordinates, projected in zip(
        prepared_entries,
        pooled_spans_per_answer,
        prompt_coordinates_per_answer,
        projected_sequences,
    ):
        prompt_segment = _prompt_segment_payload(prompt_coordinates, int(answer_entry["prompt_token_count"]))
        answers_payload.append(
            {
                "answer_index": int(answer_entry["answer_index"]),
                "correct": bool(answer_entry["correct"]),
                "raw_point_count": int(answer_entry["response_hidden_states"].size(0)),
                "pooled_point_count": int(projected.size(0)),
                "display_point_count": int(projected.size(0)) + int(prompt_segment is not None),
                "segment_mode": "fixed_size",
                "segment_size": max(1, int(mean_pool_size)),
                "coordinates": projected.numpy().tolist(),
                "prompt_segment": prompt_segment,
                "point_mapping": _segment_mapping_payload(spans, int(answer_entry["prompt_token_count"])),
            }
        )
    return {
        "variant": TRAJECTORY_VARIANT_QUESTION_SHARED_POOL_BEFORE_PCA,
        "explained_variance_ratio": explained_variance_ratio,
        "answers": answers_payload,
    }


def build_question_shared_pca_before_mean_pool_payload(
    answer_entries: list[dict[str, Any]],
    mean_pool_size: int,
) -> dict[str, Any]:
    prepared_entries = _prepare_question_shared_entries(answer_entries)
    prompt_coordinates_per_answer, projected_sequences, explained_variance_ratio = _project_shared_sequences_with_prompt_context(
        [entry["response_hidden_states"] for entry in prepared_entries],
        [entry["prompt_hidden_states"] for entry in prepared_entries],
    )
    answers_payload: list[dict[str, Any]] = []
    for answer_entry, prompt_coordinates, raw_coordinates in zip(
        prepared_entries,
        prompt_coordinates_per_answer,
        projected_sequences,
    ):
        spans = build_fixed_size_spans(int(raw_coordinates.size(0)), mean_pool_size)
        pooled_coordinates, spans = mean_pool_sequence_by_spans(raw_coordinates, spans)
        prompt_segment = _prompt_segment_payload(prompt_coordinates, int(answer_entry["prompt_token_count"]))
        answers_payload.append(
            {
                "answer_index": int(answer_entry["answer_index"]),
                "correct": bool(answer_entry["correct"]),
                "raw_point_count": int(raw_coordinates.size(0)),
                "pooled_point_count": int(pooled_coordinates.size(0)),
                "display_point_count": int(pooled_coordinates.size(0)) + int(prompt_segment is not None),
                "segment_mode": "fixed_size",
                "segment_size": max(1, int(mean_pool_size)),
                "raw_coordinates": raw_coordinates.numpy().tolist(),
                "coordinates": pooled_coordinates.numpy().tolist(),
                "prompt_segment": prompt_segment,
                "point_mapping": _segment_mapping_payload(spans, int(answer_entry["prompt_token_count"])),
            }
        )
    return {
        "variant": TRAJECTORY_VARIANT_QUESTION_SHARED_PCA_BEFORE_POOL,
        "explained_variance_ratio": explained_variance_ratio,
        "answers": answers_payload,
    }


def build_question_shared_newline_mean_pool_before_pca_payload(
    answer_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    prepared_entries = _prepare_question_shared_entries(answer_entries)
    pooled_sequences: list[torch.Tensor] = []
    pooled_spans_per_answer: list[list[tuple[int, int]]] = []
    for answer_entry in prepared_entries:
        spans = build_newline_spans(answer_entry["response_token_text_pieces"])
        pooled_hidden_states, spans = mean_pool_sequence_by_spans(answer_entry["response_hidden_states"], spans)
        pooled_sequences.append(pooled_hidden_states)
        pooled_spans_per_answer.append(spans)
    prompt_coordinates_per_answer, projected_sequences, explained_variance_ratio = _project_shared_sequences_with_prompt_context(
        pooled_sequences,
        [entry["prompt_hidden_states"] for entry in prepared_entries],
    )
    answers_payload: list[dict[str, Any]] = []
    for answer_entry, spans, prompt_coordinates, projected in zip(
        prepared_entries,
        pooled_spans_per_answer,
        prompt_coordinates_per_answer,
        projected_sequences,
    ):
        prompt_segment = _prompt_segment_payload(prompt_coordinates, int(answer_entry["prompt_token_count"]))
        answers_payload.append(
            {
                "answer_index": int(answer_entry["answer_index"]),
                "correct": bool(answer_entry["correct"]),
                "raw_point_count": int(answer_entry["response_hidden_states"].size(0)),
                "pooled_point_count": int(projected.size(0)),
                "display_point_count": int(projected.size(0)) + int(prompt_segment is not None),
                "segment_mode": "newline",
                "coordinates": projected.numpy().tolist(),
                "prompt_segment": prompt_segment,
                "point_mapping": _segment_mapping_payload(spans, int(answer_entry["prompt_token_count"])),
            }
        )
    return {
        "variant": TRAJECTORY_VARIANT_QUESTION_SHARED_NEWLINE_POOL_BEFORE_PCA,
        "explained_variance_ratio": explained_variance_ratio,
        "answers": answers_payload,
    }


def build_question_shared_pca_before_newline_mean_pool_payload(
    answer_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    prepared_entries = _prepare_question_shared_entries(answer_entries)
    prompt_coordinates_per_answer, projected_sequences, explained_variance_ratio = _project_shared_sequences_with_prompt_context(
        [entry["response_hidden_states"] for entry in prepared_entries],
        [entry["prompt_hidden_states"] for entry in prepared_entries],
    )
    answers_payload: list[dict[str, Any]] = []
    for answer_entry, prompt_coordinates, raw_coordinates in zip(
        prepared_entries,
        prompt_coordinates_per_answer,
        projected_sequences,
    ):
        spans = build_newline_spans(answer_entry["response_token_text_pieces"])
        pooled_coordinates, spans = mean_pool_sequence_by_spans(raw_coordinates, spans)
        prompt_segment = _prompt_segment_payload(prompt_coordinates, int(answer_entry["prompt_token_count"]))
        answers_payload.append(
            {
                "answer_index": int(answer_entry["answer_index"]),
                "correct": bool(answer_entry["correct"]),
                "raw_point_count": int(raw_coordinates.size(0)),
                "pooled_point_count": int(pooled_coordinates.size(0)),
                "display_point_count": int(pooled_coordinates.size(0)) + int(prompt_segment is not None),
                "segment_mode": "newline",
                "raw_coordinates": raw_coordinates.numpy().tolist(),
                "coordinates": pooled_coordinates.numpy().tolist(),
                "prompt_segment": prompt_segment,
                "point_mapping": _segment_mapping_payload(spans, int(answer_entry["prompt_token_count"])),
            }
        )
    return {
        "variant": TRAJECTORY_VARIANT_QUESTION_SHARED_PCA_BEFORE_NEWLINE_POOL,
        "explained_variance_ratio": explained_variance_ratio,
        "answers": answers_payload,
    }


def build_raw_state_mapping_payload(
    prompt_token_ids: list[int],
    response_token_ids: list[int],
    prompt_tokens: list[str],
    response_tokens: list[str],
) -> dict[str, Any]:
    full_token_ids = prompt_token_ids + response_token_ids
    full_tokens = prompt_tokens + response_tokens
    points: list[dict[str, Any]] = []
    prompt_count = len(prompt_token_ids)
    for full_index, (token_id, token_text) in enumerate(zip(full_token_ids, full_tokens)):
        is_prompt = full_index < prompt_count
        segment_index = full_index if is_prompt else full_index - prompt_count
        points.append(
            {
                "full_index": full_index,
                "segment": "prompt" if is_prompt else "response",
                "segment_index": segment_index,
                "token_id": token_id,
                "token_text": token_text,
            }
        )
    return {
        "prompt_point_count": prompt_count,
        "response_point_count": len(response_token_ids),
        "full_point_count": len(full_token_ids),
        "points": points,
    }


def save_answer_artifacts(
    answer_dir: Path,
    save_dtype: str,
    full_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor,
    response_hidden_states: torch.Tensor,
    prompt_token_ids: list[int],
    response_token_ids: list[int],
    prompt_tokens: list[str],
    response_tokens: list[str],
    response_token_text_pieces: list[str],
    mean_pool_size: int,
    stride_k: int,
    save_trajectory_projections: bool = True,
    save_full_hidden_state: bool = True,
    shared_prompt_hidden_state_file: str | None = None,
) -> AnswerArtifacts:
    """Persist tensors, raw token mapping, and all per-answer projected trajectory variants."""

    full_hidden_path = answer_dir / "full_hidden_states.pt"
    prompt_hidden_path = answer_dir / "prompt_hidden_states.pt"
    response_hidden_path = answer_dir / "response_hidden_states.pt"
    raw_state_mapping_path = answer_dir / "raw_state_mapping.json"

    full_hidden_state_file: str | None = None
    if save_full_hidden_state:
        torch.save(_convert_tensor_dtype(full_hidden_states.cpu(), save_dtype), full_hidden_path)
        full_hidden_state_file = str(full_hidden_path)

    prompt_hidden_state_file = shared_prompt_hidden_state_file
    if prompt_hidden_state_file is None:
        torch.save(_convert_tensor_dtype(prompt_hidden_states.cpu(), save_dtype), prompt_hidden_path)
        prompt_hidden_state_file = str(prompt_hidden_path)

    torch.save(_convert_tensor_dtype(response_hidden_states.cpu(), save_dtype), response_hidden_path)

    raw_state_mapping_payload = build_raw_state_mapping_payload(
        prompt_token_ids=prompt_token_ids,
        response_token_ids=response_token_ids,
        prompt_tokens=prompt_tokens,
        response_tokens=response_tokens,
    )
    raw_state_mapping_path.write_text(
        json.dumps(raw_state_mapping_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    trajectory_projection_files: dict[str, str] = {}
    trajectory_projection_summaries: dict[str, dict[str, Any]] = {}
    if save_trajectory_projections:
        prompt_token_count = len(prompt_token_ids)
        trajectory_root = answer_dir / "trajectory_projections"
        before_dir = trajectory_root / TRAJECTORY_GROUP_MEAN_POOL_BEFORE
        for directory in (before_dir,):
            directory.mkdir(parents=True, exist_ok=True)

        trajectory_payloads = {
            TRAJECTORY_VARIANT_POOL_BEFORE_PCA: build_mean_pool_before_pca_payload(
                response_hidden_states=response_hidden_states,
                prompt_hidden_states=prompt_hidden_states,
                prompt_token_count=prompt_token_count,
                mean_pool_size=mean_pool_size,
            ),
            TRAJECTORY_VARIANT_NEWLINE_POOL_BEFORE_PCA: build_newline_mean_pool_before_pca_payload(
                response_hidden_states=response_hidden_states,
                prompt_hidden_states=prompt_hidden_states,
                prompt_token_count=prompt_token_count,
                response_token_text_pieces=response_token_text_pieces,
            ),
        }

        for variant_name, payload in trajectory_payloads.items():
            if variant_name in (
                TRAJECTORY_VARIANT_POOL_BEFORE_PCA,
                TRAJECTORY_VARIANT_NEWLINE_POOL_BEFORE_PCA,
            ):
                payload_path = before_dir / f"{variant_name}.json"
            payload_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            trajectory_projection_files[variant_name] = str(payload_path)
            trajectory_projection_summaries[variant_name] = {
                "explained_variance_ratio": payload.get("explained_variance_ratio", []),
            }

    return AnswerArtifacts(
        full_hidden_state_file=full_hidden_state_file,
        prompt_hidden_state_file=prompt_hidden_state_file,
        response_hidden_state_file=str(response_hidden_path),
        raw_state_mapping_file=str(raw_state_mapping_path),
        trajectory_projection_files=trajectory_projection_files,
        trajectory_projection_summaries=trajectory_projection_summaries,
    )
