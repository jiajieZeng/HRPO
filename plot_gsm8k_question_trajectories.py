"""Plot per-question multi-answer trajectories with PCA, t-SNE, and UMAP."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

try:
    import umap
except ImportError:  # pragma: no cover - optional dependency
    umap = None

try:
    from sklearn.manifold import TSNE, trustworthiness
except ImportError:  # pragma: no cover - optional dependency
    TSNE = None
    trustworthiness = None

from gsm8k_analysis.analysis import (
    build_fixed_size_spans,
    build_newline_spans,
    mean_pool_sequence_by_spans,
    project_hidden_states_pca,
    summarize_prompt_hidden_states,
)
from gsm8k_analysis.visualization import plot_question_answer_trajectories


ProjectionMethod = Literal["pca", "tsne", "umap"]


@dataclass(frozen=True, slots=True)
class VariantSpec:
    name: str
    shared: bool
    sequence_mode: Literal["raw", "fixed_pool", "newline_pool", "newline_endpoints"]
    postprocess_mode: Literal["none", "fixed_pool", "newline_pool"]


VARIANT_SPECS: tuple[VariantSpec, ...] = (
    VariantSpec("mean_pool_before", False, "fixed_pool", "none"),
    VariantSpec("newline_mean_pool_before", False, "newline_pool", "none"),
    VariantSpec("question_shared_mean_pool_before", True, "fixed_pool", "none"),
    VariantSpec("question_shared_newline_mean_pool_before", True, "newline_pool", "none"),
    VariantSpec("newline_endpoint_points", False, "newline_endpoints", "none"),
    VariantSpec("question_shared_newline_endpoint_points", True, "newline_endpoints", "none"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot saved multi-answer trajectories.")
    parser.add_argument("--analysis_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--arrow_step", type=int, default=1)
    parser.add_argument("--coordinate_smooth_window", type=int, default=5)
    parser.add_argument("--coordinate_smooth_rounds", type=int, default=2)
    parser.add_argument("--projection_methods", nargs="+", choices=["pca", "tsne", "umap"], default=["pca", "tsne", "umap"])
    parser.add_argument("--include_footer_metrics", action="store_true", default=True)
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _clean_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.png"):
        path.unlink()
    manifest = output_dir / "plot_manifest.json"
    if manifest.exists():
        manifest.unlink()


def _safe_trustworthiness(original: np.ndarray, embedded: np.ndarray) -> float:
    if trustworthiness is None:
        return 1.0
    n_samples = int(original.shape[0])
    if n_samples <= 2:
        return 1.0
    k = max(1, min(5, (n_samples - 1) // 2))
    if k <= 0:
        return 1.0
    return float(trustworthiness(original, embedded, n_neighbors=k))


def _pca_evr_sum(hidden_states: torch.Tensor) -> float:
    _, explained_variance_ratio = project_hidden_states_pca(hidden_states)
    return float(sum(explained_variance_ratio[:2]))


def _project_pca(sequence: torch.Tensor) -> tuple[np.ndarray, dict[str, float]]:
    coordinates, explained_variance_ratio = project_hidden_states_pca(sequence)
    metrics = {
        "retain": float(sum(explained_variance_ratio[:2])),
        "loss": float(max(0.0, 1.0 - sum(explained_variance_ratio[:2]))),
        "trust": _safe_trustworthiness(sequence.numpy(), coordinates.numpy()),
    }
    return coordinates.numpy(), metrics


def _project_tsne(sequence: torch.Tensor) -> tuple[np.ndarray, dict[str, float]]:
    if TSNE is None:
        raise ImportError("scikit-learn is not installed, but projection method 'tsne' was requested.")
    x = sequence.numpy()
    if x.shape[0] <= 2:
        coords, _ = project_hidden_states_pca(sequence)
        embedded = coords.numpy()
    else:
        perplexity = max(1.0, min(30.0, float(x.shape[0] - 1) / 3.0))
        embedded = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=0,
            max_iter=500,
            n_iter_without_progress=100,
        ).fit_transform(x)
    trust = _safe_trustworthiness(x, embedded)
    return embedded, {"retain": trust, "loss": 1.0 - trust}


def _project_umap(sequence: torch.Tensor) -> tuple[np.ndarray, dict[str, float]]:
    if umap is None:
        raise ImportError("umap is not installed, but projection method 'umap' was requested.")
    x = sequence.numpy()
    if x.shape[0] <= 2:
        coords, _ = project_hidden_states_pca(sequence)
        embedded = coords.numpy()
    else:
        n_neighbors = max(2, min(15, x.shape[0] - 1))
        embedded = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            metric="euclidean",
            random_state=0,
            transform_seed=0,
        ).fit_transform(x)
    trust = _safe_trustworthiness(x, embedded)
    return embedded, {"retain": trust, "loss": 1.0 - trust}


def _project_sequence(sequence: torch.Tensor, method: ProjectionMethod) -> tuple[np.ndarray, dict[str, float]]:
    if method == "pca":
        return _project_pca(sequence)
    if method == "tsne":
        return _project_tsne(sequence)
    return _project_umap(sequence)


def _project_shared_sequences(
    sequences: list[torch.Tensor],
    method: ProjectionMethod,
) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    if not sequences:
        return [], []
    stacked = torch.cat(sequences, dim=0)
    if method == "pca":
        projected, global_metrics = _project_pca(stacked)
    elif method == "tsne":
        projected, global_metrics = _project_tsne(stacked)
    else:
        projected, global_metrics = _project_umap(stacked)

    outputs: list[np.ndarray] = []
    metrics: list[dict[str, float]] = []
    start = 0
    for sequence in sequences:
        end = start + int(sequence.size(0))
        coordinates = projected[start:end]
        outputs.append(coordinates)
        trust = _safe_trustworthiness(sequence.numpy(), coordinates)
        if method == "pca":
            metrics.append(
                {
                    "retain": float(global_metrics["retain"]),
                    "loss": float(global_metrics["loss"]),
                    "trust": trust,
                }
            )
        else:
            metrics.append({"retain": trust, "loss": 1.0 - trust})
        start = end
    return outputs, metrics


def _endpoint_indices_from_spans(spans: list[tuple[int, int]]) -> list[int]:
    indices = [max(0, end - 1) for _, end in spans if end > 0]
    deduped: list[int] = []
    for index in indices:
        if not deduped or deduped[-1] != index:
            deduped.append(index)
    return deduped


def _select_sequence_by_indices(sequence: torch.Tensor, indices: list[int]) -> torch.Tensor:
    if not indices:
        return sequence.new_zeros((0, sequence.size(-1)))
    return sequence[indices]


def _coordinates_by_spans(coordinates: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    tensor = torch.from_numpy(coordinates.astype(np.float32))
    pooled, _ = mean_pool_sequence_by_spans(tensor, spans)
    return pooled.numpy()


def _coordinates_by_indices(coordinates: np.ndarray, indices: list[int]) -> np.ndarray:
    if not indices:
        return np.zeros((0, 2), dtype=np.float32)
    return coordinates[indices]


def _prepend_prompt_segment(
    sequence: torch.Tensor,
    prompt_hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_segment = summarize_prompt_hidden_states(
        prompt_hidden_states,
        hidden_size=int(sequence.size(-1)),
    )
    if prompt_segment.size(0) == 0:
        return sequence, prompt_segment
    return torch.cat([prompt_segment, sequence], dim=0), prompt_segment


def _variant_input_sequence(
    response_hidden_states: torch.Tensor,
    prompt_hidden_states: torch.Tensor,
    response_token_text_pieces: list[str],
    mean_pool_size: int,
    sequence_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    fixed_spans = build_fixed_size_spans(int(response_hidden_states.size(0)), mean_pool_size)
    newline_spans = build_newline_spans(response_token_text_pieces)
    if sequence_mode == "fixed_pool":
        pooled, spans = mean_pool_sequence_by_spans(response_hidden_states, fixed_spans)
        return _prepend_prompt_segment(pooled, prompt_hidden_states)
    if sequence_mode == "newline_pool":
        pooled, spans = mean_pool_sequence_by_spans(response_hidden_states, newline_spans)
        return _prepend_prompt_segment(pooled, prompt_hidden_states)
    if sequence_mode == "newline_endpoints":
        endpoint_indices = _endpoint_indices_from_spans(newline_spans)
        selected = _select_sequence_by_indices(response_hidden_states, endpoint_indices)
        return _prepend_prompt_segment(selected, prompt_hidden_states)
    return _prepend_prompt_segment(response_hidden_states, prompt_hidden_states)


def _display_coordinates_and_source(
    prompt_segment: torch.Tensor,
    response_hidden_states: torch.Tensor,
    response_token_text_pieces: list[str],
    mean_pool_size: int,
    postprocess_mode: str,
    raw_coordinates: np.ndarray,
) -> tuple[np.ndarray, torch.Tensor]:
    prompt_coordinates = np.zeros((0, 2), dtype=np.float32)
    response_raw_coordinates = raw_coordinates
    if prompt_segment.size(0) > 0 and raw_coordinates.shape[0] > 0:
        prompt_coordinates = raw_coordinates[:1]
        response_raw_coordinates = raw_coordinates[1:]

    fixed_spans = build_fixed_size_spans(int(response_hidden_states.size(0)), mean_pool_size)
    newline_spans = build_newline_spans(response_token_text_pieces)
    if postprocess_mode == "fixed_pool":
        coordinates = _coordinates_by_spans(response_raw_coordinates, fixed_spans)
        source, _ = mean_pool_sequence_by_spans(response_hidden_states, fixed_spans)
    elif postprocess_mode == "newline_pool":
        coordinates = _coordinates_by_spans(response_raw_coordinates, newline_spans)
        source, _ = mean_pool_sequence_by_spans(response_hidden_states, newline_spans)
    else:
        coordinates = response_raw_coordinates
        source = response_hidden_states

    if prompt_segment.size(0) == 0:
        return coordinates, source
    if coordinates.size == 0:
        return prompt_coordinates, prompt_segment
    return np.concatenate([prompt_coordinates, coordinates], axis=0), torch.cat([prompt_segment, source], dim=0)


def _footer_line(answer_index: int, correct: bool, method: ProjectionMethod, metrics: dict[str, float]) -> str:
    if method == "pca":
        trust = float(metrics.get("trust", 1.0))
        return (
            f"A{answer_index} {'correct' if correct else 'wrong'} "
            f"retain={metrics['retain']:.4f}(EVR) loss={metrics['loss']:.4f} trust={trust:.4f}"
        )
    return (
        f"A{answer_index} {'correct' if correct else 'wrong'} "
        f"retain={metrics['retain']:.4f}(trust) loss={metrics['loss']:.4f}"
    )


def _load_answer_inputs(question_record: dict) -> list[dict]:
    answers = []
    for answer_record in sorted(question_record["answers"], key=lambda item: int(item["answer_index"])):
        response_hidden_states = torch.load(
            answer_record["hidden_state_artifacts"]["response_hidden_state_file"],
            map_location="cpu",
        ).to(torch.float32)
        prompt_hidden_state_file = answer_record["hidden_state_artifacts"].get("prompt_hidden_state_file")
        if prompt_hidden_state_file:
            prompt_hidden_states = torch.load(prompt_hidden_state_file, map_location="cpu").to(torch.float32)
        else:
            prompt_hidden_states = torch.zeros((0, response_hidden_states.size(-1)), dtype=torch.float32)
        answers.append(
            {
                "answer_index": int(answer_record["answer_index"]),
                "correct": bool(answer_record["correct"]),
                "prompt_hidden_states": prompt_hidden_states,
                "response_hidden_states": response_hidden_states,
                "response_token_text_pieces": list(answer_record.get("response_token_text_pieces", [])),
            }
        )
    return answers


def _build_variant_trajectories(
    answers: list[dict],
    variant: VariantSpec,
    method: ProjectionMethod,
    mean_pool_size: int,
) -> tuple[list[dict[str, object]], list[str]]:
    if variant.shared:
        source_sequences: list[torch.Tensor] = []
        answer_inputs: list[dict] = []
        for answer in answers:
            source_sequence, prompt_segment = _variant_input_sequence(
                answer["response_hidden_states"],
                answer["prompt_hidden_states"],
                answer["response_token_text_pieces"],
                mean_pool_size,
                variant.sequence_mode,
            )
            answer_inputs.append(
                {
                    "answer": answer,
                    "source_sequence": source_sequence,
                    "prompt_segment": prompt_segment,
                }
            )
            source_sequences.append(source_sequence)

        shared_coordinates, shared_metrics = _project_shared_sequences(source_sequences, method)
        trajectories: list[dict[str, object]] = []
        footer_lines: list[str] = []
        for answer_input, raw_coordinates, metrics in zip(answer_inputs, shared_coordinates, shared_metrics):
            answer = answer_input["answer"]
            if variant.postprocess_mode == "none":
                display_coordinates = raw_coordinates
                source_for_metrics = answer_input["source_sequence"]
            else:
                display_coordinates, source_for_metrics = _display_coordinates_and_source(
                    answer_input["prompt_segment"],
                    answer["response_hidden_states"],
                    answer["response_token_text_pieces"],
                    mean_pool_size,
                    variant.postprocess_mode,
                    raw_coordinates,
                )
                if method == "pca":
                    retain = _pca_evr_sum(source_for_metrics)
                    metrics = {
                        "retain": retain,
                        "loss": max(0.0, 1.0 - retain),
                        "trust": _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates),
                    }
                else:
                    trust = _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates)
                    metrics = {"retain": trust, "loss": 1.0 - trust}

            if len(display_coordinates) == 0:
                continue
            trajectories.append(
                {
                    "answer_index": answer["answer_index"],
                    "correct": answer["correct"],
                    "coordinates": display_coordinates.tolist(),
                }
            )
            footer_lines.append(_footer_line(answer["answer_index"], answer["correct"], method, metrics))
        return trajectories, footer_lines

    trajectories = []
    footer_lines = []
    for answer in answers:
        source_sequence, prompt_segment = _variant_input_sequence(
            answer["response_hidden_states"],
            answer["prompt_hidden_states"],
            answer["response_token_text_pieces"],
            mean_pool_size,
            variant.sequence_mode,
        )
        raw_coordinates, metrics = _project_sequence(source_sequence, method)
        if variant.postprocess_mode == "none":
            display_coordinates = raw_coordinates
            source_for_metrics = source_sequence
        else:
            display_coordinates, source_for_metrics = _display_coordinates_and_source(
                prompt_segment,
                answer["response_hidden_states"],
                answer["response_token_text_pieces"],
                mean_pool_size,
                variant.postprocess_mode,
                raw_coordinates,
            )
            if method == "pca":
                retain = _pca_evr_sum(source_for_metrics)
                metrics = {
                    "retain": retain,
                    "loss": max(0.0, 1.0 - retain),
                    "trust": _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates),
                }
            else:
                trust = _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates)
                metrics = {"retain": trust, "loss": 1.0 - trust}

        if len(display_coordinates) == 0:
            continue
        trajectories.append(
            {
                "answer_index": answer["answer_index"],
                "correct": answer["correct"],
                "coordinates": display_coordinates.tolist(),
            }
        )
        footer_lines.append(_footer_line(answer["answer_index"], answer["correct"], method, metrics))
    return trajectories, footer_lines


def main() -> None:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir)
    payload = _load_json(analysis_dir / "summary.json")
    summary = payload["summary"]
    mean_pool_size = int(summary["trajectory_processing"]["mean_pool_size"])
    output_dir = Path(args.output_dir) if args.output_dir else analysis_dir / "trajectory_plots"
    _clean_output_dir(output_dir)

    generated_plots: list[dict[str, str]] = []
    for question_record in payload["questions"]:
        question_index = int(question_record["question_index"])
        dataset_index = int(question_record["dataset_index"])
        reference_answer = question_record["reference_answer"]
        answers = _load_answer_inputs(question_record)

        for variant in VARIANT_SPECS:
            for method in args.projection_methods:
                trajectories, footer_lines = _build_variant_trajectories(
                    answers=answers,
                    variant=variant,
                    method=method,
                    mean_pool_size=mean_pool_size,
                )
                trajectories = [trajectory for trajectory in trajectories if trajectory["coordinates"]]
                if not trajectories:
                    continue
                output_path = output_dir / (
                    f"question_{question_index:05d}_dataset_{dataset_index:05d}_{variant.name}_{method}_traj_08.png"
                )
                title = (
                    f"Q{question_index:05d} dataset_idx={dataset_index} "
                    f"{variant.name} {method} ref={reference_answer} traj=8"
                )
                plot_question_answer_trajectories(
                    trajectories=trajectories,
                    output_path=output_path,
                    title=title,
                    arrow_step=max(1, args.arrow_step),
                    smooth_window=max(1, args.coordinate_smooth_window),
                    smooth_rounds=max(0, args.coordinate_smooth_rounds),
                    footer_lines=footer_lines if args.include_footer_metrics else None,
                )
                generated_plots.append(
                    {
                        "question_index": str(question_index),
                        "dataset_index": str(dataset_index),
                        "variant": variant.name,
                        "projection_method": method,
                        "trajectory_count": "8",
                        "path": str(output_path),
                    }
                )

    manifest_path = output_dir / "plot_manifest.json"
    _save_json(
        manifest_path,
        {
            "analysis_dir": str(analysis_dir),
            "plot_count": len(generated_plots),
            "plots": generated_plots,
        },
    )
    print(f"[done] plots={len(generated_plots)} manifest={manifest_path}")


if __name__ == "__main__":
    main()
