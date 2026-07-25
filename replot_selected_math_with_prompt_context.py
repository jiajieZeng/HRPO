from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import torch

from plot_gsm8k_question_trajectories import (
    VARIANT_SPECS,
    _build_variant_trajectories,
    _clean_output_dir,
    _load_answer_inputs,
    _save_json,
)
from gsm8k_analysis.visualization import plot_question_answer_trajectories


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot selected math questions with prompt context prepended to trajectories."
    )
    parser.add_argument(
        "--analysis_dir",
        type=str,
        default=None,
        help="Optional single source analysis dir. If omitted, use per-question roots from selected_metrics.",
    )
    parser.add_argument(
        "--selected_metrics",
        type=str,
        default="outputs/selected_math_qwen7b/analysis_metrics.json",
        help="Selected question manifest with dataset_index entries.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for regenerated plots. Default: <selected_metrics_dir>/replots_with_prompt",
    )
    parser.add_argument(
        "--root_prefix",
        type=str,
        default=None,
        help="Optional prefix prepended to relative per-question roots from selected_metrics, e.g. outputs/old2.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional subset of variant names from plot_gsm8k_question_trajectories.VARIANT_SPECS.",
    )
    parser.add_argument(
        "--projection_methods",
        nargs="+",
        choices=["pca", "tsne", "umap"],
        default=["pca"],
    )
    parser.add_argument("--arrow_step", type=int, default=1)
    parser.add_argument("--coordinate_smooth_window", type=int, default=5)
    parser.add_argument("--coordinate_smooth_rounds", type=int, default=2)
    parser.add_argument("--include_footer_metrics", action="store_true", default=True)
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_analysis_dir(root_value: str, root_prefix: Path | None) -> Path:
    root_path = Path(root_value)
    if root_path.exists():
        return root_path
    if root_prefix is not None:
        candidate = root_prefix / root_path.name
        if candidate.exists():
            return candidate
        candidate = root_prefix / root_path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not resolve analysis root: {root_value}")


def _resolve_selected_questions(
    selected_metrics_path: Path,
    fallback_analysis_dir: Path | None,
    root_prefix: Path | None,
) -> list[tuple[str, int, Path]]:
    payload = _load_json(selected_metrics_path)
    selected: list[tuple[str, int, Path]] = []
    for question_id, question_payload in sorted(payload.items()):
        if not isinstance(question_payload, dict):
            continue
        if "dataset_index" not in question_payload:
            continue
        if fallback_analysis_dir is not None:
            analysis_dir = fallback_analysis_dir
        else:
            root_value = question_payload.get("root")
            if not root_value:
                raise ValueError(
                    f"selected question {question_id} has no root and no --analysis_dir fallback was provided"
                )
            analysis_dir = _resolve_analysis_dir(str(root_value), root_prefix)
        selected.append((str(question_id), int(question_payload["dataset_index"]), analysis_dir))
    if not selected:
        raise ValueError(f"No selected questions with dataset_index found in {selected_metrics_path}")
    return selected


def _subset_questions_by_dataset_index(
    source_payload: dict,
    selected_questions: list[tuple[str, int, Path]],
) -> tuple[list[dict], list[int]]:
    source_records = {
        int(question_record["dataset_index"]): question_record
        for question_record in source_payload["questions"]
    }

    subset_records: list[dict] = []
    sampled_dataset_indices: list[int] = []
    for selected_question_id, dataset_index, source_analysis_dir in selected_questions:
        if dataset_index not in source_records:
            raise KeyError(
                f"dataset_index={dataset_index} from selected manifest not found in source summary.json"
            )
        record = copy.deepcopy(source_records[dataset_index])
        _rebase_question_record_paths(record, source_analysis_dir)
        record["question_index"] = int(selected_question_id)
        record.setdefault("metadata", {})
        record["metadata"]["selected_question_id"] = selected_question_id
        record["metadata"]["source_question_index"] = int(source_records[dataset_index]["question_index"])
        for answer_record in record.get("answers", []):
            answer_record["question_index"] = int(selected_question_id)
        subset_records.append(record)
        sampled_dataset_indices.append(dataset_index)
    return subset_records, sampled_dataset_indices


def _rebase_path_string(path_value: str, source_analysis_dir: Path) -> str:
    path = Path(path_value)
    if path.exists():
        return str(path)
    parts = path.parts
    if "questions" in parts:
        qidx = parts.index("questions")
        candidate = source_analysis_dir / Path(*parts[qidx:])
        return str(candidate)
    if path.name:
        return str(source_analysis_dir / path.name)
    return str(path)


def _rebase_question_record_paths(question_record: dict, source_analysis_dir: Path) -> None:
    if "question_dir" in question_record:
        question_record["question_dir"] = _rebase_path_string(question_record["question_dir"], source_analysis_dir)

    question_artifacts = question_record.get("question_artifacts", {})
    for key, value in list(question_artifacts.get("trajectory_projection_files", {}).items()):
        question_artifacts["trajectory_projection_files"][key] = _rebase_path_string(value, source_analysis_dir)

    for answer_record in question_record.get("answers", []):
        text_artifacts = answer_record.get("text_artifacts", {})
        for key, value in list(text_artifacts.items()):
            if isinstance(value, str):
                text_artifacts[key] = _rebase_path_string(value, source_analysis_dir)

        hidden_state_artifacts = answer_record.get("hidden_state_artifacts", {})
        for key, value in list(hidden_state_artifacts.items()):
            if isinstance(value, str):
                hidden_state_artifacts[key] = _rebase_path_string(value, source_analysis_dir)
        for key, value in list(hidden_state_artifacts.get("trajectory_projection_files", {}).items()):
            hidden_state_artifacts["trajectory_projection_files"][key] = _rebase_path_string(value, source_analysis_dir)


def main() -> None:
    args = parse_args()

    analysis_dir = Path(args.analysis_dir) if args.analysis_dir else None
    selected_metrics_path = Path(args.selected_metrics)
    root_prefix = Path(args.root_prefix) if args.root_prefix else None
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else selected_metrics_path.resolve().parent / "replots_with_prompt"
    )

    selected_questions = _resolve_selected_questions(selected_metrics_path, analysis_dir, root_prefix)

    allowed_variant_names = (
        set(args.variants) if args.variants is not None else {variant.name for variant in VARIANT_SPECS}
    )
    unknown_variants = sorted(allowed_variant_names - {variant.name for variant in VARIANT_SPECS})
    if unknown_variants:
        raise ValueError(f"Unknown variant names: {unknown_variants}")

    _clean_output_dir(output_dir)

    generated_plots: list[dict[str, str]] = []
    sampled_dataset_indices: list[int] = []
    grouped_selected_questions: dict[Path, list[tuple[str, int, Path]]] = {}
    for item in selected_questions:
        grouped_selected_questions.setdefault(item[2], []).append(item)

    for source_analysis_dir, source_selected_questions in grouped_selected_questions.items():
        source_payload = _load_json(source_analysis_dir / "summary.json")
        subset_records, source_dataset_indices = _subset_questions_by_dataset_index(
            source_payload,
            source_selected_questions,
        )
        sampled_dataset_indices.extend(source_dataset_indices)
        mean_pool_size = int(source_payload["summary"]["trajectory_processing"]["mean_pool_size"])

        for question_record in subset_records:
            question_index = int(question_record["question_index"])
            dataset_index = int(question_record["dataset_index"])
            reference_answer = question_record["reference_answer"]
            print(
                f"[question] selected_qid={question_index:05d} dataset_index={dataset_index} "
                f"source={source_analysis_dir}"
            )
            answers = _load_answer_inputs(question_record)

            for variant in VARIANT_SPECS:
                if variant.name not in allowed_variant_names:
                    continue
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
                    output_path = output_dir / f"question_{question_index:05d}_{variant.name}_{method}_traj_08.png"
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
                            "source_analysis_dir": str(source_analysis_dir),
                            "variant": variant.name,
                            "projection_method": method,
                            "trajectory_count": str(len(trajectories)),
                            "path": str(output_path),
                        }
                    )

            del answers
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    manifest_path = output_dir / "plot_manifest.json"
    _save_json(
        manifest_path,
        {
            "analysis_dir": str(analysis_dir) if analysis_dir is not None else None,
            "selected_metrics": str(selected_metrics_path),
            "root_prefix": str(root_prefix) if root_prefix is not None else None,
            "sampled_dataset_indices": sampled_dataset_indices,
            "plot_count": len(generated_plots),
            "plots": generated_plots,
        },
    )
    print(f"[done] plots={len(generated_plots)} manifest={manifest_path}")


if __name__ == "__main__":
    main()
