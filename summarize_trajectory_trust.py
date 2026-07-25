#!/root/miniconda3/envs/hrpo/bin/python

from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from plot_gsm8k_question_trajectories import (
    VARIANT_SPECS,
    _display_coordinates_and_source,
    _load_answer_inputs,
    _project_sequence,
    _project_shared_sequences,
    _safe_trustworthiness,
    _variant_input_sequence,
)


DEFAULT_ANALYSIS_DIRS = (
    "/root/autodl-tmp/HRPO/outputs/gsm8k_qwen25_3b_multi_answer_traj",
    "/root/autodl-tmp/HRPO/outputs/gsm8k_qwen25_7b_multi_answer_traj",
    "/root/autodl-tmp/HRPO/outputs/math_qwen25_3b_multi_answer_traj",
    "/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_multi_answer_traj",
)

DEFAULT_OUTPUT_MD = "/root/autodl-tmp/HRPO/outputs/trajectory_trust_report.md"
DEFAULT_OUTPUT_JSON = "/root/autodl-tmp/HRPO/outputs/trajectory_trust_report.json"


@dataclass(frozen=True)
class VariantInfo:
    scope: str
    base_variant: str
    sequence_mode: str
    postprocess_mode: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize average trust scores for trajectory plot variants.")
    parser.add_argument(
        "--analysis_dirs",
        nargs="+",
        default=list(DEFAULT_ANALYSIS_DIRS),
        help="Analysis directories containing summary.json files.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["pca", "umap"],
        default=["pca", "umap"],
        help="Projection methods to summarize.",
    )
    parser.add_argument(
        "--output_md",
        type=str,
        default=DEFAULT_OUTPUT_MD,
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=DEFAULT_OUTPUT_JSON,
        help="JSON summary output path.",
    )
    return parser.parse_args()


def _variant_info(variant_name: str) -> VariantInfo:
    scope = "shared" if variant_name.startswith("question_shared_") else "local"
    base_variant = variant_name[len("question_shared_") :] if scope == "shared" else variant_name
    for spec in VARIANT_SPECS:
        if spec.name == variant_name:
            return VariantInfo(
                scope=scope,
                base_variant=base_variant,
                sequence_mode=spec.sequence_mode,
                postprocess_mode=spec.postprocess_mode,
            )
    raise KeyError(f"Unknown variant: {variant_name}")


def _analysis_label(analysis_dir: Path) -> dict[str, str]:
    name = analysis_dir.name
    parts = name.split("_")
    dataset = parts[0] if parts else name
    model = "_".join(parts[1:3]) if len(parts) >= 3 else name
    return {
        "analysis_dir": str(analysis_dir),
        "analysis_name": name,
        "dataset": dataset,
        "model": model,
    }


def _compute_answer_metrics(
    answers: list[dict[str, Any]],
    variant: Any,
    method: str,
    mean_pool_size: int,
    local_sequence_cache: dict[tuple[int, str], Any],
    local_projection_cache: dict[tuple[int, str, str], Any],
    shared_sequence_cache: dict[str, list[Any]],
    shared_projection_cache: dict[tuple[str, str], list[Any]],
) -> list[dict[str, float]]:
    metrics_list: list[dict[str, float]] = []
    if variant.shared:
        if variant.sequence_mode not in shared_sequence_cache:
            shared_sequence_cache[variant.sequence_mode] = [
                _variant_input_sequence(
                    answer["response_hidden_states"],
                    answer["response_token_text_pieces"],
                    mean_pool_size,
                    variant.sequence_mode,
                )[0]
                for answer in answers
            ]
        source_sequences = shared_sequence_cache[variant.sequence_mode]

        projection_key = (method, variant.sequence_mode)
        if projection_key not in shared_projection_cache:
            shared_projection_cache[projection_key] = _project_shared_sequences(source_sequences, method)
        shared_coordinates, shared_metrics = shared_projection_cache[projection_key]
        for answer, raw_coordinates, metrics in zip(answers, shared_coordinates, shared_metrics):
            if variant.postprocess_mode == "none":
                display_coordinates = raw_coordinates
                source_for_metrics = local_sequence_cache[(int(answer["answer_index"]), variant.sequence_mode)]
            else:
                display_coordinates, source_for_metrics = _display_coordinates_and_source(
                    answer["response_hidden_states"],
                    answer["response_token_text_pieces"],
                    mean_pool_size,
                    variant.postprocess_mode,
                    raw_coordinates,
                )
                if method == "pca":
                    metrics = {
                        "retain": float(metrics["retain"]),
                        "loss": float(metrics["loss"]),
                        "trust": _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates),
                    }
                else:
                    trust = _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates)
                    metrics = {"retain": trust, "loss": 1.0 - trust, "trust": trust}
            if len(display_coordinates) == 0:
                continue
            metrics_list.append(
                {
                    "retain": float(metrics["retain"]),
                    "loss": float(metrics["loss"]),
                    "trust": float(metrics["trust"]),
                }
            )
        return metrics_list

    for answer in answers:
        answer_index = int(answer["answer_index"])
        local_sequence_key = (answer_index, variant.sequence_mode)
        if local_sequence_key not in local_sequence_cache:
            local_sequence_cache[local_sequence_key] = _variant_input_sequence(
                answer["response_hidden_states"],
                answer["response_token_text_pieces"],
                mean_pool_size,
                variant.sequence_mode,
            )[0]
        source_sequence = local_sequence_cache[local_sequence_key]

        projection_key = (answer_index, method, variant.sequence_mode)
        if projection_key not in local_projection_cache:
            local_projection_cache[projection_key] = _project_sequence(source_sequence, method)
        raw_coordinates, metrics = local_projection_cache[projection_key]
        if variant.postprocess_mode == "none":
            display_coordinates = raw_coordinates
            source_for_metrics = source_sequence
        else:
            display_coordinates, source_for_metrics = _display_coordinates_and_source(
                answer["response_hidden_states"],
                answer["response_token_text_pieces"],
                mean_pool_size,
                variant.postprocess_mode,
                raw_coordinates,
            )
            if method == "pca":
                metrics = {
                    "retain": float(metrics["retain"]),
                    "loss": float(metrics["loss"]),
                    "trust": _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates),
                }
            else:
                trust = _safe_trustworthiness(source_for_metrics.numpy(), display_coordinates)
                metrics = {"retain": trust, "loss": 1.0 - trust, "trust": trust}
        if len(display_coordinates) == 0:
            continue
        metrics_list.append(
            {
                "retain": float(metrics["retain"]),
                "loss": float(metrics["loss"]),
                "trust": float(metrics["trust"]),
            }
        )
    return metrics_list


def build_rows(analysis_dirs: list[Path], methods: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for analysis_dir in analysis_dirs:
        rows.extend(build_rows_for_analysis_dir(str(analysis_dir), methods))
    return rows


def build_rows_for_analysis_dir(analysis_dir_str: str, methods: list[str]) -> list[dict[str, Any]]:
    analysis_dir = Path(analysis_dir_str)
    rows: list[dict[str, Any]] = []
    summary_path = analysis_dir / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    mean_pool_size = int(payload["summary"]["trajectory_processing"]["mean_pool_size"])
    label = _analysis_label(analysis_dir)
    print(f"[analysis_dir] {analysis_dir}", flush=True)
    for question_record in payload["questions"]:
        question_index = int(question_record["question_index"])
        print(f"[question] {analysis_dir.name} q={question_index:05d}", flush=True)
        answers = _load_answer_inputs(question_record)
        local_sequence_cache: dict[tuple[int, str], Any] = {}
        local_projection_cache: dict[tuple[int, str, str], Any] = {}
        shared_sequence_cache: dict[str, list[Any]] = {}
        shared_projection_cache: dict[tuple[str, str], list[Any]] = {}
        for variant in VARIANT_SPECS:
            variant_info = _variant_info(variant.name)
            for method in methods:
                answer_metrics = _compute_answer_metrics(
                    answers,
                    variant,
                    method,
                    mean_pool_size,
                    local_sequence_cache,
                    local_projection_cache,
                    shared_sequence_cache,
                    shared_projection_cache,
                )
                if not answer_metrics:
                    continue
                retain_values = [float(item["retain"]) for item in answer_metrics]
                loss_values = [float(item["loss"]) for item in answer_metrics]
                trust_values = [float(item["trust"]) for item in answer_metrics]
                rows.append(
                    {
                        **label,
                        "question_index": question_index,
                        "method": method,
                        "variant": variant.name,
                        "scope": variant_info.scope,
                        "base_variant": variant_info.base_variant,
                        "sequence_mode": variant_info.sequence_mode,
                        "postprocess_mode": variant_info.postprocess_mode,
                        "question_avg_retain": float(mean(retain_values)),
                        "question_avg_loss": float(mean(loss_values)),
                        "question_avg_trust": float(mean(trust_values)),
                        "answer_avg_retain": float(mean(retain_values)),
                        "answer_avg_loss": float(mean(loss_values)),
                        "answer_avg_trust": float(mean(trust_values)),
                        "answer_count": len(answer_metrics),
                        "answer_metrics": answer_metrics,
                    }
                )
    return rows


def _group_mean(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    aggregated: list[dict[str, Any]] = []
    for group_key, items in sorted(groups.items()):
        question_retain_means = [float(item["question_avg_retain"]) for item in items]
        question_loss_means = [float(item["question_avg_loss"]) for item in items]
        question_means = [float(item["question_avg_trust"]) for item in items]
        answer_counts = [int(item["answer_count"]) for item in items]
        aggregated.append(
            {
                **{key: value for key, value in zip(keys, group_key)},
                "avg_question_retain": float(mean(question_retain_means)),
                "avg_question_loss": float(mean(question_loss_means)),
                "avg_question_trust": float(mean(question_means)),
                "min_question_trust": float(min(question_means)),
                "max_question_trust": float(max(question_means)),
                "question_count": len(question_means),
                "total_answer_count": int(sum(answer_counts)),
            }
        )
    return aggregated


def _markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> list[str]:
    headers = [label for _, label in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        values = []
        for key, _ in columns:
            value = row[key]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def build_report(rows: list[dict[str, Any]], analysis_dirs: list[Path], methods: list[str]) -> str:
    overview_rows = _group_mean(rows, ("dataset", "model", "method", "scope"))
    variant_rows = _group_mean(
        rows,
        ("dataset", "model", "method", "scope", "base_variant", "sequence_mode", "postprocess_mode"),
    )
    global_variant_rows = _group_mean(rows, ("method", "scope", "base_variant"))

    lines: list[str] = []
    lines.append("# Trajectory Trust Report")
    lines.append("")
    lines.append(f"- Generated at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"- Methods: {', '.join(methods)}")
    lines.append(f"- Analysis dirs: {len(analysis_dirs)}")
    for analysis_dir in analysis_dirs:
        lines.append(f"  - `{analysis_dir}`")
    lines.append("")
    lines.append("## How To Read")
    lines.append("")
    lines.append("- `question_avg_retain`, `question_avg_loss`, `question_avg_trust` mean: for one question, average the per-answer report metrics under the same variant and projection method.")
    lines.append("- Reported averages then take the mean of those per-question averages, so each question contributes equally.")
    lines.append("- `scope=local` means each answer is projected on its own; `scope=shared` means all answers for a question share one manifold.")
    lines.append("- `newline_*` variants now mean blank-line segmentation, i.e. split on `\\n\\n`, not single `\\n`.")
    lines.append("- For `pca`, `retain` now means the EVR sum of the actual PCA used to generate that variant's coordinates. For `*_after` variants, this keeps the pre-pooling PCA EVR instead of recomputing EVR after pooling/stride.")
    lines.append("- For `pca`, `loss = 1 - retain`; `trust` is still computed on the displayed trajectory points.")
    lines.append("")
    lines.append("## Overview By Dataset Model Method Scope")
    lines.append("")
    lines.extend(
        _markdown_table(
            overview_rows,
            [
                ("dataset", "dataset"),
                ("model", "model"),
                ("method", "method"),
                ("scope", "scope"),
                ("avg_question_retain", "avg_question_retain"),
                ("avg_question_loss", "avg_question_loss"),
                ("avg_question_trust", "avg_question_trust"),
                ("min_question_trust", "min_question_trust"),
                ("max_question_trust", "max_question_trust"),
                ("question_count", "question_count"),
            ],
        )
    )
    lines.append("")
    lines.append("## Detailed By Variant")
    lines.append("")
    lines.extend(
        _markdown_table(
            variant_rows,
            [
                ("dataset", "dataset"),
                ("model", "model"),
                ("method", "method"),
                ("scope", "scope"),
                ("base_variant", "base_variant"),
                ("sequence_mode", "sequence_mode"),
                ("postprocess_mode", "postprocess_mode"),
                ("avg_question_retain", "avg_question_retain"),
                ("avg_question_loss", "avg_question_loss"),
                ("avg_question_trust", "avg_question_trust"),
                ("min_question_trust", "min_question_trust"),
                ("max_question_trust", "max_question_trust"),
                ("question_count", "question_count"),
            ],
        )
    )
    lines.append("")
    lines.append("## Global Variant Ranking")
    lines.append("")
    lines.extend(
        _markdown_table(
            sorted(global_variant_rows, key=lambda item: item["avg_question_trust"], reverse=True),
            [
                ("method", "method"),
                ("scope", "scope"),
                ("base_variant", "base_variant"),
                ("avg_question_retain", "avg_question_retain"),
                ("avg_question_loss", "avg_question_loss"),
                ("avg_question_trust", "avg_question_trust"),
                ("min_question_trust", "min_question_trust"),
                ("max_question_trust", "max_question_trust"),
                ("question_count", "question_count"),
            ],
        )
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore", message=".*n_jobs value 1 overridden to 1 by setting random_state.*")
    warnings.filterwarnings("ignore", message=".*weights_only=False.*")
    warnings.filterwarnings("ignore", message=".*TBB threading layer is disabled.*")
    analysis_dirs = [Path(path) for path in args.analysis_dirs]
    rows = build_rows(analysis_dirs, list(args.methods))

    output_md = Path(args.output_md)
    output_json = Path(args.output_json)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    report_text = build_report(rows, analysis_dirs, list(args.methods))
    output_md.write_text(report_text, encoding="utf-8")
    output_json.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[done] markdown={output_md} json={output_json} rows={len(rows)}")


if __name__ == "__main__":
    main()
