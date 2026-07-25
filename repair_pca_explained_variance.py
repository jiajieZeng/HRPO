"""Repair explained-variance metadata in saved trajectory payloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gsm8k_analysis.analysis import (
    build_fixed_size_spans,
    build_newline_spans,
    mean_pool_sequence_by_spans,
    project_hidden_states_pca,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair explained variance ratios in saved trajectory outputs.")
    parser.add_argument("--analysis_dir", type=str, required=True)
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _response_hidden_states(answer_record: dict) -> torch.Tensor:
    path = answer_record["hidden_state_artifacts"]["response_hidden_state_file"]
    return torch.load(path, map_location="cpu").to(torch.float32)


def _compute_raw_evr(hidden_states: torch.Tensor) -> list[float]:
    _, explained_variance_ratio = project_hidden_states_pca(hidden_states)
    return explained_variance_ratio


def _compute_pooled_evr(hidden_states: torch.Tensor, spans: list[tuple[int, int]]) -> list[float]:
    pooled_hidden_states, _ = mean_pool_sequence_by_spans(hidden_states, spans)
    _, explained_variance_ratio = project_hidden_states_pca(pooled_hidden_states)
    return explained_variance_ratio


def repair_analysis_dir(analysis_dir: Path) -> None:
    summary_path = analysis_dir / "summary.json"
    summary_payload = _load_json(summary_path)
    summary = summary_payload["summary"]
    mean_pool_size = int(summary["trajectory_processing"]["mean_pool_size"])

    for question_record in summary_payload["questions"]:
        question_dir = Path(question_record["question_dir"])
        prepared_entries: list[dict] = []

        for answer_record in question_record["answers"]:
            response_hidden_states = _response_hidden_states(answer_record)
            response_token_text_pieces = answer_record.get("response_token_text_pieces", [])

            raw_evr = _compute_raw_evr(response_hidden_states)
            fixed_spans = build_fixed_size_spans(int(response_hidden_states.size(0)), mean_pool_size)
            newline_spans = build_newline_spans(response_token_text_pieces)
            fixed_before_evr = _compute_pooled_evr(response_hidden_states, fixed_spans)
            newline_before_evr = _compute_pooled_evr(response_hidden_states, newline_spans)

            trajectory_files = answer_record["hidden_state_artifacts"]["trajectory_projection_files"]
            trajectory_summaries: dict[str, dict[str, list[float]]] = {}
            per_answer_evr = {
                "mean_pool_before_pca": fixed_before_evr,
                "pca_before_mean_pool": raw_evr,
                "newline_mean_pool_before_pca": newline_before_evr,
                "pca_before_newline_mean_pool": raw_evr,
                "stride_k_after_pca": raw_evr,
            }
            for variant_name, explained_variance_ratio in per_answer_evr.items():
                payload_path = Path(trajectory_files[variant_name])
                payload = _load_json(payload_path)
                payload["explained_variance_ratio"] = explained_variance_ratio
                _save_json(payload_path, payload)
                trajectory_summaries[variant_name] = {
                    "explained_variance_ratio": explained_variance_ratio,
                }

            answer_record["hidden_state_artifacts"]["trajectory_projection_summaries"] = trajectory_summaries
            _save_json(question_dir / "answers" / f"answer_{int(answer_record['answer_index']):02d}" / "answer_record.json", answer_record)

            prepared_entries.append(
                {
                    "answer_record": answer_record,
                    "response_hidden_states": response_hidden_states,
                    "response_token_text_pieces": response_token_text_pieces,
                }
            )

        raw_sequences = [entry["response_hidden_states"] for entry in prepared_entries]
        fixed_pooled_sequences = [
            mean_pool_sequence_by_spans(
                entry["response_hidden_states"],
                build_fixed_size_spans(int(entry["response_hidden_states"].size(0)), mean_pool_size),
            )[0]
            for entry in prepared_entries
        ]
        newline_pooled_sequences = [
            mean_pool_sequence_by_spans(
                entry["response_hidden_states"],
                build_newline_spans(entry["response_token_text_pieces"]),
            )[0]
            for entry in prepared_entries
        ]

        shared_evr = {
            "question_shared_pca": _compute_raw_evr(torch.cat(raw_sequences, dim=0)),
            "question_shared_mean_pool_before_pca": _compute_raw_evr(torch.cat(fixed_pooled_sequences, dim=0)),
            "question_shared_pca_before_mean_pool": _compute_raw_evr(torch.cat(raw_sequences, dim=0)),
            "question_shared_newline_mean_pool_before_pca": _compute_raw_evr(torch.cat(newline_pooled_sequences, dim=0)),
            "question_shared_pca_before_newline_mean_pool": _compute_raw_evr(torch.cat(raw_sequences, dim=0)),
        }

        question_summaries: dict[str, dict[str, list[float]]] = {}
        for variant_name, explained_variance_ratio in shared_evr.items():
            payload_path = Path(question_record["question_artifacts"]["trajectory_projection_files"][variant_name])
            payload = _load_json(payload_path)
            payload["explained_variance_ratio"] = explained_variance_ratio
            _save_json(payload_path, payload)
            question_summaries[variant_name] = {
                "explained_variance_ratio": explained_variance_ratio,
            }

        question_record["question_artifacts"]["trajectory_projection_summaries"] = question_summaries
        _save_json(question_dir / "question_record.json", question_record)

    _save_json(summary_path, summary_payload)


def main() -> None:
    args = parse_args()
    repair_analysis_dir(Path(args.analysis_dir))
    print(f"[done] repaired={args.analysis_dir}")


if __name__ == "__main__":
    main()
