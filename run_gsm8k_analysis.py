"""CLI entrypoint for GSM8K transformers inference and trajectory analysis.

This file parses command-line arguments, builds a structured config, and calls
the modular analysis runner.
"""

from __future__ import annotations

import argparse
import site
import sys
from pathlib import Path


def _prefer_env_site_packages_for_transformers() -> None:
    """Put environment site-packages ahead of the repo root on sys.path.

    This prevents the local vendored `transformers/` directory in the repo from
    shadowing the virtual-environment installation that this script should use.
    """

    repo_root = str(Path(__file__).resolve().parent)
    site_packages = []
    for candidate in site.getsitepackages():
        if candidate not in site_packages:
            site_packages.append(candidate)
    user_site = site.getusersitepackages()
    if isinstance(user_site, str) and user_site not in site_packages:
        site_packages.append(user_site)

    new_path: list[str] = []
    for candidate in site_packages:
        if candidate in sys.path and candidate not in new_path:
            new_path.append(candidate)
    for candidate in sys.path:
        if candidate == repo_root:
            continue
        if candidate not in new_path:
            new_path.append(candidate)
    new_path.append(repo_root)
    sys.path[:] = new_path


_prefer_env_site_packages_for_transformers()

from gsm8k_analysis import AnalysisConfig, run_analysis
from gsm8k_analysis.config import HiddenStateSaveConfig, TrajectoryProcessingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run transformers-based GSM8K/MATH trajectory analysis.")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset_type", type=str, default="auto", choices=["auto", "gsm8k", "math"])
    parser.add_argument("--dataset_name", type=str, default="openai/gsm8k")
    parser.add_argument("--dataset_config_name", type=str, default="main")
    parser.add_argument("--dataset_split", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_questions", type=int, default=8)
    parser.add_argument("--question_index_start", type=int, default=0)
    parser.add_argument("--question_sample_seed", type=int, default=42)
    parser.add_argument("--answers_per_question", type=int, default=8)
    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--torch_dtype", type=str, default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--attn_implementation", type=str, default=None)
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--hidden_state_save_dtype", type=str, default="float16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--mean_pool_size", type=int, default=16)
    parser.add_argument("--stride_k", type=int, default=10)
    parser.add_argument("--disable_save_per_example_json", action="store_true")
    parser.add_argument("--save_only", action="store_true", help="Only save rollout texts and hidden states; skip extra metrics and trajectory projections.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AnalysisConfig(
        model_name_or_path=args.model_name_or_path,
        output_dir=args.output_dir,
        dataset_type=args.dataset_type,
        dataset_name=args.dataset_name,
        dataset_config_name=args.dataset_config_name,
        dataset_split=args.dataset_split,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        num_questions=args.num_questions,
        question_index_start=args.question_index_start,
        question_sample_seed=args.question_sample_seed,
        max_input_length=args.max_input_length,
        max_new_tokens=args.max_new_tokens,
        answers_per_question=args.answers_per_question,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        device_map=args.device_map,
        save_hidden_states=HiddenStateSaveConfig(
            dtype=args.hidden_state_save_dtype,
        ),
        trajectory_processing=TrajectoryProcessingConfig(
            mean_pool_size=args.mean_pool_size,
            stride_k=args.stride_k,
        ),
        save_per_example_json=not args.disable_save_per_example_json,
        save_only=args.save_only,
    )
    summary = run_analysis(config)
    print(summary)


if __name__ == "__main__":
    main()
