"""Typed configuration objects for GSM8K trajectory analysis.

This file centralizes runtime options so the CLI layer stays thin and the core
runner can depend on one structured config object instead of many flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(slots=True)
class HiddenStateSaveConfig:
    """Controls how hidden states are persisted for each sampled answer."""

    dtype: Literal["float32", "float16", "bfloat16"] = "float16"


@dataclass(slots=True)
class TrajectoryProcessingConfig:
    """Controls smoothing and projection of per-answer response trajectories."""

    mean_pool_size: int = 16
    stride_k: int = 10


@dataclass(slots=True)
class AnalysisConfig:
    """Top-level config for model loading, sampling, generation, and export."""

    model_name_or_path: str
    output_dir: str
    dataset_type: Literal["auto", "gsm8k", "math"] = "auto"
    dataset_name: str = "openai/gsm8k"
    dataset_config_name: str = "main"
    dataset_split: str = "test"
    batch_size: int = 1
    max_samples: int | None = None
    num_questions: int = 8
    question_index_start: int = 0
    question_sample_seed: int = 42
    max_input_length: int = 1024
    max_new_tokens: int = 256
    answers_per_question: int = 8
    do_sample: bool = True
    temperature: float = 0.7
    top_k: int | None = None
    top_p: float = 0.95
    trust_remote_code: bool = True
    torch_dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    attn_implementation: str | None = None
    device_map: str = "auto"
    save_hidden_states: HiddenStateSaveConfig = field(default_factory=HiddenStateSaveConfig)
    trajectory_processing: TrajectoryProcessingConfig = field(default_factory=TrajectoryProcessingConfig)
    save_per_example_json: bool = True
    save_only: bool = False

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
