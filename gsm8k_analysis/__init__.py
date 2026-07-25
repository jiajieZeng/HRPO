"""Public package entrypoints for the GSM8K transformers analysis pipeline."""

from __future__ import annotations

from .config import AnalysisConfig

__all__ = ["AnalysisConfig", "run_analysis"]


def run_analysis(*args, **kwargs):
    from .runner import run_analysis as _run_analysis

    return _run_analysis(*args, **kwargs)
