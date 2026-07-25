from __future__ import annotations

import os
from pathlib import Path


VIS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIS_ROOT.parent

DEFAULT_SOURCE_ROOT = Path(
    "/root/autodl-tmp/HRPO/outputs/"
    "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/"
    "hidden_state_action_composition_report_20260407"
)

SUMMARY_FILENAME = "route_pair_report_500q_paragraph_pool_10bin_v1_summary.json"
EXPORT_SUBDIR = "route_pair_report_500q_paragraph_pool_10bin_v1"
REPORT_MD_FILENAME = "25_route_pair_report_500q_paragraph_pool_10bin_v1.md"

STATIC_DIR = VIS_ROOT / "static"
BUILD_DIR = VIS_ROOT / "build"


def resolve_source_root() -> Path:
    env_override = os.environ.get("HRPO_VIS_SOURCE_ROOT")
    if env_override:
        return Path(env_override).expanduser().resolve()
    return DEFAULT_SOURCE_ROOT


def resolve_route_export_dir(source_root: Path | None = None) -> Path:
    base = source_root or resolve_source_root()
    return base / "report_data" / EXPORT_SUBDIR


def resolve_route_summary_path(source_root: Path | None = None) -> Path:
    base = source_root or resolve_source_root()
    return base / "report_data" / SUMMARY_FILENAME


def resolve_route_report_md(source_root: Path | None = None) -> Path:
    base = source_root or resolve_source_root()
    return base / REPORT_MD_FILENAME


def resolve_case_dir(source_root: Path | None = None) -> Path:
    base = source_root or resolve_source_root()
    return base / "cases"
