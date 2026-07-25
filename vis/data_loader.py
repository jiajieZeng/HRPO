from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from .config import (
    BUILD_DIR,
    REPO_ROOT,
    resolve_case_dir,
    resolve_route_export_dir,
    resolve_route_report_md,
    resolve_route_summary_path,
    resolve_source_root,
)


ALIGN_SEGMENTS = 10
ALIGN_BIN_CENTERS = [(idx + 0.5) / float(ALIGN_SEGMENTS) for idx in range(ALIGN_SEGMENTS)]
ALIGN_BIN_STARTS = [idx / float(ALIGN_SEGMENTS) for idx in range(ALIGN_SEGMENTS)]
EARLY_INDICES = [idx for idx, start in enumerate(ALIGN_BIN_STARTS) if start < 0.35]
MIDDLE_INDICES = [idx for idx, start in enumerate(ALIGN_BIN_STARTS) if 0.35 <= start < 0.70]
MIDLATE_INDICES = [idx for idx, start in enumerate(ALIGN_BIN_STARTS) if start >= 0.35]
LATE_INDICES = [idx for idx, start in enumerate(ALIGN_BIN_STARTS) if start >= 0.70]
WHOLE_INDICES = list(range(ALIGN_SEGMENTS))

CASE_STORY = [
    {
        "id": "act_single_path",
        "title": "Act I · 单路径基线",
        "question_id": "question_00037",
        "summary": "先看一个几乎没有 path 分叉的题，建立“同一路径内部扰动”是什么量级的基线。",
        "why_it_matters": "如果这一步不做，后面看到任何分离都很容易被误判成真正的多路径探索。",
    },
    {
        "id": "act_internal_split",
        "title": "Act II · 题内开始分叉",
        "question_id": "question_00387",
        "summary": "这道题展示了同一题内部出现不同 path 的时刻，能看到 gap 在中后段逐渐抬升。",
        "why_it_matters": "它说明分叉不是全局平均现象，而是可以在单题上被明确定位和解释。",
    },
    {
        "id": "act_method_level",
        "title": "Act III · 方法级分离",
        "question_id": "question_00405",
        "summary": "这里 hidden cluster 和方法族高度对齐，是 route/path 分离最容易讲清楚的强正例。",
        "why_it_matters": "这一步把“latent gap”翻译成可理解的方法程序差异，适合做论文故事核心页。",
    },
    {
        "id": "act_counterpoint",
        "title": "Act IV · 反例与边界",
        "question_id": "question_00487",
        "summary": "不是每道多簇题都会出现稳定的 Different > Same；这个反例用来提醒读者不要过度概括。",
        "why_it_matters": "故事到这里才完整：系统不仅能展示强信号，也能展示信号何时不成立。",
    },
]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(mean(values))


def stage_mean(curve: list[float] | None, indices: list[int]) -> float | None:
    if not curve:
        return None
    return average([float(curve[idx]) for idx in indices])


def round_or_none(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def build_gap_curve(same_curve: list[float], different_curve: list[float] | None) -> list[float] | None:
    if different_curve is None:
        return None
    return [float(different_curve[idx]) - float(same_curve[idx]) for idx in range(len(same_curve))]


def question_bucket(different_curve: list[float] | None, gap_midlate: float | None) -> str:
    if different_curve is None:
        return "single_route"
    if gap_midlate is None:
        return "unresolved"
    if gap_midlate > 0:
        return "separated"
    if gap_midlate < 0:
        return "entangled"
    return "tied"


def parse_case_markdown(case_path: Path) -> dict[str, Any]:
    if not case_path.exists():
        return {
            "prompt": None,
            "bullets": [],
            "takeaway": None,
        }

    lines = case_path.read_text(encoding="utf-8").splitlines()
    in_section_one = False
    prompt_lines: list[str] = []
    bullets: list[str] = []
    paragraph_lines: list[str] = []

    for line in lines:
        if line.startswith("## 1."):
            in_section_one = True
            continue
        if in_section_one and line.startswith("## "):
            break
        if not in_section_one:
            continue

        stripped = line.strip()
        if line.startswith("> "):
            prompt_lines.append(line[2:].strip())
        elif line.startswith("- "):
            bullets.append(line[2:].strip())
        elif stripped:
            paragraph_lines.append(stripped)

    takeaway = " ".join(
        line for line in paragraph_lines if not line.startswith("###") and not line.startswith("![")
    ).strip()

    return {
        "prompt": " ".join(prompt_lines).strip() or None,
        "bullets": bullets,
        "takeaway": takeaway or None,
    }


def load_case_assets(question_id: str, route_export_dir: Path, case_dir: Path) -> dict[str, Any] | None:
    intuitive_path = route_export_dir / f"{question_id}_route_pair_intuitive.json"
    pca_paths = sorted(route_export_dir.glob(f"{question_id}_route_pairtraj_pca3d_*.json"))
    question_curve_path = route_export_dir / f"{question_id}_route_binary_question_curve.json"
    case_markdown_path = case_dir / f"{question_id}.md"

    has_any_asset = intuitive_path.exists() or pca_paths or question_curve_path.exists() or case_markdown_path.exists()
    if not has_any_asset:
        return None

    parsed_case = parse_case_markdown(case_markdown_path)
    payload: dict[str, Any] = {
        "question_id": question_id,
        "case_notes": parsed_case,
        "intuitive_curve": load_json(intuitive_path) if intuitive_path.exists() else None,
        "pca_views": [load_json(path) for path in pca_paths],
        "question_curve": load_json(question_curve_path) if question_curve_path.exists() else None,
    }
    return payload


def strip_plot_payload(payload: dict[str, Any]) -> dict[str, Any]:
    slim: dict[str, Any] = {}
    for key in ("panel", "panels", "band_mode", "figsize", "sharey"):
        if key in payload:
            slim[key] = payload[key]
    return slim


def build_question_records(route_export_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    question_curve_payload = load_json(route_export_dir / "labeled500_route_pair_curves_question_avg_ci95.json")
    ordering_payload = load_json(route_export_dir.parent / "route_pair_report_500q_paragraph_pool_10bin_v1_summary.json")[
        "ordering_stats"
    ]
    ordering_map = {
        row["question_id"]: row for row in ordering_payload["question_values"]
    }
    records: list[dict[str, Any]] = []

    for row in question_curve_payload["question_curve_rows"]:
        question_id = row["question_id"]
        same_curve = [float(value) for value in row["same_route"]]
        different_curve = None
        if row["different_route"] is not None:
            different_curve = [float(value) for value in row["different_route"]]

        gap_curve = build_gap_curve(same_curve, different_curve)
        metrics = {
            "same_route_early": round_or_none(stage_mean(same_curve, EARLY_INDICES)),
            "same_route_middle": round_or_none(stage_mean(same_curve, MIDDLE_INDICES)),
            "same_route_midlate": round_or_none(stage_mean(same_curve, MIDLATE_INDICES)),
            "same_route_late": round_or_none(stage_mean(same_curve, LATE_INDICES)),
            "same_route_endpoint": round_or_none(same_curve[-1]),
            "different_route_early": round_or_none(stage_mean(different_curve, EARLY_INDICES)),
            "different_route_middle": round_or_none(stage_mean(different_curve, MIDDLE_INDICES)),
            "different_route_midlate": round_or_none(stage_mean(different_curve, MIDLATE_INDICES)),
            "different_route_late": round_or_none(stage_mean(different_curve, LATE_INDICES)),
            "different_route_endpoint": round_or_none(different_curve[-1] if different_curve else None),
            "gap_whole": round_or_none(stage_mean(gap_curve, WHOLE_INDICES)),
            "gap_early": round_or_none(stage_mean(gap_curve, EARLY_INDICES)),
            "gap_middle": round_or_none(stage_mean(gap_curve, MIDDLE_INDICES)),
            "gap_midlate": round_or_none(stage_mean(gap_curve, MIDLATE_INDICES)),
            "gap_late": round_or_none(stage_mean(gap_curve, LATE_INDICES)),
            "gap_endpoint": round_or_none(gap_curve[-1] if gap_curve else None),
        }
        ordering_row = ordering_map.get(question_id, {})

        record = {
            "question_id": question_id,
            "same_route_pair_count": int(row["same_route_pair_count"]),
            "different_route_pair_count": int(row["different_route_pair_count"]),
            "has_different_route": bool(different_curve is not None and row["different_route_pair_count"] > 0),
            "same_route_curve": same_curve,
            "different_route_curve": different_curve,
            "gap_curve": gap_curve,
            "metrics": metrics,
            "ordering_stats": {
                "same_route_midlate": round_or_none(ordering_row.get("same_route")),
                "different_route_midlate": round_or_none(ordering_row.get("different_route")),
            },
            "bucket": question_bucket(different_curve, metrics["gap_midlate"]),
        }
        records.append(record)

    records.sort(key=lambda item: item["question_id"])
    return records, {"panel": question_curve_payload["panel"], "band_mode": question_curve_payload["band_mode"]}


def build_presets(question_records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    comparable = [row for row in question_records if row["has_different_route"]]
    singles = [row for row in question_records if not row["has_different_route"]]

    top_positive = sorted(
        comparable,
        key=lambda item: item["metrics"]["gap_midlate"] if item["metrics"]["gap_midlate"] is not None else -999.0,
        reverse=True,
    )[:8]
    top_negative = sorted(
        comparable,
        key=lambda item: item["metrics"]["gap_midlate"] if item["metrics"]["gap_midlate"] is not None else 999.0,
    )[:8]
    strongest_singles = sorted(singles, key=lambda item: item["same_route_pair_count"], reverse=True)[:8]

    return {
        "story": [
            {"label": step["title"], "question_id": step["question_id"]} for step in CASE_STORY
        ],
        "top_positive_gap": [
            {
                "label": f'{item["question_id"]} · gap={item["metrics"]["gap_midlate"]:.3f}',
                "question_id": item["question_id"],
            }
            for item in top_positive
        ],
        "top_negative_gap": [
            {
                "label": f'{item["question_id"]} · gap={item["metrics"]["gap_midlate"]:.3f}',
                "question_id": item["question_id"],
            }
            for item in top_negative
        ],
        "single_route_baselines": [
            {
                "label": f'{item["question_id"]} · pairs={item["same_route_pair_count"]}',
                "question_id": item["question_id"],
            }
            for item in strongest_singles
        ],
    }


def build_dataset(source_root: Path | None = None) -> dict[str, Any]:
    resolved_source_root = source_root or resolve_source_root()
    route_export_dir = resolve_route_export_dir(resolved_source_root)
    route_summary_path = resolve_route_summary_path(resolved_source_root)
    case_dir = resolve_case_dir(resolved_source_root)
    route_report_md = resolve_route_report_md(resolved_source_root)

    summary = load_json(route_summary_path)
    question_records, question_curve_meta = build_question_records(route_export_dir)
    question_ids = {row["question_id"] for row in question_records}
    case_assets = {
        question_id: asset
        for question_id in question_ids
        if (asset := load_case_assets(question_id, route_export_dir, case_dir)) is not None
    }

    for row in question_records:
        row["has_case_asset"] = row["question_id"] in case_assets

    dataset = {
        "metadata": {
            "title": "Hidden-State Route Composition Explorer",
            "subtitle": "Linked views for route-level latent distance analysis across 500 math questions",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "repo_root": str(REPO_ROOT),
            "vis_root": str(BUILD_DIR.parent),
            "source_root": str(resolved_source_root),
            "source_report_md": str(route_report_md),
            "align_segments": summary["align_segments"],
            "question_count_with_curves": len(question_records),
            "language": "zh-CN",
        },
        "global": {
            "summary": summary,
            "question_avg_curve": strip_plot_payload(
                load_json(route_export_dir / "labeled500_route_pair_curves_question_avg_ci95.json")
            ),
            "within_prompt_gap_curve": strip_plot_payload(
                load_json(route_export_dir / "labeled500_within_prompt_gap_curve_ci95.json")
            ),
            "ordering_fraction_curve": strip_plot_payload(
                load_json(route_export_dir / "labeled500_route_ordering_fraction_curve.json")
            ),
            "global_gap_panels": strip_plot_payload(
                load_json(route_export_dir / "global_within_between_gap_curve_ci95.json")
            ),
            "question_curve_meta": question_curve_meta,
        },
        "questions": question_records,
        "cases": case_assets,
        "story": {
            "headline": "从全局几何到单题分叉，把 route/path 的 latent 分离过程讲成一个可交互的故事。",
            "steps": CASE_STORY,
        },
        "presets": build_presets(question_records),
    }
    return dataset


def write_dataset_copy(payload: dict[str, Any], output_path: Path | None = None) -> Path:
    destination = output_path or (BUILD_DIR / "app_dataset.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def parse_question_id(text: str) -> int:
    match = re.search(r"(\d+)$", text)
    return int(match.group(1)) if match else -1
