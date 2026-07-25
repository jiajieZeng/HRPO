from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_15_add_semantic_pair_counterexample_text_report as extra15  # noqa: E402
import analysis_scripts.generate_intuitive_action_report as intuitive_base  # noqa: E402
import analysis_scripts.generate_semantic_pair_report_500q_paragraph_pool_10bin as report15  # noqa: E402
import analysis_scripts.plot_path_pair_report_500q_paragraph_pool_10bin_v1 as replot_path  # noqa: E402


RUN_DIR = report15.RUN_DIR
REPORT_DIR = report15.REPORT_DIR
PLOTS_SUBDIR = "plots_path_pair_10bin_v1"
PLOTS_DIR = REPORT_DIR / PLOTS_SUBDIR
EXPORT_SUBDIR = "path_pair_report_500q_paragraph_pool_10bin_v1"
EXPORT_DIR = REPORT_DIR / "report_data" / EXPORT_SUBDIR
SCRIPTS_DIR = REPORT_DIR / "scripts"

DOC_PATH = REPORT_DIR / "25_path_pair_report_500q_paragraph_pool_10bin_v1.md"
SUMMARY_PATH = REPORT_DIR / "report_data" / "path_pair_report_500q_paragraph_pool_10bin_v1_summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_path_pair_report_500q_paragraph_pool_10bin_v1.py"
PLOT_SCRIPT_COPY_PATH = SCRIPTS_DIR / "plot_path_pair_report_500q_paragraph_pool_10bin_v1.py"
PLOT_MANIFEST_PATH = EXPORT_DIR / "plot_manifest.json"
EXPORT_SUMMARY_PATH = EXPORT_DIR / "summary.json"
FULL_LABELS_PATH = report15.FULL_LABELS_PATH

PATH_COLORS = {
    "same_path": "#7aa6a3",
    "different_path": "#cf7f8f",
}
PAIR_TRAJECTORY_COLORS = ["#7aa6a3", "#cf7f8f"]
ACCENT_COLOR = "#e2ac72"
CLUSTER_COLORS = ["#7aa6a3", "#8ea3d1", "#d2a1c2", "#dfa96f", "#a1bf7f", "#d59282", "#90b4d0", "#b7a2d8"]
PATH_LABELS_EN = {
    "same_path": "Same Path",
    "different_path": "Different Path",
}
PATH_LABELS_ZH = {
    "same_path": "同 Path",
    "different_path": "不同 Path",
}

REPRESENTATIVE_PATH_QUESTIONS = ["question_00386", "question_00416", "question_00474"]
CASE_CONFIG_PATH = [
    {
        "question_id": "question_00386",
        "title_zh": "极小组内距离正例",
        "pairs": [
            {"name": "same path", "answers": (1, 6)},
            {"name": "different path", "answers": (2, 5)},
        ],
        "text_answers": [1, 2, 5, 6],
        "has_different_path": True,
    },
    {
        "question_id": "question_00416",
        "title_zh": "轻度组内距离正例",
        "pairs": [
            {"name": "same path", "answers": (5, 6)},
            {"name": "different path", "answers": (1, 2)},
        ],
        "text_answers": [1, 2, 5, 6],
        "has_different_path": True,
    },
    {
        "question_id": "question_00474",
        "title_zh": "中等组内距离正例",
        "pairs": [
            {"name": "same path", "answers": (0, 7)},
            {"name": "different path", "answers": (0, 5)},
        ],
        "text_answers": [0, 5, 7],
        "has_different_path": True,
    },
]
CASE_PAIR_NAME_ZH_PATH = {
    "same path": "同一路径",
    "different path": "不同路径",
    "same-path variant": "同路径变体",
}
CASE_PAIR_NAME_EN_PATH = {
    "same path": "Same Path",
    "different path": "Different Path",
    "same-path variant": "Same-Path Variant",
}
SUPPLEMENTAL_PAIR_PCA_CONFIG = [
    {
        "question_id": "question_00442",
        "pairs": [
            {"name": "same path", "answers": (1, 7), "suffix": "same"},
            {"name": "different path", "answers": (4, 5), "suffix": "different"},
        ],
    },
    {
        "question_id": "question_00487",
        "pairs": [
            {"name": "same path", "answers": (1, 2), "suffix": "same"},
            {"name": "different path", "answers": (2, 5), "suffix": "different"},
        ],
    },
]


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.5))


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report15.base.write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def short(text: str, limit: int = 110) -> str:
    text = " ".join(str(text).replace("\n", " ").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def answer_text(question_id: str, answer_index: int) -> str:
    return report15.trimmed_text_file_for_answer(question_id, answer_index).read_text(encoding="utf-8")


def cluster_color(cluster_label: str, fallback_idx: int = 0) -> str:
    if cluster_label and cluster_label != "-":
        offset = max(0, ord(str(cluster_label)[0]) - ord("A"))
        return CLUSTER_COLORS[offset % len(CLUSTER_COLORS)]
    return CLUSTER_COLORS[fallback_idx % len(CLUSTER_COLORS)]


def answer_meta(question_id: str, answer_index: int, by_question_answer: dict, labels_by_question: dict) -> dict:
    row = by_question_answer[question_id][answer_index]
    label = labels_by_question.get(question_id, {}).get(answer_index, {})
    return {
        "cluster_label": row["cluster_label"],
        "style_label": label.get("style_label", "-"),
        "detail_score": label.get("detail_score", "-"),
        "method_summary_zh": label.get("method_summary_zh", ""),
        "response_token_count": row.get("response_token_count", "-"),
    }


def save_plot_payload(manifest_plots: list[dict], data_file: str, payload: dict, kind: str, output_file: str) -> None:
    write_json(EXPORT_DIR / data_file, payload)
    manifest_plots.append({"kind": kind, "data_file": data_file, "output_file": output_file})


def curve_mean_std_band(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curve_mean = curves.mean(axis=0)
    curve_std = curves.std(axis=0)
    return curve_mean, curve_mean - curve_std, curve_mean + curve_std


def curve_mean_quantile_band(curves: np.ndarray, q_low: float = 0.25, q_high: float = 0.75) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curve_mean = curves.mean(axis=0)
    lower = np.quantile(curves, q_low, axis=0)
    upper = np.quantile(curves, q_high, axis=0)
    return curve_mean, lower, upper


def curve_mean_ci_band(curves: np.ndarray, z_value: float = 1.96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curve_mean = curves.mean(axis=0)
    if curves.shape[0] <= 1:
        half_width = np.zeros_like(curve_mean)
    else:
        half_width = z_value * curves.std(axis=0, ddof=1) / np.sqrt(float(curves.shape[0]))
    return curve_mean, curve_mean - half_width, curve_mean + half_width


def compute_global_gap_payload(question_rows: list[dict]) -> tuple[dict, dict[str, float]]:
    multi_rows = [row for row in question_rows if int(row["cluster_count"]) >= 2 and int(row["correct_count"]) >= 2]
    within_curves = np.asarray([row["within_curve"] for row in multi_rows], dtype=np.float64)
    between_curves = np.asarray([row["between_curve"] for row in multi_rows], dtype=np.float64)
    gap_curves = between_curves - within_curves

    within_mean = within_curves.mean(axis=0)
    within_std = within_curves.std(axis=0)
    between_mean = between_curves.mean(axis=0)
    between_std = between_curves.std(axis=0)
    gap_mean = gap_curves.mean(axis=0)
    gap_std = gap_curves.std(axis=0)

    gap_midlate = [mean(list((between_curves[idx] - within_curves[idx])[report15.MIDLATE_INDICES[0] :])) for idx in range(len(multi_rows))]
    gap_late = [mean(list((between_curves[idx] - within_curves[idx])[report15.LATE_INDICES[0] :])) for idx in range(len(multi_rows))]
    paragraph_means = [float(row["paragraph_count_mean"]) for row in question_rows]

    payload = {
        "figsize": [13.2, 4.9],
        "sharey": False,
        "panels": [
            {
                "title": "Latent-Space Separation over Reasoning Progress",
                "x": list(report15.ALIGN_BIN_CENTERS),
                "x_label": "Reasoning Progress",
                "y_label": "Pairwise Latent-Space Cosine Distance",
                "series": [
                    {
                        "label": "Same Path Mean",
                        "color": PATH_COLORS["same_path"],
                        "y": within_mean.tolist(),
                        "band": {"lower": (within_mean - within_std).tolist(), "upper": (within_mean + within_std).tolist(), "alpha": 0.16},
                    },
                    {
                        "label": "Different Path Mean",
                        "color": PATH_COLORS["different_path"],
                        "y": between_mean.tolist(),
                        "band": {"lower": (between_mean - between_std).tolist(), "upper": (between_mean + between_std).tolist(), "alpha": 0.14},
                    },
                ],
            },
            {
                "title": "Path Separation Margin",
                "x": list(report15.ALIGN_BIN_CENTERS),
                "x_label": "Reasoning Progress",
                "y_label": "Distance Gap",
                "hline_zero": True,
                "series": [
                    {
                        "label": "Different Path minus Same Path",
                        "color": ACCENT_COLOR,
                        "y": gap_mean.tolist(),
                        "band": {"lower": (gap_mean - gap_std).tolist(), "upper": (gap_mean + gap_std).tolist(), "alpha": 0.16},
                    }
                ],
            },
        ],
        "raw_curves": {
            "same_path": within_curves.tolist(),
            "different_path": between_curves.tolist(),
            "gap": gap_curves.tolist(),
        },
    }

    stats = {
        "multi_question_count": len(multi_rows),
        "gap_midlate_mean": mean(gap_midlate),
        "gap_midlate_median": median(gap_midlate),
        "gap_midlate_q25": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.25)) if gap_midlate else 0.0,
        "gap_midlate_q75": float(np.quantile(np.asarray(gap_midlate, dtype=np.float64), 0.75)) if gap_midlate else 0.0,
        "gap_midlate_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_midlate]),
        "gap_late_mean": mean(gap_late),
        "gap_late_median": median(gap_late),
        "gap_late_positive_fraction": mean([1.0 if value > 0 else 0.0 for value in gap_late]),
        "paragraph_count_mean_over_questions": mean(paragraph_means),
        "paragraph_count_median_over_questions": median(paragraph_means),
    }
    return payload, stats


def compute_global_gap_quantile_payload(question_rows: list[dict]) -> dict:
    multi_rows = [row for row in question_rows if int(row["cluster_count"]) >= 2 and int(row["correct_count"]) >= 2]
    within_curves = np.asarray([row["within_curve"] for row in multi_rows], dtype=np.float64)
    between_curves = np.asarray([row["between_curve"] for row in multi_rows], dtype=np.float64)
    gap_curves = between_curves - within_curves

    within_mean, within_q25, within_q75 = curve_mean_quantile_band(within_curves)
    between_mean, between_q25, between_q75 = curve_mean_quantile_band(between_curves)
    gap_mean, gap_q25, gap_q75 = curve_mean_quantile_band(gap_curves)

    return {
        "figsize": [13.2, 4.9],
        "sharey": False,
        "panels": [
            {
                "title": "Latent-Space Separation over Reasoning Progress",
                "x": list(report15.ALIGN_BIN_CENTERS),
                "x_label": "Reasoning Progress",
                "y_label": "Pairwise Latent-Space Cosine Distance",
                "series": [
                    {
                        "label": "Same Path Mean",
                        "color": PATH_COLORS["same_path"],
                        "y": within_mean.tolist(),
                        "band": {"lower": within_q25.tolist(), "upper": within_q75.tolist(), "alpha": 0.16},
                    },
                    {
                        "label": "Different Path Mean",
                        "color": PATH_COLORS["different_path"],
                        "y": between_mean.tolist(),
                        "band": {"lower": between_q25.tolist(), "upper": between_q75.tolist(), "alpha": 0.14},
                    },
                ],
            },
            {
                "title": "Path Separation Margin",
                "x": list(report15.ALIGN_BIN_CENTERS),
                "x_label": "Reasoning Progress",
                "y_label": "Distance Gap",
                "hline_zero": True,
                "series": [
                    {
                        "label": "Different Path minus Same Path",
                        "color": ACCENT_COLOR,
                        "y": gap_mean.tolist(),
                        "band": {"lower": gap_q25.tolist(), "upper": gap_q75.tolist(), "alpha": 0.16},
                    }
                ],
            },
        ],
        "raw_curves": {
            "same_path": within_curves.tolist(),
            "different_path": between_curves.tolist(),
            "gap": gap_curves.tolist(),
        },
        "band_mode": "q25_q75",
    }


def compute_global_gap_ci_payload(question_rows: list[dict]) -> dict:
    multi_rows = [row for row in question_rows if int(row["cluster_count"]) >= 2 and int(row["correct_count"]) >= 2]
    within_curves = np.asarray([row["within_curve"] for row in multi_rows], dtype=np.float64)
    between_curves = np.asarray([row["between_curve"] for row in multi_rows], dtype=np.float64)
    gap_curves = between_curves - within_curves

    within_mean, within_lower, within_upper = curve_mean_ci_band(within_curves)
    between_mean, between_lower, between_upper = curve_mean_ci_band(between_curves)
    gap_mean, gap_lower, gap_upper = curve_mean_ci_band(gap_curves)

    return {
        "figsize": [13.2, 4.9],
        "sharey": False,
        "panels": [
            {
                "title": "Latent-Space Separation over Reasoning Progress",
                "x": list(report15.ALIGN_BIN_CENTERS),
                "x_label": "Reasoning Progress",
                "y_label": "Pairwise Latent-Space Cosine Distance",
                "series": [
                    {
                        "label": "Same Path Mean",
                        "color": PATH_COLORS["same_path"],
                        "y": within_mean.tolist(),
                        "band": {"lower": within_lower.tolist(), "upper": within_upper.tolist(), "alpha": 0.16},
                    },
                    {
                        "label": "Different Path Mean",
                        "color": PATH_COLORS["different_path"],
                        "y": between_mean.tolist(),
                        "band": {"lower": between_lower.tolist(), "upper": between_upper.tolist(), "alpha": 0.14},
                    },
                ],
            },
            {
                "title": "Path Separation Margin",
                "x": list(report15.ALIGN_BIN_CENTERS),
                "x_label": "Reasoning Progress",
                "y_label": "Distance Gap",
                "hline_zero": True,
                "series": [
                    {
                        "label": "Different Path minus Same Path",
                        "color": ACCENT_COLOR,
                        "y": gap_mean.tolist(),
                        "band": {"lower": gap_lower.tolist(), "upper": gap_upper.tolist(), "alpha": 0.16},
                    }
                ],
            },
        ],
        "raw_curves": {
            "same_path": within_curves.tolist(),
            "different_path": between_curves.tolist(),
            "gap": gap_curves.tolist(),
        },
        "band_mode": "ci95_over_prompts",
    }


def compute_path_pair_stats(answer_rows: list[dict[str, str]]) -> dict:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    pair_type_curves: dict[str, list[list[float]]] = defaultdict(list)
    pair_type_scalars: dict[str, list[dict[str, float]]] = defaultdict(list)
    paragraph_count_rows: list[dict[str, float | int | str]] = []

    for question_id, answer_map in sorted(by_question_answer.items()):
        correct_indexes = [idx for idx, row in sorted(answer_map.items()) if row["correct"] == "1"]
        if len(correct_indexes) < 2:
            continue
        seqs = {idx: report15.load_paragraph_aligned_sequence(question_id, idx) for idx in correct_indexes}
        para_counts = {idx: report15.paragraph_count_for_answer(question_id, idx) for idx in correct_indexes}
        for idx in correct_indexes:
            paragraph_count_rows.append({"question_id": question_id, "answer_index": idx, "paragraph_count": para_counts[idx]})

        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                same_path = answer_map[left]["cluster_label"] == answer_map[right]["cluster_label"]
                pair_type = "same_path" if same_path else "different_path"
                curve = report15.cosine_curve_from_sequences(seqs[left], seqs[right])
                pair_type_curves[pair_type].append(curve)
                scalar = report15.scalar_summary(curve)
                scalar["left_paragraph_count"] = float(para_counts[left])
                scalar["right_paragraph_count"] = float(para_counts[right])
                scalar["paragraph_count_gap"] = abs(float(para_counts[left] - para_counts[right]))
                pair_type_scalars[pair_type].append(scalar)

    return {
        "pair_type_curves": {key: [list(map(float, curve)) for curve in value] for key, value in pair_type_curves.items()},
        "pair_type_scalars": pair_type_scalars,
        "paragraph_count_rows": paragraph_count_rows,
    }


def compute_question_path_curve_rows(answer_rows: list[dict[str, str]]) -> list[dict]:
    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    rows = []
    for question_id, answer_map in sorted(by_question_answer.items()):
        correct_indexes = [idx for idx, row in sorted(answer_map.items()) if row["correct"] == "1"]
        if len(correct_indexes) < 2:
            continue
        seq_cache = {idx: report15.load_paragraph_aligned_sequence(question_id, idx) for idx in correct_indexes}
        type_to_curves: dict[str, list[list[float]]] = defaultdict(list)
        for left_pos in range(len(correct_indexes)):
            for right_pos in range(left_pos + 1, len(correct_indexes)):
                left = correct_indexes[left_pos]
                right = correct_indexes[right_pos]
                pair_type = "same_path" if answer_map[left]["cluster_label"] == answer_map[right]["cluster_label"] else "different_path"
                curve = report15.cosine_curve_from_sequences(seq_cache[left], seq_cache[right])
                type_to_curves[pair_type].append([float(x) for x in curve])

        row = {"question_id": question_id}
        for pair_type in ["same_path", "different_path"]:
            curves = type_to_curves[pair_type]
            row[f"{pair_type}_pair_count"] = len(curves)
            row[pair_type] = list(np.mean(np.asarray(curves, dtype=np.float64), axis=0)) if curves else None
        rows.append(row)
    return rows


def compute_path_ordering_fraction_rows(question_curve_rows: list[dict]) -> dict[str, list[float]]:
    comparable = [row for row in question_curve_rows if row["same_path"] is not None and row["different_path"] is not None]
    if not comparable:
        return {"different_path_gt_same_path_fraction_curve": []}
    progress_count = len(comparable[0]["same_path"])
    return {
        "different_path_gt_same_path_fraction_curve": [
            mean([1.0 if row["different_path"][idx] > row["same_path"][idx] else 0.0 for row in comparable])
            for idx in range(progress_count)
        ]
    }


def compute_path_ordering_stats(question_curve_rows: list[dict]) -> dict:
    comparable = [row for row in question_curve_rows if row["same_path"] is not None and row["different_path"] is not None]
    return {
        "question_values": [
            {
                "question_id": row["question_id"],
                "same_path": mean([float(row["same_path"][idx]) for idx in report15.MIDLATE_INDICES]) if row["same_path"] is not None else None,
                "different_path": mean([float(row["different_path"][idx]) for idx in report15.MIDLATE_INDICES]) if row["different_path"] is not None else None,
            }
            for row in comparable
        ],
        "comparable_count": len(comparable),
        "different_path_gt_same_path_fraction": mean(
            [
                1.0
                if mean([float(row["different_path"][idx]) for idx in report15.MIDLATE_INDICES]) > mean([float(row["same_path"][idx]) for idx in report15.MIDLATE_INDICES])
                else 0.0
                for row in comparable
            ]
        ),
    }


def compute_stage_path_ordering_rows(question_curve_rows: list[dict]) -> list[dict[str, float | str]]:
    comparable = [row for row in question_curve_rows if row["same_path"] is not None and row["different_path"] is not None]
    if not comparable:
        return []

    progress_points = list(report15.ALIGN_BIN_CENTERS)
    stage_defs = [
        ("整条", list(range(len(progress_points)))),
        ("前段", [idx for idx, p in enumerate(progress_points) if float(p) < 0.35]),
        ("中段", [idx for idx, p in enumerate(progress_points) if 0.35 <= float(p) < 0.70]),
        ("后段", [idx for idx, p in enumerate(progress_points) if float(p) >= 0.70]),
    ]

    rows = []
    for stage_name, indices in stage_defs:
        if not indices:
            continue
        fraction = mean(
            [
                1.0
                if mean([row["different_path"][idx] for idx in indices]) > mean([row["same_path"][idx] for idx in indices])
                else 0.0
                for row in comparable
            ]
        )
        rows.append({"stage": stage_name, "different_path_gt_same_path_fraction": fraction, "comparable_count": float(len(comparable))})
    return rows


def compute_path_pair_summary(pair_type_scalars: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for pair_type in ["same_path", "different_path"]:
        rows = pair_type_scalars[pair_type]
        summary[pair_type] = {}
        for metric in ["early", "midlate", "late", "endpoint"]:
            summary[pair_type][metric] = mean([float(row[metric]) for row in rows])
    return summary


def build_pair_curve_payload(pair_type_curves: dict[str, list[list[float]]]) -> dict:
    series = []
    raw_curves = {}
    for pair_type in ["same_path", "different_path"]:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        raw_curves[pair_type] = curves.tolist()
        if curves.size == 0:
            continue
        curve_mean, lower, upper = curve_mean_std_band(curves)
        series.append(
            {
                "label": PATH_LABELS_EN[pair_type],
                "color": PATH_COLORS[pair_type],
                "y": curve_mean.tolist(),
                "band": {"lower": lower.tolist(), "upper": upper.tolist(), "alpha": 0.16},
            }
        )
    return {
        "panel": {
            "title": "Average Latent-Space Distance over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Pairwise Latent-Space Cosine Distance",
            "series": series,
        },
        "raw_curves": raw_curves,
    }


def build_question_avg_payload(question_curve_rows: list[dict]) -> dict:
    series = []
    raw_curves = {}
    for pair_type in ["same_path", "different_path"]:
        curves = np.asarray([row[pair_type] for row in question_curve_rows if row[pair_type] is not None], dtype=np.float64)
        raw_curves[pair_type] = curves.tolist()
        if curves.size == 0:
            continue
        curve_mean, lower, upper = curve_mean_std_band(curves)
        series.append(
            {
                "label": PATH_LABELS_EN[pair_type],
                "color": PATH_COLORS[pair_type],
                "y": curve_mean.tolist(),
                "band": {"lower": lower.tolist(), "upper": upper.tolist(), "alpha": 0.16},
            }
        )
    return {
        "panel": {
            "title": "Question-Level Average Latent-Space Distance over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Pairwise Latent-Space Cosine Distance",
            "series": series,
        },
        "question_curve_rows": question_curve_rows,
        "raw_curves": raw_curves,
    }


def build_question_avg_quantile_payload(question_curve_rows: list[dict]) -> dict:
    series = []
    raw_curves = {}
    for pair_type in ["same_path", "different_path"]:
        curves = np.asarray([row[pair_type] for row in question_curve_rows if row[pair_type] is not None], dtype=np.float64)
        raw_curves[pair_type] = curves.tolist()
        if curves.size == 0:
            continue
        curve_mean, lower, upper = curve_mean_quantile_band(curves)
        series.append(
            {
                "label": PATH_LABELS_EN[pair_type],
                "color": PATH_COLORS[pair_type],
                "y": curve_mean.tolist(),
                "band": {"lower": lower.tolist(), "upper": upper.tolist(), "alpha": 0.16},
            }
        )
    return {
        "panel": {
            "title": "Question-Level Average Latent-Space Distance over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Pairwise Latent-Space Cosine Distance",
            "series": series,
        },
        "question_curve_rows": question_curve_rows,
        "raw_curves": raw_curves,
        "band_mode": "q25_q75",
    }


def build_question_avg_ci_payload(question_curve_rows: list[dict]) -> dict:
    series = []
    raw_curves = {}
    for pair_type in ["same_path", "different_path"]:
        curves = np.asarray([row[pair_type] for row in question_curve_rows if row[pair_type] is not None], dtype=np.float64)
        raw_curves[pair_type] = curves.tolist()
        if curves.size == 0:
            continue
        curve_mean, lower, upper = curve_mean_ci_band(curves)
        series.append(
            {
                "label": PATH_LABELS_EN[pair_type],
                "color": PATH_COLORS[pair_type],
                "y": curve_mean.tolist(),
                "band": {"lower": lower.tolist(), "upper": upper.tolist(), "alpha": 0.16},
            }
        )
    return {
        "panel": {
            "title": "Question-Level Average Latent-Space Distance over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Pairwise Latent-Space Cosine Distance",
            "series": series,
        },
        "question_curve_rows": question_curve_rows,
        "raw_curves": raw_curves,
        "band_mode": "ci95_over_prompts",
    }


def build_ordering_fraction_payload(ordering_fraction_rows: dict[str, list[float]]) -> dict:
    values = ordering_fraction_rows.get("different_path_gt_same_path_fraction_curve", [])
    return {
        "panel": {
            "title": "Ordering Fraction over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Question Fraction",
            "ylim": [0.0, 1.0],
            "series": [{"label": "Different Path > Same Path", "color": ACCENT_COLOR, "y": values}],
        },
        "ordering_fraction_rows": ordering_fraction_rows,
    }


def build_question_gap_payload(question_curve_rows: list[dict]) -> dict:
    gap_rows = [
        np.asarray(row["different_path"], dtype=np.float64) - np.asarray(row["same_path"], dtype=np.float64)
        for row in question_curve_rows
        if row["same_path"] is not None and row["different_path"] is not None
    ]
    series = []
    if gap_rows:
        gap_arr = np.asarray(gap_rows, dtype=np.float64)
        mean_curve, lower, upper = curve_mean_std_band(gap_arr)
        series.append(
            {
                "label": "Different Path - Same Path",
                "color": ACCENT_COLOR,
                "y": mean_curve.tolist(),
                "band": {"lower": lower.tolist(), "upper": upper.tolist(), "alpha": 0.16},
            }
        )
    return {
        "panel": {
            "title": "Average Latent-Space Gap over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Latent-Space Distance Gap",
            "hline_zero": True,
            "series": series,
        },
        "gap_rows": {"different_minus_same": [row.tolist() for row in gap_rows]},
    }


def build_within_prompt_gap_quantile_payload(question_curve_rows: list[dict]) -> dict:
    gap_rows = [
        np.asarray(row["different_path"], dtype=np.float64) - np.asarray(row["same_path"], dtype=np.float64)
        for row in question_curve_rows
        if row["same_path"] is not None and row["different_path"] is not None
    ]
    series = []
    if gap_rows:
        gap_arr = np.asarray(gap_rows, dtype=np.float64)
        mean_curve, lower, upper = curve_mean_quantile_band(gap_arr)
        series.append(
            {
                "label": "Different Path - Same Path",
                "color": ACCENT_COLOR,
                "y": mean_curve.tolist(),
                "band": {"lower": lower.tolist(), "upper": upper.tolist(), "alpha": 0.16},
            }
        )
    return {
        "panel": {
            "title": "Within-Prompt Path Gap over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Latent-Space Distance Gap",
            "hline_zero": True,
            "series": series,
        },
        "gap_rows": {"different_minus_same": [row.tolist() for row in gap_rows]},
        "band_mode": "q25_q75",
    }


def build_within_prompt_gap_ci_payload(question_curve_rows: list[dict]) -> dict:
    gap_rows = [
        np.asarray(row["different_path"], dtype=np.float64) - np.asarray(row["same_path"], dtype=np.float64)
        for row in question_curve_rows
        if row["same_path"] is not None and row["different_path"] is not None
    ]
    series = []
    if gap_rows:
        gap_arr = np.asarray(gap_rows, dtype=np.float64)
        mean_curve, lower, upper = curve_mean_ci_band(gap_arr)
        series.append(
            {
                "label": "Different Path - Same Path",
                "color": ACCENT_COLOR,
                "y": mean_curve.tolist(),
                "band": {"lower": lower.tolist(), "upper": upper.tolist(), "alpha": 0.16},
            }
        )
    return {
        "panel": {
            "title": "Within-Prompt Path Gap over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Latent-Space Distance Gap",
            "hline_zero": True,
            "series": series,
        },
        "gap_rows": {"different_minus_same": [row.tolist() for row in gap_rows]},
        "band_mode": "ci95_over_prompts",
    }


def build_summary_bar_payload(pair_type_scalars: dict[str, list[dict[str, float]]], pair_type_summary: dict[str, dict[str, float]]) -> dict:
    metrics = ["early", "midlate", "late", "endpoint"]
    groups = ["early", "midlate", "late", "endpoint"]
    series = []
    raw_values = {}
    for pair_type in ["same_path", "different_path"]:
        raw_values[pair_type] = {metric: [float(row[metric]) for row in pair_type_scalars[pair_type]] for metric in metrics}
        series.append(
            {
                "label": PATH_LABELS_EN[pair_type],
                "color": PATH_COLORS[pair_type],
                "values": [float(pair_type_summary[pair_type][metric]) for metric in metrics],
            }
        )
    return {
        "title": "Average Latent-Space Distance",
        "groups": groups,
        "x_label": "Reasoning Stage",
        "y_label": "Mean Pairwise Latent-Space Cosine Distance",
        "series": series,
        "width": 0.28,
        "annotate": None,
        "raw_values": raw_values,
    }


def build_ordering_bar_payload(ordering_stats: dict) -> dict:
    return {
        "title": "Question-Level Ordering Fraction",
        "groups": ["Different Path > Same Path"],
        "y_label": "Question Fraction",
        "ylim": [0.0, 1.0],
        "series": [{"label": "fraction", "color": ACCENT_COLOR, "values": [ordering_stats["different_path_gt_same_path_fraction"]]}],
        "width": 0.56,
        "annotate": "percent",
        "ordering_stats": ordering_stats,
    }


def build_stage_ordering_payload(stage_rows: list[dict[str, float | str]]) -> dict:
    stage_label_map = {"整条": "whole", "前段": "early", "中段": "mid", "后段": "late"}
    return {
        "title": "Stage-Wise Ordering Fraction",
        "groups": [stage_label_map.get(str(row["stage"]), str(row["stage"])) for row in stage_rows],
        "y_label": "Question Fraction",
        "ylim": [0.0, 1.0],
        "series": [
            {
                "label": "Different Path > Same Path",
                "color": ACCENT_COLOR,
                "values": [float(row["different_path_gt_same_path_fraction"]) for row in stage_rows],
            }
        ],
        "annotate": "percent",
        "width": 0.28,
        "stage_rows": stage_rows,
    }


def build_paragraph_hist_payload(paragraph_count_rows: list[dict[str, float | int | str]]) -> tuple[dict, dict[str, float]]:
    counts = [int(row["paragraph_count"]) for row in paragraph_count_rows]
    bins = np.arange(0.5, max(counts) + 1.6, 1.0).tolist() if counts else [0.5, 1.5]
    stats = {
        "count": len(counts),
        "mean": mean([float(x) for x in counts]),
        "median": median([float(x) for x in counts]),
        "min": min(counts) if counts else 0,
        "max": max(counts) if counts else 0,
    }
    payload = {
        "title": "Correct Rollout Paragraph Count Distribution",
        "x_label": "Paragraph Count per Answer",
        "y_label": "Answer Count",
        "values": counts,
        "bins": bins,
        "color": CLUSTER_COLORS[1],
        "stats": stats,
    }
    return payload, stats


def build_single_question_curve_payload(question_curve_row: dict, title: str) -> dict:
    series = []
    for pair_type in ["same_path", "different_path"]:
        values = question_curve_row.get(pair_type)
        if values is None:
            continue
        series.append({"label": PATH_LABELS_EN[pair_type], "color": PATH_COLORS[pair_type], "y": values})
    return {
        "panel": {
            "title": title,
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Pairwise Latent-Space Cosine Distance",
            "series": series,
        },
        "question_curve_row": question_curve_row,
    }


def build_case_pair_curves_payload(case_data: dict) -> dict:
    series = []
    for pair in case_data["pairs"]:
        pair_type = pair["path_type"]
        series.append({"label": pair["label"], "color": PATH_COLORS.get(pair_type, CLUSTER_COLORS[0]), "y": pair["curve"]})
    return {
        "panel": {
            "title": f"{case_data['question_id']}: Pairwise Latent-Space Distance",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Pairwise Latent-Space Cosine Distance",
            "series": series,
        },
        "pairs": case_data["pairs"],
    }


def build_pair_pca3d_payload(question_id: str, answer_pair: tuple[int, int], pair_name: str, by_question_answer: dict) -> dict:
    left_answer, right_answer = answer_pair
    prompt_start = intuitive_base.load_prompt_start_state(question_id)
    seq_map: dict[int, torch.Tensor] = {}
    for answer_index in answer_pair:
        paragraph_seq = report15.load_paragraph_pooled_sequence(question_id, answer_index)
        seq_map[answer_index] = torch.cat([prompt_start, paragraph_seq], dim=0)

    projections, explained = extra15.project_sequences_shared_pca_nd(seq_map, n_components=3)
    answers = []
    for idx, answer_index in enumerate(answer_pair):
        cluster_label = by_question_answer[question_id][answer_index]["cluster_label"]
        answers.append(
            {
                "answer_index": answer_index,
                "cluster_label": cluster_label,
                "paragraph_count": report15.paragraph_count_for_answer(question_id, answer_index),
                "coords": projections[answer_index].tolist(),
                "color": PAIR_TRAJECTORY_COLORS[idx % len(PAIR_TRAJECTORY_COLORS)],
            }
        )
    return {
        "question_id": question_id,
        "title": f"{question_id}: A{left_answer} vs A{right_answer}",
        "explained_variance_ratio": explained,
        "answers": answers,
        "view": {"elev": 23, "azim": -58},
    }


def build_rollout_table(question_id: str, selected_answers: list[int], by_question_answer: dict, labels_by_question: dict) -> str:
    rows = []
    for idx in selected_answers:
        meta = answer_meta(question_id, idx, by_question_answer, labels_by_question)
        rows.append(
            [
                f"A{idx}",
                meta["cluster_label"],
                str(meta["style_label"]),
                str(meta["detail_score"]),
                str(meta["response_token_count"]),
                short(meta["method_summary_zh"], 120),
            ]
        )
    return md_table(["Rollout", "Cluster", "Style", "Detail", "Tokens", "LLM 摘要"], rows)


def build_classic_text_blocks(question_id: str, selected_answers: list[int], by_question_answer: dict, labels_by_question: dict) -> list[str]:
    lines: list[str] = []
    for idx in selected_answers:
        meta = answer_meta(question_id, idx, by_question_answer, labels_by_question)
        lines.append(f"#### A{idx} | cluster={meta['cluster_label']} | style={meta['style_label']} | detail={meta['detail_score']}")
        lines.append("")
        if meta["method_summary_zh"]:
            lines.append(f"LLM 摘要：{meta['method_summary_zh']}")
            lines.append("")
        lines.append("```text")
        lines.append(extra15.wrap_rollout_text(answer_text(question_id, idx)))
        lines.append("```")
        lines.append("")
    return lines


def build_case_bundle(by_question_answer: dict, labels_by_question: dict) -> list[dict]:
    bundle = []
    for case_cfg in CASE_CONFIG_PATH:
        question_id = case_cfg["question_id"]
        question_record = report15.load_question_record(question_id)
        pair_rows = []
        for pair_idx, pair_cfg in enumerate(case_cfg["pairs"]):
            left, right = pair_cfg["answers"]
            left_seq = report15.load_paragraph_aligned_sequence(question_id, left)
            right_seq = report15.load_paragraph_aligned_sequence(question_id, right)
            curve = report15.cosine_curve_from_sequences(left_seq, right_seq)
            path_type = "same_path" if by_question_answer[question_id][left]["cluster_label"] == by_question_answer[question_id][right]["cluster_label"] else "different_path"
            pair_rows.append(
                {
                    "name": pair_cfg["name"],
                    "label": f"{CASE_PAIR_NAME_EN_PATH.get(pair_cfg['name'], pair_cfg['name'])}: A{left} vs A{right}",
                    "answers": (left, right),
                    "curve": curve,
                    "path_type": path_type,
                    "left_paragraph_count": report15.paragraph_count_for_answer(question_id, left),
                    "right_paragraph_count": report15.paragraph_count_for_answer(question_id, right),
                    "pca3d_plot": f"{question_id}_pairtraj_pca3d_{pair_idx}.png",
                }
            )
        bundle.append(
            {
                "question_id": question_id,
                "question_text": question_record["question"],
                "title_zh": case_cfg["title_zh"],
                "pairs": pair_rows,
                "pair_curve_plot": f"{question_id}_pair_intuitive.png",
                "rollout_table": build_rollout_table(question_id, list(case_cfg["text_answers"]), by_question_answer, labels_by_question),
                "text_blocks": build_classic_text_blocks(question_id, list(case_cfg["text_answers"]), by_question_answer, labels_by_question),
                "has_different_path": case_cfg["has_different_path"],
            }
        )
    return bundle


def build_markdown(
    global_stats: dict[str, float],
    pair_stats: dict,
    pair_summary: dict[str, dict[str, float]],
    ordering_stats: dict,
    stage_rows: list[dict[str, float | str]],
    case_bundle: list[dict],
    total_questions: int,
    total_rollouts: int,
    total_correct: int,
    paragraph_count_stats: dict[str, float],
    paragraph_alignment_stats: dict[str, dict[str, float]],
) -> str:
    rows = []
    for pair_type in ["same_path", "different_path"]:
        rows.append(
            [
                PATH_LABELS_ZH[pair_type],
                str(len(pair_stats["pair_type_scalars"][pair_type])),
                fmt(pair_summary[pair_type]["early"]),
                fmt(pair_summary[pair_type]["midlate"]),
                fmt(pair_summary[pair_type]["late"]),
                fmt(pair_summary[pair_type]["endpoint"], 4),
            ]
        )

    alignment_all = paragraph_alignment_stats["all_rollouts"]
    alignment_correct = paragraph_alignment_stats["correct_rollouts"]
    lines: list[str] = []
    lines.append("# 500 题 Path 二分类 Pair 曲线报告（`\\n\\n` 段落 mean-pool 版，v1）")
    lines.append("")
    lines.append("这份报告把原先的三类 pair 定义压成了一个更直接的二分类版本：只区分 `Same Path` 和 `Different Path`。")
    lines.append("")
    lines.append("这里的 path 只由 hidden cluster 决定：")
    lines.append("")
    lines.append("- `Same Path`：两条正确 rollout 落在同一个 hidden cluster。")
    lines.append("- `Different Path`：两条正确 rollout 落在不同 hidden cluster。")
    lines.append("")
    lines.append("也就是说，所有跨 cluster 的正确 rollout pair，在这份报告里统一归入 `Different Path`。")
    lines.append("")
    lines.append("这版仍然提供完整资产：")
    lines.append("")
    lines.append(f"- 报告文档：`{DOC_PATH.name}`")
    lines.append(f"- 图目录：`{PLOTS_SUBDIR}/`")
    lines.append(f"- 绘图数值：`report_data/{EXPORT_SUBDIR}/`")
    lines.append(f"- 生成脚本：`scripts/{SCRIPT_COPY_PATH.name}`")
    lines.append(f"- 复绘脚本：`scripts/{PLOT_SCRIPT_COPY_PATH.name}`")
    lines.append("")
    lines.append("## 1. 统计口径")
    lines.append("")
    lines.append(md_table(
        ["量", "数值"],
        [
            ["进入 path pair 统计的题数", str(total_questions)],
            ["全量 rollout 数", str(total_rollouts)],
            ["正确 rollout 数", str(total_correct)],
            ["自动成多簇的正确题数", str(int(global_stats["multi_question_count"]))],
            ["正确 rollout 平均段落数", fmt(paragraph_count_stats["mean"])],
            ["正确 rollout 段落数中位数", fmt(paragraph_count_stats["median"])],
            ["正确 rollout 段落数范围", f"{int(paragraph_count_stats['min'])} - {int(paragraph_count_stats['max'])}"],
            ["全部 rollout 真实段落数均值", fmt(alignment_all["text_mean"])],
            ["全部 rollout 真实段落数中位数", fmt(alignment_all["text_median"])],
        ],
    ))
    lines.append("")
    lines.append("和 semantic 三分类版不同，这里 path 统计不再依赖 `method_family` 标签，因此全部 `500` 题都可以直接进入 path-only 统计。")
    lines.append("")
    lines.append("## 2. 段落对齐与 hidden 序列构造")
    lines.append("")
    lines.append("- 先把文本里的字面量 `\\n` 还原成真实换行。")
    lines.append("- 再按空段 `\\n\\s*\\n+` 切成段落。")
    lines.append("- token 侧把 `Ċ` 和字面量 `\\n` 都统一看成换行，只在累计至少两个换行时切段。")
    lines.append("- 每段内部对对应 token hidden states 做 mean pool。")
    lines.append("- 再把段落级 hidden 序列重采样到统一的 `10` 个 normalized progress 点。")
    lines.append("")
    lines.append(
        "这套修正后，在全 `4000` 条 rollout 上，token 侧段落数与文本侧真实段落数的 exact-match 是 `"
        + fmt(alignment_all["exact_match_fraction"] * 100, 1)
        + "%`，MAE 是 `"
        + fmt(alignment_all["mae"], 3)
        + "`；只看正确 rollout，则 exact-match 是 `"
        + fmt(alignment_correct["exact_match_fraction"] * 100, 1)
        + "%`，MAE 是 `"
        + fmt(alignment_correct["mae"], 3)
        + "`。"
    )
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/paragraph_count_histogram.png)")
    lines.append("")
    lines.append("## 3. Same Path vs Different Path")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_pair_curves.png)")
    lines.append("")
    lines.append("图中的阴影带表示 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append("这张图最直接回答的问题是：在统一的段落进度上，不同路线之间的 latent-space 距离，是否整体高于同一路线内部的扰动。")
    lines.append("")
    lines.append("## 3.1 先题内平均，再跨题平均")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_pair_curves_question_avg.png)")
    lines.append("")
    lines.append("这张图先在题内求 `Same Path` / `Different Path` 的均值曲线，再把题当作单位跨题平均。当前阴影画的是 `均值 ± 1 标准差`，不是方差。")
    lines.append("")
    lines.append("更适合作为论文主图的是下面这张：每个 progress 点都画 `across prompts` 的 `95% CI`，而不是 `std`。")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_pair_curves_question_avg_ci95.png)")
    lines.append("")
    lines.append(
        "Caption: For each prompt, we first compute the average pairwise latent distance for same-path and different-path trajectory pairs, "
        "and then average these values across prompts. Shaded regions denote 95% confidence intervals over prompts."
    )
    lines.append("")
    lines.append("如果希望弱化重尾题目的影响，可以改看分位数区间版：阴影改成跨题的 `q25-q75`。")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_pair_curves_question_avg_iqr.png)")
    lines.append("")
    lines.append("## 3.2 逐 progress 的题内成立率")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_ordering_fraction_curve.png)")
    lines.append("")
    lines.append("这里统计的是：在每个 progress 点上，有多少题满足 `Different Path > Same Path`。")
    lines.append("")
    lines.append("## 3.3 题内 gap 曲线")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_gap_curve.png)")
    lines.append("")
    lines.append("这里直接画 `Different Path - Same Path`，方便弱化不同题目绝对尺度的差异。")
    lines.append("")
    lines.append("最适合回答核心问题的是下面这张 `within-prompt gap + 95% CI`：")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_within_prompt_gap_curve_ci95.png)")
    lines.append("")
    lines.append(
        "Caption: We report the within-prompt separation gap between different-path and same-path trajectory pairs. "
        "Shaded regions denote 95% confidence intervals over prompts."
    )
    lines.append("")
    lines.append("把它显式写成 `within-prompt gap`，就是每道题内先算 `Different Path - Same Path`，再跨题聚合。下面这张图的阴影也改成 `q25-q75`：")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_within_prompt_gap_curve_iqr.png)")
    lines.append("")
    lines.append("## 4. 标量摘要")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_pair_summary.png)")
    lines.append("")
    lines.append(md_table(["Path 类型", "Pair 数", "前段均值", "中后段均值", "后段均值", "终点均值"], rows))
    lines.append("")
    lines.append(f"- `Same Path` 中后段均值：`{fmt(pair_summary['same_path']['midlate'])}`")
    lines.append(f"- `Different Path` 中后段均值：`{fmt(pair_summary['different_path']['midlate'])}`")
    lines.append("")
    lines.append("## 5. 题内排序在多少题上成立")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_pair_ordering.png)")
    lines.append("")
    lines.append(md_table(
        ["检验", "可比较题数", "成立占比"],
        [["Different Path > Same Path", str(ordering_stats["comparable_count"]), fmt(ordering_stats["different_path_gt_same_path_fraction"] * 100, 1) + "%"]],
    ))
    lines.append("")
    lines.append("进一步把整条、前段、中段、后段分开统计：")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_path_pair_ordering_stage_bars.png)")
    lines.append("")
    lines.append(md_table(
        ["阶段", "Different Path > Same Path"],
        [[str(row["stage"]), fmt(float(row["different_path_gt_same_path_fraction"]) * 100, 1) + "%"] for row in stage_rows],
    ))
    lines.append("")
    lines.append("## 6. 与全局几何分离余量的对应")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/global_within_between_gap_curve.png)")
    lines.append("")
    lines.append("这张双 panel 图当前的阴影同样是 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append("如果还是希望保留这组 `same/different` 双 panel，对应的 `95% CI over prompts` 版本如下：")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/global_within_between_gap_curve_ci95.png)")
    lines.append("")
    lines.append("对应的分位数区间版如下：")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/global_within_between_gap_curve_iqr.png)")
    lines.append("")
    lines.append(
        "在几何层面，`"
        + str(int(global_stats["multi_question_count"]))
        + "` 道多簇正确题的中后段分离余量均值是 `"
        + fmt(global_stats["gap_midlate_mean"])
        + "`，正值占比是 `"
        + fmt(global_stats["gap_midlate_positive_fraction"] * 100, 1)
        + "%`。"
    )
    lines.append("")
    lines.append("因此 path-only 版本的核心结论可以直接表述成：只要正确 rollout 在 hidden cluster 上真正分叉为不同 path，它们的段落级 latent-space 距离通常就会高于同一路径内部的扰动。")
    lines.append("")
    lines.append("## 7. 几道题内二分类曲线例子")
    lines.append("")
    for qid in REPRESENTATIVE_PATH_QUESTIONS:
        lines.append(f"### `{qid}` 题内二分类均值曲线")
        lines.append("")
        lines.append(f"![]({PLOTS_SUBDIR}/{qid}_path_binary_question_curve.png)")
        lines.append("")
    lines.append("## 8. 三道经典题正例")
    lines.append("")
    for idx, case in enumerate(case_bundle, start=1):
        lines.append(f"### 8.{idx} `{case['question_id']}`：{case['title_zh']}")
        lines.append("")
        lines.append("> " + case["question_text"])
        lines.append("")
        if not case["has_different_path"]:
            lines.append("这题所有正确 rollout 都落在同一个 cluster，因此它只作为单路径基线，不展示 `Different Path` 正例。")
            lines.append("")
        for pair in case["pairs"]:
            lines.append(
                f"#### {CASE_PAIR_NAME_ZH_PATH.get(pair['name'], pair['name'])}：A{pair['answers'][0]} vs A{pair['answers'][1]} "
                f"（段落数 {pair['left_paragraph_count']} vs {pair['right_paragraph_count']}）"
            )
            lines.append("")
            lines.append(f"![]({PLOTS_SUBDIR}/{pair['pca3d_plot']})")
            lines.append("")
        lines.append(f"![]({PLOTS_SUBDIR}/{case['pair_curve_plot']})")
        lines.append("")
        lines.append("#### 代表 rollout 标签表")
        lines.append("")
        lines.append(case["rollout_table"])
        lines.append("")
        lines.append("#### 代表 rollout 文本")
        lines.append("")
        lines.extend(case["text_blocks"])
    lines.append("## 9. 对 intrinsic reward 的解释")
    lines.append("")
    lines.append("如果不再强调语义方法标签，而只强调 path，本页结论可以压成更干净的训练解释：")
    lines.append("")
    lines.append("- `Same Path` 表示组内扰动。")
    lines.append("- `Different Path` 表示 hidden 轨迹已经真正分叉。")
    lines.append("- reward 更应该奖励“在保持正确性的前提下，持续走出不同 path”的探索。")
    lines.append("")
    lines.append("这时最自然的叙述不再是“方法多样性”，而是“有效路线多样性”。")
    lines.append("")
    return "\n".join(lines) + "\n"


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    addition = f"- [{DOC_PATH.name}]({DOC_PATH.name})\n"
    if addition not in text:
        text += addition
        report15.base.write_text(readme_path, text)


def main() -> None:
    if PLOTS_DIR.exists():
        shutil.rmtree(PLOTS_DIR)
    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    base_question_rows = report15.base.read_json(report15.base.QUESTION_METRICS_PATH)
    answer_rows = report15.base.read_csv(report15.base.ANSWER_METRICS_PATH)
    label_blocks = report15.base.read_json(FULL_LABELS_PATH)
    labels_by_question = {block["question_id"]: {int(item["answer_index"]): item for item in block.get("labels", [])} for block in label_blocks}

    pooled_question_rows = report15.build_pooled_question_rows(answer_rows, base_question_rows)
    pair_stats = compute_path_pair_stats(answer_rows)
    question_curve_rows = compute_question_path_curve_rows(answer_rows)
    ordering_fraction_rows = compute_path_ordering_fraction_rows(question_curve_rows)
    ordering_stats = compute_path_ordering_stats(question_curve_rows)
    stage_rows = compute_stage_path_ordering_rows(question_curve_rows)
    paragraph_alignment_stats = report15.compute_paragraph_alignment_stats(answer_rows)
    pair_summary = compute_path_pair_summary(pair_stats["pair_type_scalars"])
    paragraph_hist_payload, paragraph_count_stats = build_paragraph_hist_payload(pair_stats["paragraph_count_rows"])
    global_gap_payload, global_stats = compute_global_gap_payload(pooled_question_rows)
    global_gap_ci_payload = compute_global_gap_ci_payload(pooled_question_rows)
    global_gap_quantile_payload = compute_global_gap_quantile_payload(pooled_question_rows)

    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    manifest_plots: list[dict] = []
    save_plot_payload(manifest_plots, "paragraph_count_histogram.json", paragraph_hist_payload, "histogram", "paragraph_count_histogram.png")
    save_plot_payload(manifest_plots, "labeled500_path_pair_curves.json", build_pair_curve_payload(pair_stats["pair_type_curves"]), "curve", "labeled500_path_pair_curves.png")
    save_plot_payload(manifest_plots, "labeled500_path_pair_curves_question_avg.json", build_question_avg_payload(question_curve_rows), "curve", "labeled500_path_pair_curves_question_avg.png")
    save_plot_payload(manifest_plots, "labeled500_path_pair_curves_question_avg_ci95.json", build_question_avg_ci_payload(question_curve_rows), "curve", "labeled500_path_pair_curves_question_avg_ci95.png")
    save_plot_payload(manifest_plots, "labeled500_path_pair_curves_question_avg_iqr.json", build_question_avg_quantile_payload(question_curve_rows), "curve", "labeled500_path_pair_curves_question_avg_iqr.png")
    save_plot_payload(manifest_plots, "labeled500_path_ordering_fraction_curve.json", build_ordering_fraction_payload(ordering_fraction_rows), "curve", "labeled500_path_ordering_fraction_curve.png")
    save_plot_payload(manifest_plots, "labeled500_path_gap_curve.json", build_question_gap_payload(question_curve_rows), "curve", "labeled500_path_gap_curve.png")
    save_plot_payload(manifest_plots, "labeled500_within_prompt_gap_curve_ci95.json", build_within_prompt_gap_ci_payload(question_curve_rows), "curve", "labeled500_within_prompt_gap_curve_ci95.png")
    save_plot_payload(manifest_plots, "labeled500_within_prompt_gap_curve_iqr.json", build_within_prompt_gap_quantile_payload(question_curve_rows), "curve", "labeled500_within_prompt_gap_curve_iqr.png")
    save_plot_payload(manifest_plots, "labeled500_path_pair_summary.json", build_summary_bar_payload(pair_stats["pair_type_scalars"], pair_summary), "bar_group", "labeled500_path_pair_summary.png")
    save_plot_payload(manifest_plots, "labeled500_path_pair_ordering.json", build_ordering_bar_payload(ordering_stats), "bar_group", "labeled500_path_pair_ordering.png")
    save_plot_payload(manifest_plots, "labeled500_path_pair_ordering_stage_bars.json", build_stage_ordering_payload(stage_rows), "bar_group", "labeled500_path_pair_ordering_stage_bars.png")
    save_plot_payload(manifest_plots, "global_within_between_gap_curve.json", global_gap_payload, "curve_panels", "global_within_between_gap_curve.png")
    save_plot_payload(manifest_plots, "global_within_between_gap_curve_ci95.json", global_gap_ci_payload, "curve_panels", "global_within_between_gap_curve_ci95.png")
    save_plot_payload(manifest_plots, "global_within_between_gap_curve_iqr.json", global_gap_quantile_payload, "curve_panels", "global_within_between_gap_curve_iqr.png")

    for question_id in REPRESENTATIVE_PATH_QUESTIONS:
        tri_row = next((row for row in question_curve_rows if row["question_id"] == question_id), None)
        if tri_row is None:
            continue
        save_plot_payload(
            manifest_plots,
            f"{question_id}_path_binary_question_curve.json",
            build_single_question_curve_payload(tri_row, f"{question_id}: path-binary mean curves"),
            "curve",
            f"{question_id}_path_binary_question_curve.png",
        )

    case_bundle = build_case_bundle(by_question_answer, labels_by_question)
    for case in case_bundle:
        save_plot_payload(
            manifest_plots,
            f"{case['question_id']}_path_pair_intuitive.json",
            build_case_pair_curves_payload(case),
            "curve",
            case["pair_curve_plot"],
        )
        for pair_idx, pair in enumerate(case["pairs"]):
            save_plot_payload(
                manifest_plots,
                f"{case['question_id']}_path_pairtraj_pca3d_{pair_idx}.json",
                build_pair_pca3d_payload(case["question_id"], tuple(pair["answers"]), pair["name"], by_question_answer),
                "pca_3d",
                pair["pca3d_plot"],
            )

    for item in SUPPLEMENTAL_PAIR_PCA_CONFIG:
        question_id = item["question_id"]
        for pair in item["pairs"]:
            save_plot_payload(
                manifest_plots,
                f"{question_id}_pairtraj_pca3d_{pair['suffix']}.json",
                build_pair_pca3d_payload(question_id, tuple(pair["answers"]), pair["name"], by_question_answer),
                "pca_3d",
                f"{question_id}_pairtraj_pca3d_{pair['suffix']}.png",
            )

    write_json(PLOT_MANIFEST_PATH, {"plots": manifest_plots})
    replot_path.regenerate_from_export_dir(EXPORT_DIR, PLOTS_DIR)

    total_questions = len({row["question_id"] for row in answer_rows})
    total_rollouts = len(answer_rows)
    total_correct = sum(1 for row in answer_rows if row["correct"] == "1")
    markdown = build_markdown(
        global_stats=global_stats,
        pair_stats=pair_stats,
        pair_summary=pair_summary,
        ordering_stats=ordering_stats,
        stage_rows=stage_rows,
        case_bundle=case_bundle,
        total_questions=total_questions,
        total_rollouts=total_rollouts,
        total_correct=total_correct,
        paragraph_count_stats=paragraph_count_stats,
        paragraph_alignment_stats=paragraph_alignment_stats,
    )
    report15.base.write_text(DOC_PATH, markdown)

    summary = {
        "align_segments": report15.ALIGN_SEGMENTS,
        "global_stats": global_stats,
        "path_pair_summary": pair_summary,
        "ordering_stats": ordering_stats,
        "stage_rows": stage_rows,
        "total_questions": total_questions,
        "total_rollouts": total_rollouts,
        "total_correct": total_correct,
        "paragraph_count_stats": paragraph_count_stats,
        "paragraph_alignment_stats": paragraph_alignment_stats,
        "plots_dir": str(PLOTS_DIR),
        "export_dir": str(EXPORT_DIR),
        "doc_path": str(DOC_PATH),
    }
    write_json(SUMMARY_PATH, summary)
    write_json(EXPORT_SUMMARY_PATH, summary)
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    shutil.copy2(REPO_ROOT / "analysis_scripts" / "plot_path_pair_report_500q_paragraph_pool_10bin_v1.py", PLOT_SCRIPT_COPY_PATH)
    update_readme()


if __name__ == "__main__":
    main()
