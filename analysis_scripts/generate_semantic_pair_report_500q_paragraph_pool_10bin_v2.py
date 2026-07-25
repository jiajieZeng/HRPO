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
import analysis_scripts.plot_semantic_pair_report_500q_paragraph_pool_10bin_v2 as replot_v2  # noqa: E402


RUN_DIR = report15.RUN_DIR
REPORT_DIR = report15.REPORT_DIR
PLOTS_SUBDIR = "plots_paragraph_pool_10bin_v2"
PLOTS_DIR = REPORT_DIR / PLOTS_SUBDIR
EXPORT_SUBDIR = "semantic_pair_report_500q_paragraph_pool_10bin_v2"
EXPORT_DIR = REPORT_DIR / "report_data" / EXPORT_SUBDIR
SCRIPTS_DIR = REPORT_DIR / "scripts"

DOC_PATH = REPORT_DIR / "15_semantic_pair_report_500q_paragraph_pool_10bin_v2.md"
SUMMARY_PATH = REPORT_DIR / "report_data" / "semantic_pair_report_500q_paragraph_pool_10bin_v2_summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_semantic_pair_report_500q_paragraph_pool_10bin_v2.py"
PLOT_SCRIPT_COPY_PATH = SCRIPTS_DIR / "plot_semantic_pair_report_500q_paragraph_pool_10bin_v2.py"
PLOT_MANIFEST_PATH = EXPORT_DIR / "plot_manifest.json"
EXPORT_SUMMARY_PATH = EXPORT_DIR / "summary.json"

SOFT_PAIR_TYPE_COLORS = {
    "same_family_same_route": "#7aa6a3",
    "same_family_diff_route": "#e2ac72",
    "diff_family": "#cf7f8f",
}
SOFT_CLUSTER_COLORS = ["#7aa6a3", "#8ea3d1", "#d2a1c2", "#dfa96f", "#a1bf7f", "#d59282", "#90b4d0", "#b7a2d8"]
SOFT_NEUTRAL_COLORS = {
    "blue": "#8ea3d1",
    "teal": "#7aa6a3",
    "rose": "#cf7f8f",
    "gold": "#e2ac72",
    "green": "#a1bf7f",
    "brown": "#7d726c",
}

PAPER_RELATION_LABELS = {
    "same_family_same_route": "Same Method, Same Route",
    "same_family_diff_route": "Same Method, Different Route",
    "diff_family": "Different Methods",
}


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


def answer_meta(question_id: str, answer_index: int, by_question_answer, labels_by_question) -> dict:
    row = by_question_answer[question_id][answer_index]
    label = labels_by_question[question_id][answer_index]
    return {
        "cluster_label": row["cluster_label"],
        "method_family": label["method_family"],
        "style_label": label.get("style_label", "-"),
        "detail_score": label.get("detail_score", "-"),
        "method_summary_zh": label.get("method_summary_zh", ""),
        "response_token_count": row.get("response_token_count", "-"),
    }


def cluster_color(cluster_label: str, fallback_idx: int = 0) -> str:
    if cluster_label and cluster_label != "-":
        offset = max(0, ord(str(cluster_label)[0]) - ord("A"))
        return SOFT_CLUSTER_COLORS[offset % len(SOFT_CLUSTER_COLORS)]
    return SOFT_CLUSTER_COLORS[fallback_idx % len(SOFT_CLUSTER_COLORS)]


def save_plot_payload(manifest_plots: list[dict], data_file: str, payload: dict, kind: str, output_file: str) -> None:
    write_json(EXPORT_DIR / data_file, payload)
    manifest_plots.append({"kind": kind, "data_file": data_file, "output_file": output_file})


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
                        "label": "Within-Route Mean",
                        "color": SOFT_PAIR_TYPE_COLORS["same_family_same_route"],
                        "y": within_mean.tolist(),
                        "band": {"lower": (within_mean - within_std).tolist(), "upper": (within_mean + within_std).tolist(), "alpha": 0.16},
                    },
                    {
                        "label": "Cross-Route Mean",
                        "color": SOFT_PAIR_TYPE_COLORS["diff_family"],
                        "y": between_mean.tolist(),
                        "band": {"lower": (between_mean - between_std).tolist(), "upper": (between_mean + between_std).tolist(), "alpha": 0.14},
                    },
                ],
            },
            {
                "title": "Latent-Space Separation Margin",
                "x": list(report15.ALIGN_BIN_CENTERS),
                "x_label": "Reasoning Progress",
                "y_label": "Distance Gap",
                "hline_zero": True,
                "series": [
                    {
                        "label": "Cross-Route minus Within-Route",
                        "color": SOFT_NEUTRAL_COLORS["gold"],
                        "y": gap_mean.tolist(),
                        "band": {"lower": (gap_mean - gap_std).tolist(), "upper": (gap_mean + gap_std).tolist(), "alpha": 0.16},
                    }
                ],
            },
        ],
        "raw_curves": {
            "within": within_curves.tolist(),
            "between": between_curves.tolist(),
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


def compute_pair_type_summary(pair_type_scalars: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows = pair_type_scalars[pair_type]
        summary[pair_type] = {}
        for metric in ["early", "midlate", "late", "endpoint"]:
            summary[pair_type][metric] = mean([float(row[metric]) for row in rows])
    return summary


def build_pair_type_curve_payload(pair_type_curves: dict[str, list[list[float]]]) -> dict:
    series = []
    raw_curves = {}
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        raw_curves[pair_type] = curves.tolist()
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        series.append(
            {
                "label": PAPER_RELATION_LABELS[pair_type],
                "color": SOFT_PAIR_TYPE_COLORS[pair_type],
                "y": curve_mean.tolist(),
                "band": {"lower": (curve_mean - curve_std).tolist(), "upper": (curve_mean + curve_std).tolist(), "alpha": 0.16},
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
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        curves = np.asarray([row[pair_type] for row in question_curve_rows if row[pair_type] is not None], dtype=np.float64)
        raw_curves[pair_type] = curves.tolist()
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        series.append(
            {
                "label": PAPER_RELATION_LABELS[pair_type],
                "color": SOFT_PAIR_TYPE_COLORS[pair_type],
                "y": curve_mean.tolist(),
                "band": {"lower": (curve_mean - curve_std).tolist(), "upper": (curve_mean + curve_std).tolist(), "alpha": 0.16},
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
        "question_curve_rows": question_curve_rows,
        "raw_curves": raw_curves,
    }


def build_ordering_fraction_payload(ordering_fraction_rows: dict[str, list[float]]) -> dict:
    labels = {
        "same_diff_gt_same_same_fraction_curve": "within-question: same-family diff-route > same-family same-route",
        "diff_family_gt_same_family_fraction_curve": "within-question: diff-family > same-family",
        "diff_family_gt_same_diff_fraction_curve": "extra: diff-family > same-family diff-route",
    }
    colors = {
        "same_diff_gt_same_same_fraction_curve": SOFT_PAIR_TYPE_COLORS["same_family_diff_route"],
        "diff_family_gt_same_family_fraction_curve": SOFT_PAIR_TYPE_COLORS["diff_family"],
        "diff_family_gt_same_diff_fraction_curve": SOFT_PAIR_TYPE_COLORS["same_family_same_route"],
    }
    series = []
    for key, values in ordering_fraction_rows.items():
        if not values:
            continue
        series.append({"label": labels[key], "color": colors[key], "y": values})
    return {
        "panel": {
            "title": "Ordering Fraction over Reasoning Progress",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Question Fraction",
            "ylim": [0.0, 1.0],
            "series": series,
        },
        "ordering_fraction_rows": ordering_fraction_rows,
    }


def build_question_gap_payload(question_curve_rows: list[dict]) -> dict:
    gap1_rows = [
        (np.asarray(row["same_family_diff_route"], dtype=np.float64) - np.asarray(row["same_family_same_route"], dtype=np.float64))
        for row in question_curve_rows
        if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None
    ]
    gap2_rows = [
        (
            np.asarray(row["diff_family"], dtype=np.float64)
            - np.mean(
                np.asarray([curve for curve in [row["same_family_same_route"], row["same_family_diff_route"]] if curve is not None], dtype=np.float64),
                axis=0,
            )
        )
        for row in question_curve_rows
        if row["diff_family"] is not None and any(row[key] is not None for key in ["same_family_same_route", "same_family_diff_route"])
    ]
    gap3_rows = [
        np.asarray(row["diff_family"], dtype=np.float64) - np.asarray(row["same_family_diff_route"], dtype=np.float64)
        for row in question_curve_rows
        if row["diff_family"] is not None and row["same_family_diff_route"] is not None
    ]

    series = []
    if gap1_rows:
        gap1_arr = np.asarray(gap1_rows, dtype=np.float64)
        mean_curve = gap1_arr.mean(axis=0)
        std_curve = gap1_arr.std(axis=0)
        series.append(
            {
                "label": "gap1 = same-family diff-route - same-family same-route",
                "color": SOFT_PAIR_TYPE_COLORS["same_family_diff_route"],
                "y": mean_curve.tolist(),
                "band": {"lower": (mean_curve - std_curve).tolist(), "upper": (mean_curve + std_curve).tolist(), "alpha": 0.16},
            }
        )
    if gap2_rows:
        gap2_arr = np.asarray(gap2_rows, dtype=np.float64)
        mean_curve = gap2_arr.mean(axis=0)
        std_curve = gap2_arr.std(axis=0)
        series.append(
            {
                "label": "gap2 = diff-family - same-family",
                "color": SOFT_PAIR_TYPE_COLORS["diff_family"],
                "y": mean_curve.tolist(),
                "band": {"lower": (mean_curve - std_curve).tolist(), "upper": (mean_curve + std_curve).tolist(), "alpha": 0.16},
            }
        )
    if gap3_rows:
        gap3_arr = np.asarray(gap3_rows, dtype=np.float64)
        mean_curve = gap3_arr.mean(axis=0)
        std_curve = gap3_arr.std(axis=0)
        series.append(
            {
                "label": "extra gap = diff-family - same-family diff-route",
                "color": SOFT_PAIR_TYPE_COLORS["same_family_same_route"],
                "y": mean_curve.tolist(),
                "band": {"lower": (mean_curve - std_curve).tolist(), "upper": (mean_curve + std_curve).tolist(), "alpha": 0.12},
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
        "gap_rows": {
            "gap1": [row.tolist() for row in gap1_rows],
            "gap2": [row.tolist() for row in gap2_rows],
            "gap3": [row.tolist() for row in gap3_rows],
        },
    }


def build_summary_bar_payload(pair_type_scalars: dict[str, list[dict[str, float]]], pair_type_summary: dict[str, dict[str, float]]) -> dict:
    metrics = ["early", "midlate", "late", "endpoint"]
    groups = ["early", "midlate", "late", "endpoint"]
    series = []
    raw_values = {}
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        raw_values[pair_type] = {metric: [float(row[metric]) for row in pair_type_scalars[pair_type]] for metric in metrics}
        series.append(
            {
                "label": PAPER_RELATION_LABELS[pair_type],
                "color": SOFT_PAIR_TYPE_COLORS[pair_type],
                "values": [float(pair_type_summary[pair_type][metric]) for metric in metrics],
            }
        )
    return {
        "title": "Average Latent-Space Distance",
        "groups": groups,
        "x_label": "Reasoning Relation",
        "y_label": "Mean Pairwise Latent-Space Cosine Distance",
        "series": series,
        "width": 0.24,
        "annotate": None,
        "raw_values": raw_values,
    }


def build_ordering_bar_payload(ordering_stats: dict) -> dict:
    values = [
        ordering_stats["same_diff_gt_same_same_fraction"],
        ordering_stats["diff_family_gt_same_family_fraction"],
        ordering_stats["diff_family_gt_same_diff_fraction"],
    ]
    return {
        "title": "Question-Level Ordering Fraction",
        "groups": ["same-diff > same-same", "diff-family > same-family", "extra: diff-family > same-diff"],
        "y_label": "Question Fraction",
        "ylim": [0.0, 1.0],
        "series": [
            {
                "label": "fraction",
                "color": SOFT_NEUTRAL_COLORS["gold"],
                "values": values,
            }
        ],
        "width": 0.56,
        "annotate": "percent",
        "ordering_stats": ordering_stats,
    }


def build_stage_ordering_payload(stage_rows: list[dict[str, float | str]]) -> dict:
    stage_label_map = {"整条": "whole", "前段": "early", "中段": "mid", "后段": "late"}
    groups = [stage_label_map.get(str(row["stage"]), str(row["stage"])) for row in stage_rows]
    return {
        "title": "Stage-Wise Ordering Fraction",
        "groups": groups,
        "y_label": "Question Fraction",
        "ylim": [0.0, 1.0],
        "series": [
            {
                "label": "same-diff > same-same",
                "color": SOFT_PAIR_TYPE_COLORS["same_family_diff_route"],
                "values": [float(row["same_diff_gt_same_same_fraction"]) for row in stage_rows],
            },
            {
                "label": "diff-family > same-family",
                "color": SOFT_PAIR_TYPE_COLORS["diff_family"],
                "values": [float(row["diff_family_gt_same_family_fraction"]) for row in stage_rows],
            },
            {
                "label": "extra: diff-family > same-diff",
                "color": SOFT_PAIR_TYPE_COLORS["same_family_same_route"],
                "values": [float(row["diff_family_gt_same_diff_fraction"]) for row in stage_rows],
            },
        ],
        "annotate": "percent",
        "width": 0.22,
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
        "title": "Correct rollout paragraph-count distribution",
        "x_label": "Paragraph Count per Answer",
        "y_label": "Answer Count",
        "values": counts,
        "bins": bins,
        "color": SOFT_NEUTRAL_COLORS["blue"],
        "stats": stats,
    }
    return payload, stats


def build_single_question_curve_payload(question_curve_row: dict, title: str) -> dict:
    series = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        values = question_curve_row.get(pair_type)
        if values is None:
            continue
        pair_count = int(question_curve_row.get(f"{pair_type}_pair_count", 0))
        series.append(
            {
                "label": PAPER_RELATION_LABELS[pair_type],
                "color": SOFT_PAIR_TYPE_COLORS[pair_type],
                "y": values,
            }
        )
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
    for idx, pair in enumerate(case_data["pairs"]):
        color = SOFT_CLUSTER_COLORS[idx % len(SOFT_CLUSTER_COLORS)]
        series.append(
            {
                "label": f"{pair['name']}: A{pair['answers'][0]} vs A{pair['answers'][1]}",
                "color": color,
                "y": pair["curve"],
            }
        )
    return {
        "panel": {
            "title": f"{case_data['question_id']}: Average Latent-Space Distance",
            "x": list(report15.ALIGN_BIN_CENTERS),
            "x_label": "Reasoning Progress",
            "y_label": "Pairwise Latent-Space Cosine Distance",
            "series": series,
        },
        "pairs": case_data["pairs"],
    }


def build_pair_pca3d_payload(question_id: str, answer_pair: tuple[int, int], pair_name: str, by_question_answer, labels_by_question) -> dict:
    prompt_start = intuitive_base.load_prompt_start_state(question_id)
    seq_map: dict[int, torch.Tensor] = {}
    for answer_index in answer_pair:
        paragraph_seq = report15.load_paragraph_pooled_sequence(question_id, answer_index)
        seq_map[answer_index] = torch.cat([prompt_start, paragraph_seq], dim=0)

    projections, explained = extra15.project_sequences_shared_pca_nd(seq_map, n_components=3)
    answers = []
    for idx, answer_index in enumerate(answer_pair):
        meta = answer_meta(question_id, answer_index, by_question_answer, labels_by_question)
        answers.append(
            {
                "answer_index": answer_index,
                "cluster_label": meta["cluster_label"],
                "method_family": meta["method_family"],
                "style_label": meta["style_label"],
                "detail_score": meta["detail_score"],
                "paragraph_count": report15.paragraph_count_for_answer(question_id, answer_index),
                "coords": projections[answer_index].tolist(),
                "color": cluster_color(meta["cluster_label"], idx),
            }
        )
    return {
        "question_id": question_id,
        "title": f"{question_id}: {pair_name}",
        "explained_variance_ratio": explained,
        "answers": answers,
        "view": {"elev": 23, "azim": -58},
    }


def build_rollout_table(question_id: str, selected_answers: list[int], by_question_answer, labels_by_question) -> str:
    rows = []
    for idx in selected_answers:
        meta = answer_meta(question_id, idx, by_question_answer, labels_by_question)
        rows.append(
            [
                f"A{idx}",
                meta["cluster_label"],
                meta["method_family"],
                str(meta["style_label"]),
                str(meta["detail_score"]),
                str(meta["response_token_count"]),
                short(meta["method_summary_zh"], 120),
            ]
        )
    return md_table(["Rollout", "Cluster", "Method family", "Style", "Detail", "Tokens", "LLM 方法摘要"], rows)


def build_classic_text_blocks(question_id: str, selected_answers: list[int], by_question_answer, labels_by_question) -> list[str]:
    lines: list[str] = []
    for idx in selected_answers:
        meta = answer_meta(question_id, idx, by_question_answer, labels_by_question)
        lines.append(
            f"#### A{idx} | cluster={meta['cluster_label']} | family={meta['method_family']} | "
            f"style={meta['style_label']} | detail={meta['detail_score']}"
        )
        lines.append("")
        lines.append(f"LLM 摘要：{meta['method_summary_zh']}")
        lines.append("")
        lines.append("```text")
        lines.append(extra15.wrap_rollout_text(answer_text(question_id, idx)))
        lines.append("```")
        lines.append("")
    return lines


def build_markdown(
    global_stats: dict[str, float],
    pair_stats: dict,
    pair_type_summary: dict[str, dict[str, float]],
    ordering_stats: dict,
    stage_rows: list[dict[str, float | str]],
    case_bundle: list[dict],
    label_question_count: int,
    skipped_blocks: list[dict],
    answer_rows: list[dict[str, str]],
    paragraph_count_stats: dict[str, float],
    paragraph_alignment_stats: dict[str, dict[str, float]],
) -> str:
    rows = []
    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]:
        rows.append(
            [
                intuitive_base.PAIR_TYPE_LABELS_ZH[pair_type],
                str(len(pair_stats["pair_type_scalars"][pair_type])),
                fmt(pair_type_summary[pair_type]["early"]),
                fmt(pair_type_summary[pair_type]["midlate"]),
                fmt(pair_type_summary[pair_type]["late"]),
                fmt(pair_type_summary[pair_type]["endpoint"], 4),
            ]
        )

    total_questions = len({row["question_id"] for row in answer_rows})
    total_rollouts = len(answer_rows)
    total_correct = sum(1 for row in answer_rows if row["correct"] == "1")
    alignment_all = paragraph_alignment_stats["all_rollouts"]
    alignment_correct = paragraph_alignment_stats["correct_rollouts"]

    lines: list[str] = []
    lines.append("# 500 题语义版 Pair 曲线报告（`\\n\\n` 段落 mean-pool 版，v2）")
    lines.append("")
    lines.append("这份文档保留 `15_semantic_pair_report_500q_paragraph_pool_10bin.md` 的分析骨架和统计口径，只做三类输出层增强：")
    lines.append("")
    lines.append("- 全部图片重绘成更柔和的配色。")
    lines.append("- 经典例题里的 PCA 轨迹图统一换成 3D shared PCA。")
    lines.append("- 经典例题对应的 rollout 文本直接写进报告。")
    lines.append("")
    lines.append("同时，这一版把所有画图所需数值单独保存到 `report_data/semantic_pair_report_500q_paragraph_pool_10bin_v2/`，并把复绘脚本保存为 `scripts/plot_semantic_pair_report_500q_paragraph_pool_10bin_v2.py`。")
    lines.append("")
    lines.append("新的口径与旧版 15 一致：")
    lines.append("")
    lines.append("- 每道题把 `8` 个 rollout 一起送进 LLM，统一标注 `method_family`。")
    lines.append("- 只在正确 rollout 之间做 pair。")
    lines.append("- pair 类型分三类：")
    lines.append("- `同方法同走法`：`method_family` 相同，hidden cluster 也相同。")
    lines.append("- `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。")
    lines.append("- `不同方法`：`method_family` 不同。")
    lines.append("- 每条回答先在文本侧把字面量 `\\n` 还原成换行，再按空段切分；每一段内部对对应 token hidden states mean pool；再把段落级 hidden state 序列对齐到统一的 `10` 个 normalized progress 点。")
    lines.append("")
    lines.append("## 1. 这次的语义分析已经是 500 题口径")
    lines.append("")
    lines.append(
        md_table(
            ["量", "数值"],
            [
                ["LLM 标注题数", str(label_question_count)],
                ["用于语义 pair 统计的题数", str(label_question_count - len(skipped_blocks))],
                ["因缺失标签而跳过的题数", str(len(skipped_blocks))],
                ["全量题数", str(total_questions)],
                ["全量 rollout 数", str(total_rollouts)],
                ["正确 rollout 数", str(total_correct)],
                ["自动成多簇的正确题数", str(int(global_stats["multi_question_count"]))],
                ["正确 rollout 平均段落数", fmt(paragraph_count_stats["mean"])],
                ["正确 rollout 段落数中位数", fmt(paragraph_count_stats["median"])],
                ["正确 rollout 段落数范围", f"{int(paragraph_count_stats['min'])} - {int(paragraph_count_stats['max'])}"],
                ["全部 rollout 真实段落数均值", fmt(alignment_all["text_mean"])],
                ["全部 rollout 真实段落数中位数", fmt(alignment_all["text_median"])],
            ],
        )
    )
    lines.append("")
    lines.append("这次不是把 24 道题的趋势图简单重画一遍，而是直接在 500 题全量语义标签上，用 `\\n\\n` 段落 mean-pool distance 重新统计三类 pair。")
    if skipped_blocks:
        lines.append("")
        lines.append("这批里有极少数题因为 LLM 返回缺标签而被自动跳过，不进入三类 pair 统计。当前实际跳过的是：")
        lines.append("")
        for item in skipped_blocks:
            miss = ", ".join(f"A{idx}" for idx in item["missing_correct_answer_indexes"])
            lines.append(f"- `{item['question_id']}`：缺失 `{miss}` 的语义标签")
    lines.append("")
    lines.append("## 2. 段落数不对齐时，我怎么对齐")
    lines.append("")
    lines.append("这一步是这版报告最关键的区别。不同 rollout 的段落数并不一样，不能直接按“第 3 段对第 3 段”去比，所以我用了两层处理：")
    lines.append("")
    lines.append("1. 文本侧的真实段落数：")
    lines.append("- 先把 `trimmed_response.txt` 里的字面量 `\\n` 还原成真实换行。")
    lines.append("- 再用 `\\n\\s*\\n+` 这种空段规则切分段落。")
    lines.append("- 所以真实段落数不是旧版直接 `split(\"\\n\\n\")` 的结果；旧版会漏掉一批写成字面量 `\\n\\n` 的段落。")
    lines.append("")
    lines.append("2. token 侧的段落边界：")
    lines.append("- 先把 token 里的 `Ċ` 和字面量 `\\n` 都统一看成换行。")
    lines.append("- 然后只在“相邻内容块之间累计出现至少 2 个换行”时切段。")
    lines.append("- 这一步避免把公式内部、单个换行、列表换行误判成新段落。")
    lines.append("")
    lines.append("3. 文本侧和 token 侧不完全一致时：")
    lines.append("- 段落数分布一律以文本侧的真实段落数为准。")
    lines.append("- hidden pooling 一律以 token 侧推断出来的段落边界为准。")
    lines.append(
        "- 这套修正后，在全 `4000` 条 rollout 上，token 侧段落数与文本侧真实段落数的 exact-match 是 `"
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
    lines.append("4. 对跨 rollout 对齐：")
    lines.append("- 不直接按绝对段号比较。")
    lines.append("- 而是把每条 rollout 的段落级 trajectory 按“完成了多少比例的段落”重采样到统一的 `10` 个 normalized progress 点。")
    lines.append("- 段数少的 rollout 会在多个 progress 点上重复同一个段落 pooled state，这表示它的段落动作本来就更粗。")
    lines.append("")
    lines.append("所以这版曲线的横轴不是“第几段”，而是“段落进度比例”；纵轴是在该段落进度下，对应段落 pooled hidden state 之间的距离。")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/paragraph_count_histogram.png)")
    lines.append("")
    lines.append("## 3. 500 题语义 pair 的 progress 曲线")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_paragraph_pool.png)")
    lines.append("")
    lines.append("图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。")
    lines.append("")
    lines.append("这张图对应的是全量 500 题标注后的正确 pair，只是距离口径改成了“先按 `\\n\\n` 分段，再在对齐后的段落 pooled state 上比较”。")
    lines.append("")
    lines.append("- `同方法同走法` 最低，说明同一路线内主要是小扰动。")
    lines.append("- `同方法不同走法` 更高，说明组织方式 / 动作组合的变化在段落级动作上也能稳定拉开 hidden route。")
    lines.append("- `不同方法` 的高度则告诉我们，高层方法变化在段落级 pooled 口径下还有多强。")
    lines.append("")
    lines.append("但直接把所有 pair 混在一起平均，还是会受不同题目距离尺度不同的影响。下面三张图都改成“先题内比较，再跨题汇总”的口径。")
    lines.append("")
    lines.append("## 3.1 先题内平均，再跨题平均")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_question_avg_paragraph_pool.png)")
    lines.append("")
    lines.append("## 3.2 每个 progress 点上，有多少题满足题内不等式")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_ordering_fraction_curve_paragraph_pool.png)")
    lines.append("")
    lines.append("这张图逐 progress 统计题内不等式成立率，更能说明“规律不是平均幻觉”。")
    lines.append("")
    lines.append("## 3.3 直接画题内 gap")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_question_internal_gap_curve_paragraph_pool.png)")
    lines.append("")
    lines.append("这里直接看 `gap1` 和 `gap2`，弱化不同题目绝对距离尺度不同的问题。")
    lines.append("")
    lines.append("## 4. 500 题语义 pair 的标量摘要")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_summary_paragraph_pool.png)")
    lines.append("")
    lines.append(md_table(["Pair 类型", "Pair 数", "前段均值", "中后段均值", "后段均值", "终点均值"], rows))
    lines.append("")
    lines.append("这张表最值得看的还是中后段：")
    lines.append("")
    lines.append(f"- `同方法同走法`：`{fmt(pair_type_summary['same_family_same_route']['midlate'])}`")
    lines.append(f"- `同方法不同走法`：`{fmt(pair_type_summary['same_family_diff_route']['midlate'])}`")
    lines.append(f"- `不同方法`：`{fmt(pair_type_summary['diff_family']['midlate'])}`")
    lines.append("")
    lines.append("## 5. 不只看均值：逐题排序在多少题里成立")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_ordering_paragraph_pool.png)")
    lines.append("")
    lines.append(
        md_table(
            ["检验", "可比较题数", "成立占比"],
            [
                ["同方法不同走法 > 同方法同走法", str(ordering_stats["comparable_same_count"]), fmt(ordering_stats["same_diff_gt_same_same_fraction"] * 100, 1) + "%"],
                ["不同方法 > 同方法", str(ordering_stats["comparable_method_count"]), fmt(ordering_stats["diff_family_gt_same_family_fraction"] * 100, 1) + "%"],
                ["额外：不同方法 > 同方法不同走法", str(len([row for row in ordering_stats["question_values"] if row["diff_family"] is not None and row["same_family_diff_route"] is not None])), fmt(ordering_stats["diff_family_gt_same_diff_fraction"] * 100, 1) + "%"],
            ],
        )
    )
    lines.append("")
    lines.append("## 6. 这和 500 题几何规律怎么对上")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/global_within_between_gap_curve_paragraph_pool.png)")
    lines.append("")
    lines.append(
        "几何层面，在段落 mean-pool distance 口径下，500 题里 `"
        + str(int(global_stats["multi_question_count"]))
        + "` 道多簇正确题的中后段分离余量均值是 `"
        + fmt(global_stats["gap_midlate_mean"])
        + "`，正值占比是 `"
        + fmt(global_stats["gap_midlate_positive_fraction"] * 100, 1)
        + "%`。"
    )
    lines.append("")
    lines.append("## 7. 几道题内三类均值曲线例子")
    lines.append("")
    for qid in report15.REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        lines.append(f"### `{qid}` 题内三类均值曲线")
        lines.append("")
        lines.append(f"![]({PLOTS_SUBDIR}/{qid}_tri_type_question_curve_paragraph_pool.png)")
        lines.append("")
    lines.append("## 8. 三道经典题的 3D PCA 与 rollout 文本")
    lines.append("")
    lines.append("下面三道题继续只承担直观解释作用，但这次把 pair 的 shared PCA 改成 3D，并把代表 rollout 文本直接附上，方便把几何图和真实文本动作对应起来。")
    lines.append("")
    lines.append("这些 3D PCA 图都使用 `prompt-start + paragraph pooled states` 的共享 PCA。")
    lines.append("")
    for idx, case in enumerate(case_bundle, start=1):
        qid = case["question_id"]
        title = next(item["title_zh"] for item in intuitive_base.CASE_CONFIG if item["question_id"] == qid)
        lines.append(f"### 8.{idx} `{qid}`：{title}")
        lines.append("")
        lines.append("> " + case["question_text"])
        lines.append("")
        for pair in case["pairs"]:
            lines.append(
                f"#### {intuitive_base.CASE_PAIR_NAME_ZH.get(pair['name'], pair['name'])}：A{pair['answers'][0]} vs A{pair['answers'][1]} "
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
    lines.append("## 9. 这对 intrinsic reward 的意义")
    lines.append("")
    lines.append("这次扩到 500 题并把距离改成 `\\n\\n` 段落 mean-pool 口径以后，reward 的解释会更贴近“动作组合”这个概念：")
    lines.append("")
    lines.append("- `trajectory distance matrix` 负责刻画组内 rollout 之间的段落级动作差异。")
    lines.append("- 这类差异既可能来自不同方法，也可能只是同方法下不同的段落组织与检查顺序。")
    lines.append("- `classifier(prefix)` 负责判断这条探索到当前段落进度为止是否仍有效，而不是负责定义探索本身。")
    lines.append("")
    lines.append("如果把这页结论直接压成一个可训练的 reward 公式，我依然推荐写成：")
    lines.append("")
    lines.append("$$")
    lines.append(r"D_{ij}=d_{traj}(i,j)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"s_i=\frac{1}{G-1}\sum_{j\neq i}D_{ij}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"G_i=\mathrm{mean}_{0\le p\le 1.0}P(\text{最终正确}\mid \text{当前 prefix}_i(p))")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"r_i^{int}=z_{\mathrm{group}}(s_i)\cdot \mathrm{stopgrad}(G_i)")
    lines.append("$$")
    lines.append("")
    lines.append("只是这里的 progress 不再是固定 token 比例，而是“对齐到统一 progress 网格的段落 pooled state 序列”。")
    lines.append("")
    lines.append("> 在同一道题的一组 rollout 里，某条正确轨迹是否在段落级动作上相对于组内其他正确轨迹持续保持一条非重复的有效 hidden route，依然是最值得奖励的探索。")
    lines.append("")
    lines.append("## 附：`pair_type_ordering` 到底在比什么")
    lines.append("")
    lines.append("当前这份 `15 hidden paragraph pool 10bin v2` 报告里的 `pair_type_ordering` 不是要求整条曲线每一个 progress 点都满足不等式，也不是直接比较某两条 rollout 的整条轨迹长度。")
    lines.append("")
    lines.append("它的计算顺序是：")
    lines.append("")
    lines.append("1. 先在每一道题内部，分别求三类 pair 的题内均值曲线。")
    lines.append("2. 再把某一段 progress 上的均值压成题级标量。")
    lines.append("3. 对每一道题判断不等式是否成立：成立记 `1`，不成立记 `0`。")
    lines.append("4. 最后对可比较题求平均，得到“有多少题成立”的比例。")
    lines.append("")
    lines.append("这里三条比较分别是：")
    lines.append("")
    lines.append("- 橙色：`同方法不同走法 > 同方法同走法`")
    lines.append("- 红色：`不同方法 > 同方法`")
    lines.append("- 绿色：额外观察，`不同方法 > 同方法不同走法`")
    lines.append("")
    lines.append("为了避免“旧图到底是按整条还是按中后段在比较”的歧义，下面新增一张更直接的图：把整条、前段、中段、后段分别做同样的题内比较，再统计成立比例。")
    lines.append("")
    lines.append(f"![]({PLOTS_SUBDIR}/labeled500_pair_type_ordering_stage_bars.png)")
    lines.append("")
    lines.append(
        md_table(
            ["阶段", "同方法不同走法 > 同方法同走法", "不同方法 > 同方法", "额外：不同方法 > 同方法不同走法"],
            [
                [
                    str(row["stage"]),
                    fmt(float(row["same_diff_gt_same_same_fraction"]) * 100, 1) + "%",
                    fmt(float(row["diff_family_gt_same_family_fraction"]) * 100, 1) + "%",
                    fmt(float(row["diff_family_gt_same_diff_fraction"]) * 100, 1) + "%",
                ]
                for row in stage_rows
            ],
        )
    )
    lines.append("")
    lines.append("这张图更适合汇报，因为它直接回答：规律是只在后段成立，还是前中后都大体成立。")
    lines.append("")
    return "\n".join(lines)


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    addition = "- [15_semantic_pair_report_500q_paragraph_pool_10bin_v2.md](15_semantic_pair_report_500q_paragraph_pool_10bin_v2.md)\n"
    if addition not in text:
        text += addition
        report15.base.write_text(readme_path, text)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    base_question_rows = report15.base.read_json(report15.base.QUESTION_METRICS_PATH)
    answer_rows = report15.base.read_csv(report15.base.ANSWER_METRICS_PATH)
    label_blocks = report15.base.read_json(report15.FULL_LABELS_PATH)
    usable_label_blocks, skipped_blocks = report15.filter_complete_label_blocks(answer_rows, label_blocks)
    pooled_question_rows = report15.build_pooled_question_rows(answer_rows, base_question_rows)
    pair_stats = report15.compute_pair_type_stats(answer_rows, usable_label_blocks)
    question_curve_rows = intuitive_base.compute_question_pair_type_curve_rows(
        answer_rows,
        usable_label_blocks,
        report15.load_paragraph_aligned_sequence,
        report15.cosine_curve_from_sequences,
    )
    ordering_fraction_rows = intuitive_base.compute_progress_ordering_fraction_rows(question_curve_rows)
    ordering_stats = report15.compute_ordering_stats(answer_rows, usable_label_blocks)
    stage_rows = intuitive_base.compute_stage_ordering_fraction_rows(question_curve_rows, report15.ALIGN_BIN_CENTERS)
    paragraph_alignment_stats = report15.compute_paragraph_alignment_stats(answer_rows)
    pair_type_summary = compute_pair_type_summary(pair_stats["pair_type_scalars"])
    paragraph_hist_payload, paragraph_count_stats = build_paragraph_hist_payload(pair_stats["paragraph_count_rows"])
    global_gap_payload, global_stats = compute_global_gap_payload(pooled_question_rows)

    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row
    labels_by_question = {block["question_id"]: {int(item["answer_index"]): item for item in block["labels"]} for block in usable_label_blocks}
    label_lookup = {block["question_id"]: block for block in usable_label_blocks}

    manifest_plots: list[dict] = []
    save_plot_payload(manifest_plots, "paragraph_count_histogram.json", paragraph_hist_payload, "histogram", "paragraph_count_histogram.png")
    save_plot_payload(manifest_plots, "labeled500_pair_type_curves.json", build_pair_type_curve_payload(pair_stats["pair_type_curves"]), "curve", "labeled500_pair_type_curves_paragraph_pool.png")
    save_plot_payload(manifest_plots, "labeled500_pair_type_curves_question_avg.json", build_question_avg_payload(question_curve_rows), "curve", "labeled500_pair_type_curves_question_avg_paragraph_pool.png")
    save_plot_payload(manifest_plots, "labeled500_ordering_fraction_curve.json", build_ordering_fraction_payload(ordering_fraction_rows), "curve", "labeled500_ordering_fraction_curve_paragraph_pool.png")
    save_plot_payload(manifest_plots, "labeled500_question_internal_gap_curve.json", build_question_gap_payload(question_curve_rows), "curve", "labeled500_question_internal_gap_curve_paragraph_pool.png")
    save_plot_payload(manifest_plots, "labeled500_pair_type_summary.json", build_summary_bar_payload(pair_stats["pair_type_scalars"], pair_type_summary), "bar_group", "labeled500_pair_type_summary_paragraph_pool.png")
    save_plot_payload(manifest_plots, "labeled500_pair_type_ordering.json", build_ordering_bar_payload(ordering_stats), "bar_group", "labeled500_pair_type_ordering_paragraph_pool.png")
    save_plot_payload(manifest_plots, "labeled500_pair_type_ordering_stage_bars.json", build_stage_ordering_payload(stage_rows), "bar_group", "labeled500_pair_type_ordering_stage_bars.png")
    save_plot_payload(manifest_plots, "global_within_between_gap_curve.json", global_gap_payload, "curve_panels", "global_within_between_gap_curve_paragraph_pool.png")

    for question_id in report15.REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        if question_id not in label_lookup:
            continue
        tri_row = intuitive_base.build_single_question_pair_type_curve_row(
            question_id,
            answer_rows,
            label_lookup[question_id],
            report15.load_paragraph_aligned_sequence,
            report15.cosine_curve_from_sequences,
        )
        payload = build_single_question_curve_payload(
            tri_row,
            f"{question_id}: paragraph pooled, within-question pair-type mean curves",
        )
        save_plot_payload(
            manifest_plots,
            f"{question_id}_tri_type_question_curve.json",
            payload,
            "curve",
            f"{question_id}_tri_type_question_curve_paragraph_pool.png",
        )

    case_bundle = []
    for case_cfg in intuitive_base.CASE_CONFIG:
        question_id = case_cfg["question_id"]
        case_data = report15.build_case_data(question_id, label_lookup[question_id], by_question_answer)
        pair_curve_plot = f"{question_id}_pair_intuitive_paragraph_pool.png"
        save_plot_payload(
            manifest_plots,
            f"{question_id}_pair_intuitive.json",
            build_case_pair_curves_payload(case_data),
            "curve",
            pair_curve_plot,
        )

        enriched_pairs = []
        for pair_idx, pair in enumerate(case_data["pairs"]):
            pca_plot = f"{question_id}_pairtraj_pca3d_{pair_idx}.png"
            payload = build_pair_pca3d_payload(question_id, tuple(pair["answers"]), pair["name"], by_question_answer, labels_by_question)
            save_plot_payload(
                manifest_plots,
                f"{question_id}_pairtraj_pca3d_{pair_idx}.json",
                payload,
                "pca_3d",
                pca_plot,
            )
            pair_copy = dict(pair)
            pair_copy["pca3d_plot"] = pca_plot
            enriched_pairs.append(pair_copy)

        rollout_table = build_rollout_table(question_id, list(case_cfg["text_answers"]), by_question_answer, labels_by_question)
        text_blocks = build_classic_text_blocks(question_id, list(case_cfg["text_answers"]), by_question_answer, labels_by_question)
        case_bundle.append(
            {
                "question_id": question_id,
                "question_text": case_data["question_text"],
                "pairs": enriched_pairs,
                "pair_curve_plot": pair_curve_plot,
                "rollout_table": rollout_table,
                "text_blocks": text_blocks,
            }
        )

    write_json(PLOT_MANIFEST_PATH, {"plots": manifest_plots})
    replot_v2.regenerate_from_export_dir(EXPORT_DIR, PLOTS_DIR)

    markdown = build_markdown(
        global_stats=global_stats,
        pair_stats=pair_stats,
        pair_type_summary=pair_type_summary,
        ordering_stats=ordering_stats,
        stage_rows=stage_rows,
        case_bundle=case_bundle,
        label_question_count=len(label_blocks),
        skipped_blocks=skipped_blocks,
        answer_rows=answer_rows,
        paragraph_count_stats=paragraph_count_stats,
        paragraph_alignment_stats=paragraph_alignment_stats,
    )
    report15.base.write_text(DOC_PATH, markdown)

    summary = {
        "align_segments": report15.ALIGN_SEGMENTS,
        "global_stats": global_stats,
        "pair_type_summary": pair_type_summary,
        "ordering_stats": ordering_stats,
        "stage_rows": stage_rows,
        "label_question_count": len(label_blocks),
        "usable_label_question_count": len(usable_label_blocks),
        "skipped_blocks": skipped_blocks,
        "paragraph_count_stats": paragraph_count_stats,
        "paragraph_alignment_stats": paragraph_alignment_stats,
        "plots_dir": str(PLOTS_DIR),
        "export_dir": str(EXPORT_DIR),
        "doc_path": str(DOC_PATH),
    }
    write_json(SUMMARY_PATH, summary)
    write_json(EXPORT_SUMMARY_PATH, summary)
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    shutil.copy2(REPO_ROOT / "analysis_scripts" / "plot_semantic_pair_report_500q_paragraph_pool_10bin_v2.py", PLOT_SCRIPT_COPY_PATH)
    update_readme()


if __name__ == "__main__":
    main()
