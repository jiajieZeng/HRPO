from __future__ import annotations

import csv
import json
import math
import shutil
import os
import sys
import textwrap
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as intuitive_base
import analysis_scripts.generate_semantic_pair_report_500q_paragraph_pool_10bin as report15
import analysis_scripts.plot_15_add_semantic_pair_counterexample_report_v2 as plotter


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
REPORT_DIR = Path(os.environ.get("HRPO_REPORT_DIR", str(RUN_DIR / "hidden_state_action_composition_report_20260407")))
REPORT_DATA_DIR = REPORT_DIR / "report_data"
LABELS_PATH = RUN_DIR / "first_round_exploration_bundle_20260407" / "report_data" / "llm_labels_500q.json"
ANSWER_METRICS_PATH = REPORT_DATA_DIR / "derived_answer_metrics.csv"
SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_paragraph_pool_10bin_summary.json"

DOC_PATH = REPORT_DIR / "15_add_semantic_pair_counterexamples_with_rollout_text.md"
SCRIPT_COPY_PATH = REPORT_DIR / "scripts" / "generate_15_add_semantic_pair_counterexample_text_report.py"
PLOT_SCRIPT_SOURCE_PATH = REPO_ROOT / "analysis_scripts" / "plot_15_add_semantic_pair_counterexample_report_v2.py"
PLOT_SCRIPT_COPY_PATH = REPORT_DIR / "scripts" / "plot_15_add_semantic_pair_counterexample_report.py"
PLOTS_SUBDIR = "plots_15_add_counterexamples"
PLOTS_DIR = REPORT_DIR / PLOTS_SUBDIR
EXPORT_SUBDIR = "15_add_counterexamples"
EXPORT_DIR = REPORT_DATA_DIR / EXPORT_SUBDIR
PLOT_MANIFEST_PATH = EXPORT_DIR / "plot_manifest.json"

CASE_IDS = [
    "question_00075",
    "question_00020",
    "question_00267",
    "question_00270",
    "question_00321",
    "question_00006",
    "question_00404",
    "question_00280",
]

PAIR_TYPE_ZH = {
    "same_family_same_route": "同方法同走法",
    "same_family_diff_route": "同方法不同走法",
    "diff_family": "不同方法",
}

PAIR_TYPE_LABELS_EN = {
    "same_family_same_route": "same family + same route",
    "same_family_diff_route": "same family + different route",
    "diff_family": "different family",
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and math.isnan(value):
        return "-"
    return f"{value:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def normalize_newlines(text: str) -> str:
    return text.replace("\\n", "\n")


def wrap_rollout_text(text: str, width: int = 96) -> str:
    normalized = normalize_newlines(text).replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = []
    for block in normalized.split("\n\n"):
        block = "\n".join(line.rstrip() for line in block.splitlines()).strip()
        if not block:
            continue
        lines = []
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if len(stripped) <= width:
                lines.append(stripped)
            else:
                lines.append(textwrap.fill(stripped, width=width, break_long_words=False, break_on_hyphens=False))
        paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


def short(text: str, limit: int = 90) -> str:
    text = " ".join(str(text).replace("\n", " ").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def load_question_record(question_id: str) -> dict:
    return read_json(RUN_DIR / "questions" / question_id / "question_record.json")


def load_answer_record(question_id: str, answer_index: int) -> dict:
    answer_dir = RUN_DIR / "questions" / question_id / "answers" / f"answer_{answer_index:02d}"
    return read_json(answer_dir / "answer_record.json")


def build_maps():
    answer_rows = read_csv_rows(ANSWER_METRICS_PATH)
    summary = read_json(SUMMARY_PATH)
    label_blocks = read_json(LABELS_PATH)

    by_question_answer: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in answer_rows:
        by_question_answer[row["question_id"]][int(row["answer_index"])] = row

    labels_by_question = {
        block["question_id"]: {int(item["answer_index"]): item for item in block.get("labels", [])}
        for block in label_blocks
    }
    block_by_question = {block["question_id"]: block for block in label_blocks}
    return answer_rows, summary, label_blocks, by_question_answer, labels_by_question, block_by_question


def correct_labeled_indexes(
    question_id: str,
    by_question_answer: dict[str, dict[int, dict[str, str]]],
    labels_by_question: dict[str, dict[int, dict]],
) -> list[int]:
    labels = labels_by_question.get(question_id, {})
    return sorted(
        idx
        for idx, row in by_question_answer.get(question_id, {}).items()
        if row.get("correct") == "1" and idx in labels
    )


def pair_type_for(question_id: str, left: int, right: int, by_question_answer, labels_by_question) -> str:
    labels = labels_by_question[question_id]
    same_family = labels[left]["method_family"] == labels[right]["method_family"]
    same_route = by_question_answer[question_id][left]["cluster_label"] == by_question_answer[question_id][right]["cluster_label"]
    if same_family and same_route:
        return "same_family_same_route"
    if same_family and not same_route:
        return "same_family_diff_route"
    return "diff_family"


def midlate_scalar(curve: list[float]) -> float:
    return float(mean([curve[idx] for idx in report15.MIDLATE_INDICES]))


def compute_question_pair_rows(question_id: str, by_question_answer, labels_by_question) -> list[dict]:
    indexes = correct_labeled_indexes(question_id, by_question_answer, labels_by_question)
    seq_cache = {idx: report15.load_paragraph_aligned_sequence(question_id, idx) for idx in indexes}
    rows = []
    for left, right in combinations(indexes, 2):
        curve = report15.cosine_curve_from_sequences(seq_cache[left], seq_cache[right])
        pair_type = pair_type_for(question_id, left, right, by_question_answer, labels_by_question)
        labels = labels_by_question[question_id]
        rows.append(
            {
                "left": left,
                "right": right,
                "pair_type": pair_type,
                "midlate": midlate_scalar(curve),
                "endpoint": curve[-1],
                "left_family": labels[left]["method_family"],
                "right_family": labels[right]["method_family"],
                "left_cluster": by_question_answer[question_id][left]["cluster_label"],
                "right_cluster": by_question_answer[question_id][right]["cluster_label"],
            }
        )
    return rows


def question_stats(question_id: str, by_question_answer, labels_by_question) -> dict:
    indexes = correct_labeled_indexes(question_id, by_question_answer, labels_by_question)
    labels = labels_by_question[question_id]
    family_counts = Counter(labels[idx]["method_family"] for idx in indexes)
    cluster_counts = Counter(by_question_answer[question_id][idx]["cluster_label"] for idx in indexes)

    diff_pairs = 0
    diff_same_cluster = 0
    same_family_diff_route = 0
    same_family_same_route = 0
    for left, right in combinations(indexes, 2):
        pair_type = pair_type_for(question_id, left, right, by_question_answer, labels_by_question)
        if pair_type == "diff_family":
            diff_pairs += 1
            diff_same_cluster += int(
                by_question_answer[question_id][left]["cluster_label"]
                == by_question_answer[question_id][right]["cluster_label"]
            )
        elif pair_type == "same_family_diff_route":
            same_family_diff_route += 1
        else:
            same_family_same_route += 1

    return {
        "correct_count": len(indexes),
        "family_counts": family_counts,
        "cluster_counts": cluster_counts,
        "diff_pair_count": diff_pairs,
        "diff_same_cluster_fraction": (diff_same_cluster / diff_pairs) if diff_pairs else None,
        "same_family_diff_route_pair_count": same_family_diff_route,
        "same_family_same_route_pair_count": same_family_same_route,
    }


def build_question_value_rows(summary: dict, by_question_answer, labels_by_question) -> list[dict]:
    rows = []
    for row in summary["ordering_stats"]["question_values"]:
        if row.get("diff_family") is None:
            continue
        same_values = [
            row.get("same_family_same_route"),
            row.get("same_family_diff_route"),
        ]
        same_values = [float(value) for value in same_values if value is not None]
        if not same_values:
            continue
        question_id = row["question_id"]
        stats = question_stats(question_id, by_question_answer, labels_by_question)
        enriched = dict(row)
        enriched["same_family_mean"] = float(mean(same_values))
        enriched["gap_vs_same_family_mean"] = float(row["diff_family"] - enriched["same_family_mean"])
        enriched["gap_vs_same_family_diff_route"] = (
            None
            if row.get("same_family_diff_route") is None
            else float(row["diff_family"] - row["same_family_diff_route"])
        )
        enriched.update(stats)
        rows.append(enriched)
    return rows


def question_curve_rows_for_ids(answer_rows: list[dict[str, str]], usable_label_blocks: list[dict], question_ids: set[str]) -> list[dict]:
    subset_blocks = [block for block in usable_label_blocks if block["question_id"] in question_ids]
    return report15.base.compute_question_pair_type_curve_rows(
        answer_rows,
        subset_blocks,
        report15.load_paragraph_aligned_sequence,
        report15.cosine_curve_from_sequences,
    )


def aggregate_rows(rows: list[dict]) -> dict:
    fail_mean = [row for row in rows if row["gap_vs_same_family_mean"] <= 0]
    pass_mean = [row for row in rows if row["gap_vs_same_family_mean"] > 0]
    comparable_diff = [row for row in rows if row["gap_vs_same_family_diff_route"] is not None]
    fail_diff = [row for row in comparable_diff if row["gap_vs_same_family_diff_route"] <= 0]
    pass_diff = [row for row in comparable_diff if row["gap_vs_same_family_diff_route"] > 0]

    def stat_line(items: list[dict]) -> dict:
        return {
            "count": len(items),
            "diff_family_mean": mean([float(row["diff_family"]) for row in items]),
            "same_family_mean": mean([float(row["same_family_mean"]) for row in items]),
            "same_family_diff_route_mean": mean(
                [float(row["same_family_diff_route"]) for row in items if row.get("same_family_diff_route") is not None]
            ),
            "diff_same_cluster_fraction_mean": mean(
                [
                    float(row["diff_same_cluster_fraction"])
                    for row in items
                    if row.get("diff_same_cluster_fraction") is not None
                ]
            ),
            "dominant_cluster_fraction_mean": mean(
                [
                    max(row["cluster_counts"].values()) / row["correct_count"]
                    for row in items
                    if row["correct_count"] > 0
                ]
            ),
            "one_cluster_count": sum(1 for row in items if len(row["cluster_counts"]) == 1),
            "singleton_method_count": sum(1 for row in items if any(v == 1 for v in row["family_counts"].values())),
        }

    return {
        "fail_mean": fail_mean,
        "pass_mean": pass_mean,
        "fail_diff": fail_diff,
        "pass_diff": pass_diff,
        "fail_mean_stats": stat_line(fail_mean),
        "pass_mean_stats": stat_line(pass_mean),
        "fail_diff_stats": stat_line(fail_diff),
        "pass_diff_stats": stat_line(pass_diff),
    }


def format_counter(counter: Counter) -> str:
    return ", ".join(f"{key}: {value}" for key, value in counter.most_common())


def build_rollout_table(question_id: str, by_question_answer, labels_by_question) -> str:
    labels = labels_by_question[question_id]
    rows = []
    for idx in correct_labeled_indexes(question_id, by_question_answer, labels_by_question):
        answer_row = by_question_answer[question_id][idx]
        label = labels[idx]
        rows.append(
            [
                f"A{idx}",
                answer_row["cluster_label"],
                label["method_family"],
                str(label.get("style_label", "-")),
                str(label.get("detail_score", "-")),
                str(answer_row.get("response_token_count", "-")),
                short(label.get("method_summary_zh", ""), 110),
            ]
        )
    return md_table(["Rollout", "Cluster", "Method family", "Style", "Detail", "Tokens", "LLM 方法摘要"], rows)


def build_pair_table(pair_rows: list[dict]) -> str:
    selected = []
    diff_rows = sorted([row for row in pair_rows if row["pair_type"] == "diff_family"], key=lambda row: row["midlate"])[:8]
    same_diff_rows = sorted(
        [row for row in pair_rows if row["pair_type"] == "same_family_diff_route"],
        key=lambda row: row["midlate"],
        reverse=True,
    )[:8]
    same_same_rows = sorted([row for row in pair_rows if row["pair_type"] == "same_family_same_route"], key=lambda row: row["midlate"])[:4]
    selected.extend(diff_rows)
    selected.extend(same_diff_rows)
    selected.extend(same_same_rows)

    rows = []
    seen = set()
    for row in selected:
        key = (row["left"], row["right"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            [
                f"A{row['left']} - A{row['right']}",
                PAIR_TYPE_ZH[row["pair_type"]],
                fmt(row["midlate"]),
                fmt(row["endpoint"]),
                f"{row['left_cluster']} / {row['right_cluster']}",
                f"{row['left_family']} / {row['right_family']}",
            ]
        )
    return md_table(["Pair", "类型", "中后段距离", "终点距离", "Cluster", "Method family"], rows)


def answer_text(question_record: dict, answer_index: int) -> str:
    for answer in question_record["answers"]:
        if int(answer["answer_index"]) == int(answer_index):
            return str(answer.get("trimmed_response_text") or answer.get("raw_response_text") or "")
    raise KeyError(answer_index)


def question_curve_payload_from_row(question_curve_row: dict, title: str) -> dict:
    return {
        "title": title,
        "progress_points": list(report15.ALIGN_BIN_CENTERS),
        "x_label": "normalized paragraph progress",
        "y_label": "pair cosine distance",
        "labels": PAIR_TYPE_LABELS_EN,
        "pair_counts": {
            pair_type: int(question_curve_row.get(f"{pair_type}_pair_count", 0))
            for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]
        },
        "curves": {
            pair_type: question_curve_row.get(pair_type)
            for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]
        },
    }


def project_sequences_shared_pca_nd(
    sequences: dict[int, torch.Tensor],
    n_components: int = 3,
) -> tuple[dict[int, np.ndarray], list[float]]:
    valid_items = [(key, value.detach().to(torch.float32)) for key, value in sequences.items() if value.size(0) > 0]
    if not valid_items:
        return {}, []

    fit_source = torch.cat([value for _key, value in valid_items], dim=0)
    if fit_source.size(0) <= 1:
        zero_map = {key: np.zeros((value.size(0), n_components), dtype=np.float32) for key, value in valid_items}
        return zero_map, [0.0] * n_components

    fit_mean = fit_source.mean(dim=0, keepdim=True)
    centered_fit = fit_source - fit_mean
    sample_denom = max(1, int(centered_fit.size(0)) - 1)
    total_var = float(centered_fit.pow(2).sum().item() / sample_denom)
    q = min(n_components, int(centered_fit.size(0)), int(centered_fit.size(1)))
    _u, singular_values, right_vectors = torch.pca_lowrank(centered_fit, q=q, center=False)
    basis = right_vectors[:, :q]
    component_var = (singular_values[:q] ** 2) / float(sample_denom)
    explained = [float(value / total_var) if total_var > 0 else 0.0 for value in component_var]
    while len(explained) < n_components:
        explained.append(0.0)

    outputs: dict[int, np.ndarray] = {}
    for key, value in valid_items:
        coords = (value - fit_mean) @ basis
        if coords.size(1) < n_components:
            coords = torch.cat([coords, torch.zeros((coords.size(0), n_components - coords.size(1)), dtype=coords.dtype)], dim=1)
        outputs[key] = coords[:, :n_components].cpu().numpy()
    return outputs, explained[:n_components]


def build_question_pca3d_payload(
    question_id: str,
    selected_indexes: list[int],
    by_question_answer,
    labels_by_question,
    title: str,
) -> dict:
    prompt_start = intuitive_base.load_prompt_start_state(question_id)
    seq_map: dict[int, torch.Tensor] = {}
    for answer_index in selected_indexes:
        paragraph_seq = report15.load_paragraph_pooled_sequence(question_id, answer_index)
        seq_map[answer_index] = torch.cat([prompt_start, paragraph_seq], dim=0)

    projections, explained = project_sequences_shared_pca_nd(seq_map, n_components=3)
    labels = labels_by_question.get(question_id, {})
    answers = []
    for answer_index in selected_indexes:
        row = by_question_answer.get(question_id, {}).get(answer_index, {})
        label = labels.get(answer_index, {})
        answers.append(
            {
                "answer_index": answer_index,
                "cluster_label": row.get("cluster_label", "-"),
                "correct": row.get("correct", "0") == "1",
                "method_family": label.get("method_family", "-"),
                "style_label": label.get("style_label", "-"),
                "detail_score": label.get("detail_score", "-"),
                "paragraph_count": int(max(0, seq_map[answer_index].size(0) - 1)),
                "coords": projections.get(answer_index, np.zeros((0, 3), dtype=np.float32)).tolist(),
            }
        )
    return {
        "question_id": question_id,
        "title": title,
        "explained_variance_ratio": explained,
        "answers": answers,
    }


def build_gap_histogram_payload(rows: list[dict]) -> dict:
    comparable_diff = [row for row in rows if row["gap_vs_same_family_diff_route"] is not None]
    gap_mean = [float(row["gap_vs_same_family_mean"]) for row in rows]
    gap_diff = [float(row["gap_vs_same_family_diff_route"]) for row in comparable_diff]
    return {
        "title": "15_add: gap distributions for questions with diff-family pairs",
        "panels": [
            {
                "title": "gap = diff-family - same-family-mean",
                "x_label": "mid-late gap",
                "y_label": "question count",
                "values": gap_mean,
                "bins": 18 if len(gap_mean) >= 18 else max(8, len(gap_mean) // 2),
            },
            {
                "title": "gap = diff-family - same-family-diff-route",
                "x_label": "mid-late gap",
                "y_label": "question count",
                "values": gap_diff,
                "bins": 18 if len(gap_diff) >= 18 else max(8, len(gap_diff) // 2),
            },
        ],
    }


def build_cluster_gap_scatter_payload(rows: list[dict]) -> dict:
    comparable_diff = [row for row in rows if row["gap_vs_same_family_diff_route"] is not None and row["diff_same_cluster_fraction"] is not None]
    panel1_x = [float(row["gap_vs_same_family_diff_route"]) for row in comparable_diff]
    panel1_y = [float(row["diff_same_cluster_fraction"]) for row in comparable_diff]
    panel1_status = ["counterexample" if value <= 0 else "ordered" for value in panel1_x]

    panel2_x = [float(row["gap_vs_same_family_mean"]) for row in rows]
    panel2_y = [
        float(max(row["cluster_counts"].values()) / row["correct_count"]) if row["correct_count"] else 0.0
        for row in rows
    ]
    panel2_status = ["counterexample" if value <= 0 else "ordered" for value in panel2_x]

    return {
        "panels": [
            {
                "title": "Counterexamples often keep diff-family pairs on nearby routes",
                "x_label": "gap = diff-family - same-family-diff-route",
                "y_label": "fraction of diff-family pairs in same cluster",
                "x": panel1_x,
                "y": panel1_y,
                "status": panel1_status,
            },
            {
                "title": "Failing questions are often more collapsed onto one cluster",
                "x_label": "gap = diff-family - same-family-mean",
                "y_label": "dominant cluster fraction",
                "x": panel2_x,
                "y": panel2_y,
                "status": panel2_status,
            },
        ]
    }


def build_pair_type_curve_payload(fail_rows: list[dict], pass_rows: list[dict]) -> dict:
    return {
        "progress_points": list(report15.ALIGN_BIN_CENTERS),
        "y_label": "pair cosine distance",
        "panels": [
            {
                "title": "Counterexamples:\ndiff-family <= same-family-diff-route",
                "x_label": "normalized paragraph progress",
                "labels": PAIR_TYPE_LABELS_EN,
                "curves_by_type": {
                    pair_type: [row[pair_type] for row in fail_rows if row[pair_type] is not None]
                    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]
                },
            },
            {
                "title": "Ordered questions:\ndiff-family > same-family-diff-route",
                "x_label": "normalized paragraph progress",
                "labels": PAIR_TYPE_LABELS_EN,
                "curves_by_type": {
                    pair_type: [row[pair_type] for row in pass_rows if row[pair_type] is not None]
                    for pair_type in ["same_family_same_route", "same_family_diff_route", "diff_family"]
                },
            },
        ],
    }


def build_ordering_fraction_payload(question_curve_rows: list[dict]) -> dict:
    ordering_fraction_rows = report15.base.compute_progress_ordering_fraction_rows(question_curve_rows)
    return {
        "title": "15_add counterexamples: within-question ordering fraction by progress",
        "progress_points": list(report15.ALIGN_BIN_CENTERS),
        "x_label": "normalized paragraph progress",
        "y_label": "question fraction",
        "labels": {
            "same_diff_gt_same_same_fraction_curve": "within-question: same-family diff-route > same-family same-route",
            "diff_family_gt_same_family_fraction_curve": "within-question: diff-family > same-family",
            "diff_family_gt_same_diff_fraction_curve": "extra: diff-family > same-family diff-route",
        },
        "curves": ordering_fraction_rows,
    }


def export_plot_payloads(
    rows: list[dict],
    fail_question_curve_rows: list[dict],
    pass_question_curve_rows: list[dict],
    selected_rows: list[dict],
    answer_rows: list[dict[str, str]],
    usable_label_blocks: list[dict],
    by_question_answer,
    labels_by_question,
) -> tuple[dict[str, dict], dict[str, dict]]:
    curve_payloads: dict[str, dict] = {}
    pca_payloads: dict[str, dict] = {}
    manifest_plots = []

    gap_payload = build_gap_histogram_payload(rows)
    gap_data_name = "gap_histograms.json"
    write_json(EXPORT_DIR / gap_data_name, gap_payload)
    manifest_plots.append({"kind": "gap_histograms", "data_file": gap_data_name, "output_file": "gap_histograms.png"})

    scatter_payload = build_cluster_gap_scatter_payload(rows)
    scatter_data_name = "cluster_gap_scatter.json"
    write_json(EXPORT_DIR / scatter_data_name, scatter_payload)
    manifest_plots.append({"kind": "cluster_gap_scatter", "data_file": scatter_data_name, "output_file": "cluster_gap_scatter.png"})

    pair_curve_payload = build_pair_type_curve_payload(fail_question_curve_rows, pass_question_curve_rows)
    pair_curve_data_name = "fail_vs_pass_pair_type_curves.json"
    write_json(EXPORT_DIR / pair_curve_data_name, pair_curve_payload)
    manifest_plots.append({"kind": "pair_type_curves", "data_file": pair_curve_data_name, "output_file": "fail_vs_pass_pair_type_curves.png"})

    ordering_payload = build_ordering_fraction_payload(fail_question_curve_rows)
    ordering_data_name = "fail_progress_ordering_fraction.json"
    write_json(EXPORT_DIR / ordering_data_name, ordering_payload)
    manifest_plots.append({"kind": "ordering_fraction", "data_file": ordering_data_name, "output_file": "fail_progress_ordering_fraction.png"})

    block_lookup = {block["question_id"]: block for block in usable_label_blocks}
    for row in selected_rows:
        question_id = row["question_id"]
        block = block_lookup[question_id]
        question_curve_row = report15.base.build_single_question_pair_type_curve_row(
            question_id,
            answer_rows,
            block,
            report15.load_paragraph_aligned_sequence,
            report15.cosine_curve_from_sequences,
        )
        curve_payload = question_curve_payload_from_row(
            question_curve_row,
            f"{question_id}: paragraph pooled, within-question pair-type mean curves",
        )
        curve_payloads[question_id] = curve_payload
        curve_data_name = f"{question_id}_tri_type_curve.json"
        write_json(EXPORT_DIR / curve_data_name, curve_payload)
        manifest_plots.append({"kind": "single_question_curve", "data_file": curve_data_name, "output_file": f"{question_id}_tri_type_curve.png"})

        pca_payload = build_question_pca3d_payload(
            question_id,
            correct_labeled_indexes(question_id, by_question_answer, labels_by_question),
            by_question_answer,
            labels_by_question,
            f"{question_id}: prompt-start + paragraph pooled states (3D shared PCA)",
        )
        pca_payloads[question_id] = pca_payload
        pca_data_name = f"{question_id}_pca3d.json"
        write_json(EXPORT_DIR / pca_data_name, pca_payload)
        manifest_plots.append({"kind": "pca_3d", "data_file": pca_data_name, "output_file": f"{question_id}_pca3d.png"})

    for case_cfg in intuitive_base.CASE_CONFIG:
        question_id = case_cfg["question_id"]
        for pair_idx, pair_cfg in enumerate(case_cfg["pairs"], start=1):
            pair_name = pair_cfg["name"]
            selected_indexes = [int(pair_cfg["answers"][0]), int(pair_cfg["answers"][1])]
            pca_payload = build_question_pca3d_payload(
                question_id,
                selected_indexes,
                by_question_answer,
                labels_by_question,
                f"{question_id}: {pair_name} (3D shared PCA)",
            )
            payload_key = f"classic_pair::{question_id}::{pair_idx}"
            pca_payloads[payload_key] = pca_payload
            pca_data_name = f"classic_{question_id}_pair_{pair_idx:02d}_pca3d.json"
            write_json(EXPORT_DIR / pca_data_name, pca_payload)
            manifest_plots.append(
                {
                    "kind": "pca_3d",
                    "data_file": pca_data_name,
                    "output_file": f"classic_{question_id}_pair_{pair_idx:02d}_pca3d.png",
                }
            )

    write_json(PLOT_MANIFEST_PATH, {"plots": manifest_plots})
    plotter.regenerate_from_export_dir(EXPORT_DIR, PLOTS_DIR)
    return curve_payloads, pca_payloads


def explained_ratio_text(pca_payload: dict) -> str:
    ratios = pca_payload.get("explained_variance_ratio", [])
    if not ratios:
        return "-"
    return ", ".join(f"PC{idx + 1}={value * 100:.1f}%" for idx, value in enumerate(ratios[:3]))


def build_case_section(question_id: str, qrow: dict, by_question_answer, labels_by_question, pca_payload: dict) -> str:
    question_record = load_question_record(question_id)
    stats = question_stats(question_id, by_question_answer, labels_by_question)
    pair_rows = compute_question_pair_rows(question_id, by_question_answer, labels_by_question)
    diff_rows = [row for row in pair_rows if row["pair_type"] == "diff_family"]
    same_diff_rows = [row for row in pair_rows if row["pair_type"] == "same_family_diff_route"]
    same_same_rows = [row for row in pair_rows if row["pair_type"] == "same_family_same_route"]
    min_diff = min(diff_rows, key=lambda row: row["midlate"]) if diff_rows else None
    max_same_diff = max(same_diff_rows, key=lambda row: row["midlate"]) if same_diff_rows else None
    max_same_same = max(same_same_rows, key=lambda row: row["midlate"]) if same_same_rows else None

    same_family_diff = qrow.get("same_family_diff_route")
    gap_diff = qrow.get("gap_vs_same_family_diff_route")
    lines = [
        f"## {question_id}",
        "",
        f"> {question_record['question']}",
        "",
        "### 题级结论",
        "",
        md_table(
            ["指标", "数值"],
            [
                ["正确 rollout 数", str(stats["correct_count"])],
                ["方法 family 分布", format_counter(stats["family_counts"])],
                ["Hidden cluster 分布", format_counter(stats["cluster_counts"])],
                ["不同方法中后段均值", fmt(qrow.get("diff_family"))],
                ["同方法均值", fmt(qrow.get("same_family_mean"))],
                ["同方法不同走法均值", fmt(same_family_diff)],
                ["gap = 不同方法 - 同方法均值", fmt(qrow.get("gap_vs_same_family_mean"))],
                ["gap = 不同方法 - 同方法不同走法", fmt(gap_diff)],
                ["不同方法 pair 同 cluster 占比", fmt(stats["diff_same_cluster_fraction"])],
                ["3D PCA 前三主成分解释率", explained_ratio_text(pca_payload)],
            ],
        ),
        "",
        "这题的重点不是“LLM 标签有没有分出不同方法”，而是这些不同方法在段落级 hidden route 上是否真的分开。",
        "如果不同方法 pair 大量落在同一 cluster，或者它们共享同一套计算动作模板，那么 `diff_family` 不会稳定高于 `same_family_diff_route`。",
        "",
        f"![{question_id} tri-type curve]({PLOTS_SUBDIR}/{question_id}_tri_type_curve.png)",
        "",
        f"![{question_id} pca3d]({PLOTS_SUBDIR}/{question_id}_pca3d.png)",
        "",
        "上面的 3D PCA 图使用 `prompt-start + paragraph pooled states` 的共享 PCA，保留三维而不是压到二维，主要用于看不同 rollout 是否在中段形成真正分叉。",
        "",
        "### 这题为什么会成为反例",
        "",
    ]
    if min_diff is not None:
        lines.append(
            f"- 最小的 `不同方法` pair 是 `A{min_diff['left']}-A{min_diff['right']}`，中后段距离只有 `{fmt(min_diff['midlate'])}`，"
            f"cluster 是 `{min_diff['left_cluster']}/{min_diff['right_cluster']}`。标签已经变了，但 route 没有真正拉开。"
        )
    if max_same_diff is not None:
        lines.append(
            f"- 最大的 `同方法不同走法` pair 是 `A{max_same_diff['left']}-A{max_same_diff['right']}`，中后段距离达到 `{fmt(max_same_diff['midlate'])}`。"
            "这说明同方法内部的段落组织变化在这题里更像真正的探索。"
        )
    if max_same_same is not None:
        lines.append(
            f"- 同路 baseline 里最远的是 `A{max_same_same['left']}-A{max_same_same['right']}`，中后段距离 `{fmt(max_same_same['midlate'])}`，"
            "可以当作纯措辞/小扰动的参照上界。"
        )
    lines.extend(
        [
            f"- `不同方法 pair 同 cluster 占比 = {fmt(stats['diff_same_cluster_fraction'])}`。这个值越高，越说明语义方法差异没有换来新的 hidden route。",
            "",
            "### 正确 rollout 标签表",
            "",
            build_rollout_table(question_id, by_question_answer, labels_by_question),
            "",
            "### 代表 pair 距离",
            "",
            "下面表里优先列出距离较小的 `不同方法` pair、距离较大的 `同方法不同走法` pair，以及少量同路 baseline。",
            "",
            build_pair_table(pair_rows),
            "",
            "### Rollout 文本",
            "",
            "文本已把字面量 `\\n` 还原成真实换行，并按约 96 字符宽度重新折行，避免一整段横向铺开。",
            "",
        ]
    )

    labels = labels_by_question[question_id]
    for idx in correct_labeled_indexes(question_id, by_question_answer, labels_by_question):
        label = labels[idx]
        answer_row = by_question_answer[question_id][idx]
        lines.extend(
            [
                f"#### A{idx} | cluster={answer_row['cluster_label']} | family={label['method_family']} | style={label.get('style_label')} | detail={label.get('detail_score')}",
                "",
                f"LLM 摘要：{label.get('method_summary_zh', '')}",
                "",
                "```text",
                wrap_rollout_text(answer_text(question_record, idx)),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def build_classic_example_section(
    case_cfg: dict,
    by_question_answer,
    labels_by_question,
    pca_payloads: dict[str, dict],
) -> str:
    question_id = case_cfg["question_id"]
    question_record = load_question_record(question_id)

    lines = [
        f"### `{question_id}`：{case_cfg['title_zh']}",
        "",
        f"> {question_record['question']}",
        "",
        "经典例题这里不再把所有 rollout 一次性压进同一张图，而是严格按两条 rollout 一组来画 3D PCA，便于看清每一对的局部分叉。",
        "",
    ]

    labels = labels_by_question.get(question_id, {})
    for pair_idx, pair_cfg in enumerate(case_cfg["pairs"], start=1):
        left, right = int(pair_cfg["answers"][0]), int(pair_cfg["answers"][1])
        pair_key = f"classic_pair::{question_id}::{pair_idx}"
        pair_payload = pca_payloads[pair_key]
        lines.extend(
            [
                f"#### Pair {pair_idx}：{intuitive_base.CASE_PAIR_NAME_ZH.get(pair_cfg['name'], pair_cfg['name'])} | A{left} vs A{right}",
                "",
                f"![classic {question_id} pair {pair_idx} pca3d]({PLOTS_SUBDIR}/classic_{question_id}_pair_{pair_idx:02d}_pca3d.png)",
                "",
                f"前三主成分解释率：`{explained_ratio_text(pair_payload)}`",
                "",
            ]
        )
        for answer_index in [left, right]:
            label = labels.get(answer_index, {})
            answer_row = by_question_answer.get(question_id, {}).get(answer_index, {})
            correctness = "correct" if answer_row.get("correct") == "1" else "wrong"
            lines.extend(
                [
                    f"##### A{answer_index} | {correctness} | cluster={answer_row.get('cluster_label', '-')} | family={label.get('method_family', '-')}",
                    "",
                    f"LLM 摘要：{label.get('method_summary_zh', '-')}",
                    "",
                    "```text",
                    wrap_rollout_text(answer_text(question_record, answer_index)),
                    "```",
                    "",
                ]
            )
    return "\n".join(lines)


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    addition = "- [15_add_semantic_pair_counterexamples_with_rollout_text.md](15_add_semantic_pair_counterexamples_with_rollout_text.md)\n"
    if addition not in text:
        text += addition
        readme_path.write_text(text, encoding="utf-8")


def build_markdown() -> str:
    answer_rows, summary, label_blocks, by_question_answer, labels_by_question, _block_by_question = build_maps()
    rows = build_question_value_rows(summary, by_question_answer, labels_by_question)
    agg = aggregate_rows(rows)
    usable_label_blocks, skipped_blocks = report15.filter_complete_label_blocks(answer_rows, label_blocks)

    strict_fail_lookup = {row["question_id"]: row for row in agg["fail_diff"]}
    mean_fail_lookup = {row["question_id"]: row for row in agg["fail_mean"]}
    selected_rows = []
    for question_id in CASE_IDS:
        row = strict_fail_lookup.get(question_id) or mean_fail_lookup.get(question_id)
        if row is None:
            row = next(item for item in rows if item["question_id"] == question_id)
        selected_rows.append(row)

    fail_diff_ids = {row["question_id"] for row in agg["fail_diff"]}
    pass_diff_ids = {row["question_id"] for row in agg["pass_diff"]}
    fail_question_curve_rows = question_curve_rows_for_ids(answer_rows, usable_label_blocks, fail_diff_ids)
    pass_question_curve_rows = question_curve_rows_for_ids(answer_rows, usable_label_blocks, pass_diff_ids)

    curve_payloads, pca_payloads = export_plot_payloads(
        rows,
        fail_question_curve_rows,
        pass_question_curve_rows,
        selected_rows,
        answer_rows,
        usable_label_blocks,
        by_question_answer,
        labels_by_question,
    )

    selected_table = md_table(
        [
            "题目",
            "不同方法",
            "同方法均值",
            "同方法不同走法",
            "gap vs 同方法均值",
            "gap vs 同方法不同走法",
            "方法分布",
            "cluster 分布",
        ],
        [
            [
                row["question_id"],
                fmt(row.get("diff_family")),
                fmt(row.get("same_family_mean")),
                fmt(row.get("same_family_diff_route")),
                fmt(row.get("gap_vs_same_family_mean")),
                fmt(row.get("gap_vs_same_family_diff_route")),
                format_counter(row["family_counts"]),
                format_counter(row["cluster_counts"]),
            ]
            for row in selected_rows
        ],
    )

    export_question_rows = []
    for row in selected_rows:
        export_question_rows.append(
            {
                "question_id": row["question_id"],
                "diff_family": fmt(row.get("diff_family")),
                "same_family_mean": fmt(row.get("same_family_mean")),
                "same_family_diff_route": fmt(row.get("same_family_diff_route")),
                "gap_vs_same_family_mean": fmt(row.get("gap_vs_same_family_mean")),
                "gap_vs_same_family_diff_route": fmt(row.get("gap_vs_same_family_diff_route")),
                "family_counts": format_counter(row["family_counts"]),
                "cluster_counts": format_counter(row["cluster_counts"]),
            }
        )
    write_csv_rows(EXPORT_DIR / "selected_counterexample_questions.csv", export_question_rows)
    write_json(
        EXPORT_DIR / "aggregate_stats.json",
        {
            "fail_mean_stats": agg["fail_mean_stats"],
            "pass_mean_stats": agg["pass_mean_stats"],
            "fail_diff_stats": agg["fail_diff_stats"],
            "pass_diff_stats": agg["pass_diff_stats"],
            "selected_case_ids": CASE_IDS,
            "skipped_blocks": skipped_blocks,
        },
    )

    classic_examples_payload = []
    for case_cfg in intuitive_base.CASE_CONFIG:
        question_id = case_cfg["question_id"]
        question_record = load_question_record(question_id)
        classic_examples_payload.append(
            {
                "question_id": question_id,
                "title_zh": case_cfg["title_zh"],
                "question_text": question_record["question"],
                "pairs": [
                    {
                        "pair_name": pair_cfg["name"],
                        "answers": [
                            {
                                "answer_index": int(answer_index),
                                "text": answer_text(question_record, int(answer_index)),
                            }
                            for answer_index in pair_cfg["answers"]
                        ],
                    }
                    for pair_cfg in case_cfg["pairs"]
                ],
            }
        )
    write_json(EXPORT_DIR / "classic_example_texts.json", classic_examples_payload)

    def aggregate_table(stats_keys: list[tuple[str, dict]]) -> str:
        rows_out = []
        for name, stats in stats_keys:
            rows_out.append(
                [
                    name,
                    str(stats["count"]),
                    fmt(stats["diff_family_mean"]),
                    fmt(stats["same_family_mean"]),
                    fmt(stats["same_family_diff_route_mean"]),
                    fmt(stats["diff_same_cluster_fraction_mean"]),
                    fmt(stats["dominant_cluster_fraction_mean"]),
                    f"{stats['one_cluster_count']} / {stats['count']}",
                    f"{stats['singleton_method_count']} / {stats['count']}",
                ]
            )
        return md_table(
            [
                "集合",
                "题数",
                "不同方法均值",
                "同方法均值",
                "同方法不同走法均值",
                "不同方法同 cluster 均值",
                "主 cluster 占比均值",
                "单 cluster 题",
                "有 singleton 方法",
            ],
            rows_out,
        )

    lines = [
        "# 15_add：不同方法但距离没有更大的 rollout 规律与文本细读",
        "",
        "这份新版补充报告接在 `15_semantic_pair_report_500q_paragraph_pool_10bin.md` 后面，只看一个问题：",
        "",
        "> 为什么有些 `不同方法` rollout 的段落级 hidden distance，并没有大于 `同方法` 或 `同方法不同走法` 的距离？",
        "",
        "报告主体延续旧版 `15_add` 的分析框架，但额外做了三件事：",
        "",
        "1. 所有本报告里的图都换成更柔和的配色。",
        "2. 需要看轨迹几何的图统一改成 3D shared PCA，而不是再压成 2D。",
        "3. 把经典例题对应的 rollout 文本也直接写进报告，并把复绘图所需数值保存到独立数据目录。",
        "",
        "这里继续使用 15 里的口径：只看正确 rollout；按 `\\n\\n` 段落切分；每段 hidden state mean-pool；对齐到 10 个 normalized progress 点；标量默认取中后段均值。",
        "",
        "绘图数值保存在 `report_data/15_add_counterexamples/`，复绘脚本保存为 `scripts/plot_15_add_semantic_pair_counterexample_report.py`。",
        "",
        "## 1. 总体定位",
        "",
        aggregate_table(
            [
                ("不同方法 <= 同方法均值", agg["fail_mean_stats"]),
                ("不同方法 > 同方法均值", agg["pass_mean_stats"]),
                ("不同方法 <= 同方法不同走法", agg["fail_diff_stats"]),
                ("不同方法 > 同方法不同走法", agg["pass_diff_stats"]),
            ]
        ),
        "",
        "关键读法：",
        "",
        "- `不同方法 <= 同方法均值` 有 49 道题；这些题里 `不同方法 pair 同 cluster 占比` 均值是 0.7121，中位现象是很多不同方法并没有离开同一个 hidden route。",
        "- `不同方法 <= 同方法不同走法` 的严格反例有 23 道；它们不一定是单 cluster，而是同方法内部的段落组织差异往往比方法标签差异更大。",
        "- 这说明 `method_family` 是语义标签，粒度有时比 hidden action route 更细；hidden distance 更敏感的是段落顺序、验证步骤、枚举步骤、解释详略和中间对象组织方式。",
        "",
        "## 1.1 gap 分布",
        "",
        f"![gap histograms]({PLOTS_SUBDIR}/gap_histograms.png)",
        "",
        "左图是 `不同方法 - 同方法均值`，右图是更严格的 `不同方法 - 同方法不同走法`。",
        "右图左半边那一团就是严格反例：这些题里，哪怕已经分到不同方法，`diff-family` 仍然没有赢过同方法内部的不同走法。",
        "",
        "## 1.2 反例和 cluster 折叠的关系",
        "",
        f"![cluster gap scatter]({PLOTS_SUBDIR}/cluster_gap_scatter.png)",
        "",
        "左图看 `gap` 和 `不同方法 pair 同 cluster 占比` 的关系；右图看 `gap` 和主 cluster 占比的关系。",
        "它们共同在说明：很多反例题不是“方法差异不真实”，而是这些差异并没有把 rollout 从现有 hidden route 上推开。",
        "",
        "## 1.3 反例题 vs 成立题的题内三类曲线",
        "",
        f"![fail vs pass curves]({PLOTS_SUBDIR}/fail_vs_pass_pair_type_curves.png)",
        "",
        "这张图采用和 15 同样的“先题内平均，再跨题平均”。",
        "左边只看严格反例题；右边看严格成立题。可以直接看到：反例里 `same-family-diff-route` 往往高于 `diff-family`，而成立题正好相反。",
        "",
        "## 1.4 严格反例题的 progress ordering fraction",
        "",
        f"![fail ordering fraction]({PLOTS_SUBDIR}/fail_progress_ordering_fraction.png)",
        "",
        "这张图只看严格反例题，逐 progress 统计题内不等式成立率。",
        "如果绿色线一直抬不起来，就说明不是均值偶然被少数题拖低，而是题内逐段就经常不满足 `不同方法 > 同方法不同走法`。",
        "",
        "## 2. 本报告选的案例",
        "",
        selected_table,
        "",
        "这些案例覆盖几种常见机制：互补法 vs 容斥法、公式法 vs 拆解法、计算链轻微重排、枚举 vs 代数、单位换算路径差异。下面逐题看。",
        "",
    ]

    for row in selected_rows:
        lines.append(build_case_section(row["question_id"], row, by_question_answer, labels_by_question, pca_payloads[row["question_id"]]))
        lines.append("")

    lines.extend(
        [
            "## 3. 合并观察",
            "",
            "这些反例不是随机噪声，主要有四种 rollout 规律：",
            "",
            "1. 语义方法名不同，但动作模板相同。比如“补集法”和“容斥法”都在执行 `识别事件 -> 计数 -> 求概率`，段落 hidden route 不一定分开。",
            "2. 同方法内部的组织差异更强。详细版、简洁版、枚举版、加入验证版可能产生更大的段落动作变化，即使 `method_family` 没变。",
            "3. 少数方法经常是主方法的边缘变体。很多题呈现 `7+1` 或 `6+2` 分布，singleton method 更像标签细分，而不是稳定分叉路线。",
            "4. 后段收敛压低方法差异。不同方法一旦进入同一个最终计算、同一个 boxed answer、同一种总结模板，后段距离会明显回落。",
            "",
            "因此，对 intrinsic reward 来说，不建议直接把 `method_family 不同` 当作探索强信号。",
            "更稳的信号仍然是：同一题内 rollout 是否在段落级 hidden route 上持续离开已有路线，同时最终仍保持正确。",
            "",
            "## 4. 经典例题文本补充",
            "",
            "下面把 15 里那三道经典例题的文本也补进来。图仍然只负责帮助直观看几何分叉，文本负责说明分叉对应的具体解题动作。",
            "",
        ]
    )

    for case_cfg in intuitive_base.CASE_CONFIG:
        lines.append(build_classic_example_section(case_cfg, by_question_answer, labels_by_question, pca_payloads))
        lines.append("")

    lines.extend(
        [
            "## 5. 可复现文件",
            "",
            md_table(
                ["文件", "作用"],
                [
                    [f"`{DOC_PATH.name}`", "新版分析报告"],
                    [f"`{PLOTS_SUBDIR}/`", "新版图表输出目录"],
                    [f"`report_data/{EXPORT_SUBDIR}/plot_manifest.json`", "所有图的复绘清单"],
                    [f"`report_data/{EXPORT_SUBDIR}/selected_counterexample_questions.csv`", "入选反例题汇总表"],
                    [f"`report_data/{EXPORT_SUBDIR}/aggregate_stats.json`", "总体统计与分组结果"],
                    [f"`report_data/{EXPORT_SUBDIR}/classic_example_texts.json`", "经典例题正文文本导出"],
                    [f"`scripts/{SCRIPT_COPY_PATH.name}`", "生成新版报告的主脚本副本"],
                    [f"`scripts/{PLOT_SCRIPT_COPY_PATH.name}`", "读取保存数值后重新画图的脚本副本"],
                ],
            ),
            "",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_COPY_PATH.parent.mkdir(parents=True, exist_ok=True)

    markdown = build_markdown()
    DOC_PATH.write_text(markdown, encoding="utf-8")
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    shutil.copy2(PLOT_SCRIPT_SOURCE_PATH, PLOT_SCRIPT_COPY_PATH)
    update_readme()
    print(DOC_PATH)


if __name__ == "__main__":
    main()
