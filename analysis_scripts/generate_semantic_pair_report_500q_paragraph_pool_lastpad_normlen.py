from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as base  # noqa: E402
import analysis_scripts.generate_semantic_pair_report_500q_paragraph_pool_10bin as p15  # noqa: E402
import analysis_scripts.generate_semantic_pair_report_500q_paragraph_pool_lastpad as p23  # noqa: E402


RUN_DIR = p23.RUN_DIR
REPORT_DIR = p23.REPORT_DIR
REPORT_DATA_DIR = p23.REPORT_DATA_DIR
SCRIPTS_DIR = p23.SCRIPTS_DIR
FULL_LABELS_PATH = p23.FULL_LABELS_PATH

PLOTS_SUBDIR = "plots_paragraph_pool_lastpad_normlen"
PLOTS_DIR = REPORT_DIR / PLOTS_SUBDIR
DOC_PATH = REPORT_DIR / "24_semantic_pair_report_500q_paragraph_pool_lastpad_normlen.md"
SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_paragraph_pool_lastpad_normlen_summary.json"
SCRIPT_COPY_PATH = SCRIPTS_DIR / "generate_semantic_pair_report_500q_paragraph_pool_lastpad_normlen.py"
LASTPAD_SUMMARY_PATH = REPORT_DATA_DIR / "semantic_pair_report_500q_paragraph_pool_lastpad_summary.json"

REPRESENTATIVE_TRI_TYPE_QUESTIONS = p23.REPRESENTATIVE_TRI_TYPE_QUESTIONS
PAIR_TYPES = p23.PAIR_TYPES
ALIGN_SEGMENTS = 10
ALIGN_BIN_CENTERS = [(idx + 0.5) / float(ALIGN_SEGMENTS) for idx in range(ALIGN_SEGMENTS)]


def fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def normalize_curve(curve: list[float], segments: int = ALIGN_SEGMENTS) -> list[float]:
    if not curve:
        return []
    count = len(curve)
    out = []
    for idx in range(segments):
        frac = float(idx + 1) / float(segments)
        target = max(1, int(np.ceil(frac * count)))
        out.append(float(curve[target - 1]))
    return out


def normalize_pair_type_curves(pair_type_curves: dict[str, list[list[float]]]) -> dict[str, list[list[float]]]:
    return {
        pair_type: [normalize_curve(curve) for curve in curves]
        for pair_type, curves in pair_type_curves.items()
    }


def normalize_question_rows(question_rows: list[dict]) -> list[dict]:
    rows = []
    for row in question_rows:
        normalized = {
            "question_id": row["question_id"],
            "raw_max_paragraph_len": row["max_paragraph_len"],
            "max_paragraph_len": ALIGN_SEGMENTS,
        }
        for pair_type in PAIR_TYPES:
            curve = row[pair_type]
            normalized[pair_type] = normalize_curve(curve) if curve is not None else None
            normalized[f"{pair_type}_pair_count"] = row.get(f"{pair_type}_pair_count", 0)
        rows.append(normalized)
    return rows


def build_normalized_pair_type_scalars(pair_type_curves: dict[str, list[list[float]]]) -> dict[str, list[dict[str, float]]]:
    out: dict[str, list[dict[str, float]]] = {pair_type: [] for pair_type in PAIR_TYPES}
    for pair_type, curves in pair_type_curves.items():
        for curve in curves:
            out[pair_type].append(p23.scalar_summary(curve))
    return out


def plot_pair_type_curves(pair_type_curves: dict[str, list[list[float]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for pair_type in PAIR_TYPES:
        curves = np.asarray(pair_type_curves[pair_type], dtype=np.float64)
        if curves.size == 0:
            continue
        curve_mean = curves.mean(axis=0)
        curve_std = curves.std(axis=0)
        ax.plot(
            ALIGN_BIN_CENTERS,
            curve_mean,
            linewidth=2.4,
            color=base.PAIR_TYPE_COLORS[pair_type],
            label=f"{base.PAIR_TYPE_LABELS_EN[pair_type]} (n={len(curves)})",
        )
        ax.fill_between(ALIGN_BIN_CENTERS, curve_mean - curve_std, curve_mean + curve_std, color=base.PAIR_TYPE_COLORS[pair_type], alpha=0.14)
    ax.set_xlabel("normalized padded paragraph progress")
    ax.set_ylabel("cosine distance")
    ax.set_title("Pair distance after question-level last-pad, then normalized-length alignment")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_single_question_curve(row: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for pair_type in PAIR_TYPES:
        curve = row[pair_type]
        if curve is None:
            continue
        ax.plot(ALIGN_BIN_CENTERS, curve, linewidth=2.4, color=base.PAIR_TYPE_COLORS[pair_type], label=base.PAIR_TYPE_LABELS_EN[pair_type])
    ax.set_xlabel("normalized padded paragraph progress")
    ax.set_ylabel("cosine distance")
    ax.set_title(f"{row['question_id']}: last-pad then normalized-length")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def update_readme() -> None:
    readme_path = REPORT_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    addition = "- [24_semantic_pair_report_500q_paragraph_pool_lastpad_normlen.md](24_semantic_pair_report_500q_paragraph_pool_lastpad_normlen.md)\n"
    if addition not in text:
        text += addition
    base.write_text(readme_path, text)


def build_markdown(
    *,
    label_blocks: list[dict],
    usable_label_blocks: list[dict],
    skipped_blocks: list[dict],
    alignment_stats: dict,
    group_max_stats: dict,
    pair_type_summary: dict,
    ordering_stats: dict,
    stage_rows: list[dict],
    lastpad_summary: dict,
) -> str:
    pair_rows = []
    for pair_type in PAIR_TYPES:
        pair_rows.append(
            [
                base.PAIR_TYPE_LABELS_ZH[pair_type],
                fmt(pair_type_summary[pair_type]["early"]),
                fmt(pair_type_summary[pair_type]["midlate"]),
                fmt(pair_type_summary[pair_type]["late"]),
                fmt(pair_type_summary[pair_type]["endpoint"], 4),
            ]
        )
    stage_table = []
    zh_stage = {"whole": "整条", "early": "前段", "mid": "中段", "late": "后段"}
    for row in stage_rows:
        stage_table.append(
            [
                zh_stage[row["stage"]],
                f"{row['same_diff_gt_same_same'] * 100:.1f}% ({row['support_same']})",
                f"{row['diff_family_gt_same_family'] * 100:.1f}% ({row['support_method']})",
                f"{row['diff_family_gt_same_diff'] * 100:.1f}% ({row['support_extra']})",
            ]
        )

    lines = [
        "# 500 题语义版 Pair 曲线报告（`\\n\\n` 段落 mean-pool + 题内 last-padding + 归一化长度版）",
        "",
        "这份文档延续 `23_semantic_pair_report_500q_paragraph_pool_lastpad.md`，但额外做了一步：",
        "",
        "> 先在每道题内部按组内最长段落数做 last-padding，再把得到的 pair / question 曲线对齐到固定 `10` 个 normalized length bins。",
        "",
        "这样做的动机很直接：`23` 的 raw step 横轴里，段落更长的题会自然贡献更多后段 step；如果 `same-family-same-route` 普遍更长，那么后段平均里就更容易出现“`diff-family` 比不过”的假象。",
        "",
        "## 1. 统计范围",
        "",
        md_table(
            ["量", "数值"],
            [
                ["LLM 标注题数", str(len(label_blocks))],
                ["用于语义 pair 统计的题数", str(len(usable_label_blocks))],
                ["因缺失标签而跳过的题数", str(len(skipped_blocks))],
                ["全量题数", "500"],
                ["全量 rollout 数", "4000"],
                ["正确 rollout 数", "2806"],
                ["正确 rollout 平均段落数", fmt(alignment_stats["correct_rollouts"]["text_mean"])],
                ["正确 rollout 段落数中位数", fmt(alignment_stats["correct_rollouts"]["text_median"])],
                ["题内最长段落数均值", fmt(group_max_stats["mean"])],
                ["题内最长段落数中位数", fmt(group_max_stats["median"])],
                ["归一化长度 bins", str(ALIGN_SEGMENTS)],
            ],
        ),
        "",
        "## 2. `24` 和 `23` 的差别",
        "",
        "`23` 的横轴是 raw padded step，长题在后段自然占更多位置。",
        "",
        "`24` 的做法是：",
        "",
        "- 每道题先保留 `23` 的 last-padding 语义。",
        "- 然后把每条 pair 曲线、每道题的三类均值曲线压到固定 `10` 个 normalized length bins。",
        "- 所有题在后段都只贡献同样数量的 bins，不再因为原始段落更长而“多投票”。",
        "",
        "这一步不是回到 `15`。`15` 是 rollout 级归一化；`24` 是 question/pair 级归一化，先保留 last-padding，再做长度归一化。",
        "",
        "## 3. 全量 pair 的 normalized-length 曲线",
        "",
        f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_lastpad_normlen.png)",
        "",
        "这里所有正确 pair 都被对齐到 `10` 个 normalized bins，所以不存在 raw step 尾部 support 下降的问题。",
        "",
        "## 4. 先题内平均，再跨题平均",
        "",
        f"![]({PLOTS_SUBDIR}/labeled500_pair_type_curves_question_avg_lastpad_normlen.png)",
        "",
        "这张图最适合直接回答用户的担心：如果 `same-family-same-route` 只是因为更长而在 raw step 后段更占优势，那么做完 normalized length 后，这种优势应该明显减弱。",
        "",
        "## 5. 每个 normalized bin 上，有多少题满足题内不等式",
        "",
        f"![]({PLOTS_SUBDIR}/labeled500_ordering_fraction_curve_lastpad_normlen.png)",
        "",
        "因为每道题现在都有完整的 `10` 个 bins，这里的 ordering fraction 不再受 raw support 尾部下降影响。",
        "",
        "## 6. 直接画题内 gap",
        "",
        f"![]({PLOTS_SUBDIR}/labeled500_question_internal_gap_curve_lastpad_normlen.png)",
        "",
        "这里继续看 `gap1 = 同方法不同走法 - 同方法同走法` 和 `gap2 = 不同方法 - 同方法`，但这次两条曲线已经剥掉了 raw length 的后段偏置。",
        "",
        "## 7. 标量摘要和题内排序",
        "",
        f"![]({PLOTS_SUBDIR}/labeled500_pair_type_summary_lastpad_normlen.png)",
        "",
        md_table(["Pair 类型", "Early", "MidLate", "Late", "Endpoint"], pair_rows),
        "",
        f"![]({PLOTS_SUBDIR}/labeled500_pair_type_ordering_lastpad_normlen.png)",
        "",
        md_table(
            ["比较", "可比较题数", "成立占比"],
            [
                ["同方法不同走法 > 同方法同走法", str(ordering_stats["comparable_same_count"]), f"{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%"],
                ["不同方法 > 同方法", str(ordering_stats["comparable_method_count"]), f"{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%"],
                ["额外：不同方法 > 同方法不同走法", str(ordering_stats["comparable_extra_count"]), f"{ordering_stats['diff_family_gt_same_diff_fraction'] * 100:.1f}%"],
            ],
        ),
        "",
        "## 8. 前段 / 中段 / 后段排序比例",
        "",
        f"![]({PLOTS_SUBDIR}/labeled500_pair_type_ordering_stage_bars_lastpad_normlen.png)",
        "",
        md_table(
            ["阶段", "同方法不同走法 > 同方法同走法", "不同方法 > 同方法", "额外：不同方法 > 同方法不同走法"],
            stage_table,
        ),
        "",
        "## 9. 和 `23` 的直接对比：归一化长度是否修正了后段偏置",
        "",
        md_table(
            ["口径", "同方法同走法 MidLate", "同方法不同走法 MidLate", "不同方法 MidLate", "同方法不同走法 > 同方法同走法", "不同方法 > 同方法", "额外：不同方法 > 同方法不同走法"],
            [
                [
                    "`23` raw last-padding",
                    fmt(lastpad_summary["pair_type_summary"]["same_family_same_route"]["midlate"]),
                    fmt(lastpad_summary["pair_type_summary"]["same_family_diff_route"]["midlate"]),
                    fmt(lastpad_summary["pair_type_summary"]["diff_family"]["midlate"]),
                    f"{lastpad_summary['ordering_stats']['same_diff_gt_same_same_fraction'] * 100:.1f}%",
                    f"{lastpad_summary['ordering_stats']['diff_family_gt_same_family_fraction'] * 100:.1f}%",
                    f"{lastpad_summary['ordering_stats']['diff_family_gt_same_diff_fraction'] * 100:.1f}%",
                ],
                [
                    "`24` last-pad + normalized length",
                    fmt(pair_type_summary["same_family_same_route"]["midlate"]),
                    fmt(pair_type_summary["same_family_diff_route"]["midlate"]),
                    fmt(pair_type_summary["diff_family"]["midlate"]),
                    f"{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%",
                    f"{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%",
                    f"{ordering_stats['diff_family_gt_same_diff_fraction'] * 100:.1f}%",
                ],
            ],
        ),
        "",
        "如果 `24` 里 `diff-family` 的排序占比明显高于 `23`，就说明用户指出的问题是对的：`23` 的后段判断里，确实混入了长度主导的偏置。",
        "",
        "## 10. 代表题",
        "",
    ]
    for qid in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
        lines.extend(
            [
                f"### `{qid}`",
                "",
                f"![]({PLOTS_SUBDIR}/{qid}_tri_type_question_curve_lastpad_normlen.png)",
                "",
                "这张图看的是：同一题里，做完 last-padding 后再压到 normalized length，三类曲线的相对顺序是否比 `23` 更稳定。",
                "",
            ]
        )
    lines.extend(
        [
            "## 11. 结论",
            "",
            "- `24` 保留了 `23` 的工程语义：先题内 last-pad，再比较三类 pair。",
            "- 但它把 raw padded step 改成了固定 `10` 个 normalized bins，所以每道题在后段只贡献同样数量的观察，不会因为更长就更有话语权。",
            f"- `同方法不同走法 > 同方法同走法` 的 MidLate 逐题成立率是 `{ordering_stats['same_diff_gt_same_same_fraction'] * 100:.1f}%`。",
            f"- `不同方法 > 同方法` 的 MidLate 逐题成立率是 `{ordering_stats['diff_family_gt_same_family_fraction'] * 100:.1f}%`。",
            f"- `额外：不同方法 > 同方法不同走法` 的 MidLate 逐题成立率是 `{ordering_stats['diff_family_gt_same_diff_fraction'] * 100:.1f}%`。",
            "- 如果这几个数比 `23` 提升，尤其是后段排序提升，就能说明 raw length 的确在 `23` 里压低了 `diff-family` 的后段表现。",
            "- 因而，对 reward 来说，`24` 会比 `23` 更适合作为“保留 last-padding 工程语义、同时消除长度偏置”的折中版本。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    if not LASTPAD_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing prerequisite summary: {LASTPAD_SUMMARY_PATH}")

    if PLOTS_DIR.exists():
        shutil.rmtree(PLOTS_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    answer_rows = base.read_csv(REPORT_DATA_DIR / "derived_answer_metrics.csv")
    label_blocks = p23.read_json(FULL_LABELS_PATH)
    usable_label_blocks, skipped_blocks = p23.filter_complete_label_blocks(answer_rows, label_blocks)
    alignment_stats = p15.compute_paragraph_alignment_stats(answer_rows)

    print("stage: build last-padded paragraph hidden sequences", flush=True)
    sequence_cache, max_len_by_question, para_count_cache = p23.build_lastpad_sequence_cache(answer_rows)
    group_stats = p23.group_max_len_stats(max_len_by_question)

    print("stage: compute raw lastpad pair rows", flush=True)
    pair_stats = p23.compute_pair_type_stats(answer_rows, usable_label_blocks, sequence_cache, para_count_cache)
    question_rows = p23.build_question_curve_rows(answer_rows, usable_label_blocks, sequence_cache, max_len_by_question)

    print("stage: normalize curves to fixed bins", flush=True)
    normalized_pair_type_curves = normalize_pair_type_curves(pair_stats["pair_type_curves"])
    normalized_pair_type_scalars = build_normalized_pair_type_scalars(normalized_pair_type_curves)
    normalized_question_rows = normalize_question_rows(question_rows)

    print("stage: draw plots", flush=True)
    plot_pair_type_curves(normalized_pair_type_curves, PLOTS_DIR / "labeled500_pair_type_curves_lastpad_normlen.png")
    base.plot_question_level_pair_type_curves(
        normalized_question_rows,
        ALIGN_BIN_CENTERS,
        PLOTS_DIR / "labeled500_pair_type_curves_question_avg_lastpad_normlen.png",
        "Question-first average after last-pad then normalized-length alignment",
    )
    ordering_fraction_rows = base.compute_progress_ordering_fraction_rows(normalized_question_rows)
    base.plot_progress_ordering_fraction_curves(
        ordering_fraction_rows,
        ALIGN_BIN_CENTERS,
        PLOTS_DIR / "labeled500_ordering_fraction_curve_lastpad_normlen.png",
        "Within-question ordering fraction after last-pad then normalized-length alignment",
    )
    base.plot_question_gap_curves(
        normalized_question_rows,
        ALIGN_BIN_CENTERS,
        PLOTS_DIR / "labeled500_question_internal_gap_curve_lastpad_normlen.png",
        "Within-question gaps after last-pad then normalized-length alignment",
    )
    pair_type_summary = p23.plot_pair_type_summary(normalized_pair_type_scalars, PLOTS_DIR / "labeled500_pair_type_summary_lastpad_normlen.png")
    ordering_stats = p23.compute_ordering_stats(normalized_question_rows)
    p23.plot_ordering_stats(ordering_stats, PLOTS_DIR / "labeled500_pair_type_ordering_lastpad_normlen.png")
    stage_rows = p23.compute_stage_ordering_rows(normalized_question_rows)
    p23.plot_stage_ordering_rows(stage_rows, PLOTS_DIR / "labeled500_pair_type_ordering_stage_bars_lastpad_normlen.png")
    for row in normalized_question_rows:
        if row["question_id"] in REPRESENTATIVE_TRI_TYPE_QUESTIONS:
            plot_single_question_curve(row, PLOTS_DIR / f"{row['question_id']}_tri_type_question_curve_lastpad_normlen.png")

    lastpad_summary = p23.read_json(LASTPAD_SUMMARY_PATH)
    summary = {
        "mode": "paragraph_pool_lastpad_normlen",
        "description": "First last-pad paragraph hidden-state curves within each question to the group max paragraph length, then normalize every pair/question curve to fixed 10 bins.",
        "align_segments": ALIGN_SEGMENTS,
        "label_question_count": len(label_blocks),
        "usable_label_question_count": len(usable_label_blocks),
        "skipped_blocks": skipped_blocks,
        "alignment_stats": alignment_stats,
        "group_max_paragraph_count_stats": group_stats,
        "pair_type_summary": pair_type_summary,
        "ordering_stats": ordering_stats,
        "stage_ordering_rows": stage_rows,
        "ordering_fraction_rows": ordering_fraction_rows,
        "reference_lastpad_summary": {
            "pair_type_summary": lastpad_summary["pair_type_summary"],
            "ordering_stats": lastpad_summary["ordering_stats"],
        },
    }
    base.write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2))
    base.write_text(
        DOC_PATH,
        build_markdown(
            label_blocks=label_blocks,
            usable_label_blocks=usable_label_blocks,
            skipped_blocks=skipped_blocks,
            alignment_stats=alignment_stats,
            group_max_stats=group_stats,
            pair_type_summary=pair_type_summary,
            ordering_stats=ordering_stats,
            stage_rows=stage_rows,
            lastpad_summary=lastpad_summary,
        ),
    )
    shutil.copy2(__file__, SCRIPT_COPY_PATH)
    update_readme()
    print(f"done: {DOC_PATH}", flush=True)


if __name__ == "__main__":
    main()
