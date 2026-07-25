from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as base  # noqa: E402
import analysis_scripts.generate_semantic_text_pair_reports_18_19 as mini  # noqa: E402
import analysis_scripts.generate_semantic_text_pair_reports_20_21_qwen3 as qwen  # noqa: E402


MARKER_START = "<!-- ORDERING_STAGE_SECTION_START -->"
MARKER_END = "<!-- ORDERING_STAGE_SECTION_END -->"


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def replace_or_append_section(doc_path: Path, section_md: str) -> None:
    text = doc_path.read_text(encoding="utf-8")
    block = f"{MARKER_START}\n{section_md.rstrip()}\n{MARKER_END}\n"
    if MARKER_START in text and MARKER_END in text:
        left = text.split(MARKER_START, 1)[0].rstrip()
        right = text.split(MARKER_END, 1)[1].lstrip("\n")
        new_text = left + "\n\n" + block + "\n" + right
    else:
        new_text = text.rstrip() + "\n\n" + block
    doc_path.write_text(new_text, encoding="utf-8")


def compute_text_stage_rows(question_curve_rows: list[dict], progress_points: list[float]) -> list[dict[str, float | str]]:
    stage_defs = [
        ("整条", [idx for idx in range(len(progress_points))]),
        ("前段", [idx for idx, p in enumerate(progress_points) if float(p) < 0.35]),
        ("中段", [idx for idx, p in enumerate(progress_points) if 0.35 <= float(p) < 0.70]),
        ("后段", [idx for idx, p in enumerate(progress_points) if float(p) >= 0.70]),
    ]
    rows = []
    for stage_name, indices in stage_defs:
        comparable_same = [
            row for row in question_curve_rows
            if row["same_family_same_route"] is not None and row["same_family_diff_route"] is not None
        ]
        comparable_method = [
            row for row in question_curve_rows
            if row["diff_family"] is not None and row["same_family_same_route"] is not None
        ]
        comparable_extra = [
            row for row in question_curve_rows
            if row["diff_family"] is not None and row["same_family_diff_route"] is not None
        ]
        same_fraction = mean([
            1.0
            if mean([row["same_family_diff_route"][idx] for idx in indices]) > mean([row["same_family_same_route"][idx] for idx in indices])
            else 0.0
            for row in comparable_same
        ])
        method_fraction = mean([
            1.0
            if mean([row["diff_family"][idx] for idx in indices]) > mean([row["same_family_same_route"][idx] for idx in indices])
            else 0.0
            for row in comparable_method
        ])
        extra_fraction = mean([
            1.0
            if mean([row["diff_family"][idx] for idx in indices]) > mean([row["same_family_diff_route"][idx] for idx in indices])
            else 0.0
            for row in comparable_extra
        ])
        rows.append(
            {
                "stage": stage_name,
                "same_diff_gt_same_same_fraction": same_fraction,
                "diff_family_gt_same_family_fraction": method_fraction,
                "diff_family_gt_same_diff_fraction": extra_fraction,
            }
        )
    return rows


def build_section(plot_ref: str, title_prefix: str, stage_rows: list[dict[str, float | str]]) -> str:
    rows = []
    for row in stage_rows:
        rows.append(
            [
                str(row["stage"]),
                fmt_pct(float(row["same_diff_gt_same_same_fraction"])),
                fmt_pct(float(row["diff_family_gt_same_family_fraction"])),
                fmt_pct(float(row["diff_family_gt_same_diff_fraction"])),
            ]
        )
    return "\n".join(
        [
            "## 附：`pair_type_ordering` 到底在比什么",
            "",
            f"当前这份 `{title_prefix}` 报告里的 `pair_type_ordering` 不是逐点要求整条曲线都满足不等式，而是先做题内均值，再做题级成立率统计。",
            "",
            "这张补充图展示的是**严格阶段版**比较：前段/中段/后段/整条都各自先取该阶段均值，再在题内判断不等式是否成立。",
            "",
            "- `同方法不同走法 > 同方法同走法`：比较这两类在同一阶段的题内均值",
            "- `不同方法 > 同方法`：这里的“同方法”沿用旧图口径，只拿 `同方法同走法` 做基线",
            "- `不同方法 > 同方法不同走法`：额外观察",
            "",
            "注意：这张图里的 `整条` 是**严格整条**定义。",
            "而文本版原报告前面的 `pair_type_ordering` 条形图不是这个定义：它把 `同方法同走法` 取整条均值，但把 `同方法不同走法` 和 `不同方法` 取中后段均值。",
            "所以这里的 `整条` 数值不要求和前面原条形图里的比例完全相同；它们回答的是两个不同问题。",
            "",
            f"![]({plot_ref})",
            "",
            md_table(
                ["阶段", "同方法不同走法 > 同方法同走法", "不同方法 > 同方法", "额外：不同方法 > 同方法不同走法"],
                rows,
            ),
            "",
        ]
    )


def process_module(mod, mode: str, title_prefix: str, doc_path: Path, plots_dir: Path) -> None:
    answer_rows = mod.read_csv(mod.REPORT_DATA_DIR / "derived_answer_metrics.csv")
    label_blocks = mod.read_json(mod.LABELS_PATH)
    usable, _ = mod.filter_complete_label_blocks(answer_rows, label_blocks)
    if mode == "pool":
        cache = mod.precompute_text_pool_sequences(answer_rows)
        loader = lambda qid, ans: cache[(qid, int(ans))]
    else:
        cache = mod.precompute_text_paragraph_sequences(answer_rows)
        loader = lambda qid, ans: cache[(qid, int(ans))]
    try:
        question_curve_rows = mod.compute_question_pair_type_curve_rows(answer_rows, usable, loader)
        stage_rows = compute_text_stage_rows(question_curve_rows, list(mod.PROGRESS_BIN_CENTERS))
        plot_path = plots_dir / "labeled500_pair_type_ordering_stage_bars.png"
        base.plot_stage_ordering_fraction_bars(stage_rows, plot_path, f"{doc_path.stem}: whole/early/mid/late ordering fraction")
        section_md = build_section(f"{plots_dir.name}/{plot_path.name}", title_prefix, stage_rows)
        replace_or_append_section(doc_path, section_md)
    finally:
        del cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    print("stage: 18", flush=True)
    process_module(mini, "pool", "18 text MiniLM pool0.1 版", mini.TEXT_POOL_DOC_PATH, mini.TEXT_POOL_PLOTS_DIR)
    print("stage: 19", flush=True)
    process_module(mini, "paragraph", "19 text MiniLM paragraph 10bin 版", mini.TEXT_PARAGRAPH_DOC_PATH, mini.TEXT_PARAGRAPH_PLOTS_DIR)
    print("stage: 20", flush=True)
    process_module(qwen, "pool", "20 text Qwen3 pool0.1 版", qwen.TEXT_POOL_DOC_PATH, qwen.TEXT_POOL_PLOTS_DIR)
    print("stage: 21", flush=True)
    process_module(qwen, "paragraph", "21 text Qwen3 paragraph 10bin 版", qwen.TEXT_PARAGRAPH_DOC_PATH, qwen.TEXT_PARAGRAPH_PLOTS_DIR)
    print("done: fixed text ordering stage sections", flush=True)


if __name__ == "__main__":
    main()
