from __future__ import annotations

import gc
import importlib
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis_scripts.generate_intuitive_action_report as base  # noqa: E402


RUN_DIR = Path(os.environ.get("HRPO_RUN_DIR", str(REPO_ROOT / "outputs" / "math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031")))
REPORT_DIR = Path(os.environ.get("HRPO_REPORT_DIR", str(RUN_DIR / "hidden_state_action_composition_report_20260407")))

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


def build_stage_section(plot_ref: str, stage_rows: list[dict[str, float | str]], title_prefix: str) -> str:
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
            f"当前这份 `{title_prefix}` 报告里的 `pair_type_ordering` 不是要求整条曲线每一个 progress 点都满足不等式，也不是直接比较某两条 rollout 的整条轨迹长度。",
            "",
            "它的计算顺序是：",
            "",
            "1. 先在每一道题内部，分别求三类 pair 的题内均值曲线。",
            "2. 再把某一段 progress 上的均值压成题级标量。",
            "3. 对每一道题判断不等式是否成立：成立记 `1`，不成立记 `0`。",
            "4. 最后对可比较题求平均，得到“有多少题成立”的比例。",
            "",
            "这里三条比较分别是：",
            "",
            "- 橙色：`同方法不同走法 > 同方法同走法`",
            "- 红色：`不同方法 > 同方法`",
            "- 绿色：额外观察，`不同方法 > 同方法不同走法`",
            "",
            "为了避免“旧图到底是按整条还是按中后段在比较”的歧义，下面新增一张更直接的图：把整条、前段、中段、后段分别做同样的题内比较，再统计成立比例。",
            "",
            f"![]({plot_ref})",
            "",
            md_table(
                ["阶段", "同方法不同走法 > 同方法同走法", "不同方法 > 同方法", "额外：不同方法 > 同方法不同走法"],
                rows,
            ),
            "",
            "这张图更适合汇报，因为它直接回答：规律是只在后段成立，还是前中后都大体成立。",
            "",
        ]
    )


def compute_hidden09() -> tuple[list[dict], list[float], Path, Path, str]:
    mod = importlib.import_module("analysis_scripts.generate_semantic_pair_report_500q")
    answer_rows = base.read_csv(base.ANSWER_METRICS_PATH)
    label_blocks = base.read_json(mod.FULL_LABELS_PATH)
    usable, _ = mod.filter_complete_label_blocks(answer_rows, label_blocks)
    question_curve_rows = base.compute_question_pair_type_curve_rows(answer_rows, usable, base.answer_hidden_curve)
    return question_curve_rows, list(base.DENSE_PROGRESS), mod.PLOTS_DIR, mod.DOC_PATH, "09 标准 hidden-state 21 点版"


def compute_hidden_module(module_name: str, loader_name: str, pair_name: str | None, progress_name: str, title: str, doc_attr: str = "DOC_PATH", plots_attr: str = "PLOTS_DIR") -> tuple[list[dict], list[float], Path, Path, str]:
    mod = importlib.import_module(f"analysis_scripts.{module_name}")
    answer_rows = base.read_csv(base.ANSWER_METRICS_PATH)
    label_blocks = base.read_json(mod.FULL_LABELS_PATH)
    usable, _ = mod.filter_complete_label_blocks(answer_rows, label_blocks)
    loader = base.answer_hidden_curve if loader_name == "base.answer_hidden_curve" else getattr(mod, loader_name)
    pair_loader = getattr(mod, pair_name) if pair_name else None
    question_curve_rows = base.compute_question_pair_type_curve_rows(answer_rows, usable, loader, pair_loader)
    return question_curve_rows, list(getattr(mod, progress_name)), getattr(mod, plots_attr), getattr(mod, doc_attr), title


def compute_hidden_module_with_wrapper(module_name: str, loader_builder, pair_name: str | None, progress_name: str, title: str, doc_attr: str = "DOC_PATH", plots_attr: str = "PLOTS_DIR") -> tuple[list[dict], list[float], Path, Path, str]:
    mod = importlib.import_module(f"analysis_scripts.{module_name}")
    answer_rows = base.read_csv(base.ANSWER_METRICS_PATH)
    label_blocks = base.read_json(mod.FULL_LABELS_PATH)
    usable, _ = mod.filter_complete_label_blocks(answer_rows, label_blocks)
    loader = loader_builder(mod)
    pair_loader = getattr(mod, pair_name) if pair_name else None
    question_curve_rows = base.compute_question_pair_type_curve_rows(answer_rows, usable, loader, pair_loader)
    return question_curve_rows, list(getattr(mod, progress_name)), getattr(mod, plots_attr), getattr(mod, doc_attr), title


def compute_text_module(module_name: str, mode: str, title: str, doc_attr: str, plots_attr: str) -> tuple[list[dict], list[float], Path, Path, str]:
    mod = importlib.import_module(f"analysis_scripts.{module_name}")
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
    finally:
        del cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return question_curve_rows, list(mod.PROGRESS_BIN_CENTERS), getattr(mod, plots_attr), getattr(mod, doc_attr), title


def main() -> None:
    selected = set(sys.argv[1:])
    config_builders: list[tuple[str, object]] = [
        ("09", lambda: compute_hidden09()),
        ("10", lambda: compute_hidden_module_with_wrapper("generate_semantic_pair_report_500q_pool005", lambda mod: (lambda qid, ans: mod.load_pool005_sequence(mod.hidden_state_file_for_answer(qid, ans))), "pair_curve_from_sequences", "POOL_BIN_CENTERS", "10 hidden pool005 版")),
        ("11", lambda: compute_hidden_module_with_wrapper("generate_semantic_pair_report_500q_pool005_prefix", lambda mod: (lambda qid, ans: mod.load_pool005_prefix_sequence(mod.hidden_state_file_for_answer(qid, ans))), "pair_curve_from_sequences", "POOL_BIN_CENTERS", "11 hidden pool005 prefix 版")),
        ("12", lambda: compute_hidden_module("generate_semantic_pair_report_500q_paragraph_prefix", "load_paragraph_prefix_aligned_sequence", "cosine_curve_from_sequences", "ALIGN_BIN_CENTERS", "12 hidden paragraph prefix 版")),
        ("13", lambda: compute_hidden_module("generate_semantic_pair_report_500q_paragraph_pool", "load_paragraph_aligned_sequence", "cosine_curve_from_sequences", "ALIGN_BIN_CENTERS", "13 hidden paragraph pool 版")),
        ("14", lambda: compute_hidden_module("generate_semantic_pair_report_500q_paragraph_prefix_10bin", "load_paragraph_prefix_aligned_sequence", "cosine_curve_from_sequences", "ALIGN_BIN_CENTERS", "14 hidden paragraph prefix 10bin 版")),
        ("15", lambda: compute_hidden_module("generate_semantic_pair_report_500q_paragraph_pool_10bin", "load_paragraph_aligned_sequence", "cosine_curve_from_sequences", "ALIGN_BIN_CENTERS", "15 hidden paragraph pool 10bin 版")),
        ("16", lambda: compute_hidden_module("generate_semantic_pair_report_500q_progress01", "base.answer_hidden_curve", None, "PROGRESS_POINTS", "16 hidden progress0.1 版")),
        ("17", lambda: compute_hidden_module_with_wrapper("generate_semantic_pair_report_500q_pool01", lambda mod: (lambda qid, ans: mod.load_pool01_sequence(mod.hidden_state_file_for_answer(qid, ans))), "pair_curve_from_sequences", "POOL_BIN_CENTERS", "17 hidden pool0.1 版")),
        ("18", lambda: compute_text_module("generate_semantic_text_pair_reports_18_19", "pool", "18 text MiniLM pool0.1 版", "TEXT_POOL_DOC_PATH", "TEXT_POOL_PLOTS_DIR")),
        ("19", lambda: compute_text_module("generate_semantic_text_pair_reports_18_19", "paragraph", "19 text MiniLM paragraph 10bin 版", "TEXT_PARAGRAPH_DOC_PATH", "TEXT_PARAGRAPH_PLOTS_DIR")),
        ("20", lambda: compute_text_module("generate_semantic_text_pair_reports_20_21_qwen3", "pool", "20 text Qwen3 pool0.1 版", "TEXT_POOL_DOC_PATH", "TEXT_POOL_PLOTS_DIR")),
    ]

    hidden09_stage_rows: list[dict[str, float | str]] | None = None
    hidden09_plot_ref = "plots/labeled500_pair_type_ordering_stage_bars.png"

    for key, build_config in config_builders:
        if selected and key not in selected:
            continue
        question_curve_rows, progress_points, plots_dir, doc_path, title = build_config()
        print(f"stage: {title}", flush=True)
        stage_rows = base.compute_stage_ordering_fraction_rows(question_curve_rows, progress_points)
        plot_path = plots_dir / "labeled500_pair_type_ordering_stage_bars.png"
        base.plot_stage_ordering_fraction_bars(stage_rows, plot_path, f"500 questions: {doc_path.stem}, whole/early/mid/late ordering fraction")
        section_md = build_stage_section(f"{plots_dir.name}/{plot_path.name}", stage_rows, title)
        replace_or_append_section(doc_path, section_md)
        if doc_path.name == "09_semantic_pair_report_500q.md":
            hidden09_stage_rows = stage_rows

    if selected:
        return

    if hidden09_stage_rows is None:
        hidden09_stage_rows = []

    overview_section = build_stage_section(hidden09_plot_ref, hidden09_stage_rows, "09 标准 hidden-state 21 点版")
    for name in ["07_intuitive_exploration_story.md", "08_scope_and_500q_globality.md"]:
        replace_or_append_section(REPORT_DIR / name, overview_section)
    print("done: added ordering stage plots and markdown sections", flush=True)


if __name__ == "__main__":
    main()
