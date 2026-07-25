from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis_scripts.analyze_rollout_hidden_exploration import (
    escape_md,
    fmt,
    load_json,
    md_table,
    plot_question_avgcos_dual,
    plot_question_pairwise_heatmap,
    plot_question_status_progress,
    plot_question_trajectory,
    relpath,
    summarize_question,
    write_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate second-round selected report from first-round 500q outputs.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--label-file", required=True, type=Path)
    parser.add_argument("--structure-max-points", type=int, default=96)
    parser.add_argument("--equal-pool-segments", type=int, default=20)
    parser.add_argument("--all-question-pages", action="store_true")
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def ensure_dirs(bundle_dir: Path) -> tuple[Path, Path]:
    plots_dir = bundle_dir / "plots"
    questions_dir = bundle_dir / "questions"
    plots_dir.mkdir(parents=True, exist_ok=True)
    questions_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir, questions_dir


def labels_by_question(payload: list[dict]) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for question in payload:
        qid = str(question["question_id"])
        out[qid] = {}
        for item in question["labels"]:
            out[qid][int(item["answer_index"])] = item
    return out


def load_question_records(run_dir: Path, selected_ids: set[str]) -> list[dict]:
    paths = sorted((run_dir / "questions").glob("question_*/question_record.json"))
    records = []
    for path in paths:
        record = load_json(path)
        qid = f"question_{int(record['question_index']):05d}"
        if qid in selected_ids:
            records.append(record)
    return records


def top_question_rows(question_features: list[dict], selected_ids: set[str]) -> list[dict]:
    rows = []
    for row in question_features:
        if row["question_id"] not in selected_ids:
            continue
        item = dict(row)
        for key in ["correct_count", "wrong_count", "style_split_correct", "style_split_wrong", "cluster_count"]:
            item[key] = int(float(item[key]))
        for key in ["cluster_silhouette", "traj_ratio", "late_ratio", "endpoint_ratio"]:
            item[key] = float(item[key])
        rows.append(item)
    return sorted(rows, key=lambda item: (item["traj_ratio"], item["cluster_silhouette"]), reverse=True)


def summarize_llm_label_distribution(label_payload: list[dict]) -> dict:
    style_counter = Counter()
    method_counter = Counter()
    same_as_counter = 0
    total = 0
    for question in label_payload:
        for item in question["labels"]:
            style_counter[str(item["style_label"])] += 1
            method_counter[str(item["method_family"])] += 1
            if item.get("same_as_answer") is not None:
                same_as_counter += 1
            total += 1
    return {
        "style_counter": dict(style_counter),
        "method_counter": method_counter.most_common(20),
        "same_as_ratio": same_as_counter / total if total else 0.0,
        "total_labels": total,
    }


def render_overview(bundle_dir: Path, global_summary: dict, selected_rows: list[dict], label_payload: list[dict]) -> None:
    overview_path = bundle_dir / "00_overview.md"
    plots = {
        "final": bundle_dir / "plots" / "global_correct_wrong_final_metrics.png",
        "progress": bundle_dir / "plots" / "global_correct_wrong_raw_progress.png",
        "avgcos": bundle_dir / "plots" / "global_avgcos_dual_by_status.png",
        "novelty": bundle_dir / "plots" / "global_novelty_by_status.png",
    }
    label_stats = summarize_llm_label_distribution(label_payload)
    candidate_rows = []
    for item in global_summary["candidate_metrics"]:
        candidate_rows.append(
            [
                escape_md(item["label"]),
                escape_md(item["role"]),
                fmt(item["corr_tokens"]),
                fmt(item["correct_minus_wrong"]),
                fmt(item["correct_detailed_minus_concise"]),
            ]
        )

    selected_table = []
    for row in selected_rows[:24]:
        selected_table.append(
            [
                escape_md(row["question_id"]),
                fmt(row["correct_count"]),
                fmt(row["cluster_count"]),
                fmt(row["traj_ratio"]),
                fmt(row["late_ratio"]),
                fmt(row["endpoint_ratio"]),
                fmt(row["cluster_silhouette"]),
            ]
        )

    top_method_rows = [[escape_md(name), fmt(count)] for name, count in label_stats["method_counter"][:12]]
    text = f"""# 500Q 第二轮总览

## 1. 数据规模

- 题目数：`{global_summary['question_count']}`
- rollout 数：`{global_summary['answer_count']}`
- 正确 rollout：`{global_summary['correct_answer_count']}`
- 错误 rollout：`{global_summary['wrong_answer_count']}`
- 正确率：`{fmt(global_summary['correct_rate'])}`
- 自动分成多簇的正确题数：`{global_summary['multi_cluster_correct_questions']}`
- 正确 bucket 中能自动切出 concise / detailed 的题数：`{global_summary['style_split_correct_questions']}`

## 2. 第一轮已经产出的全局证据图

- [global_correct_wrong_final_metrics.png]({escape_md(relpath(plots['final'], overview_path))})
- [global_correct_wrong_raw_progress.png]({escape_md(relpath(plots['progress'], overview_path))})
- [global_avgcos_dual_by_status.png]({escape_md(relpath(plots['avgcos'], overview_path))})
- [global_novelty_by_status.png]({escape_md(relpath(plots['novelty'], overview_path))})

## 3. 当前最重要的全局结论

1. `NN Traj Novelty` 和 `NN LateTraj Novelty` 依然是最像组内 exploration 的主候选，因为它们是 prompt 内相对量，而且长度相关性不高。
2. `Raw Entropy / Raw ID / Raw Anisotropy` 更像有效性或结构诊断特征，更适合先送进 prefix classifier。
3. `Endpoint` 有用，但更适合作为辅助证据，不适合单独定义探索。
4. 当前 500 题数据里，`newline` 口径几乎没有信息量，说明模型输出文本大多没有形成有效的 `\\n\\n` 分段，第二轮如果要强化文本步骤分析，需要改分段规则。

## 4. 候选指标表

{md_table(['Metric', 'Role', 'corr(tokens, x)', 'Correct - Wrong', 'Correct Detailed - Concise'], candidate_rows)}

## 5. 多簇正确题的整体分离水平

- `TrajRatio` 中位数：`{fmt(global_summary['cluster_ratio_medians']['traj_ratio'])}`
- `LateRatio` 中位数：`{fmt(global_summary['cluster_ratio_medians']['late_ratio'])}`
- `EndpointRatio` 中位数：`{fmt(global_summary['cluster_ratio_medians']['endpoint_ratio'])}`

这意味着在 500 题里，正确 rollout 的多方法分叉并不是极少数现象。至少在自动聚类后的多簇正确题上，`TrajRatio` 和 `LateRatio` 的中位数都已经稳定高于 1。

## 6. 第二轮重点题

{md_table(['Question', 'Correct', 'Clusters', 'TrajRatio', 'LateRatio', 'EndpointRatio', 'Silhouette'], selected_table)}

## 7. LLM 语义标签统计

- 当前已标注题数：`{len(label_payload)}`
- 已标注 answer 数：`{label_stats['total_labels']}`
- `same_as_answer` 非空占比：`{fmt(label_stats['same_as_ratio'])}`
- style 分布：`{escape_md(json.dumps(label_stats['style_counter'], ensure_ascii=False))}`

### 高频 method family

{md_table(['Method Family', 'Count'], top_method_rows or [['-', '-']])}

## 8. 下一步 reward shortlist

### 主 exploration 候选

1. `NN Traj Novelty`
2. `NN LateTraj Novelty`

### classifier 特征候选

1. `Raw Entropy`
2. `Raw ID`
3. `Raw Anisotropy`
4. `Raw Prefix CosDistSum / AvgCosDistSum`

### 辅助项

1. `NN Endpoint Novelty`
2. `Equal AvgCosDistSum`
3. `Newline AvgCosDistSum`
"""
    write_text(overview_path, text)


def render_reward_notes(bundle_dir: Path, global_summary: dict) -> None:
    note_path = bundle_dir / "02_reward_and_classifier_notes.md"
    metrics = {item["metric_key"]: item for item in global_summary["candidate_metrics"]}
    text = f"""# 第二轮 Reward / Classifier 结论

## 1. 不建议直接当主 intrinsic reward 的量

- `Raw ER`：长度代理风险大。
- `Raw CosDistSum`：路径越长越容易升高。
- `NN Endpoint Novelty`：相关性比 trajectory novelty 更高，且只看终点，证据不够完整。
- `Newline AvgCosDistSum`：当前 500 题里几乎失效，说明 `\\n\\n` 分段不稳定。

## 2. 当前最值得保留的 exploration 主候选

### `NN Traj Novelty`

- `corr(tokens, x)` = `{fmt(metrics['nn_traj_novelty_all']['corr_tokens'])}`
- `Correct - Wrong` = `{fmt(metrics['nn_traj_novelty_all']['correct_minus_wrong'])}`
- `Correct Detailed - Concise` = `{fmt(metrics['nn_traj_novelty_all']['correct_detailed_minus_concise'])}`

解释：

- 它不是靠绝对长度变大。
- 它衡量的是“同题 8 条 rollout 中，这条轨迹离最近邻还有多远”。
- 最适合用来奖励组内非重复轨迹。

### `NN LateTraj Novelty`

- `corr(tokens, x)` = `{fmt(metrics['nn_late_traj_novelty_all']['corr_tokens'])}`
- `Correct - Wrong` = `{fmt(metrics['nn_late_traj_novelty_all']['correct_minus_wrong'])}`
- `Correct Detailed - Concise` = `{fmt(metrics['nn_late_traj_novelty_all']['correct_detailed_minus_concise'])}`

解释：

- 更关注后段是否真的分叉。
- 适合和 `NN Traj Novelty` 一起做 ablation。

## 3. 当前最值得交给 classifier 的结构特征

### `Raw Entropy`

- `corr(tokens, x)` = `{fmt(metrics['raw_entropy']['corr_tokens'])}`
- `Correct - Wrong` = `{fmt(metrics['raw_entropy']['correct_minus_wrong'])}`

### `Raw ID`

- `corr(tokens, x)` = `{fmt(metrics['raw_id']['corr_tokens'])}`
- `Correct - Wrong` = `{fmt(metrics['raw_id']['correct_minus_wrong'])}`

### `Raw Anisotropy`

- `corr(tokens, x)` = `{fmt(metrics['raw_anisotropy']['corr_tokens'])}`
- `Correct - Wrong` = `{fmt(metrics['raw_anisotropy']['correct_minus_wrong'])}`

解释：

- 这三项都比路径总长度更像“结构状态”。
- 它们更适合作为 `p(correct | prefix)` 的输入，而不是直接加到主 reward。

## 4. 当前推荐的训练方向

### 方案 A：纯组内 exploration

`r_int = NN_Traj_Novelty`

优点：
- 最直接
- 最接近“防止 GRPO 坍塌到唯一路径”

风险：
- 不区分“新但无效”和“新且有效”

### 方案 B：exploration + classifier gating

`r_int = NN_Traj_Novelty * g(prefix)`

其中 `g(prefix)` 来自 prefix classifier，例如 `p(correct | prefix)` 或其平滑变体。

优点：
- 奖励“新的有效轨迹”
- 更接近你真正想要的 productive exploration

### 方案 C：主 reward + 轻辅助项

`r_int = NN_Traj_Novelty + λ1 * NN_LateTraj_Novelty + λ2 * NN_Endpoint_Novelty`

其中 `λ1, λ2` 取很小值。

优点：
- 能补后段和终点证据

风险：
- 如果辅助项权重大，会重新把 reward 拉回杂糅。

## 5. 当前推荐的务实顺序

1. 先用 `prefix_features.csv` 训一个轻量 classifier。
2. 同时只做 `NN Traj Novelty` 和 `NN LateTraj Novelty` 的 reward ablation。
3. 等 classifier 稳定后，再试 `novelty * validity_gate`。
"""
    write_text(note_path, text)


def build_selected_question_page(
    bundle_dir: Path,
    page_dir: Path,
    question_summary: dict,
    label_lookup: dict[int, dict],
) -> None:
    plots_dir = bundle_dir / "plots"
    page_dir.mkdir(parents=True, exist_ok=True)
    question_path = page_dir / f"{question_summary['question_id']}.md"

    trajectory_plot = plots_dir / f"{question_summary['question_id']}_trajectory.png"
    status_progress_plot = plots_dir / f"{question_summary['question_id']}_status_progress.png"
    avgcos_plot = plots_dir / f"{question_summary['question_id']}_avgcos_dual.png"
    heatmap_plot = plots_dir / f"{question_summary['question_id']}_pairwise_heatmap.png"

    if not trajectory_plot.exists():
        plot_question_trajectory(question_summary, trajectory_plot)
    if not status_progress_plot.exists():
        plot_question_status_progress(question_summary, status_progress_plot)
    if not avgcos_plot.exists():
        plot_question_avgcos_dual(question_summary, avgcos_plot)
    if not heatmap_plot.exists():
        plot_question_pairwise_heatmap(question_summary, heatmap_plot)

    answer_rows = []
    method_counter = Counter()
    for answer in sorted(question_summary["answers"], key=lambda item: int(item["answer_index"])):
        label = label_lookup.get(int(answer["answer_index"]), {})
        method_counter[str(label.get("method_family", "unknown"))] += 1
        answer_rows.append(
            [
                f"A{int(answer['answer_index'])}",
                "对" if answer["correct"] else "错",
                escape_md(str(answer["cluster_label"])),
                escape_md(str(answer["style_label"])),
                escape_md(str(label.get("method_family", "-"))),
                escape_md(str(label.get("style_label", "-"))),
                fmt(answer["response_token_count"]),
                fmt(answer["raw_erank"]),
                fmt(answer["raw_entropy"]),
                fmt(answer["raw_anisotropy"]),
                fmt(answer["raw_id"]),
                fmt(answer["nn_traj_novelty_all"]),
                fmt(answer["nn_late_traj_novelty_all"]),
                fmt(answer["raw_endpoint_peer_all"]),
                escape_md(str(label.get("notes_zh", answer["text_excerpt"]))),
            ]
        )

    method_rows = [[escape_md(name), fmt(count)] for name, count in method_counter.most_common()]
    cluster_summary = question_summary["cluster_summary"]
    question_text = question_summary["question_text"]
    text = f"""# {question_summary['question_id']}

## 1. 题目摘要

- 正确 rollout：`{question_summary['correct_count']}`
- 错误 rollout：`{question_summary['wrong_count']}`
- 自动 cluster 数：`{fmt(cluster_summary.get('cluster_count', 0))}`
- `TrajRatio`：`{fmt(cluster_summary.get('traj_ratio', 0.0))}`
- `LateRatio`：`{fmt(cluster_summary.get('late_ratio', 0.0))}`
- `EndpointRatio`：`{fmt(cluster_summary.get('endpoint_ratio', 0.0))}`
- `Silhouette`：`{fmt(cluster_summary.get('silhouette', 0.0))}`

题目：

> {question_text}

## 2. 图

- [trajectory]({escape_md(relpath(trajectory_plot, question_path))})
- [status_progress]({escape_md(relpath(status_progress_plot, question_path))})
- [avgcos_dual]({escape_md(relpath(avgcos_plot, question_path))})
- [pairwise_heatmap]({escape_md(relpath(heatmap_plot, question_path))})

## 3. LLM 语义标签分布

{md_table(['Method Family', 'Count'], method_rows or [['-', '-']])}

## 4. rollout 证据表

{md_table(
    ['Answer', '对错', 'Cluster', 'AutoStyle', 'LLMFamily', 'LLMStyle', 'Tok', 'ER', 'Entropy', 'Anis', 'ID', 'NNTraj', 'NNLate', 'Endpoint', 'Notes'],
    answer_rows,
)}

## 5. 本题怎么读

- 如果 `LLMFamily` 在不同 cluster 间稳定分开，而且 `TrajRatio / LateRatio` 也明显大于 1，这题更像真正的方法探索。
- 如果 `LLMFamily` 基本相同，只是 `LLMStyle` 在 `standard / detailed` 间变化，更像写法展开程度差异。
- 如果 `NNTraj` 抬高但 `LLMFamily` 和 cluster 都不分开，更可能是非重复写法，而不是不同解法。
"""
    write_text(question_path, text)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    bundle_dir = args.bundle_dir.resolve()
    label_file = args.label_file.resolve()

    plots_dir, questions_dir = ensure_dirs(bundle_dir)
    _ = plots_dir, questions_dir

    global_summary = load_json(bundle_dir / "report_data" / "global_summary.json")
    question_features = read_csv_rows(bundle_dir / "report_data" / "question_features.csv")
    label_payload = load_json(label_file)
    label_map = labels_by_question(label_payload)
    selected_ids = set(label_map.keys())
    selected_rows = top_question_rows(question_features, selected_ids)

    render_overview(bundle_dir, global_summary, selected_rows, label_payload)
    render_reward_notes(bundle_dir, global_summary)

    records = load_question_records(run_dir, selected_ids)
    for record in records:
        question_summary = summarize_question(
            record,
            structure_max_points=int(args.structure_max_points),
            equal_pool_segments=int(args.equal_pool_segments),
        )
        qid = question_summary["question_id"]
        build_selected_question_page(bundle_dir, bundle_dir / "questions", question_summary, label_map.get(qid, {}))

    selected_index_path = bundle_dir / "06_selected_questions.md"
    rows = [[escape_md(row["question_id"]), f"[open](questions/{row['question_id']}.md)", fmt(row["traj_ratio"]), fmt(row["late_ratio"]), fmt(row["cluster_silhouette"])] for row in selected_rows]
    write_text(
        selected_index_path,
        "# 第二轮代表题目录\n\n" + md_table(["Question", "Page", "TrajRatio", "LateRatio", "Silhouette"], rows),
    )

    if args.all_question_pages:
        all_page_dir = bundle_dir / "questions_all"
        all_index_rows = []
        all_records = sorted((run_dir / "questions").glob("question_*/question_record.json"))
        total = len(all_records)
        for index, path in enumerate(all_records, start=1):
            record = load_json(path)
            question_summary = summarize_question(
                record,
                structure_max_points=int(args.structure_max_points),
                equal_pool_segments=int(args.equal_pool_segments),
            )
            qid = question_summary["question_id"]
            build_selected_question_page(bundle_dir, all_page_dir, question_summary, label_map.get(qid, {}))
            cluster_summary = question_summary["cluster_summary"]
            all_index_rows.append(
                [
                    escape_md(qid),
                    f"[open](questions_all/{qid}.md)",
                    fmt(question_summary["correct_count"]),
                    fmt(cluster_summary.get("cluster_count", 0)),
                    fmt(cluster_summary.get("traj_ratio", 0.0)),
                    fmt(cluster_summary.get("late_ratio", 0.0)),
                    fmt(cluster_summary.get("cluster_silhouette", cluster_summary.get("silhouette", 0.0))),
                ]
            )
            if index % 25 == 0 or index == total:
                print(json.dumps({"all_pages_progress": f"{index}/{total}", "question_id": qid}, ensure_ascii=False), flush=True)

        write_text(
            bundle_dir / "07_all_questions.md",
            "# 500题全量逐题页目录\n\n"
            + md_table(
                ["Question", "Page", "Correct", "Clusters", "TrajRatio", "LateRatio", "Silhouette"],
                all_index_rows,
            ),
        )


if __name__ == "__main__":
    main()
