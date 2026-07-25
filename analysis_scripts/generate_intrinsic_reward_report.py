from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO_ROOT / "outputs" / "math_qwen25_7b_multi_answer_traj_extra_20260403_085837" / "text_family_markdown_report_20260404"
DATA_DIR = REPORT_DIR / "report_data"
PLOTS_DIR = REPORT_DIR / "plots"
OUTPUT_MD = REPORT_DIR / "01_intrinsic_reward_design_report.md"
OUTPUT_JSON = DATA_DIR / "intrinsic_reward_summary.json"

SINGLE_FAMILY_QIDS = {
    "question_00001",
    "question_00002",
    "question_00004",
    "question_00006",
    "question_00011",
}


def fmt(x: float | int, digits: int = 3) -> str:
    if isinstance(x, int):
        return str(x)
    return f"{float(x):.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def relpath(path: Path, start_file: Path) -> str:
    return os.path.relpath(str(path), str(start_file.parent))


def robust_z(values: list[float]) -> list[float]:
    values = list(values)
    if not values:
        return []
    med = statistics.median(values)
    abs_dev = [abs(v - med) for v in values]
    mad = statistics.median(abs_dev)
    scale = 1.4826 * mad + 1e-6
    return [max(-3.0, min(3.0, (v - med) / scale)) for v in values]


def mean(items: list[dict], key: str) -> float:
    return sum(float(item[key]) for item in items) / len(items) if items else 0.0


def load_question_payloads() -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(DATA_DIR.glob("question_*.json"))
    ]


def build_answer_rows(question_payloads: list[dict]) -> list[dict]:
    answer_rows: list[dict] = []
    for payload in question_payloads:
        family_sizes = {
            row["family_id"]: len(row["members"])
            for row in payload["family_rows"]
        }
        prompt_gate = 1.0 if len(payload["family_rows"]) > 1 and payload["newline_traj_gap"] > 0.01 else 0.35

        local_rows = []
        for answer in payload["answers"]:
            step_rows = answer["step_rows"]
            traj = sum(float(row["progress_endpointcos"]) for row in step_rows) / len(step_rows)
            middle = [
                float(row["progress_endpointcos"])
                for row in step_rows
                if 0.2 <= float(row["progress"]) <= 0.8
            ]
            branch = sum(middle) / len(middle) if middle else traj
            er_values = [float(row["prefix_erank"]) for row in step_rows]
            entropy_values = [float(row["prefix_entropy"]) for row in step_rows]
            aniso_values = [float(row["prefix_anisotropy"]) for row in step_rows]
            id_values = [float(row["prefix_id"]) for row in step_rows]
            local_rows.append(
                {
                    "qid": payload["qid"],
                    "question": payload["question"],
                    "question_idea": payload["question_idea"],
                    "family_count": len(payload["family_rows"]),
                    "question_traj_gap": float(payload["newline_traj_gap"]),
                    "question_endpoint_gap": float(payload["official_endpoint_gap"]),
                    "official_correct_count": int(payload["official_correct_count"]),
                    "content_correct_count": int(payload["content_correct_count"]),
                    "format_mismatch_count": int(payload["format_mismatch_count"]),
                    "answer_index": int(answer["answer_index"]),
                    "family_id": answer["family_id"],
                    "family_name": answer["family_name"],
                    "family_size": family_sizes[answer["family_id"]],
                    "family_rarity": math.log(8.0 / family_sizes[answer["family_id"]]),
                    "official_correct": bool(answer["official_correct"]),
                    "content_correct": bool(answer["content_correct"]),
                    "format_mismatch": bool(answer["content_correct"] and not answer["official_correct"]),
                    "traj_peer_novelty": traj,
                    "mid_branch_novelty": branch,
                    "path_sum": float(answer["newline_path_sum"]),
                    "endpoint_aux": float(answer["official_endpointcos"]),
                    "erank": float(answer["official_mean_erank"]),
                    "entropy": float(answer["official_mean_entropy"]),
                    "anisotropy": float(answer["official_mean_anisotropy"]),
                    "intrinsic_dimension": float(answer["official_mean_id"]),
                    "erank_range": max(er_values) - min(er_values) if er_values else 0.0,
                    "entropy_range": max(entropy_values) - min(entropy_values) if entropy_values else 0.0,
                    "anisotropy_range": max(aniso_values) - min(aniso_values) if aniso_values else 0.0,
                    "id_range": max(id_values) - min(id_values) if id_values else 0.0,
                    "prompt_gate": prompt_gate,
                }
            )

        for key in [
            "traj_peer_novelty",
            "mid_branch_novelty",
            "path_sum",
            "endpoint_aux",
            "family_rarity",
            "erank",
            "anisotropy",
        ]:
            z_values = robust_z([row[key] for row in local_rows])
            for row, z_value in zip(local_rows, z_values):
                row[f"z_{key}"] = z_value

        for row in local_rows:
            endpoint_only_penalty = max(
                0.0,
                row["z_endpoint_aux"] - 0.5 * (row["z_traj_peer_novelty"] + row["z_mid_branch_novelty"]),
            )
            template_penalty = max(0.0, row["z_anisotropy"] - row["z_erank"])
            wander_penalty = max(0.0, row["z_path_sum"] - row["z_mid_branch_novelty"] - 0.5)

            raw_reward = (
                0.40 * row["z_traj_peer_novelty"]
                + 0.25 * row["z_mid_branch_novelty"]
                + 0.15 * row["z_path_sum"]
                + 0.10 * row["z_family_rarity"]
                + 0.10 * row["z_endpoint_aux"]
                - 0.15 * endpoint_only_penalty
                - 0.10 * template_penalty
                - 0.10 * wander_penalty
            )

            official_quality_gate = 0.20 + 0.80 * (1.0 if row["official_correct"] else 0.0)
            semantic_quality_gate = 0.20 + 0.80 * (1.0 if row["content_correct"] else 0.0)
            row["endpoint_only_penalty"] = endpoint_only_penalty
            row["template_penalty"] = template_penalty
            row["wander_penalty"] = wander_penalty
            row["raw_intrinsic_reward_proxy"] = raw_reward
            row["official_quality_gate_proxy"] = official_quality_gate
            row["semantic_quality_gate_proxy"] = semantic_quality_gate
            row["official_gated_intrinsic_reward_proxy"] = row["prompt_gate"] * official_quality_gate * raw_reward
            row["semantic_gated_intrinsic_reward_proxy"] = row["prompt_gate"] * semantic_quality_gate * raw_reward

        answer_rows.extend(local_rows)
    return answer_rows


def build_summary(answer_rows: list[dict], question_payloads: list[dict]) -> dict:
    official_correct = [row for row in answer_rows if row["official_correct"]]
    content_correct = [row for row in answer_rows if row["content_correct"]]
    content_correct_official_wrong = [row for row in answer_rows if row["format_mismatch"]]
    content_wrong = [row for row in answer_rows if not row["content_correct"]]
    multifamily = [row for row in answer_rows if row["qid"] not in SINGLE_FAMILY_QIDS]
    multifamily_content_correct = [row for row in multifamily if row["content_correct"]]
    multifamily_content_wrong = [row for row in multifamily if not row["content_correct"]]

    signal_keys = [
        ("traj_peer_novelty", "Trajectory Peer Novelty"),
        ("mid_branch_novelty", "Mid-Branch Novelty"),
        ("path_sum", "Path Sum"),
        ("endpoint_aux", "Endpoint Aux"),
        ("family_rarity", "Family Rarity Proxy"),
        ("erank", "MeanPool ER"),
        ("anisotropy", "MeanPool Anisotropy"),
    ]

    signal_rows = []
    for key, label in signal_keys:
        signal_rows.append(
            {
                "metric_key": key,
                "metric_label": label,
                "official_correct": mean(official_correct, key),
                "content_correct": mean(content_correct, key),
                "content_correct_official_wrong": mean(content_correct_official_wrong, key),
                "content_wrong": mean(content_wrong, key),
                "multi_content_correct": mean(multifamily_content_correct, key),
                "multi_content_wrong": mean(multifamily_content_wrong, key),
            }
        )

    reward_proxy_rows = [
        {
            "metric_label": "Raw Intrinsic Reward Proxy",
            "content_correct": mean(content_correct, "raw_intrinsic_reward_proxy"),
            "content_correct_official_wrong": mean(content_correct_official_wrong, "raw_intrinsic_reward_proxy"),
            "content_wrong": mean(content_wrong, "raw_intrinsic_reward_proxy"),
            "multi_content_correct": mean(multifamily_content_correct, "raw_intrinsic_reward_proxy"),
            "multi_content_wrong": mean(multifamily_content_wrong, "raw_intrinsic_reward_proxy"),
        },
        {
            "metric_label": "Official-Gated Reward Proxy",
            "content_correct": mean(content_correct, "official_gated_intrinsic_reward_proxy"),
            "content_correct_official_wrong": mean(content_correct_official_wrong, "official_gated_intrinsic_reward_proxy"),
            "content_wrong": mean(content_wrong, "official_gated_intrinsic_reward_proxy"),
            "multi_content_correct": mean(multifamily_content_correct, "official_gated_intrinsic_reward_proxy"),
            "multi_content_wrong": mean(multifamily_content_wrong, "official_gated_intrinsic_reward_proxy"),
        },
        {
            "metric_label": "Semantic-Gated Reward Proxy",
            "content_correct": mean(content_correct, "semantic_gated_intrinsic_reward_proxy"),
            "content_correct_official_wrong": mean(content_correct_official_wrong, "semantic_gated_intrinsic_reward_proxy"),
            "content_wrong": mean(content_wrong, "semantic_gated_intrinsic_reward_proxy"),
            "multi_content_correct": mean(multifamily_content_correct, "semantic_gated_intrinsic_reward_proxy"),
            "multi_content_wrong": mean(multifamily_content_wrong, "semantic_gated_intrinsic_reward_proxy"),
        },
    ]

    question_rows = []
    for payload in question_payloads:
        content_correct_answers = [a for a in payload["answers"] if a["content_correct"]]
        content_wrong_answers = [a for a in payload["answers"] if not a["content_correct"]]
        question_rows.append(
            {
                "qid": payload["qid"],
                "question_idea": payload["question_idea"],
                "family_count": len(payload["family_rows"]),
                "official_correct_count": int(payload["official_correct_count"]),
                "content_correct_count": int(payload["content_correct_count"]),
                "format_mismatch_count": int(payload["format_mismatch_count"]),
                "traj_gap": float(payload["newline_traj_gap"]),
                "endpoint_gap": float(payload["official_endpoint_gap"]),
                "mean_path_content_correct": mean(content_correct_answers, "newline_path_sum"),
                "mean_path_content_wrong": mean(content_wrong_answers, "newline_path_sum"),
                "mean_endpoint_content_correct": mean(content_correct_answers, "official_endpointcos"),
                "mean_endpoint_content_wrong": mean(content_wrong_answers, "official_endpointcos"),
            }
        )

    most_branching = sorted(question_rows, key=lambda row: row["traj_gap"], reverse=True)[:5]

    return {
        "answer_count": len(answer_rows),
        "official_correct_count": len(official_correct),
        "content_correct_count": len(content_correct),
        "format_mismatch_count": len(content_correct_official_wrong),
        "content_wrong_count": len(content_wrong),
        "signal_rows": signal_rows,
        "reward_proxy_rows": reward_proxy_rows,
        "question_rows": question_rows,
        "most_branching_questions": most_branching,
    }


def save_signal_plot(summary: dict) -> Path:
    rows = summary["signal_rows"]
    labels = [row["metric_label"] for row in rows]
    official_correct = [row["official_correct"] for row in rows]
    content_format = [row["content_correct_official_wrong"] for row in rows]
    content_wrong = [row["content_wrong"] for row in rows]
    multi_content_correct = [row["multi_content_correct"] for row in rows]
    multi_content_wrong = [row["multi_content_wrong"] for row in rows]
    xs = np.arange(len(labels))
    width = 0.24

    fig, axes = plt.subplots(2, 1, figsize=(15, 10), constrained_layout=True)

    axes[0].bar(xs - width, official_correct, width=width, label="内容对 / 官方对", color="#2E7D32")
    axes[0].bar(xs, content_format, width=width, label="内容对 / 官方错", color="#F9A825")
    axes[0].bar(xs + width, content_wrong, width=width, label="内容错", color="#C62828")
    axes[0].set_title("Overall: Status-Corrected Signal Evidence")
    axes[0].set_xticks(xs, labels, rotation=30, ha="right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(xs - width / 2, multi_content_correct, width=width, label="内容对", color="#4C78A8")
    axes[1].bar(xs + width / 2, multi_content_wrong, width=width, label="内容错", color="#F58518")
    axes[1].set_title("Multi-Family Questions Only: Content-Correct vs Content-Wrong")
    axes[1].set_xticks(xs, labels, rotation=30, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    out = PLOTS_DIR / "intrinsic_reward_signal_evidence.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_reward_proxy_plot(summary: dict) -> Path:
    rows = summary["reward_proxy_rows"]
    labels = [row["metric_label"] for row in rows]
    content_correct = [row["content_correct"] for row in rows]
    content_format = [row["content_correct_official_wrong"] for row in rows]
    content_wrong = [row["content_wrong"] for row in rows]
    multi_content_correct = [row["multi_content_correct"] for row in rows]
    multi_content_wrong = [row["multi_content_wrong"] for row in rows]
    xs = np.arange(len(labels))
    width = 0.16

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(xs - 2 * width, content_correct, width=width, label="内容对", color="#2E7D32")
    ax.bar(xs - width, content_format, width=width, label="内容对 / 官方错", color="#F9A825")
    ax.bar(xs, content_wrong, width=width, label="内容错", color="#C62828")
    ax.bar(xs + width, multi_content_correct, width=width, label="多 family 内容对", color="#4C78A8")
    ax.bar(xs + 2 * width, multi_content_wrong, width=width, label="多 family 内容错", color="#F58518")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Reward Proxy: Raw vs Official Gate vs Semantic Gate")
    ax.set_xticks(xs, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    out = PLOTS_DIR / "intrinsic_reward_proxy_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def build_markdown(summary: dict, signal_plot: Path, reward_plot: Path) -> str:
    signal_plot_rel = relpath(signal_plot, OUTPUT_MD)
    reward_plot_rel = relpath(reward_plot, OUTPUT_MD)
    gap_plot_rel = relpath(PLOTS_DIR / "all_questions_family_gap.png", OUTPUT_MD)
    correct_wrong_plot_rel = relpath(PLOTS_DIR / "correct_vs_wrong_metric_means.png", OUTPUT_MD)

    signal_rows = []
    for row in summary["signal_rows"]:
        signal_rows.append(
            [
                row["metric_label"],
                fmt(row["overall_correct"]),
                fmt(row["overall_wrong"]),
                fmt(row["overall_wrong"] - row["overall_correct"]),
                fmt(row["multi_correct"]),
                fmt(row["multi_wrong"]),
                fmt(row["multi_wrong"] - row["multi_correct"]),
            ]
        )

    reward_rows = []
    for row in summary["reward_proxy_rows"]:
        reward_rows.append(
            [
                row["metric_label"],
                fmt(row["overall_correct"], 4),
                fmt(row["overall_wrong"], 4),
                fmt(row["multi_correct"], 4),
                fmt(row["multi_wrong"], 4),
            ]
        )

    question_rows = []
    for row in summary["question_rows"]:
        question_rows.append(
            [
                f"[{row['qid']}](questions/{row['qid']}.md)",
                row["question_idea"],
                str(row["family_count"]),
                str(row["correct_count"]),
                fmt(row["traj_gap"], 4),
                fmt(row["endpoint_gap"], 4),
                fmt(row["mean_path_wrong"] - row["mean_path_correct"], 3) if row["correct_count"] not in (0, 8) else "NA",
                fmt(row["mean_endpoint_wrong"] - row["mean_endpoint_correct"], 3) if row["correct_count"] not in (0, 8) else "NA",
            ]
        )

    top_branching = "；".join(
        f"{row['qid']}({fmt(row['traj_gap'], 4)})" for row in summary["most_branching_questions"]
    )

    lines = []
    lines.append("# Intrinsic Reward 设计报告")
    lines.append("")
    lines.append("- 基础报告：[`00_overview.md`](00_overview.md)")
    lines.append("- 数据来源：[`report_data/`](report_data)")
    lines.append("- 本文目标：基于已经完成的 text family + hidden metric 报告，定义“什么叫探索”，并设计可接入 GRPO 的 intrinsic reward。")
    lines.append("")
    lines.append("## 1. 先给结论")
    lines.append("")
    lines.append("- 这批 12 题里，真正值得奖励的探索，不是“最后答案不一样”，而是“中段 reasoning path 真的分叉”。")
    lines.append("- 离线证据最强的分叉题是：" + top_branching + "。这些题的共同点不是终点多，而是文本动作 family 真的不同。")
    lines.append("- 错误答案整体上往往更 rare、更离群、路径更长，所以 intrinsic reward 不能直接奖励 `rarity / endpointcos / path_sum`。")
    lines.append("- 因此 reward 设计必须满足三点：`trajectory novelty 为主`、`mid-branch novelty 为辅`、`质量门控 + 假新颖性惩罚`。")
    lines.append("")
    lines.append("## 2. 基于现有报告，什么才算“探索了”")
    lines.append("")
    lines.append("### 2.1 语义定义")
    lines.append("")
    lines.append("在这份项目里，探索不是指：")
    lines.append("- 只在最后 boxed answer 不同。")
    lines.append("- 只是在终点 hidden 上离群。")
    lines.append("- 只是在一条主路径上多绕了几步。")
    lines.append("")
    lines.append("探索应该指：")
    lines.append("- 同题同批采样里，某条 rollout 在中段 hidden trajectory 上明显偏离其它 rollout。")
    lines.append("- 这个偏离对应真实文本动作差异，例如换了分组方式、换了设元方式、换了比例推导路线。")
    lines.append("- 这种偏离不是纯随机胡写，而是仍然保持基本解题质量和结构。")
    lines.append("")
    lines.append("### 2.2 为什么主信号必须是 trajectory，而不是 endpoint")
    lines.append("")
    lines.append(f"![跨题 family gap 图]({gap_plot_rel})")
    lines.append("")
    lines.append("- `Q00008 / Q00003 / Q00009 / Q00007` 的 `traj_gap` 明显为正，说明真正的差异主要在过程，而不是只在末尾。")
    lines.append("- 单 family 题如 `Q00004 / Q00006 / Q00011`，几乎没有宏观分叉；对这些题强行给探索奖励，只会鼓励无意义发散。")
    lines.append("- 所以 online intrinsic reward 应该先看 prompt 内有没有分叉潜力，再决定是否启用。")
    lines.append("")
    lines.append("## 3. 证据：为什么不能把“离群”直接当探索")
    lines.append("")
    lines.append(f"![正确/错误原始指标图]({correct_wrong_plot_rel})")
    lines.append("")
    lines.append(f"![探索信号对比图]({signal_plot_rel})")
    lines.append("")
    lines.append(md_table(
        [
            "信号",
            "Overall Correct",
            "Overall Wrong",
            "Wrong-Correct",
            "Multi Correct",
            "Multi Wrong",
            "Wrong-Correct",
        ],
        signal_rows,
    ))
    lines.append("")
    lines.append("从上表能看到三个关键事实：")
    lines.append("- 全体 96 条 answer 上，错误答案的 `family rarity / endpoint aux / path sum / ER` 通常更高。这说明“更离群”不等于“更值得奖励”。")
    lines.append("- 但在多 family 题里，正确答案的 `traj_peer_novelty`、`mid_branch_novelty`、`path_sum` 不一定更低，甚至可能略高。说明真正有价值的是“过程分叉”，而不是简单的收敛保守。")
    lines.append("- `anisotropy` 在错误答案上往往更高，因此模板化塌缩本身不能算探索，应作为轻量惩罚项。")
    lines.append("")
    lines.append("## 4. Prompt 级证据：哪些题适合开探索奖励")
    lines.append("")
    lines.append(md_table(
        [
            "题号",
            "题型",
            "family 数",
            "正确数",
            "traj gap",
            "endpoint gap",
            "path_diff(w-c)",
            "endpoint_diff(w-c)",
        ],
        question_rows,
    ))
    lines.append("")
    lines.append("这里的结论是：")
    lines.append("- `traj_gap` 明显大于 0 的题，才是探索奖励最该发挥作用的题。")
    lines.append("- 单 family 或 `traj_gap≈0` 的题，intrinsic reward 应该弱化，否则只会鼓励模型乱走。")
    lines.append("- 因此 reward 需要一个 `prompt gate`，根据当前 prompt 组内的 trajectory dispersion 自动调节权重。")
    lines.append("")
    lines.append("## 5. 我建议的 intrinsic reward 定义")
    lines.append("")
    lines.append("### 5.1 在线可计算的五个主信号")
    lines.append("")
    lines.append("设同一个 prompt 在 GRPO 中一次采样 `G` 条 rollout，记第 `i` 条为 `a_i`。对每条 rollout 用 last-layer hidden states 构造一个 pooled sequence：")
    lines.append("- 离线分析推荐 `newline` 分段。")
    lines.append("- 在线训练更稳妥的做法是：优先用 blank-line/newline 分段；如果段数太少，则退化为固定 `K=8` 段等长 mean-pool。")
    lines.append("")
    lines.append("记 `H_i = [h_i^1, ..., h_i^M]` 为 pooled hidden sequence。定义：")
    lines.append("")
    lines.append("1. `Trajectory Peer Novelty`")
    lines.append("   `s_traj(i) = mean_{j!=i} mean_m [1 - cos(h_i^m, h_j^m)]`")
    lines.append("   这是主项，表示这条 rollout 的整体过程是否走出了不同路径。")
    lines.append("")
    lines.append("2. `Mid-Branch Novelty`")
    lines.append("   `s_branch(i) = mean_{j!=i} mean_{m in M_mid} [1 - cos(h_i^m, h_j^m)]`")
    lines.append("   其中 `M_mid` 取进度 `0.2~0.8` 的中段。它强调中途分叉，而不是最后一句格式差异。")
    lines.append("")
    lines.append("3. `Path Length`")
    lines.append("   `s_path(i) = sum_{m=2..M} [1 - cos(h_i^m, h_i^{m-1})]`")
    lines.append("   它不是 novelty，而是 rollout 自身的走动强度。只做辅助项。")
    lines.append("")
    lines.append("4. `Endpoint Auxiliary`")
    lines.append("   `s_end(i) = mean_{j!=i} [1 - cos(h_i^M, h_j^M)]`")
    lines.append("   终点只做弱辅助，不能当主奖励。")
    lines.append("")
    lines.append("5. `Anti-Collapse Bonus`")
    lines.append("   不建议在线直接用人工 family。更实用的是近邻计数：")
    lines.append("   `n_close(i) = |{j!=i : D_traj(i,j) < tau_close}|`")
    lines.append("   `s_col(i) = log(G / (1 + n_close(i)))`")
    lines.append("   如果一条 rollout 周围全是相似路径，它的 anti-collapse bonus 就低。")
    lines.append("")
    lines.append("### 5.2 两个必须加的惩罚")
    lines.append("")
    lines.append("1. `Endpoint-only penalty`")
    lines.append("   如果终点很新，但 trajectory 和中段 branch 并不新，说明这更像末尾偏掉：")
    lines.append("   `p_end_only(i) = max(0, z(s_end(i)) - 0.5 * (z(s_traj(i)) + z(s_branch(i))))`")
    lines.append("")
    lines.append("2. `Template / Wander penalty`")
    lines.append("   如果 `anisotropy` 高、`ER` 低，说明轨迹更模板化；如果 `path_sum` 很高但 `s_branch` 不高，说明只是乱走：")
    lines.append("   `p_template(i) = max(0, z(anisotropy_i) - z(ER_i))`")
    lines.append("   `p_wander(i) = max(0, z(s_path(i)) - z(s_branch(i)) - 0.5)`")
    lines.append("")
    lines.append("### 5.3 质量门控和 prompt 门控")
    lines.append("")
    lines.append("1. `quality gate`")
    lines.append("   `g_quality(i) = I(format_valid(i)) * (0.20 + 0.80 * q_task(i))`")
    lines.append("   其中 `q_task(i)` 建议用 `[0,1]` 范围的 task quality，例如 exact match、soft verifier、rule-based checker。")
    lines.append("")
    lines.append("2. `prompt gate`")
    lines.append("   如果一个 prompt 本身几乎没有分叉，就不该强开探索奖励：")
    lines.append("   `g_prompt = sigmoid((Disp_traj(prompt) - tau_prompt) / sigma_prompt)`")
    lines.append("   其中 `Disp_traj(prompt)` 是该 prompt 内 `mean pairwise trajectory distance`。")
    lines.append("")
    lines.append("### 5.4 推荐公式")
    lines.append("")
    lines.append("先对同一 prompt 组内做 robust z-score：")
    lines.append("`z_rob(x) = clip((x - median(x)) / (1.4826 * MAD(x) + eps), -3, 3)`")
    lines.append("")
    lines.append("主公式：")
    lines.append("")
    lines.append("```text")
    lines.append("r_int_raw(i) =")
    lines.append("  0.40 * z_rob(s_traj(i))")
    lines.append("+ 0.25 * z_rob(s_branch(i))")
    lines.append("+ 0.15 * z_rob(s_path(i))")
    lines.append("+ 0.10 * z_rob(s_col(i))")
    lines.append("+ 0.10 * z_rob(s_end(i))")
    lines.append("- 0.15 * p_end_only(i)")
    lines.append("- 0.10 * p_template(i)")
    lines.append("- 0.10 * p_wander(i)")
    lines.append("")
    lines.append("r_int(i) = g_prompt * g_quality(i) * clip(r_int_raw(i), -2, 2)")
    lines.append("```")
    lines.append("")
    lines.append("解释：")
    lines.append("- `trajectory` 占 40%，因为你真正想鼓励的是 reasoning path novelty。")
    lines.append("- `mid-branch` 占 25%，保证分叉发生在中段，而不是只在终点。")
    lines.append("- `path_sum` 只占 15%，因为它容易把乱走误判成探索。")
    lines.append("- `endpoint` 只占 10%，只做弱辅助。")
    lines.append("- 稀有度来自 `s_col`，不用人工 family，训练时完全可以在线计算。")
    lines.append("")
    lines.append("## 6. 离线 proxy 验证：为什么 gate 必须存在")
    lines.append("")
    lines.append(f"![reward proxy 对比图]({reward_plot_rel})")
    lines.append("")
    lines.append(md_table(
        ["Proxy Reward", "Overall Correct", "Overall Wrong", "Multi Correct", "Multi Wrong"],
        reward_rows,
    ))
    lines.append("")
    lines.append("这张表的含义是：")
    lines.append("- `Raw Intrinsic Reward Proxy` 只看探索信号本身。它并不会天然偏向正确答案。")
    lines.append("- `Gated Intrinsic Reward Proxy` 加入 `quality gate + prompt gate` 后，正确答案均值明显高于错误答案。")
    lines.append("- 所以如果你直接把 novelty 当奖励，模型会学会“离群”；只有把 novelty 放在质量门控之后，模型才会学会“有价值的探索”。")
    lines.append("")
    lines.append("## 7. 如何接到 GRPO 里")
    lines.append("")
    lines.append("### 7.1 推荐接法")
    lines.append("")
    lines.append("对每个 prompt：")
    lines.append("1. 采样 `G=8` 或 `G=16` 条 rollout。")
    lines.append("2. 从生成 forward pass 中取 last-layer hidden states。")
    lines.append("3. 构造 pooled sequence，计算 `s_traj / s_branch / s_path / s_end / s_col`。")
    lines.append("4. 计算 `r_int_raw`、`g_quality`、`g_prompt`，得到 `r_int`。")
    lines.append("5. 与任务 reward 合并：`R_total(i) = R_task(i) + lambda_t * r_int(i)`。")
    lines.append("6. 再做 GRPO 组内 advantage：")
    lines.append("   `A_i = (R_total(i) - mean_j R_total(j)) / (std_j R_total(j) + eps)`")
    lines.append("")
    lines.append("### 7.2 `lambda_t` 的训练日程")
    lines.append("")
    lines.append("- 训练前期：`lambda_t = 0.20 ~ 0.30`，帮助模型摆脱单一路径。")
    lines.append("- 中期：`lambda_t = 0.10 ~ 0.20`，保持探索，但不盖过 task reward。")
    lines.append("- 后期：`lambda_t = 0.05 ~ 0.10`，让训练以 correctness / verifier 为主。")
    lines.append("")
    lines.append("更实用的写法是：")
    lines.append("`lambda_t = lambda_max * exp(-k * progress)`")
    lines.append("或者在 validation accuracy 上升后自动衰减。")
    lines.append("")
    lines.append("### 7.3 工程注意事项")
    lines.append("")
    lines.append("- 不要在全局 batch 上算 novelty，只在同一 prompt 的 rollout group 内算。")
    lines.append("- 不要直接用 2D PCA 距离做训练 reward，训练时应使用 hidden-space cosine distance。")
    lines.append("- 如果 newline 分段不稳定，训练时退化到固定 `K=8` 或 `K=12` 段 mean-pool。")
    lines.append("- 对 very short completion 直接把 `r_int=0`，避免短输出因为分段太少而噪声很大。")
    lines.append("- 如果 exact match 很稀疏，就把 `q_task` 换成 `soft verifier` 或 `rule-based checker`。")
    lines.append("")
    lines.append("### 7.4 最小可落地版本")
    lines.append("")
    lines.append("如果你想先做一版简单实验，不必一次上全套。最小版可以先实现：")
    lines.append("")
    lines.append("```text")
    lines.append("s_traj(i)   = mean peer hidden trajectory distance")
    lines.append("s_branch(i) = mean peer mid-stage distance")
    lines.append("s_path(i)   = consecutive cosine distance sum")
    lines.append("s_end(i)    = mean endpoint cosine distance")
    lines.append("")
    lines.append("r_int_min(i) = g_prompt * g_quality(i) * [")
    lines.append("  0.50 * z_rob(s_traj(i))")
    lines.append("+ 0.30 * z_rob(s_branch(i))")
    lines.append("+ 0.20 * z_rob(s_path(i))")
    lines.append("- 0.15 * p_end_only(i)")
    lines.append("]")
    lines.append("```")
    lines.append("")
    lines.append("这个版本已经足够测试：")
    lines.append("- 是否减少同题 rollout collapse")
    lines.append("- 是否增加真正的 process diversity")
    lines.append("- 是否在不明显掉准确率的前提下，让 family 数增加")
    lines.append("")
    lines.append("## 8. 建议的实验与验收指标")
    lines.append("")
    lines.append("建议至少做 4 个 ablation：")
    lines.append("- `Task reward only`")
    lines.append("- `Task + endpoint novelty`")
    lines.append("- `Task + trajectory novelty`")
    lines.append("- `Task + full intrinsic reward (with gates and penalties)`")
    lines.append("")
    lines.append("验收时不要只看 accuracy，还要看：")
    lines.append("- 同题 rollout 的平均 pairwise trajectory distance")
    lines.append("- prompt 内 trajectory cluster / family 数")
    lines.append("- 中段 branch score")
    lines.append("- 错误但高 novelty 的比例是否下降")
    lines.append("- 最终 answer correctness 是否维持或提升")
    lines.append("")
    lines.append("## 9. 最终建议")
    lines.append("")
    lines.append("- 用 `trajectory novelty` 定义探索，用 `mid-branch novelty` 定义真正分叉。")
    lines.append("- 用 `quality gate + prompt gate` 决定什么时候该奖励探索。")
    lines.append("- 用 `endpoint-only / template / wander penalty` 压住假新颖性。")
    lines.append("- 在 GRPO 里把它作为 `task reward` 的辅助项，而不是替代项。")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    question_payloads = load_question_payloads()
    answer_rows = build_answer_rows(question_payloads)
    summary = build_summary(answer_rows, question_payloads)
    signal_plot = save_signal_plot(summary)
    reward_plot = save_reward_proxy_plot(summary)
    OUTPUT_MD.write_text(build_markdown(summary, signal_plot, reward_plot), encoding="utf-8")
    OUTPUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
