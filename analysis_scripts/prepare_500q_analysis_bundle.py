from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYZE_SCRIPT = REPO_ROOT / "analysis_scripts" / "analyze_rollout_hidden_exploration.py"
LLM_LABEL_SCRIPT = REPO_ROOT / "analysis_scripts" / "label_rollout_answers_with_llm.py"
WRAPPER_SCRIPT = REPO_ROOT / "run_math_500_hidden_exploration_analysis.sh"
README_SCRIPT = REPO_ROOT / "analysis_scripts" / "README_rollout_hidden_exploration.md"
REFERENCE_FILES = [
    REPO_ROOT / "a.md",
    REPO_ROOT / "lto.txt",
]
LEGACY_REFERENCE_SCRIPTS = [
    REPO_ROOT / "analysis_scripts" / "generate_raw_token_prefix_detailed_report.py",
    REPO_ROOT / "analysis_scripts" / "generate_avg_cosdistsum_dual_report.py",
    REPO_ROOT / "analysis_scripts" / "generate_pairwise_metric_deep_report.py",
    REPO_ROOT / "analysis_scripts" / "generate_explained_style_internal_report.py",
    REPO_ROOT / "analysis_scripts" / "generate_correct_only_exploration_report.py",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and run the 500-question exploration analysis bundle.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Defaults to <run-dir>/first_round_exploration_bundle_<date>",
    )
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--selected-question-count", type=int, default=36)
    parser.add_argument("--question-pages-mode", choices=["selected", "all", "none"], default="selected")
    parser.add_argument("--structure-max-points", type=int, default=128)
    parser.add_argument("--equal-pool-segments", type=int, default=20)
    parser.add_argument("--skip-analysis", action="store_true")
    return parser.parse_args()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_bundle_docs(bundle_dir: Path, run_dir: Path) -> None:
    script_dir = bundle_dir / "scripts"
    reference_dir = bundle_dir / "references"
    docs = {
        bundle_dir / "03_first_round_analysis_plan.md": f"""# 第一轮分析方案

## 1. 目标

这轮不是直接定 reward，而是先在 `500 x 8` 的 rollout 上把“哪些量像探索、哪些量只是长度代理、哪些量更适合作为 classifier 特征”分清楚。

目标分三层：

1. **正确 vs 错误**
   看哪些 hidden-state 指标能稳定区分有效轨迹和无效轨迹。
2. **同题组内探索**
   看同一道题的 8 条 rollout 里，哪些轨迹只是重复写法，哪些真的走出不同轨迹。
3. **可用于 GRPO 的 reward 候选**
   重点筛选 prompt 内相对量，而不是全局绝对量。

## 2. 第一轮必看指标

- 结构指标：`ER / Entropy / Anisotropy / ID`
- 路径指标：`CosDistSum / AvgCosDistSum`
- progress 指标：`Raw Prefix Progress`
- 终点指标：`Raw EndpointDist / Equal EndpointDist / Newline EndpointDist`
- 组内探索指标：`NN Traj Novelty / NN LateTraj Novelty / NN Endpoint Novelty / Far Traj Novelty`
- 多簇分离指标：`TrajRatio / LateRatio / EndpointRatio`

## 3. 为什么保留三种 split

1. `raw`
   直接看原始 hidden states，保留最大信息量。
2. `equal`
   排除只因 token 数多造成的表观差异。
3. `newline`
   更接近文本步骤，把“写得更细”和“每一步真的更复杂”区分开。

## 4. 第一轮先不强做什么

- 先不把 `ER / Entropy / ID / Anisotropy` 直接堆成 reward。
- 先不把 `Endpoint` 当主探索奖励。
- 先不把大模型打出来的 family label 当金标准。

它们第一轮主要作用是：解释、诊断、筛选。

## 5. 第一轮之后要回答的问题

1. 哪些指标和 token 长度高度绑定，应该排除出主 reward。
2. 哪些指标在正确 rollout 组内，能稳定反映“非重复轨迹”。
3. 哪些指标更像“有效性”，应该交给 prefix classifier。
4. 哪些题在正确 rollout 内自动分成多簇，并且 `TrajRatio / LateRatio` 确实抬高。

## 6. 目录说明

- 当前 run 目录：`{run_dir}`
- 当前 bundle 目录：`{bundle_dir}`
- 主分析入口：`00_overview.md`
- 指标定义：`01_metric_definitions.md`
- classifier / reward 说明：`02_reward_and_classifier_notes.md`
""",
        bundle_dir / "04_script_inventory.md": f"""# 脚本清单

## 1. 主脚本

- [`scripts/analyze_rollout_hidden_exploration.py`](scripts/analyze_rollout_hidden_exploration.py)
  500 题第一轮通用分析脚本。负责读 hidden states、导出 CSV、画全局图、写 overview。

- [`scripts/run_math_500_hidden_exploration_analysis.sh`](scripts/run_math_500_hidden_exploration_analysis.sh)
  调主脚本的 shell wrapper。

## 2. 可选的大模型标签脚本

- [`scripts/label_rollout_answers_with_llm.py`](scripts/label_rollout_answers_with_llm.py)
  可选。用 API 给每题 8 条 rollout 打 `method_family / style_label` 标签。第一轮不强依赖它，但已经先写好。

## 3. 参考脚本

这些脚本来自前面 12 题分析，是当前 500 题版方法论的来源：

{chr(10).join([f"- [`scripts/legacy/{path.name}`](scripts/legacy/{path.name})" for path in LEGACY_REFERENCE_SCRIPTS])}

## 4. 参考文档

{chr(10).join([f"- [`references/{path.name}`](references/{path.name})" for path in REFERENCE_FILES])}

## 5. 推荐运行顺序

1. 先跑主脚本，拿到全局图和导出表。
2. 看 `00_overview.md` 和 `report_data/*.csv`。
3. 如果需要更细的“方法 family 标签”，再跑 LLM 标签脚本。
4. 第二轮再决定是否把 classifier 和 novelty 结合成 reward。
""",
        bundle_dir / "05_optional_llm_labeling_plan.md": """# 可选的大模型标签方案

## 1. 这个脚本解决什么问题

当前主分析脚本能自动做：

- 正确 / 错误分桶
- concise / detailed / standard 自动切分
- 正确 rollout 的轨迹聚类 `Group A / B / C`

但它**不会**直接给出文本语义上的“解法 family 名称”。  
如果你后面想做：

- “列因子法 vs 因式分解法”
- “代入检验法 vs 枚举法”
- “同方法但更详细 / 更简洁”

那就可以再用 LLM 标签脚本给 500 题补一层语义标签。

## 2. 现阶段为什么把它放成可选

第一轮最重要的是先搞清楚 hidden-state 指标本身的普遍规律。  
如果一开始就把 family 完全依赖 LLM，会把误差混到主结论里。

所以推荐顺序是：

1. 先看 hidden-state 的自动规律。
2. 再用 LLM 标签补“可解释名字”。
3. 最后再检查这些语义标签和 hidden cluster 是否一致。

## 3. 脚本输出

`label_rollout_answers_with_llm.py` 会输出一个 JSON 文件，每道题包含：

- `method_family`
- `method_summary_zh`
- `style_label`
- `detail_score`
- `same_as_answer`
- `notes_zh`

## 4. 未来怎么用

这层标签未来可以拿来做三件事：

1. 验证自动轨迹聚类 `Group A / B / C` 是否真的对应不同解法。
2. 统计某些 exploration 指标在“不同解法”和“同解法只更详细”之间的差异。
3. 给论文 / PPT 提供更容易解释的 family 名称。
""",
        bundle_dir / "README.md": f"""# 500Q First-Round Exploration Bundle

这是针对 `math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031` 的第一轮分析 bundle。

## 入口

- 总览：[`00_overview.md`](00_overview.md)
- 指标定义：[`01_metric_definitions.md`](01_metric_definitions.md)
- classifier / reward 说明：[`02_reward_and_classifier_notes.md`](02_reward_and_classifier_notes.md)
- 第一轮方案：[`03_first_round_analysis_plan.md`](03_first_round_analysis_plan.md)
- 脚本清单：[`04_script_inventory.md`](04_script_inventory.md)
- 可选 LLM 标签方案：[`05_optional_llm_labeling_plan.md`](05_optional_llm_labeling_plan.md)

## 子目录

- `plots/`：第一轮全局图和选题图
- `questions/`：选题 Markdown 页
- `report_data/`：CSV / JSON 导出
- `scripts/`：本轮分析脚本和前面 12 题分析的参考脚本
- `references/`：`a.md`、`lto.txt` 等参考材料
""",
    }
    for path, text in docs.items():
        write_text(path, text)

    copy_file(ANALYZE_SCRIPT, script_dir / ANALYZE_SCRIPT.name)
    copy_file(LLM_LABEL_SCRIPT, script_dir / LLM_LABEL_SCRIPT.name)
    copy_file(WRAPPER_SCRIPT, script_dir / WRAPPER_SCRIPT.name)
    copy_file(README_SCRIPT, script_dir / README_SCRIPT.name)
    for path in LEGACY_REFERENCE_SCRIPTS:
        copy_file(path, script_dir / "legacy" / path.name)
    for path in REFERENCE_FILES:
        copy_file(path, reference_dir / path.name)


def run_analysis(bundle_dir: Path, args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        str(ANALYZE_SCRIPT),
        "--run-dir",
        str(args.run_dir.resolve()),
        "--output-dir",
        str(bundle_dir.resolve()),
        "--selected-question-count",
        str(int(args.selected_question_count)),
        "--question-pages-mode",
        str(args.question_pages_mode),
        "--structure-max-points",
        str(int(args.structure_max_points)),
        "--equal-pool-segments",
        str(int(args.equal_pool_segments)),
    ]
    if args.max_questions is not None:
        command.extend(["--max-questions", str(int(args.max_questions))])
    subprocess.run(command, check=True, cwd=str(REPO_ROOT))


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    bundle_dir = args.bundle_dir.resolve() if args.bundle_dir else run_dir / f"first_round_exploration_bundle_{datetime.utcnow().strftime('%Y%m%d')}"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    build_bundle_docs(bundle_dir, run_dir)

    if not args.skip_analysis:
        run_analysis(bundle_dir, args)
    write_text(
        bundle_dir / "bundle_meta.json",
        json.dumps(
            {
                "run_dir": str(run_dir),
                "bundle_dir": str(bundle_dir),
                "analysis_script": str(ANALYZE_SCRIPT),
                "generated_at_utc": datetime.utcnow().isoformat(),
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    print(json.dumps({"bundle_dir": str(bundle_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
