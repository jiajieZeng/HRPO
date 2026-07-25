# Rollout Hidden Exploration Analysis

这个脚本面向 `run_math_500_rollout_save_hidden_states.sh` 产生的输出目录。

## 入口

- Python 主脚本：
  [`analysis_scripts/analyze_rollout_hidden_exploration.py`](analyze_rollout_hidden_exploration.py)
- Shell wrapper：
  [`run_math_500_hidden_exploration_analysis.sh`](../run_math_500_hidden_exploration_analysis.sh)

## 最常用调用方式

```bash
./run_math_500_hidden_exploration_analysis.sh \
  outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_<RUN_TAG>
```

如果只想先 smoke test 前几题：

```bash
python analysis_scripts/analyze_rollout_hidden_exploration.py \
  --run-dir outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_<RUN_TAG> \
  --max-questions 20 \
  --selected-question-count 8
```

## 主要输出

分析目录默认会创建在：

```text
<run_dir>/hidden_exploration_analysis_<timestamp>/
```

其中最重要的是：

- `00_overview.md`
- `01_metric_definitions.md`
- `02_reward_and_classifier_notes.md`
- `report_data/answer_features.csv`
- `report_data/prefix_features.csv`
- `report_data/pair_features.csv`
- `report_data/question_features.csv`

## 这些文件分别给谁用

- `answer_features.csv`
  适合看最终正确/错误、style、novelty 的总体规律。
- `prefix_features.csv`
  适合训练前缀 classifier，或者看 progress 上哪些结构指标先发生分化。
- `pair_features.csv`
  适合做 GRPO 组内的 trajectory novelty / collapse 分析。

## 可调参数

- `--structure-max-points`
  长序列算 ER / Entropy / ID / Anisotropy 时，最多保留多少 raw hidden states。
- `--equal-pool-segments`
  等长 mean pool 的目标段数。
- `--question-pages-mode`
  `selected / all / none`
- `--selected-question-count`
  只生成部分 question page 时，生成多少页。
