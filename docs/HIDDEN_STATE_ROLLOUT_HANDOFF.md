# Hidden-state rollout 与分析交接

## 目标

这个仓库保留的是“用任意兼容的 causal LM 重新 rollout、保存 response hidden states、再复用 500 题分析方法”的最小可复现代码与知识库。HRPO 训练不是这条流程的前置条件。

克隆仓库后，建议先阅读：

1. [action-composition 报告索引](../outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/README.md)
2. [总体结论](../outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/00_overview.md)
3. [指标定义](../outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/01_metric_and_signal_definitions.md)
4. [直观 action-composition 解释](../outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/07_intuitive_exploration_story.md)
5. 报告索引中的 `09` 到 `25` 系列对比实验。

Git 中只保留报告 Markdown 和案例 Markdown。报告里引用的图、PDF、JSON 以及原始 hidden-state 张量体积较大，已明确排除；报告正文中的结论和公式仍可直接作为新实验的分析知识。

## 环境

```bash
conda create -n hrpo python=3.11 -y
conda activate hrpo
python -m pip install -r requirements_infer.txt
```

PyTorch 应按新服务器的 CUDA 版本安装合适的 wheel。`requirements_infer.txt` 中的无版本 `torch` 只是 CPU/默认源兜底，不应覆盖已经正确安装的 CUDA build。

## 数据 schema

`gsm8k_analysis/dataset.py` 同时支持 Hugging Face dataset id、本地 dataset 目录和单个 JSON/JSONL/CSV/Parquet 文件。

MATH 数据至少需要以下字段：

- `problem`：题目文本；
- `answer`：归一化参考答案；
- `solution`：参考解答，可为空但字段应存在；
- 可选字段：`subject`、`level`、`unique_id`。

本地目录可以包含 `train.jsonl`、`test.jsonl`、`train.json` 或 `test.json`。仓库已提交原实验实际使用的固定 500 题清单 `data/math_500_questions.jsonl`；复现实验时优先将 `DATASET_NAME` 指向该文件。

## 先做 smoke test

```bash
conda activate hrpo

MODEL_PATH=/data/models/NEW_MODEL \
DATASET_NAME="$PWD/data/math_500_questions.jsonl" \
NUM_QUESTIONS=2 \
ANSWERS_PER_QUESTION=2 \
MAX_NEW_TOKENS=256 \
RUN_TAG=smoke \
./run_math_500_rollout_save_hidden_states.sh
```

`MODEL_PATH` 也可以是 Hugging Face model id。确认下面的文件都生成后，再启动完整实验：

```text
outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_smoke/
  summary.json
  questions/question_00000/question_record.json
  questions/question_00000/answers/answer_00/answer_record.json
  questions/question_00000/answers/answer_00/response_hidden_states.pt
```

## 完整 500 x 8 rollout

```bash
conda activate hrpo

MODEL_PATH=/data/models/NEW_MODEL \
DATASET_NAME="$PWD/data/math_500_questions.jsonl" \
DATASET_SPLIT=test \
NUM_QUESTIONS=500 \
ANSWERS_PER_QUESTION=8 \
BATCH_SIZE=1 \
MAX_INPUT_LENGTH=2048 \
MAX_NEW_TOKENS=3072 \
TEMPERATURE=1.0 \
TOP_P=0.95 \
HIDDEN_STATE_SAVE_DTYPE=float16 \
MEAN_POOL_SIZE=16 \
STRIDE_K=10 \
QUESTION_SAMPLE_SEED=20260406 \
RUN_TAG=new_model_500q_8a \
./run_math_500_rollout_save_hidden_states.sh
```

这个入口调用 `run_gsm8k_analysis.py --save_only`。关键实现位于：

- `gsm8k_analysis/modeling.py`：加载模型、tokenizer 与 generation config；
- `gsm8k_analysis/runner.py`：生成回答并保存 prompt/response hidden states；
- `gsm8k_analysis/dataset.py`：加载与适配数据；
- `gsm8k_analysis/prompting.py`：prompt、答案抽取与归一化。

中断后应使用同一模型、数据、采样 seed 和输出目录恢复：

```bash
MODEL_PATH=/data/models/NEW_MODEL \
DATASET_NAME="$PWD/data/math_500_questions.jsonl" \
OUTPUT_DIR="$PWD/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_new_model_500q_8a" \
./resume_math_500_rollout_save_hidden_states.sh
```

## 通用 hidden-state 分析

```bash
RUN_DIR="$PWD/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_new_model_500q_8a"

./run_math_500_hidden_exploration_analysis.sh \
  "$RUN_DIR" \
  --selected-question-count 24 \
  --question-pages-mode selected
```

主程序是 `analysis_scripts/analyze_rollout_hidden_exploration.py`。它直接接受任意 `--run-dir`，输出 `answer_features.csv`、`prefix_features.csv`、`pair_features.csv`、`question_features.csv`、图和 Markdown 报告。

如需固定成后续 action-composition 脚本历史上使用的目录结构：

```bash
python analysis_scripts/prepare_500q_analysis_bundle.py \
  --run-dir "$RUN_DIR" \
  --bundle-dir "$RUN_DIR/first_round_exploration_bundle_20260407" \
  --selected-question-count 36
```

## 可选的语义标签

`09` 到 `25` 系列报告使用每题 rollout 的 `method_family` / `style_label`。生成 500 题标签：

```bash
export OPENAI_API_KEY=YOUR_KEY

python analysis_scripts/label_rollout_answers_with_llm.py \
  --run-dir "$RUN_DIR" \
  --output-file "$RUN_DIR/first_round_exploration_bundle_20260407/report_data/llm_labels_500q.json" \
  --model YOUR_LABEL_MODEL
```

API key 只能放在环境变量或新服务器的 secret manager 中，不要写进仓库。

## 复用 action-composition 报告脚本

`analysis_scripts/generate_intuitive_action_report.py` 以及 `generate_semantic_*`、`generate_*_pair_report_*` 是原 500 x 8 报告的生成代码。它们现在从以下环境变量读取新实验位置：

```bash
export HRPO_RUN_DIR="$RUN_DIR"
export HRPO_REPORT_DIR="$RUN_DIR/hidden_state_action_composition_report_new_model"
```

建议按报告编号依次运行：先生成通用 bundle 和 LLM labels，再运行 intuitive report，最后运行 `09` 到 `25` 对应的 semantic/path/route 脚本。部分报告包含人工选择的代表题号和历史日期命名；换模型后必须重新检查这些题号，而不能把旧案例结论原样复制到新模型。

仓库提供了按依赖顺序调用这些脚本的入口：

```bash
./run_action_composition_reports.sh "$RUN_DIR" "$HRPO_REPORT_DIR"
```

这个入口要求 `first_round_exploration_bundle_20260407/report_data/llm_labels_500q.json` 已存在。它会先生成 `00` 到 `06` 的基础报告，再生成 intuitive、semantic、path 和 route 报告。代表题仍需在新模型结果上人工复核。

## 不应 push 的内容

- `outputs/**/questions/` 下逐题回答、prompt 与 `*.pt`；
- `summary.json` 等完整 rollout 聚合文件；
- 模型权重、checkpoint、MLP/Transformer 训练输出；
- plots、PDF、SVG、ZIP 和可再生成的 build 目录；
- `auth.json`、`auth.txt`、`.env*`、API key。

这些文件应通过对象存储、共享盘或实验追踪系统单独传输；Git 只承载代码、依赖、方法文档和小型报告知识。
