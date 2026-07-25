# GSM8K / MATH Transformers 多答案轨迹推理

## 目标

这套流程不再推理完整 GSM8K，而是：

1. 从指定 split 随机抽取少量问题。
2. 每个问题生成 8 条答案轨迹。
3. 保存每条答案的完整 hidden state，以及 raw token 到 hidden state 的映射。
4. 额外保存每条答案的纯文本文件，方便从轨迹回查文本。
5. 对每条答案的 response 轨迹单独做 PCA 降维。
6. 分别导出 local PCA、shared PCA、固定长度 mean pool、按换行分段 mean pool、stride 采样等多种二维轨迹。
7. 所有轨迹结果按 `mean_pool_before / mean_pool_after / shared_pca / stride_after` 分文件夹保存。
8. 支持 `gsm8k` 和 `math` 两类数据集。
9. 再由独立绘图脚本读取保存结果，为每个问题生成全部变体的轨迹图。

说明：

- `full/prompt/response` hidden state 都会保存。
- 降维和绘图使用的是 `response hidden state` 轨迹。
- 同一个问题的 8 条答案轨迹会画在同一张图里。

## Todo

当前实现按照下面的 todo 落地：

1. 随机抽样少量问题，而不是遍历整个 GSM8K。
2. 每个问题固定生成 8 条答案。
3. 每条答案保存 `full_hidden_states.pt / prompt_hidden_states.pt / response_hidden_states.pt`。
4. 保存 `raw_state_mapping.json`，建立 token 与 hidden state 的显式映射。
5. 为每条答案额外保存 `prompt.txt / raw_response.txt / trimmed_response.txt`。
6. 每条答案保存 local PCA 相关轨迹：
   - `5.1` 先分段 mean pool，再 PCA
   - `5.2` 先 PCA，再分段 mean pool
   - `5.3` 先 PCA，再每隔 `k` 个点取一个点连线
7. 再补一套按换行 `\n` 分段的 local `before / after` 变体。
8. 对同一个问题的 8 条答案额外保存 shared PCA 相关轨迹，包括 raw、fixed-size `before / after`、newline `before / after`。
9. 所有轨迹 json 分目录保存，不再平铺在同一层。
10. 同时支持 `gsm8k` 和 `math` 的 prompt 与答案归一化。
11. 新增独立绘图脚本，对每个问题输出所有变体。
12. 图里标记起点、终点、方向，并用图例标明 `correct / wrong`。

## 修改后的 Prompt 与答案抽取

### Prompt

现在不再复用旧的 `SYSTEM_PROMPT`，而是使用一个更简单的 user prompt：

```text
{question}

Let's solve this problem step by step and put the answer in \boxed{}.
```

### 答案抽取

- `gsm8k`
  模型答案优先抽 `\boxed{}`，否则回退到数值提取；参考答案从原始 `####` 字段抽取。
- `math`
  模型答案优先抽 `\boxed{}`，否则回退到最后一个 LaTeX / 数值答案；参考答案直接读取数据集 `answer` 字段并做 LaTeX 归一化。

## 新的数据流

运行 `run_gsm8k_analysis.py` 时，流程如下：

1. 加载模型和 tokenizer。
2. 加载 `gsm8k` 或 `math` 数据集。
3. 根据 `--dataset_type` 自动选择字段和答案归一化逻辑。
4. 用 `--question_sample_seed` 随机抽取 `--num_questions` 个问题。
5. 每个问题复制 prompt 8 次。
6. 对这 8 个 prompt 做采样生成，得到 8 条答案。
7. 对每条 `prompt + response` 再做一次显式 forward，取 final-layer hidden state。
8. 保存 raw hidden state tensor、raw token 映射，以及文本文件。
9. 对每条 response 轨迹分别保存 local fixed-size、local newline、shared fixed-size、shared newline、stride 等多类二维版本。
10. 写出 `summary.json`、`question_record.json`、`answer_record.json` 和 `answer_text_index.json`。

注意：

- 运行脚本本身不画轨迹图。
- 轨迹图由 `plot_gsm8k_question_trajectories.py` 单独启动。

## 轨迹变体

### Local 固定长度分段

文件名：

- `trajectory_projections/mean_pool_before/mean_pool_before_pca.json`
- `trajectory_projections/mean_pool_after/pca_before_mean_pool.json`

逻辑：

1. 对 raw response hidden state 按固定段长分段。
2. `mean_pool_before_pca` 先对每段做 mean pool，再做单条轨迹 PCA。
3. `pca_before_mean_pool` 先做单条轨迹 PCA，再在 2D 坐标上按同样分段做 mean pool。
4. 保存二维坐标以及 `point_mapping`。

### Local 按换行分段

文件名：

- `trajectory_projections/mean_pool_before/newline_mean_pool_before_pca.json`
- `trajectory_projections/mean_pool_after/pca_before_newline_mean_pool.json`

逻辑：

1. 遇到包含换行 `\n` 的 token piece 就切一段。
2. 每一段内部做 mean pool。
3. `newline_mean_pool_before_pca` 在高维空间先 pool 再 local PCA。
4. `pca_before_newline_mean_pool` 先 local PCA，再在 2D 上按换行分段 pool。

### Local stride 采样

文件名：

- `trajectory_projections/stride_after/stride_k_after_pca.json`

逻辑：

1. 先对 raw response hidden state 做单条轨迹 PCA。
2. 在 PCA 2D 平面中保留每隔 `k` 个点的采样点。
3. 总是保留最后一个点。
4. 保存 `selected_raw_indices`、`selected_full_indices` 和二维坐标。

### Shared PCA 变体

文件名：

- `trajectory_projections/shared_pca/question_shared_pca.json`
- `trajectory_projections/mean_pool_before/question_shared_mean_pool_before_pca.json`
- `trajectory_projections/mean_pool_after/question_shared_pca_before_mean_pool.json`
- `trajectory_projections/mean_pool_before/question_shared_newline_mean_pool_before_pca.json`
- `trajectory_projections/mean_pool_after/question_shared_pca_before_newline_mean_pool.json`

逻辑：

1. `question_shared_pca`：把同一题 8 条答案的 `response_hidden_states.pt` 拼接后做一次 shared PCA，再切回各自轨迹。
2. `question_shared_mean_pool_before_pca`：每条答案先按固定长度 pool，再把 pooled hidden states 拼起来做 shared PCA。
3. `question_shared_pca_before_mean_pool`：先做 shared PCA，再按固定长度在 2D 上 pool。
4. `question_shared_newline_mean_pool_before_pca`：每条答案先按换行分段 pool，再做 shared PCA。
5. `question_shared_pca_before_newline_mean_pool`：先做 shared PCA，再按换行分段在 2D 上 pool。

## 新增/修改文件

- `run_gsm8k_analysis.py`
  主推理入口，负责随机抽题、8 答案生成、hidden state 保存。
- `plot_gsm8k_question_trajectories.py`
  独立绘图脚本，只读取已保存结果，不加载模型。
- `gsm8k_analysis/config.py`
  新增问题采样、每题答案数、mean pool、stride 配置。
- `gsm8k_analysis/prompting.py`
  改成简单 prompt，并改成 `\boxed{}` 抽取答案。
- `gsm8k_analysis/analysis.py`
  保存 raw hidden state、token 映射，以及 local/shared 的全部轨迹 json。
- `gsm8k_analysis/runner.py`
  改成按问题组织输出目录和结果结构。
- `gsm8k_analysis/visualization.py`
  新增同题 8 条答案共图的绘图函数。

## 运行命令

### 第一步：运行推理与保存轨迹

#### GSM8K + Qwen2.5-3B-Instruct

```bash
cd /root/autodl-tmp/HRPO && python run_gsm8k_analysis.py \
  --model_name_or_path /root/autodl-tmp/models/Qwen2.5-3B-Instruct \
  --dataset_type gsm8k \
  --dataset_name /root/autodl-tmp/datasets/gsm8k \
  --dataset_split test \
  --output_dir /root/autodl-tmp/HRPO/outputs/gsm8k_multi_answer_traj \
  --num_questions 8 \
  --answers_per_question 8 \
  --question_sample_seed 42 \
  --batch_size 1 \
  --max_input_length 1024 \
  --max_new_tokens 256 \
  --do_sample \
  --temperature 1.0 \
  --top_p 0.95 \
  --mean_pool_size 16 \
  --stride_k 10 \
  --trust_remote_code \
  --torch_dtype bfloat16 \
  --device_map auto
```

#### MATH + Qwen2.5-7B-Instruct

```bash
cd /root/autodl-tmp/HRPO && python run_gsm8k_analysis.py \
  --model_name_or_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  --dataset_type math \
  --dataset_name nlile/hendrycks-MATH-benchmark \
  --dataset_split test \
  --output_dir /root/autodl-tmp/HRPO/outputs/math_qwen25_7b_multi_answer_traj \
  --num_questions 8 \
  --answers_per_question 8 \
  --question_sample_seed 42 \
  --batch_size 1 \
  --max_input_length 1024 \
  --max_new_tokens 256 \
  --do_sample \
  --temperature 1.0 \
  --top_p 0.95 \
  --mean_pool_size 16 \
  --stride_k 10 \
  --trust_remote_code \
  --torch_dtype bfloat16 \
  --device_map auto
```

说明：

- `--num_questions` 控制随机抽多少题。
- `--answers_per_question` 默认就应该设为 8。
- `--mean_pool_size` 对应 5.1 和 5.2 的分段长度。
- `--stride_k` 对应 5.3 的取点间隔。
- `--dataset_type` 可选 `gsm8k`、`math` 或 `auto`。
- `math` 数据集已验证可直接使用 `nlile/hendrycks-MATH-benchmark`。

### 第二步：单独绘图

```bash
cd /root/autodl-tmp/HRPO && python plot_gsm8k_question_trajectories.py \
  --analysis_dir /root/autodl-tmp/HRPO/outputs/gsm8k_multi_answer_traj \
  --output_dir /root/autodl-tmp/HRPO/outputs/gsm8k_multi_answer_traj/trajectory_plots \
  --arrow_step 1 \
  --trajectory_counts 1 2 4 8 \
  --coordinate_smooth_window 5 \
  --coordinate_smooth_rounds 2
```

执行后会产生：

- 每个问题在每种轨迹变体下各输出 `1/2/4/8` 条轨迹版本
- 轨迹变体一共 10 类
- 总图数 = `num_questions * 10 * 4`
- 每张图里最多有 8 条线，每条线对应一个答案轨迹

## 输出目录结构

```text
output_dir/
  summary.json
  questions/
    question_00000/
      question_record.json
      trajectory_projections/
        shared_pca/
          question_shared_pca.json
        mean_pool_before/
          question_shared_mean_pool_before_pca.json
          question_shared_newline_mean_pool_before_pca.json
        mean_pool_after/
          question_shared_pca_before_mean_pool.json
          question_shared_pca_before_newline_mean_pool.json
      answers/
        answer_00/
          answer_record.json
          full_hidden_states.pt
          prompt.txt
          prompt_hidden_states.pt
          response_hidden_states.pt
          raw_response.txt
          raw_state_mapping.json
          trimmed_response.txt
          trajectory_projections/
            mean_pool_before/
              mean_pool_before_pca.json
              newline_mean_pool_before_pca.json
            mean_pool_after/
              pca_before_mean_pool.json
              pca_before_newline_mean_pool.json
            stride_after/
              stride_k_after_pca.json
        answer_01/
          ...
    question_00001/
      ...
  trajectory_plots/
    plot_manifest.json
    question_00000_mean_pool_before_pca_traj_01.png
    question_00000_mean_pool_before_pca_traj_02.png
    question_00000_mean_pool_before_pca_traj_04.png
    question_00000_mean_pool_before_pca_traj_08.png
    ...
```

## 关键字段说明

### `summary.json`

- `summary.sampled_question_count`
- `summary.answers_per_question`
- `summary.sampled_dataset_indices`
- `summary.answer_accuracy`
- `summary.questions_with_any_correct`
- `summary.trajectory_variants`
- `summary.trajectory_processing`
- `questions`

### `question_record.json`

- `question_index`
- `dataset_index`
- `question`
- `prompt_text`
- `reference_answer`
- `correct_answer_count`
- `has_any_correct_answer`
- `question_artifacts`
- `answers`

### `answer_record.json`

- `answer_index`
- `raw_response_text`
- `trimmed_response_text`
- `predicted_answer`
- `reference_answer`
- `correct`
- `prompt_token_ids`
- `response_token_ids`
- `response_token_text_pieces`
- `full_sequence_token_ids`
- `text_artifacts`
- `token_metrics`
- `hidden_state_artifacts`

### `answer_text_index.json`

这个文件按问题汇总：

- `answer_index`
- `correct`
- `predicted_answer`
- `reference_answer`
- `raw_response_text_file`
- `trimmed_response_text_file`

### `raw_state_mapping.json`

这里保存 raw full sequence 的点位映射：

- `full_index`
- `segment`
- `segment_index`
- `token_id`
- `token_text`

这保证可以从 `full_hidden_states.pt` 反查到具体 token。

### 单答案轨迹 json

单答案轨迹文件都会包含：

- `variant`
- `coordinates`
- `explained_variance_ratio`

其中还会额外包含：

- `mean_pool_before_pca.json`
  有 `segment_size` 和 `point_mapping`
- `newline_mean_pool_before_pca.json`
  有 `segment_mode=newline` 和 `point_mapping`
- `pca_before_mean_pool.json`
  有 `raw_coordinates` 和 `point_mapping`
- `pca_before_newline_mean_pool.json`
  有 `raw_coordinates`、`segment_mode=newline` 和 `point_mapping`
- `stride_k_after_pca.json`
  有 `raw_coordinates`、`selected_raw_indices`、`selected_full_indices`

### `question_shared_pca.json`

这个文件包含：

- `variant`
- `explained_variance_ratio`
- `answers`

其中 `answers[i]` 包含：

- `answer_index`
- `correct`
- `response_point_count`
- `coordinates`
- `point_mapping`

其他 4 个 shared 变体也沿用相同的 `answers` 结构，只是会额外带上：

- `segment_size`
- `segment_mode`
- `raw_coordinates`

## 绘图规则

`plot_gsm8k_question_trajectories.py` 会对每个问题分别画 10 类图：

- 一张对应 `mean_pool_before_pca`
- 一张对应 `pca_before_mean_pool`
- 一张对应 `newline_mean_pool_before_pca`
- 一张对应 `pca_before_newline_mean_pool`
- 一张对应 `stride_k_after_pca`
- 一张对应 `question_shared_pca`
- 一张对应 `question_shared_mean_pool_before_pca`
- 一张对应 `question_shared_pca_before_mean_pool`
- 一张对应 `question_shared_newline_mean_pool_before_pca`
- 一张对应 `question_shared_pca_before_newline_mean_pool`

每张图中：

- 8 条线使用不同颜色
- `correct` 轨迹用实线
- `wrong` 轨迹用虚线
- 起点用圆点
- 终点用 `X`
- 方向通过箭头表示
- 绘图阶段会对 2D 坐标额外做 rolling mean 平滑，默认窗口 `5`、轮数 `2`

## 代码 Review 清单

写完后应重点检查：

1. `question_index / dataset_index / answer_index` 是否始终一致。
2. `raw_state_mapping.json` 里的 `full_index` 是否和 `full_hidden_states.pt` 对齐。
3. local/shared 各种轨迹 json 的 `point_mapping` 或 `selected_*_indices` 是否能回溯到 raw token。
4. `\boxed{}` 抽取失败时是否正确回退到数值提取。
5. 按换行分段时 `response_token_text_pieces` 和 token 索引是否一致。
6. 绘图脚本是否严格只读取保存结果，不重新做推理。

## 本次实现的限制

- 当前只保存 final-layer hidden state。
- 所有 local/shared 轨迹都基于 `response hidden state` 做降维和绘图。
- 按换行分段依赖 `response_token_text_pieces` 中是否包含 `\n`。
- `math` 数据集默认会优先读取 Hugging Face Hub；首次运行可能会有数据集下载耗时。
