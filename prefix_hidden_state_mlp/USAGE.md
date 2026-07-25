# 使用文档

## 1. 适用数据

当前脚本默认面向这个 run 目录：

- [`math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031`](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031)

默认标签来自：

- [`derived_answer_metrics.csv`](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/report_data/derived_answer_metrics.csv)

其中使用的字段是：

- `question_id`
- `answer_index`
- `correct`

真正的 hidden-state 文件路径不是从 CSV 里直接拿，而是通过：

- `questions/<question_id>/question_record.json`

去定位对应 answer 的：

- `response_hidden_states.pt`

## 2. 环境要求

脚本依赖：

- Python
- PyTorch
- matplotlib
- tqdm

如果环境里没有 `tqdm`，训练仍然能跑，只是不会显示 progress bar。

## 3. 训练

下面分成两条训练线：

- `MLP`：prefix mean pool 后做分类
- `Segment-MLP`：只看当前段 `[p,p+0.05]` 的 mean pool 做分类（非累计）
- `Transformer`：prefix 序列直接输入两层 Transformer，再做序列级分类

### 3.1 最简单的训练命令

在仓库根目录执行：

```bash
python prefix_hidden_state_mlp/train.py
```

默认行为：

- `run_dir` 使用固定的 500 题 hidden-state 目录
- `segments=20`
- hidden dims = `1024 256`
- `dropout=0.1`
- optimizer = `AdamW`
- `batch_size=256`
- `epochs=10`
- `lr=1e-3`
- `weight_decay=1e-2`
- 按题级切分 train/val/test
- train / val / test dataloader 默认显示 progress bar
- 输出目录默认是：
  `prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/`

### 3.2 关闭 progress bar

如果你不想看进度条：

```bash
python prefix_hidden_state_mlp/train.py --no-progress-bar
```

### 3.3 自定义训练参数

示例：

```bash
python prefix_hidden_state_mlp/train.py \
  --run-dir outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --answer-metrics-path outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/report_data/derived_answer_metrics.csv \
  --output-dir prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031_exp1 \
  --segments 20 \
  --hidden-dims 1024 256 \
  --dropout 0.1 \
  --batch-size 256 \
  --epochs 20 \
  --lr 1e-3 \
  --weight-decay 1e-2 \
  --train-fraction 0.8 \
  --val-fraction 0.1 \
  --seed 42 \
  --device cuda
```

### 3.4 可直接运行的全量命令

MLP 全量训练：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/train.py \
  --device cuda
```

MLP 评估 `val`：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/evaluate.py \
  --experiment-dir /root/autodl-tmp/HRPO/prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split val \
  --device cuda
```

### 3.5 训练过程会打印什么

每个 epoch 会打印：

```text
epoch=1 train_loss=... train_acc=... val_loss=... val_acc=...
```

除此之外，如果环境里有 `tqdm`，还会看到：

- train epoch progress bar
- val epoch progress bar
- test evaluation progress bar

progress bar 上会显示当前运行中的：

- `loss`
- `acc`

这里的 `acc` 是当前 batch 的准确率，末尾打印那一行是整个 epoch 的 overall 指标。

如果你要持久化 step 级曲线，用：

```bash
--step-log-every 1
```

这表示每个 optimizer step 记录一次；如果想降日志量，可以设成 `2/5/10`。

另外，每个 epoch 的 `val` 结束后还会额外打印：

- `val_prefix_acc`

它会把 `0.05, 0.10, ..., 1.00` 各个 prefix 长度上的准确率全部列出来。

### 3.6 只做小规模 smoke run

如果你只是想快速验证代码链路，不想直接跑完整的 500 题，可以加：

```bash
--max-questions 20
```

这个参数会先随机取固定数量的问题，再在这个子集上做 train / val / test 切分。

### 3.7 Segment-MLP（非累计）命令

Segment-MLP 全量训练：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/train_segment_mlp.py \
  --device cuda
```

Segment-MLP 评估 `val`：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/evaluate_segment_mlp.py \
  --experiment-dir /root/autodl-tmp/HRPO/prefix_hidden_state_mlp/segment_outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split val \
  --device cuda
```

Segment-MLP 小规模 smoke run：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/train_segment_mlp.py \
  --epochs 1 \
  --max-questions 20 \
  --batch-size 512 \
  --output-dir /root/autodl-tmp/HRPO/prefix_hidden_state_mlp/segment_outputs/smoke_q20 \
  --device cuda
```

## 4. Transformer 训练

### 4.1 最简单的训练命令

```bash
python prefix_hidden_state_mlp/train_transformer.py
```

默认行为：

- `segments=20`
- `num_layers=2`
- `model_dim=512`
- `num_heads=8`
- `feedforward_dim=1024`
- `dropout=0.1`
- optimizer = `AdamW`
- `batch_size=2`
  这里的 batch size 单位是 answer，不是 prefix 样本
- 默认输出目录是：
  `prefix_hidden_state_mlp/transformer_outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/`

### 4.2 Transformer 自定义参数示例

```bash
python prefix_hidden_state_mlp/train_transformer.py \
  --max-questions 20 \
  --train-fraction 0.6 \
  --val-fraction 0.2 \
  --batch-size 2 \
  --model-dim 256 \
  --num-heads 8 \
  --feedforward-dim 512 \
  --epochs 1 \
  --device cuda
```

### 4.3 可直接运行的命令

Transformer 全量训练：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/train_transformer.py \
  --device cuda
```

Transformer 全量评估 `val`：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/evaluate_transformer.py \
  --experiment-dir /root/autodl-tmp/HRPO/prefix_hidden_state_mlp/transformer_outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split val \
  --device cuda
```

Transformer 小规模 smoke run：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/train_transformer.py \
  --max-questions 20 \
  --train-fraction 0.6 \
  --val-fraction 0.2 \
  --batch-size 2 \
  --model-dim 256 \
  --num-heads 8 \
  --feedforward-dim 512 \
  --epochs 1 \
  --output-dir /root/autodl-tmp/HRPO/prefix_hidden_state_mlp/transformer_outputs/smoke_q20 \
  --device cuda
```

Transformer 一个更稳的正式起步配置：

```bash
cd /root/autodl-tmp/HRPO
python prefix_hidden_state_mlp/train_transformer.py \
  --batch-size 2 \
  --model-dim 512 \
  --num-heads 8 \
  --feedforward-dim 1024 \
  --num-layers 2 \
  --epochs 10 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --device cuda
```

如果你觉得 Transformer 的 `step_training_curves.png` 太抖，可以加：

```bash
--step-smooth-window 20
```

这个参数是 step 曲线的滑动平均窗口，默认就是 `20`。  
值越大曲线越平滑，但会损失短期波动细节。

### 4.4 Transformer 的输入方式

这版不再对 prefix 做 mean pool。

对一条 answer：

- 第 `k` 个 prefix 直接取 `sequence[:end_k]`
- 不同 prefix 长度不一样
- batch 内通过 `padding + attention mask` 对齐
- Transformer 编码后做 masked mean pooling
- 最后用一层 classifier 输出 logit

## 5. 训练产物

训练完成后，输出目录下会有：

### 5.1 `best_model.pt`

保存内容包括：

- `model_state_dict`
- `input_dim`
- `hidden_dims`
- `dropout`
- `segments`
- `best_epoch`
- `best_val_overall`
- `test_overall`

### 5.2 `model_config.json`

记录模型结构和任务定义：

- 输入维度
- hidden dims
- dropout
- segments
- task 描述

### 5.3 `split_question_ids.json`

记录题级切分，例如：

```json
{
  "train": ["question_00000", "..."],
  "val": ["question_00001", "..."],
  "test": ["question_00002", "..."]
}
```

评估脚本默认会读这个文件，保证 train/val/test 和训练时完全一致。

### 5.4 `train_summary.json`

这里是最完整的实验记录，包含：

- 运行配置
- split question 数
- split sample 数
- best epoch
- best val 的 overall 与 per-prefix 指标
- test 的 overall 与 per-prefix 指标
- 每个 epoch 的训练历史
- 是否启用了 progress bar
- 曲线图路径

### 5.5 `training_curves.png`

训练脚本会自动画一张曲线图，包含两个子图：

- train / val loss curve
- train / val accuracy curve

如果你只想快速看训练是否过拟合，这张图最直接。

### 5.6 `prefix_metric_curves.png`

这张图会画出不同 prefix 长度上的指标曲线，横轴是 `progress_end`，纵轴包含：

- `loss`
- `accuracy`

训练结束时会同时把 train / val / test 三条线画在一张图里。  
如果你单独跑 `evaluate.py` 或 `evaluate_transformer.py`，也会额外输出 `prefix_metric_curves_<split>.png`。

### 5.7 `step_history.json`

训练脚本会保存 step 级训练记录，包含：

- `global_step`
- `epoch`
- `split`
- `loss`
- `accuracy`
- `batch_size`

采样频率由 `--step-log-every` 控制。

### 5.8 `step_training_curves.png`

训练脚本会基于 `step_history.json` 画 step 级曲线：

- step loss curve
- step accuracy curve

## 6. 评估

### 6.1 最简单的评估命令

```bash
python prefix_hidden_state_mlp/evaluate.py \
  --experiment-dir prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split test
```

Transformer 评估：

```bash
python prefix_hidden_state_mlp/evaluate_transformer.py \
  --experiment-dir prefix_hidden_state_mlp/transformer_outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split test
```

### 6.2 可选 split

`--split` 支持：

- `train`
- `val`
- `test`
- `all`

其中：

- `train / val / test` 会使用训练时保存的 `split_question_ids.json`
- `all` 会直接对全部样本评估

### 6.3 评估输出

评估完成后会：

- 在终端打印 overall 指标
- 在实验目录下写：
  `eval_<split>.json`

例如：

- `eval_test.json`
- `eval_val.json`
- `eval_all.json`

文件里包括：

- `overall`
- `per_prefix`
- `record_count`
- `split`

## 7. `per_prefix` 怎么看

`per_prefix` 是一个长度为 `20` 的列表，每一项对应一个 prefix 位置。

例如：

- `prefix_index = 0` 对应前 `5%`
- `prefix_index = 1` 对应前 `10%`
- ...
- `prefix_index = 19` 对应前 `100%`

每个位置会给出：

- `count`
- `loss`
- `accuracy`
- `precision`
- `recall`
- `positive_rate`

最常用的看法是：

1. 看 `accuracy` 随 prefix 增长是不是上升。
2. 看 `recall` 在前段是不是很低、后段是不是变高。
3. 看 `positive_rate` 是否严重偏置，防止模型只预测一类。

## 8. 常见修改点

### 8.1 改 MLP 结构

改这里：

- [`PrefixMLPClassifier`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

### 8.2 改 prefix 构造方式

改这里：

- [`build_prefix_end_positions`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`prefix_mean_pooled_states`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

如果你后面不想做“token 级 prefix mean pool”，而想做：

- 先 20 段 mean pool
- 再对前缀段做 cumulative mean

也是改这个函数。

### 8.3 改 Transformer 结构

改这里：

- [`PrefixSequenceTransformerClassifier`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)

### 8.4 改 Transformer 的序列 batch 组织

改这里：

- [`PrefixSequenceDataset`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)
- [`collate_prefix_sequence_batch`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)

### 8.5 改数据切分方式

改这里：

- [`split_question_ids`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

现在是随机题级切分。  
如果你以后要做固定题单 split，或者 cross-validation，也是从这里改。

### 8.6 改评估指标

改这里：

- [`compute_binary_metrics`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`compute_per_prefix_metrics`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

## 9. 一个完整工作流

### 9.1 训练

```bash
python prefix_hidden_state_mlp/train.py \
  --output-dir prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031_exp1
```

### 9.2 看训练结果

主要看：

- `best_model.pt`
- `train_summary.json`
- `training_curves.png`

### 9.3 评估 test

```bash
python prefix_hidden_state_mlp/evaluate.py \
  --experiment-dir prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031_exp1 \
  --split test
```

### 9.4 评估 all

```bash
python prefix_hidden_state_mlp/evaluate.py \
  --experiment-dir prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031_exp1 \
  --split all
```

## 10. 当前没做的事情

这版文档对应的代码目前还没有：

- 自动画 per-prefix accuracy 曲线
- 单条 rollout 的 prefix probability 导出
- 多头 prefix classifier
- 早停
- class weighting
- AUC / PR-AUC

如果你下一步要继续做，最自然的是补：

1. `predict.py`
2. `plot_metrics.py`
3. 支持不平衡数据的 loss weight
