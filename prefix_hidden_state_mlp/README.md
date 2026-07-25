# Prefix Hidden State MLP

这是一个独立子项目，用来训练一个二分类 MLP：

- 输入：一条 rollout 的 cumulative prefix hidden state
- 输出：该 rollout 最终答案是否正确的概率

这里的 prefix 定义是：

- 先把一条 response hidden-state 轨迹按 progress 等分成 `20` 段，对应 `0.05`
- 第 `k` 个样本不看单个段，而是看前缀 `[0, 0.05*(k+1)]`
- 对这个前缀内的所有 token hidden states 做 mean pool
- 得到一个向量，送进 MLP

例如：

- 第 `0` 个 prefix：`[0, 0.05]`
- 第 `1` 个 prefix：`[0, 0.10]`
- 第 `19` 个 prefix：`[0, 1.00]`

当前项目里有两条模型线：

- `MLP` 版本：先对 prefix 做 mean pool，再做二分类
- `Segment-MLP` 版本：只对当前段 `[p,p+0.05]` 做 mean pool，再做二分类
- `Transformer` 版本：直接输入 prefix hidden-state 序列，做 padding + mask 后分类

## 目录结构

- [`common.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
  公共逻辑：数据读取、prefix 构造、数据集、MLP、指标计算
- [`train.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train.py)
  训练入口
- [`evaluate.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/evaluate.py)
  加载 checkpoint 做评估
- [`train_segment_mlp.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train_segment_mlp.py)
  非累计段级 MLP 训练入口
- [`evaluate_segment_mlp.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/evaluate_segment_mlp.py)
  非累计段级 MLP 评估入口
- [`sequence_transformer.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)
  prefix 序列数据集、padding/mask collate、两层 Transformer 分类器
- [`train_transformer.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train_transformer.py)
  Transformer 训练入口
- [`evaluate_transformer.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/evaluate_transformer.py)
  Transformer 评估入口
- [`NETWORK.md`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/NETWORK.md)
  详细网络说明
- [`USAGE.md`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/USAGE.md)
  详细使用文档

## 当前实现做了什么

1. 从 `question_record.json` 找到每个 answer 对应的 `response_hidden_states.pt`
2. 用 `derived_answer_metrics.csv` 里的 `correct` 作为监督标签
3. 每条 answer 生成 `20` 个 prefix 样本
4. 用题级切分做 train/val/test，避免同一道题泄漏到不同 split
5. 训练一个共享参数的 MLP，对所有 prefix 位置都做同一个二分类任务
6. 输出整体指标和按 `prefix_index` 分层的指标
7. 训练和评估时直接打印每个 prefix 长度的准确率
8. 训练和验证阶段显示 progress bar
9. 训练结束后自动输出 `loss` / `accuracy` 曲线图
10. 训练结束后还会输出 `prefix_metric_curves.png`，看不同 prefix 长度上的指标变化

## 快速开始

训练 MLP：

```bash
python prefix_hidden_state_mlp/train.py
```

训练 Segment-MLP：

```bash
python prefix_hidden_state_mlp/train_segment_mlp.py
```

训练 Transformer：

```bash
python prefix_hidden_state_mlp/train_transformer.py
```

评估 MLP：

```bash
python prefix_hidden_state_mlp/evaluate.py \
  --experiment-dir prefix_hidden_state_mlp/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split test
```

评估 Segment-MLP：

```bash
python prefix_hidden_state_mlp/evaluate_segment_mlp.py \
  --experiment-dir prefix_hidden_state_mlp/segment_outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split test
```

评估 Transformer：

```bash
python prefix_hidden_state_mlp/evaluate_transformer.py \
  --experiment-dir prefix_hidden_state_mlp/transformer_outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --split test
```

## 你应该先看哪份文档

- 如果你想先理解模型结构：看 [`NETWORK.md`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/NETWORK.md)
- 如果你想直接跑实验：看 [`USAGE.md`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/USAGE.md)
- 如果你要改代码：先看 [`common.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)，再看 [`train.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train.py)
