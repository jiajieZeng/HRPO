# 网络说明

## 1. 总体任务

这个子项目做的是一个 answer-level binary classification 任务。

输入是一条 rollout 的 response hidden-state trajectory，标签是这条 answer 最终是否正确：

- `1`：最终答案正确
- `0`：最终答案错误

我们现在有两条并行建模路线：

- `MLP` 路线：先把 prefix 压成一个向量，再做二分类
- `Transformer` 路线：把 prefix 保持为序列，padding + mask 后做序列级分类

两条路线共享同一套数据来源和题级切分，只是 prefix 表示方式不同。

## 2. 共享数据定义

### 2.1 原始 hidden states

每条 answer 的 hidden state 来自：

- `questions/<question_id>/answers/answer_xx/response_hidden_states.pt`

它可以理解为一个 token 级序列：

$$
X_i \in \mathbb{R}^{T_i \times d}
$$

其中：

- `i` 表示第 `i` 条 answer
- `T_i` 是这条 response 的 token 数
- `d` 是 hidden size

这里只用 response hidden states，不用 prompt hidden states。

### 2.2 20 段 prefix 切分

实现里把每条 response 按长度等分成 `20` 个 equal-count spans，对应 progress 的 `0.05` 步长。

对应工具函数是：

- [`build_equal_count_spans`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`build_prefix_end_positions`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

对第 `k` 个 prefix，我们取到的是前缀结束位置 `end_k`，对应近似：

$$
\text{progress}_k \approx \frac{k+1}{20}
$$

### 2.3 题级切分

训练、验证、测试都按 `question_id` 切，不按样本随机切。

原因很直接：同一道题的不同 rollout 或不同 prefix 如果同时落入 train 和 test，会造成泄漏。

当前逻辑是：

- 先随机打乱题目
- 再按 `train / val / test` 分 split
- 最后把对应题下的样本全部放进去

对应实现：

- [`split_question_ids`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`select_question_subset`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`build_prefix_index_records`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

## 3. MLP 路线

### 3.1 输入表示

MLP 路线不直接吃序列，而是先把 prefix 内的 token hidden states 做 mean pool。

第 `i` 条 answer、第 `k` 个 prefix 的输入可以写成：

$$
h^{prefix}_{i,k}=\frac{1}{|X_i[:end_k]|}\sum_{t=1}^{end_k} X_{i,t}
$$

这里的 `h^{prefix}_{i,k}` 是一个固定维度向量。

对应实现：

- [`prefix_mean_pooled_states`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

### 3.2 样本展开方式

对每条 answer：

- hidden-state 序列只读取一次
- 生成 `20` 个 prefix state
- 每个 prefix state 作为一个训练样本

所以总样本数是：

$$
\text{samples} = \text{answers} \times 20
$$

在当前 500 题、每题 8 条 answer 的数据上，就是：

$$
500 \times 8 \times 20 = 80000
$$

对应实现：

- [`PrefixHiddenStateDataset`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`collate_batch`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

### 3.3 标签定义

一条 answer 的 20 个 prefix 样本共享同一个标签。

如果这条 answer 最终正确，那么它的所有 prefix 标签都为 `1`；错误则都为 `0`。

这意味着 MLP 学的是：

> prefix 的平均 hidden representation，是否已经包含了最终正确与否的信号

### 3.4 MLP 结构

当前网络是一个共享参数的前馈分类器：

$$
f_\theta(h)=W_3 \sigma(\mathrm{Dropout}(W_2 \sigma(\mathrm{Dropout}(W_1 h)))) + b
$$

默认隐藏层维度是：

$$
\text{input\_dim} \rightarrow 1024 \rightarrow 256 \rightarrow 1
$$

实现上是：

- Linear
- GELU
- Dropout
- Linear
- GELU
- Dropout
- Linear

对应实现：

- [`PrefixMLPClassifier`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`train.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train.py)

### 3.5 损失函数与优化器

MLP 路线使用：

- `BCEWithLogitsLoss`
- `AdamW`

单个样本的目标形式是：

$$
\mathcal{L}_{i,k}=\mathrm{BCEWithLogitsLoss}(f_\theta(h^{prefix}_{i,k}), y_i)
$$

整个 batch 就是样本平均。

### 3.6 MLP 输出指标

训练和评估都会输出：

- `loss`
- `accuracy`
- `precision`
- `recall`
- `positive_rate`

另外还会按 prefix 位置分层输出：

- `prefix_index`
- `progress_end`
- `count`
- `loss`
- `accuracy`
- `precision`
- `recall`
- `positive_rate`

这部分由以下函数负责：

- [`compute_binary_metrics`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`compute_per_prefix_metrics`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`format_per_prefix_accuracy_lines`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)

### 3.7 MLP 的训练语义

这条路线本质上是一个 prefix probe。

它回答的问题是：

> 给定某个 prefix 的 mean pooled hidden state，模型能不能预测这条 rollout 最终会不会答对？

它适合做：

- prefix correctness probing
- early correctness signal analysis
- 作为 reward gate 的候选打分器

它不直接回答：

- 哪个 token 是错误拐点
- 哪一步 reasoning 开始偏离
- 哪种序列结构最关键

## 4. Transformer 路线

### 4.1 输入表示

Transformer 路线不做 prefix mean pool，而是直接保留 prefix 序列。

第 `i` 条 answer、第 `k` 个 prefix 的输入是：

$$
S_{i,k}=X_i[:end_k]
$$

所以输入是一个可变长序列，而不是固定维度向量。

对应实现：

- [`PrefixSequenceDataset`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)

### 4.2 Batch 组织

因为 prefix 长度不一致，所以一个 batch 里要做 padding。

collate 的逻辑是：

- 先把每条 answer 展开成 20 个 prefix 序列
- 对这些序列按 batch 维度 padding 到同样长度
- 再生成 `attention_mask`

其中：

- `attention_mask = 1` 表示有效 token
- `attention_mask = 0` 表示 padding token

对应实现：

- [`collate_prefix_sequence_batch`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)

### 4.3 Transformer 编码器

模型结构是一个两层 Transformer encoder + 分类头。

先把输入投影到模型维度，再加位置嵌入：

$$
z = W_{in}S + P
$$

然后送进 Transformer encoder：

$$
H = \mathrm{TransformerEncoder}(z,\text{mask})
$$

最后做 masked mean pooling：

$$
\bar h = \frac{\sum_t m_t H_t}{\sum_t m_t}
$$

再经过一个线性分类头输出 logit：

$$
\hat y = w^\top \bar h + b
$$

默认配置是：

- `num_layers=2`
- `model_dim=512`
- `num_heads=8`
- `feedforward_dim=1024`

对应实现：

- [`PrefixSequenceTransformerClassifier`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)
- [`train_transformer.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train_transformer.py)

### 4.4 Transformer 的损失函数与优化器

Transformer 路线和 MLP 一样使用：

- `BCEWithLogitsLoss`
- `AdamW`

单个样本的目标形式是：

$$
\mathcal{L}_{i,k}=\mathrm{BCEWithLogitsLoss}(g_\phi(S_{i,k}), y_i)
$$

其中 `g_\phi` 是 Transformer 分类器。

### 4.5 Transformer 输出指标

Transformer 的 overall 和 per-prefix 指标定义与 MLP 完全一致：

- `loss`
- `accuracy`
- `precision`
- `recall`
- `positive_rate`

以及按 `prefix_index` 分层的：

- `count`
- `loss`
- `accuracy`
- `precision`
- `recall`
- `positive_rate`

### 4.6 Transformer 的训练语义

这条路线更像 sequence encoder，不再把 prefix 压缩成单个 mean vector。

它更适合捕捉：

- prefix 内 token 的顺序
- 局部结构变化
- 不同长度 prefix 下的序列模式差异

它仍然是在做 answer-level correctness prediction，只是表示能力比纯 mean pooling 更强。

## 5. 两条路线的差异

### 5.1 MLP 和 Transformer 的核心区别

- MLP 先压缩 prefix，再分类
- Transformer 先保留 prefix 序列，再分类

### 5.2 计算代价

- MLP 更轻，训练更快
- Transformer 更重，尤其是长序列和大 batch 时显存压力更高

### 5.3 表示能力

- MLP 更偏静态表示
- Transformer 更能利用 prefix 内部 token 顺序

### 5.4 适用场景

- MLP 更适合快速 probing 和 baseline
- Transformer 更适合验证“序列结构是否真的有额外信息”

## 6. 训练输出

两条路线都会写出类似的实验产物：

- `best_model.pt`
- `model_config.json`
- `split_question_ids.json`
- `train_summary.json`
- `training_curves.png`
- `prefix_metric_curves.png`

评估时还会额外输出：

- `eval_<split>.json`
- `prefix_metric_curves_<split>.png`

## 7. 代码入口

MLP 路线：

- [`train.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train.py)
- [`evaluate.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/evaluate.py)

Transformer 路线：

- [`train_transformer.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/train_transformer.py)
- [`evaluate_transformer.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/evaluate_transformer.py)

公共逻辑：

- [`common.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/common.py)
- [`sequence_transformer.py`](/root/autodl-tmp/HRPO/prefix_hidden_state_mlp/sequence_transformer.py)

## 8. 边界说明

这套实现目前还不是：

- token-level correctness locator
- reasoning step boundary detector
- reward model
- sequence-to-sequence predictor

它只是两个不同表示方式下的 binary correctness probe。

如果后面继续扩展，最自然的方向是：

1. 给 MLP 加 prefix position embedding
2. 给 Transformer 加更强的 pooling head
3. 做 prefix probability curve 可视化
4. 做 per-question 的 prefix 曲线分析
