# Math Rollout 指标公式说明

这份文档说明当前 rollout 流水线到底记录了什么指标、这些值写到哪里、以及代码里实际使用的公式。

对应实现文件：

- [analysis.py](/root/autodl-tmp/HRPO/gsm8k_analysis/analysis.py)
- [runner.py](/root/autodl-tmp/HRPO/gsm8k_analysis/runner.py)

## 1. 输出文件在哪里

主输出文件：

- `summary.json`
- `analysis_metrics.json`
- `questions/question_xxxxx/question_record.json`
- `questions/question_xxxxx/answers/answer_xx/answer_record.json`

其中：

- 每条 answer 的指标在 `answer_record.json`
- 每道题的聚合指标在 `question_record.json`
- 整次 rollout 的聚合指标在 `summary.json`
- 小而紧凑、方便后续比较 6 道题的清单在 `analysis_metrics.json`

## 2. 现在记录了哪些指标

每条 answer 现在分成两组指标：

### 2.1 `token_metrics`

这是原来就有的 token 级指标：

- `l2_consecutive`
- `cosine_consecutive`
- `js_divergence_consecutive`
- `token_entropy`
- `token_top5_entropy`
- `token_nll`
- `l2_mean`
- `cosine_mean`
- `js_divergence_mean`
- `entropy_mean`
- `top5_entropy_mean`
- `nll_mean`
- `perplexity`

### 2.2 `hidden_state_metrics`

这是现在新增的 hidden-state 结构指标。

每条 answer 会算两次：

- `raw`
  直接对完整 response hidden states 计算
- `mean_pool`
  先按固定长度 mean pool，再计算

每个 scope 都会记录：

- `point_count`
- `hidden_size`
- `entropy`
- `effective_rank`
- `anisotropy`
- `intrinsic_dimension`

其中 `mean_pool` 还会额外记录：

- `segment_size`
- `raw_point_count`
- `consecutive_cosine_distance_sum`
- `endpoint_mean_cosine_distance_to_other_answers`

## 3. hidden state 的输入对象

对一条 answer，记 response hidden states 为：

$$
H = [h_1,\dots,h_T] \in \mathbb{R}^{T \times d}
$$

其中：

- $T$ 是 response token 数
- $d$ 是 hidden size

当前代码会在两个 scope 上计算 hidden-state 指标：

### 3.1 `raw`

直接使用矩阵 $H$。

### 3.2 `mean_pool`

先把 response 序列按固定长度 `mean_pool_size` 切成连续小段，然后每段求平均，得到 pooled 矩阵 $H_{\text{pool}}$。

若第 $j$ 段覆盖区间 $[s_j, e_j)$，则：

$$
H_{\text{pool}}^{(j)} = \frac{1}{e_j - s_j}\sum_{t=s_j}^{e_j-1} h_t
$$

最后一段即使长度不足 `mean_pool_size`，也会保留并做平均。

## 4. `token_metrics` 的公式

下面这些公式对应 `answer_record.json -> token_metrics`。

### 4.1 `l2_consecutive`

对相邻 hidden state：

$$
\mathrm{L2}_t = \lVert h_{t+1} - h_t \rVert_2
$$

代码记录：

- `l2_consecutive`：完整序列
- `l2_mean`：它们的平均值

### 4.2 `cosine_consecutive`

对相邻 hidden state：

$$
\mathrm{CosDist}_t = 1 - \cos(h_{t+1}, h_t)
$$

代码记录：

- `cosine_consecutive`
- `cosine_mean`

### 4.3 `js_divergence_consecutive`

记第 $t$ 个位置的 logits 为 $z_t$，对应概率分布：

$$
p_t = \mathrm{softmax}(z_t)
$$

再定义中点分布：

$$
m_t = \frac{1}{2}(p_t + p_{t+1})
$$

则 Jensen-Shannon divergence 为：

$$
\mathrm{JS}_t = \frac{1}{2}\Big(\mathrm{KL}(p_t \| m_t) + \mathrm{KL}(p_{t+1} \| m_t)\Big)
$$

代码记录：

- `js_divergence_consecutive`
- `js_divergence_mean`

### 4.4 `token_entropy`

对每个 token 位置：

$$
\mathrm{Entropy}_t = -\sum_i p_t(i)\log p_t(i)
$$

代码记录：

- `token_entropy`
- `entropy_mean`

### 4.5 `token_top5_entropy`

先取 top-5 logits，只在这 5 个值上重新归一化：

$$
p_t^{\text{top5}} = \mathrm{softmax}(\mathrm{top5}(z_t))
$$

然后计算：

$$
\mathrm{Top5Entropy}_t = -\sum_i p_t^{\text{top5}}(i)\log p_t^{\text{top5}}(i)
$$

代码记录：

- `token_top5_entropy`
- `top5_entropy_mean`

### 4.6 `token_nll`

记第 $t$ 步真实生成出的下一个 token 为 $y_t$，shift 后 next-token logits 为 $z_t^{\text{next}}$，则：

$$
\mathrm{NLL}_t = -\log \mathrm{softmax}(z_t^{\text{next}})[y_t]
$$

代码记录：

- `token_nll`
- `nll_mean`

### 4.7 `perplexity`

由平均 NLL 得到：

$$
\mathrm{Perplexity} = \exp\Big(\frac{1}{T}\sum_t \mathrm{NLL}_t\Big)
$$

代码记录：

- `perplexity`

## 5. `hidden_state_metrics` 的公式

下面这些公式对应：

- `answer_record.json -> hidden_state_metrics.raw`
- `answer_record.json -> hidden_state_metrics.mean_pool`

设当前用于计算的矩阵为：

$$
X \in \mathbb{R}^{n \times d}
$$

这里：

- 对 `raw`，$X = H$
- 对 `mean_pool`，$X = H_{\text{pool}}$
- $n$ 是该 scope 下的 point 数

### 5.1 `point_count`

就是当前矩阵的行数：

$$
\mathrm{point\_count} = n
$$

其中：

- `raw.point_count = T`
- `mean_pool.point_count = pooled 后的段数`

### 5.2 `hidden_size`

就是当前矩阵的列数：

$$
\mathrm{hidden\_size} = d
$$

### 5.3 `entropy`

设当前矩阵 $X$ 的奇异值为：

$$
\sigma_1,\dots,\sigma_K
$$

代码先把奇异值平方作为能量：

$$
e_i = \sigma_i^2
$$

再归一化：

$$
p_i = \frac{e_i}{\sum_j e_j}
$$

最后计算谱熵：

$$
\mathrm{entropy} = -\sum_i p_i \log p_i
$$

注意：当前实现是对奇异值能量分布做熵，不是在 PCA 2D 坐标上算。

### 5.4 `effective_rank`

设归一化奇异值权重为：

$$
q_i = \frac{\sigma_i}{\sum_j \sigma_j}
$$

则：

$$
\mathrm{effective\_rank} = \exp\Big(-\sum_i q_i \log q_i\Big)
$$

### 5.5 `anisotropy`

使用奇异值平方能量：

$$
\mathrm{anisotropy} = \frac{\sigma_1^2}{\sum_i \sigma_i^2}
$$

它表示第一主方向占总能量的比例。

### 5.6 `intrinsic_dimension`

当前代码使用 Two-Nearest-Neighbor estimator，直接把矩阵的每一行看成一个点：

$$
X = \{x_1,\dots,x_n\}, \quad x_i \in \mathbb{R}^d
$$

对每个点 $x_i$，计算：

- 最近邻距离 $r_{1,i}$
- 次近邻距离 $r_{2,i}$

定义：

$$
\mu_i = \frac{r_{2,i}}{r_{1,i}}
$$

代码只保留满足下面条件的点：

$$
r_{2,i} > r_{1,i} > 0
$$

并且距离必须是有限值。

然后：

1. 将 $\mu_i$ 从小到大排序
2. 默认裁掉最大的 $10\%$，即 `trim_fraction = 0.1`
3. 定义

$$
x_j = \log \mu_{(j)}
$$

$$
F_j = \frac{j}{N}
$$

$$
y_j = -\log(1 - F_j)
$$

其中 $N$ 是裁剪前的有效点数

4. 拟合一条过原点的直线

$$
y = \hat d\,x
$$

对应斜率：

$$
\hat d = \frac{x^\top y}{x^\top x}
$$

最后返回：

$$
\mathrm{intrinsic\_dimension} = \max(0, \hat d)
$$

### 5.7 `consecutive_cosine_distance_sum`（仅 `mean_pool`）

设 mean pool 之后的向量序列为：

$$
u_1, u_2, \dots, u_M
$$

代码先计算相邻点的 cosine distance：

$$
\mathrm{CosDist}_j = 1 - \cos(u_{j+1}, u_j)
$$

然后求和：

$$
\mathrm{consecutive\_cosine\_distance\_sum}
= \sum_{j=1}^{M-1} \big(1 - \cos(u_{j+1}, u_j)\big)
$$

如果 pooled 后点数小于 2，则这个值为 $0$。

### 5.8 `endpoint_mean_cosine_distance_to_other_answers`（仅 `mean_pool`）

对同一道题，设某条 answer 的 mean pool 后 endpoint 为：

$$
e_i = u_M^{(i)}
$$

对同题其他 answers 的 endpoint $e_j$，计算 cosine distance：

$$
d_{i,j} = 1 - \cos(e_i, e_j)
$$

然后对所有其他答案取平均：

$$
\mathrm{endpoint\_mean\_cosine\_distance\_to\_other\_answers}^{(i)}
= \frac{1}{N-1}\sum_{j \ne i} \big(1 - \cos(e_i, e_j)\big)
$$

其中 $N$ 是同一道题 sampled answers 的数量。

如果这道题没有其他可比较的 endpoint，则这个值记为 $0$。

## 6. 聚合指标怎么计算

### 6.1 题目级聚合

每道题有多条 sampled answers。题目级聚合就是对 answer 级标量做简单平均。

`aggregate_token_metrics` 中每个字段都是：

$$
\mathrm{mean\ over\ answers}
$$

`aggregate_hidden_state_metrics` 对每个 scope 都会记录：

- `entropy` 的平均值
- `effective_rank` 的平均值
- `anisotropy` 的平均值
- `intrinsic_dimension` 的平均值
- `point_count_mean`
- `point_count_min`
- `point_count_max`

其中 `mean_pool` 还保留：

- `segment_size`
- `consecutive_cosine_distance_sum_mean`
- `endpoint_mean_cosine_distance_to_other_answers_mean`

### 6.2 整次 rollout 级聚合

`summary.json -> summary` 里的聚合规则相同，只不过平均范围从“一道题内的 answers”变成了“整次 rollout 的全部 answers”。

## 7. `analysis_metrics.json` 里有什么

这是一个紧凑版清单，方便你后续专门比较 6 道题。

每道题会保存：

- 题目文本和索引信息
- 题目级 `aggregate_token_metrics`
- 题目级 `aggregate_hidden_state_metrics`
- 每条 answer 的紧凑记录，包括：
  - `correct`
  - `predicted_answer`
  - `response_tokens`
  - 紧凑版 `token_metrics`
  - 完整版 `hidden_state_metrics`

## 8. 现在还会生成哪些轨迹图

这些是可视化产物，不是 4 个 hidden-state 新指标的计算空间。

### 8.1 每条 answer 仍会生成

- `mean_pool_before_pca`
- `newline_mean_pool_before_pca`

### 8.2 每道题 shared 仍会生成

- `question_shared_mean_pool_before_pca`
- `question_shared_newline_mean_pool_before_pca`

## 9. 已经停掉哪些图

当前默认不再生成：

- `mean_pool_after_pca`
- `newline_mean_pool_after_pca`
- `stride_k_after_pca`
- `question_shared_pca`
- 所有 `pca_before_*` 的 pooled 变体

也就是说，现在你看到的图只保留：

- mean pool before PCA
- newline mean pool before PCA
- 以及它们对应的 shared 版本
