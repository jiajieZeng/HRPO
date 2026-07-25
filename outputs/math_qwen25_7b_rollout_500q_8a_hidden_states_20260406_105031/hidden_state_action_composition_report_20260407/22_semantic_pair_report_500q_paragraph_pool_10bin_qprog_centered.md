# 500 题语义版 Pair 曲线报告（`\n\n` 段落 mean-pool + question-progress centered 版）

这份文档延续 [15_semantic_pair_report_500q_paragraph_pool_10bin.md](15_semantic_pair_report_500q_paragraph_pool_10bin.md) 的三类语义 pair 逻辑和 `\n\n` 段落对齐方式，但把距离口径改成了 **question-progress centered**。

新的口径是：

- 每道题把 `8` 个 rollout 一起送进 LLM，统一标注 `method_family`。
- 只在正确 rollout 之间做 pair。
- pair 类型分三类：
- `同方法同走法`：`method_family` 相同，hidden cluster 也相同。
- `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。
- `不同方法`：`method_family` 不同。
- 每条回答先在文本侧把字面量 `\n` 还原成换行，再按空段切分；每一段内部对对应 token hidden states mean pool；再把段落级 hidden state 序列对齐到统一的 `10` 个 normalized progress 点。
- 对每道题、每个 progress 点，再对该题全部 `8` 条 rollout 的对齐向量求均值，并让每条 rollout 减去这个题内共享均值；之后才计算 pair 距离。

## 1. 这次的语义分析已经是 500 题口径

| 量 | 数值 |
| --- | --- |
| LLM 标注题数 | 500 |
| 用于语义 pair 统计的题数 | 499 |
| 因缺失标签而跳过的题数 | 1 |
| 全量题数 | 500 |
| 全量 rollout 数 | 4000 |
| 正确 rollout 数 | 2806 |
| 自动成多簇的正确题数 | 223 |
| 正确 rollout 平均段落数 | 8.347 |
| 正确 rollout 段落数中位数 | 7.000 |
| 正确 rollout 段落数范围 | 1 - 49 |
| 全部 rollout 真实段落数均值 | 8.707 |
| 全部 rollout 真实段落数中位数 | 8.000 |

这次不是把 24 道题的趋势图简单重画一遍，而是直接在 500 题全量语义标签上，用 `\n\n` 段落 mean-pool + question-progress centered distance 重新统计三类 pair。

这批里有极少数题因为 LLM 返回缺标签而被自动跳过，不进入三类 pair 统计。当前实际跳过的是：

- `question_00082`：缺失 `A1, A2, A3, A4, A5, A7` 的语义标签

## 2. 段落数不对齐时，我怎么对齐

这一步是这版报告最关键的区别。不同 rollout 的段落数并不一样，不能直接按“第 3 段对第 3 段”去比，所以我用了两层处理：

1. 文本侧的真实段落数：
- 先把 `trimmed_response.txt` 里的字面量 `\n` 还原成真实换行。
- 再用 `\n\s*\n+` 这种空段规则切分段落。
- 所以真实段落数不是旧版直接 `split("\n\n")` 的结果；旧版会漏掉一批写成字面量 `\n\n` 的段落。

2. token 侧的段落边界：
- 先把 token 里的 `Ċ` 和字面量 `\n` 都统一看成换行。
- 然后只在“相邻内容块之间累计出现至少 2 个换行”时切段。
- 这一步避免把公式内部、单个换行、列表换行误判成新段落。

3. 文本侧和 token 侧不完全一致时：
- 段落数分布一律以文本侧的真实段落数为准。
- hidden pooling 一律以 token 侧推断出来的段落边界为准。
- 这套修正后，在全 `4000` 条 rollout 上，token 侧段落数与文本侧真实段落数的 exact-match 是 `99.3%`，MAE 是 `0.020`；只看正确 rollout，则 exact-match 是 `99.3%`，MAE 是 `0.023`。

4. 对跨 rollout 对齐：
- 不直接按绝对段号比较。
- 而是把每条 rollout 的段落级 trajectory 按“完成了多少比例的段落”重采样到统一的 `10` 个 normalized progress 点。
- 段数少的 rollout 会在多个 progress 点上重复同一个段落 pooled state，这表示它的段落动作本来就更粗。

所以这版曲线的横轴不是“第几段”，而是“段落进度比例”；纵轴是在去掉题内共享骨架之后，对应段落 pooled residual hidden state 之间的距离。

![](plots_paragraph_pool_10bin_qprog_centered/paragraph_count_histogram.png)

## 3. 500 题语义 pair 的 progress 曲线

![](plots_paragraph_pool_10bin_qprog_centered/labeled500_pair_type_curves_paragraph_pool.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

这张图对应的是全量 500 题标注后的正确 pair，但距离口径不再是原始 cosine，而是：先按 `\n\n` 分段并对齐到 `10` 个 progress 点，再减去同题同 progress 的 8-answer 均值，再在 residual 上比较 cosine distance。

- `同方法同走法` 最低，说明同一路线内主要是小扰动。
- `同方法不同走法` 更高，说明组织方式 / 动作组合的变化在段落级动作上也能稳定拉开 hidden route。
- `不同方法` 的高度则告诉我们，高层方法变化在段落级 pooled 口径下还有多强。

但直接把所有 pair 混在一起平均，还是会受不同题目距离尺度不同的影响。下面三张新图都改成“先题内比较，再跨题汇总”的口径。

## 3.1 先题内平均，再跨题平均

![](plots_paragraph_pool_10bin_qprog_centered/labeled500_pair_type_curves_question_avg_paragraph_pool.png)

这张图先在每道题内部求三类 pair 的题内均值曲线，再把题当作单位跨题平均。

## 3.2 每个 progress 点上，有多少题满足题内不等式

![](plots_paragraph_pool_10bin_qprog_centered/labeled500_ordering_fraction_curve_paragraph_pool.png)

这张图逐 progress 统计题内不等式成立率，更能说明“规律不是平均幻觉”。
这里保留两条主比较，并额外展示 `不同方法 > 同方法不同走法` 作为补充观察，不再讲 `full chain`。

## 3.3 直接画题内 gap

![](plots_paragraph_pool_10bin_qprog_centered/labeled500_question_internal_gap_curve_paragraph_pool.png)

这里直接看 `gap1` 和 `gap2`，弱化不同题目绝对距离尺度不同的问题。

## 4. 500 题语义 pair 的标量摘要

![](plots_paragraph_pool_10bin_qprog_centered/labeled500_pair_type_summary_paragraph_pool.png)

| Pair 类型 | Pair 数 | 前段均值 | 中后段均值 | 后段均值 | 终点均值 |
| --- | --- | --- | --- | --- | --- |
| 同方法同走法 | 4776 | 1.046 | 1.033 | 1.011 | 1.0070 |
| 同方法不同走法 | 2802 | 1.107 | 1.099 | 1.084 | 1.0753 |
| 不同方法 | 1329 | 1.146 | 1.146 | 1.118 | 1.0926 |

这张表最值得看的还是中后段：

- `同方法同走法`：`1.033`
- `同方法不同走法`：`1.099`
- `不同方法`：`1.146`

这一步回答的是：改成真实段落动作以后，稳定分叉到底更多体现为哪一类 pair。

## 5. 不只看均值：逐题排序在多少题里成立

![](plots_paragraph_pool_10bin_qprog_centered/labeled500_pair_type_ordering_paragraph_pool.png)

| 检验 | 可比较题数 | 成立占比 |
| --- | --- | --- |
| 同方法不同走法 > 同方法同走法 | 215 | 63.7% |
| 不同方法 > 同方法 | 123 | 76.4% |
| 额外：不同方法 > 同方法不同走法 | 63 | 55.6% |

这一步比只看均值更硬，因为它直接问：在逐题层面，段落级动作组合差异是不是仍然比同路扰动更远；而不同方法又是不是稳定地再远一层。

上面的成立率曲线如果在大部分 progress 点上都维持较高，就说明这个规律不是靠少数极端题拉出来的。

## 6. 这和 500 题几何规律怎么对上

![](plots_paragraph_pool_10bin_qprog_centered/global_within_between_gap_curve_paragraph_pool.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

几何层面，在 question-progress centered 的段落 mean-pool distance 口径下，500 题里 `223` 道多簇正确题的中后段分离余量均值是 `0.109`，正值占比是 `65.0%`。

语义层面，这次的 500 题标注告诉我们：这种分离不仅可能对应完全不同的方法，也经常对应同方法下的新动作组合；而且这里的“动作组合”现在就是按 `\n\n` 段落显式切开的文本动作。

## 7. 几道题内三类均值曲线例子

### `question_00442` 题内三类均值曲线

![](plots_paragraph_pool_10bin_qprog_centered/question_00442_tri_type_question_curve_paragraph_pool.png)

这张图只看单题内部。如果一题内已经能看到三层分化，那它就是“先题内成立，再扩到 500 题”的直接证据。

### `question_00487` 题内三类均值曲线

![](plots_paragraph_pool_10bin_qprog_centered/question_00487_tri_type_question_curve_paragraph_pool.png)

这张图只看单题内部。如果一题内已经能看到三层分化，那它就是“先题内成立，再扩到 500 题”的直接证据。

### `question_00161` 题内三类均值曲线

![](plots_paragraph_pool_10bin_qprog_centered/question_00161_tri_type_question_curve_paragraph_pool.png)

这张图只看单题内部。如果一题内已经能看到三层分化，那它就是“先题内成立，再扩到 500 题”的直接证据。

## 8. 三道经典题仍然只作为例子，不再承担全局结论

下面三道题现在只负责帮助直观理解，不再承担全局趋势证明的责任。

### 8.1 `question_00405`：方法级探索强正例

> If no one shares an office, in how many ways can 3 people be assigned to 5 different offices? (Each person gets exactly one office).

#### 同一路线：A0 vs A5 （段落数 7 vs 7）

![](plots_paragraph_pool_10bin_qprog_centered/question_00405_pairtraj_paragraph_pool_0.png)

#### 不同方法：A0 vs A1 （段落数 7 vs 8）

![](plots_paragraph_pool_10bin_qprog_centered/question_00405_pairtraj_paragraph_pool_1.png)

![](plots_paragraph_pool_10bin_qprog_centered/question_00405_pair_intuitive_paragraph_pool.png)

### 8.2 `question_00387`：同方法内的动作组合探索强正例

> If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

#### 同一路线：A0 vs A1 （段落数 6 vs 6）

![](plots_paragraph_pool_10bin_qprog_centered/question_00387_pairtraj_paragraph_pool_0.png)

#### 同方法不同走法：A0 vs A2 （段落数 6 vs 7）

![](plots_paragraph_pool_10bin_qprog_centered/question_00387_pairtraj_paragraph_pool_1.png)

![](plots_paragraph_pool_10bin_qprog_centered/question_00387_pair_intuitive_paragraph_pool.png)

### 8.3 `question_00037`：低探索 / 单路线基线

> A regular pentagon is rotated counterclockwise about its center. What is the minimum number of degrees it must be rotated until it coincides with its original position?

#### 同一路线：A0 vs A2 （段落数 4 vs 6）

![](plots_paragraph_pool_10bin_qprog_centered/question_00037_pairtraj_paragraph_pool_0.png)

#### 语义略变但仍同路：A0 vs A3 （段落数 4 vs 4）

![](plots_paragraph_pool_10bin_qprog_centered/question_00037_pairtraj_paragraph_pool_1.png)

![](plots_paragraph_pool_10bin_qprog_centered/question_00037_pair_intuitive_paragraph_pool.png)

## 9. 这对 intrinsic reward 的意义

这次扩到 500 题并把距离改成 `\n\n` 段落 mean-pool 口径以后，reward 的解释会更贴近“动作组合”这个概念：

- `trajectory distance matrix` 负责刻画组内 rollout 之间的段落级动作差异。
- 这类差异既可能来自不同方法，也可能只是同方法下不同的段落组织与检查顺序。
- `classifier(prefix)` 负责判断这条探索到当前段落进度为止是否仍有效，而不是负责定义探索本身。

如果把这页结论直接压成一个可训练的 reward 公式，我依然推荐写成：

$$
D_{ij}=d_{traj}(i,j)
$$

$$
s_i=\frac{1}{G-1}\sum_{j\neq i}D_{ij}
$$

$$
G_i=\mathrm{mean}_{0\le p\le 1.0}P(\text{最终正确}\mid \text{当前 prefix}_i(p))
$$

$$
r_i^{int}=z_{\mathrm{group}}(s_i)\cdot \mathrm{stopgrad}(G_i)
$$

只是这里的 progress 不再是固定 token 比例，而是“对齐到统一 progress 网格的段落 pooled state 序列”。

> 在同一道题的一组 rollout 里，某条正确轨迹是否在段落级动作上相对于组内其他正确轨迹持续保持一条非重复的有效 hidden route，依然是最值得奖励的探索。

<!-- ORDERING_STAGE_SECTION_START -->
## 附：`pair_type_ordering` 到底在比什么

当前这份 `22 hidden paragraph pool 10bin q-progress centered 版` 报告里的 `pair_type_ordering` 不是要求整条曲线每一个 progress 点都满足不等式，也不是直接比较某两条 rollout 的整条轨迹长度。

它的计算顺序是：

1. 先在每一道题内部，分别求三类 pair 的题内均值曲线。
2. 再把某一段 progress 上的均值压成题级标量。
3. 对每一道题判断不等式是否成立：成立记 `1`，不成立记 `0`。
4. 最后对可比较题求平均，得到“有多少题成立”的比例。

这里三条比较分别是：

- 橙色：`同方法不同走法 > 同方法同走法`
- 红色：`不同方法 > 同方法`
- 绿色：额外观察，`不同方法 > 同方法不同走法`

为了避免“旧图到底是按整条还是按中后段在比较”的歧义，下面新增一张更直接的图：把整条、前段、中段、后段分别做同样的题内比较，再统计成立比例。

![](plots_paragraph_pool_10bin_qprog_centered/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 68.4% | 77.2% | 60.3% |
| 前段 | 59.5% | 65.9% | 54.0% |
| 中段 | 60.0% | 77.2% | 68.3% |
| 后段 | 60.9% | 58.5% | 47.6% |

这张图更适合汇报，因为它直接回答：规律是只在后段成立，还是前中后都大体成立。
<!-- ORDERING_STAGE_SECTION_END -->
