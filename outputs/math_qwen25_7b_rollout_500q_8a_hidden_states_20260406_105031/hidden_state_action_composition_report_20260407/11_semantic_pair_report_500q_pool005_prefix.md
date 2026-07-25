# 500 题语义版 Pair 曲线报告（0.05 mean-pool prefix distance 版）

这份文档延续 `10_semantic_pair_report_500q_pool005.md` 的三类语义 pair 逻辑，但把 pair distance 的口径进一步改成了 prefix 版：**先把 response 按 progress 等长切成 `20` 个、每个长度 `0.05` 的 bin；每个 bin 内的 hidden states 先 mean pool；然后第 `k` 个 progress 点不再只看第 `k` 个 bin，而是把 `[0, 0.05*(k+1)]` 的所有 pooled bin 再做一次 prefix mean pool；最后在同一 prefix 上计算 pair cosine distance。**

这里的口径是：

- 每道题把 `8` 个 rollout 一起送进 LLM，统一标注 `method_family`。
- 只在正确 rollout 之间做 pair。
- pair 类型分三类：
- `同方法同走法`：`method_family` 相同，hidden cluster 也相同。
- `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。
- `不同方法`：`method_family` 不同。
- progress 曲线的第 `k` 个点对应 prefix `[0, 0.05*(k+1)]` 的 pooled prefix state。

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

这次不是把 24 道题的趋势图简单重画一遍，而是直接在 500 题全量语义标签上，用 0.05 mean-pool prefix distance 重新统计三类 pair。

这批里有极少数题因为 LLM 返回缺标签而被自动跳过，不进入三类 pair 统计。当前实际跳过的是：

- `question_00082`：缺失 `A1, A2, A3, A4, A5, A7` 的语义标签

## 2. 500 题语义 pair 的 progress 曲线

![](plots_pool005_prefix/labeled500_pair_type_curves_pool005_prefix.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

这张图现在对应的是全量 500 题标注后的正确 pair，只是距离口径改成了“先 0.05 mean pool，再按累计 prefix 比较”。

- `同方法同走法` 最低，说明同一路线内主要是小扰动。
- `同方法不同走法` 更高，说明组织方式 / 动作组合的变化已经能稳定拉开 hidden route。
- `不同方法` 的高度则告诉我们，高层方法变化在 pooled 口径下还有多强。

但直接把所有 pair 混在一起平均，还是会受不同题目距离尺度不同的影响。下面三张新图都改成“先题内比较，再跨题汇总”的口径。

## 2.1 先题内平均，再跨题平均

![](plots_pool005_prefix/labeled500_pair_type_curves_question_avg_pool005_prefix.png)

这张图先在每道题内部求三类 pair 的题内均值曲线，再把题当作单位跨题平均。

## 2.2 每个 progress 点上，有多少题满足题内不等式

![](plots_pool005_prefix/labeled500_ordering_fraction_curve_pool005_prefix.png)

这张图逐 progress 统计题内不等式成立率，更能说明“规律不是平均幻觉”。
这里保留两条主比较，并额外展示 `不同方法 > 同方法不同走法` 作为补充观察，不再讲 `full chain`。

prefix 版尤其要看这张图，因为 prefix pooling 会天然压平振幅。  
所以这里更重要的不是“值有多大”，而是“题内排序还成不成立”。

## 2.3 直接画题内 gap

![](plots_pool005_prefix/labeled500_question_internal_gap_curve_pool005_prefix.png)

这里直接看 `gap1` 和 `gap2`，弱化不同题目绝对距离尺度不同的问题。

这张图要重点看中后段：

- `gap1` 如果仍偏正，说明动作组合级探索没有被 prefix 平均抹掉。
- `gap2` 如果也偏正，说明方法级分化相对题内 `同方法` 基线还留着。

## 3. 500 题语义 pair 的标量摘要

![](plots_pool005_prefix/labeled500_pair_type_summary_pool005_prefix.png)

| Pair 类型 | Pair 数 | 前段均值 | 中后段均值 | 后段均值 | 终点均值 |
| --- | --- | --- | --- | --- | --- |
| 同方法同走法 | 4776 | 0.032 | 0.022 | 0.021 | 0.0203 |
| 同方法不同走法 | 2802 | 0.040 | 0.025 | 0.024 | 0.0230 |
| 不同方法 | 1329 | 0.048 | 0.044 | 0.043 | 0.0405 |

这张表最值得看的还是中后段：

- `同方法同走法`：`0.022`
- `同方法不同走法`：`0.025`
- `不同方法`：`0.044`

这一步回答的是：在先做 0.05 mean pool prefix 之后，稳定分叉到底更多体现为哪一类 pair。

所以 prefix 版不能只读“数值变小了”。更准确的读法是：量级被压平了，但层次关系是否还在。

## 4. 不只看均值：逐题排序在多少题里成立

![](plots_pool005_prefix/labeled500_pair_type_ordering_pool005_prefix.png)

| 检验 | 可比较题数 | 成立占比 |
| --- | --- | --- |
| 同方法不同走法 > 同方法同走法 | 215 | 72.6% |
| 不同方法 > 同方法 | 123 | 87.0% |
| 额外：不同方法 > 同方法不同走法 | 63 | 76.2% |

这一步比只看均值更硬，因为它直接问：在逐题层面，动作组合差异是不是仍然比同路扰动更远；而不同方法又是不是稳定地再远一层。

上面的成立率曲线如果在大部分 progress 点上都维持较高，就说明这个规律不是靠少数极端题拉出来的。

这版的主要结论是：

- 动作组合级探索还在。
- 方法级分化相对 `同方法` 基线也还在。
- 但 prefix 会让“不同方法 vs 同方法不同走法”的差别没有 0.05 mean-pool 版那么锋利。

## 5. 这和 500 题几何规律怎么对上

![](plots_pool005_prefix/global_within_between_gap_curve_pool005_prefix.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

几何层面，在 0.05 mean-pool prefix distance 口径下，500 题里 `223` 道多簇正确题的中后段分离余量均值是 `0.007`，正值占比是 `75.3%`。

语义层面，这次的 500 题标注告诉我们：这种分离不仅可能对应完全不同的方法，也经常对应同方法下的新动作组合。

## 6. 几道题内三类均值曲线例子

### `question_00442` 题内三类均值曲线

![](plots_pool005_prefix/question_00442_tri_type_question_curve_pool005_prefix.png)

这张图只看单题内部。如果一题内已经能看到三层分化，那它就是“先题内成立，再扩到 500 题”的直接证据。

### `question_00487` 题内三类均值曲线

![](plots_pool005_prefix/question_00487_tri_type_question_curve_pool005_prefix.png)

这张图只看单题内部。如果一题内已经能看到三层分化，那它就是“先题内成立，再扩到 500 题”的直接证据。

### `question_00161` 题内三类均值曲线

![](plots_pool005_prefix/question_00161_tri_type_question_curve_pool005_prefix.png)

这张图只看单题内部。如果一题内已经能看到三层分化，那它就是“先题内成立，再扩到 500 题”的直接证据。

## 7. 三道经典题仍然只作为例子，不再承担全局结论

下面三道题现在只负责帮助直观理解，不再承担全局趋势证明的责任。

### 7.1 `question_00405`：方法级探索强正例

> If no one shares an office, in how many ways can 3 people be assigned to 5 different offices? (Each person gets exactly one office).

#### 同一路线：A0 vs A5

![](plots_pool005_prefix/question_00405_pairtraj_pool005_prefix_0.png)

#### 不同方法：A0 vs A1

![](plots_pool005_prefix/question_00405_pairtraj_pool005_prefix_1.png)

![](plots_pool005_prefix/question_00405_pair_intuitive_pool005_prefix.png)

### 7.2 `question_00387`：同方法内的动作组合探索强正例

> If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

#### 同一路线：A0 vs A1

![](plots_pool005_prefix/question_00387_pairtraj_pool005_prefix_0.png)

#### 同方法不同走法：A0 vs A2

![](plots_pool005_prefix/question_00387_pairtraj_pool005_prefix_1.png)

![](plots_pool005_prefix/question_00387_pair_intuitive_pool005_prefix.png)

### 7.3 `question_00037`：低探索 / 单路线基线

> A regular pentagon is rotated counterclockwise about its center. What is the minimum number of degrees it must be rotated until it coincides with its original position?

#### 同一路线：A0 vs A2

![](plots_pool005_prefix/question_00037_pairtraj_pool005_prefix_0.png)

#### 语义略变但仍同路：A0 vs A3

![](plots_pool005_prefix/question_00037_pairtraj_pool005_prefix_1.png)

![](plots_pool005_prefix/question_00037_pair_intuitive_pool005_prefix.png)

## 8. 这对 intrinsic reward 的意义

这次扩到 500 题并把距离改成 0.05 mean-pool prefix 口径以后，reward 的解释仍然是清楚的：

- `trajectory distance matrix` 负责刻画组内 rollout 之间的整体差异。
- 这类差异既可能来自不同方法，也可能只是同方法下的新动作组合。
- `classifier(prefix)` 负责判断这条探索到当前为止是否仍有效，而不是负责定义探索本身。

如果把这页结论直接压成一个可训练的 reward 公式，我更推荐写成：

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

这里每一项的含义最好直接写清楚：

- `D`：整条 trajectory 的两两距离矩阵；第 `i` 行就是 rollout `i` 和其他 rollout 的整体差异。
- `s_i`：把矩阵第 `i` 行对其他 rollout 取平均，得到 rollout `i` 的 sequence-level diversity 分数。
- `z_{\mathrm{group}}(\cdot)`：只在同一道题的同组 rollout 内做标准化，避免 reward 退化成跨题长度或难度差异。
- `G_i`：prefix classifier 给出的有效性 gate，表示这条轨迹从前到后整体看来仍可能通向正确答案的平均概率。
- `\mathrm{stopgrad}(G_i)`：让 classifier 只负责 gating，不反过来主导 novelty 这部分定义。

换成直白的话，这个 reward 的流程是：

1. 先把一组 rollout 的两两 hidden distance 排成矩阵。
2. 对第 `i` 条 rollout，看它和其他所有 rollout 的平均距离，得到它相对于组内其他轨迹的多样性分数。
3. 再用 classifier 判断这种整体分离是不是仍然有效。

这版先不再单独拆 `0.35-1.0` 的中后段 reward，而是直接把整条 trajectory 当主量。

如果后面证明中后段版本更稳，再从这个最小矩阵版往上加细分项会更清楚。

> 在同一道题的一组 rollout 里，某条正确轨迹是否相对于组内其他正确轨迹持续保持一条非重复的有效 hidden route，依然是最值得奖励的探索。

<!-- ORDERING_STAGE_SECTION_START -->
## 附：`pair_type_ordering` 到底在比什么

当前这份 `11 hidden pool005 prefix 版` 报告里的 `pair_type_ordering` 不是要求整条曲线每一个 progress 点都满足不等式，也不是直接比较某两条 rollout 的整条轨迹长度。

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

![](plots_pool005_prefix/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 76.3% | 84.6% | 73.0% |
| 前段 | 73.5% | 69.9% | 60.3% |
| 中段 | 75.3% | 84.6% | 71.4% |
| 后段 | 69.3% | 88.6% | 84.1% |

这张图更适合汇报，因为它直接回答：规律是只在后段成立，还是前中后都大体成立。
<!-- ORDERING_STAGE_SECTION_END -->

