# 500 题语义版 Pair 曲线报告（0.1 长度分段版）

这份文档只做一件事：把 `09_semantic_pair_report_500q.md` 的语义三分类改成 `0.1` 长度分段口径，再扩成真正的 `500` 题版本。

这里的口径是：

- 每道题把 `8` 个 rollout 一起送进 LLM，统一标注 `method_family`。
- 只在正确 rollout 之间做 pair。
- pair 类型分三类：
  - `同方法同走法`：`method_family` 相同，hidden cluster 也相同。
  - `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。
  - `不同方法`：`method_family` 不同。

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

所以这次不再是 `24` 道题语义样本的趋势图，而是把 method family 的语义层直接扩到了整批 500 题。

这批里有极少数题因为 LLM 返回缺标签而被自动跳过，不进入三类 pair 统计。当前实际跳过的是：

- `question_00082`：缺失 `A1, A2, A3, A4, A5, A7` 的语义标签

## 2. 500 题语义 pair 的 progress 曲线

![](plots_progress01/labeled500_pair_type_curves_progress01.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

这张图现在对应的是全量 `500` 题标注后的正确 pair。它回答的是：在真正扩到 500 题后，hidden distance 的三层结构还成不成立。

- `同方法同走法` 最低，说明同一路线内主要是小扰动。
- `同方法不同走法` 更高，说明组织方式 / 动作组合的变化已经能稳定拉开 hidden route。
- `不同方法` 最高，说明高层程序变化通常会带来更大的整体分离。

但这张图仍然是把所有 pair 直接混在一起平均，所以会受不同题目尺度不同的影响。下面几张新图专门改成“先题内比较，再跨题汇总”的口径。

## 2.1 先看题内均值曲线，再跨题平均

![](plots_progress01/labeled500_pair_type_curves_question_avg_progress01.png)

这张图不是直接把所有 pair 混起来平均，而是：

- 先在每道题内部，分别求三类 pair 的题内均值曲线。
- 再把“题”作为单位做跨题平均。

这样就避免了某些 pair 数量特别多的题把总体趋势压歪，也更符合“先题内比较，再全部加起来”的口径。

## 2.2 逐 progress 看：有多少题满足题内不等式

![](plots_progress01/labeled500_ordering_fraction_curve_progress01.png)

这张图最重要。它在每个 progress 点上都先做题内比较，再统计成立比例：

- 橙线：有多少题满足 `同方法不同走法 > 同方法同走法`
- 红线：有多少题满足 `不同方法 > 同方法`
- 绿线：额外展示，有多少题满足 `不同方法 > 同方法不同走法`

如果你要展示“这种规律不是平均出来的幻觉，而是逐题里经常成立”，这张图比原始均值曲线更硬。

## 2.3 直接看题内 gap，而不是看原始距离

![](plots_progress01/labeled500_question_internal_gap_curve_progress01.png)

这里把题内差值直接画出来：

- `gap1 = 同方法不同走法 - 同方法同走法`
- `gap2 = 不同方法 - 同方法`

这样每道题都会先减掉自己的基线距离，弱化“不同题本身距离尺度不同”这个问题。

## 3. 500 题语义 pair 的标量摘要

![](plots_progress01/labeled500_pair_type_summary_progress01.png)

| Pair 类型 | Pair 数 | 前段均值 | 中后段均值 | 后段均值 | 终点均值 |
| --- | --- | --- | --- | --- | --- |
| 同方法同走法 | 4776 | 0.478 | 0.559 | 0.483 | 0.0074 |
| 同方法不同走法 | 2802 | 0.526 | 0.603 | 0.526 | 0.0065 |
| 不同方法 | 1329 | 0.520 | 0.594 | 0.522 | 0.0100 |

这张表最值得看的还是中后段：

- `同方法同走法`：`0.559`
- `同方法不同走法`：`0.603`
- `不同方法`：`0.594`

如果第二类已经明显高于第一类，就说明“组织方式差异本身就是探索”这个观点在 500 题上成立，而不只是个别例子。

更关键的是，这里 `同方法不同走法` 的中后段均值 `0.603` 甚至略高于 `不同方法` 的 `0.594`。这说明在 500 题总体上，最稳定的分叉并不是“换方法一定最远”，而是“同方法下的新动作组合已经足够把 hidden route 稳定拉开”。

## 4. 不只看均值：逐题排序在多少题里成立

![](plots_progress01/labeled500_pair_type_ordering_progress01.png)

| 检验 | 可比较题数 | 成立占比 |
| --- | --- | --- |
| 同方法不同走法 > 同方法同走法 | 215 | 94.4% |
| 不同方法 > 同方法 | 123 | 69.9% |
| 额外：不同方法 > 同方法不同走法 | 63 | 42.9% |

这一步比只看均值更硬。因为它直接问：

- 逐题来看，动作组合差异是不是经常真的比同路扰动更远？
- 逐题来看，不同方法是不是经常又比动作组合差异更远？

从这组数里可以直接读出两个结论：

- 第一条几乎总成立：`94.4%`。这说明“同方法不同走法”几乎总比“同方法同走法”更远。
- 第二条只成立 `42.9%`。这说明在数学题里，“不同方法”并不稳定地比“同方法不同走法”更远。

所以更准确的说法不是“方法探索最强，组织探索次之”，而是：

> **在 500 题上，最稳定、最普遍的探索形态其实是同方法下的新动作组合。**

这和上面的逐 progress 成立率曲线是统一的：橙线如果长期高于 `0.5` 甚至接近 `1.0`，说明“同方法不同走法 > 同方法同走法”不是局部现象，而是大量题目都成立。

## 5. 这和 500 题几何规律怎么对上

![](plots_progress01/global_within_between_gap_curve_progress01.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

几何层面，500 题里 `223` 道多簇正确题的中后段分离余量均值是 `0.069`，正值占比是 `96.0%`。

语义层面，这次的 500 题标注又告诉我们：这种分离并不只对应“完全不同的方法”，还大量对应“同方法下的不同动作组合”。而且从逐题排序看，后者比前者更稳定。

所以更准确的表述应该是：

> hidden exploration 在数学题里，经常不是‘换一套大方法’，而是‘沿同一高层方法走出新的动作组合路线’；而且后者在 500 题上更稳定。

## 6. 先看几道题内三类均值曲线

下面这几张图都只做一件事：在**单题内部**把三类 pair 的题内均值曲线画出来。这样可以直观看到“单题内到底有没有分层”，而不是只看全局平均。

### `question_00442` 题内三类均值曲线

![](plots_progress01/question_00442_tri_type_question_curve_progress01.png)

如果一题内部就能看到 `同方法同走法` 最低、`同方法不同走法` 更高、`不同方法` 再更高，那么这题就是很强的“题内先成立”的证据。

### `question_00487` 题内三类均值曲线

![](plots_progress01/question_00487_tri_type_question_curve_progress01.png)

如果一题内部就能看到 `同方法同走法` 最低、`同方法不同走法` 更高、`不同方法` 再更高，那么这题就是很强的“题内先成立”的证据。

### `question_00161` 题内三类均值曲线

![](plots_progress01/question_00161_tri_type_question_curve_progress01.png)

如果一题内部就能看到 `同方法同走法` 最低、`同方法不同走法` 更高、`不同方法` 再更高，那么这题就是很强的“题内先成立”的证据。

## 7. 三道经典题仍然只作为例子，不再承担全局结论

下面三道题现在只负责帮助直观理解，不再承担“全局趋势证明”的责任。全局趋势已经由前面的 `500` 题图和表给出。

### 7.1 `question_00405`：方法级探索强正例

> If no one shares an office, in how many ways can 3 people be assigned to 5 different offices? (Each person gets exactly one office).

#### 同一路线：A0 vs A5

![](plots_progress01/question_00405_pairtraj_0.png)

#### 不同方法：A0 vs A1

![](plots_progress01/question_00405_pairtraj_1.png)

![](plots_progress01/question_00405_pair_intuitive.png)

### 7.2 `question_00387`：同方法内的动作组合探索强正例

> If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

#### 同一路线：A0 vs A1

![](plots_progress01/question_00387_pairtraj_0.png)

#### 同方法不同走法：A0 vs A2

![](plots_progress01/question_00387_pairtraj_1.png)

![](plots_progress01/question_00387_pair_intuitive.png)

### 7.3 `question_00037`：低探索 / 单路线基线

> A regular pentagon is rotated counterclockwise about its center. What is the minimum number of degrees it must be rotated until it coincides with its original position?

#### 同一路线：A0 vs A2

![](plots_progress01/question_00037_pairtraj_0.png)

#### 语义略变但仍同路：A0 vs A3

![](plots_progress01/question_00037_pairtraj_1.png)

![](plots_progress01/question_00037_pair_intuitive.png)

## 8. 这对 intrinsic reward 的意义

这次扩到 500 题以后，reward 的解释更清楚了：

- `Whole NN` 奖励的是组内不要塌成复制品。
- `Local MidLate 2NN` 奖励的是中后段走出替代路线。
- 这条替代路线既可能是不同方法，也可能只是同方法下的新动作组合。
- `classifier(prefix)` 负责判断这条探索到当前为止是否仍有效，而不是负责定义探索本身。

因此，如果你后面做 GRPO，这里最值得奖励的不是“最长”或者“最远终点”，而是：

> 在同一道题的一组 rollout 里，某条正确轨迹是否在中后段持续走出一条新的有效动作组合路线。

<!-- ORDERING_STAGE_SECTION_START -->
## 附：`pair_type_ordering` 到底在比什么

当前这份 `16 hidden progress0.1 版` 报告里的 `pair_type_ordering` 不是要求整条曲线每一个 progress 点都满足不等式，也不是直接比较某两条 rollout 的整条轨迹长度。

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

![](plots_progress01/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 99.5% | 78.0% | 31.7% |
| 前段 | 84.2% | 62.6% | 39.7% |
| 中段 | 75.3% | 61.8% | 46.0% |
| 后段 | 89.8% | 65.9% | 39.7% |

这张图更适合汇报，因为它直接回答：规律是只在后段成立，还是前中后都大体成立。
<!-- ORDERING_STAGE_SECTION_END -->
