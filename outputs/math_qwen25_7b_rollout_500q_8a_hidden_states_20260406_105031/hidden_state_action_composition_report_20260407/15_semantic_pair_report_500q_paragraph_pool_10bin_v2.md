# 500 题语义版 Pair 曲线报告（`\n\n` 段落 mean-pool 版，v2）

这份文档保留 `15_semantic_pair_report_500q_paragraph_pool_10bin.md` 的分析骨架和统计口径，只做三类输出层增强：

- 全部图片重绘成更柔和的配色。
- 经典例题里的 PCA 轨迹图统一换成 3D shared PCA。
- 经典例题对应的 rollout 文本直接写进报告。

同时，这一版把所有画图所需数值单独保存到 `report_data/semantic_pair_report_500q_paragraph_pool_10bin_v2/`，并把复绘脚本保存为 `scripts/plot_semantic_pair_report_500q_paragraph_pool_10bin_v2.py`。

新的口径与旧版 15 一致：

- 每道题把 `8` 个 rollout 一起送进 LLM，统一标注 `method_family`。
- 只在正确 rollout 之间做 pair。
- pair 类型分三类：
- `同方法同走法`：`method_family` 相同，hidden cluster 也相同。
- `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。
- `不同方法`：`method_family` 不同。
- 每条回答先在文本侧把字面量 `\n` 还原成换行，再按空段切分；每一段内部对对应 token hidden states mean pool；再把段落级 hidden state 序列对齐到统一的 `10` 个 normalized progress 点。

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

这次不是把 24 道题的趋势图简单重画一遍，而是直接在 500 题全量语义标签上，用 `\n\n` 段落 mean-pool distance 重新统计三类 pair。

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

所以这版曲线的横轴不是“第几段”，而是“段落进度比例”；纵轴是在该段落进度下，对应段落 pooled hidden state 之间的距离。

![](plots_paragraph_pool_10bin_v2/paragraph_count_histogram.png)

## 3. 500 题语义 pair 的 progress 曲线

![](plots_paragraph_pool_10bin_v2/labeled500_pair_type_curves_paragraph_pool.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

这张图对应的是全量 500 题标注后的正确 pair，只是距离口径改成了“先按 `\n\n` 分段，再在对齐后的段落 pooled state 上比较”。

- `同方法同走法` 最低，说明同一路线内主要是小扰动。
- `同方法不同走法` 更高，说明组织方式 / 动作组合的变化在段落级动作上也能稳定拉开 hidden route。
- `不同方法` 的高度则告诉我们，高层方法变化在段落级 pooled 口径下还有多强。

但直接把所有 pair 混在一起平均，还是会受不同题目距离尺度不同的影响。下面三张图都改成“先题内比较，再跨题汇总”的口径。

## 3.1 先题内平均，再跨题平均

![](plots_paragraph_pool_10bin_v2/labeled500_pair_type_curves_question_avg_paragraph_pool.png)

## 3.2 每个 progress 点上，有多少题满足题内不等式

![](plots_paragraph_pool_10bin_v2/labeled500_ordering_fraction_curve_paragraph_pool.png)

这张图逐 progress 统计题内不等式成立率，更能说明“规律不是平均幻觉”。

## 3.3 直接画题内 gap

![](plots_paragraph_pool_10bin_v2/labeled500_question_internal_gap_curve_paragraph_pool.png)

这里直接看 `gap1` 和 `gap2`，弱化不同题目绝对距离尺度不同的问题。

## 4. 500 题语义 pair 的标量摘要

![](plots_paragraph_pool_10bin_v2/labeled500_pair_type_summary_paragraph_pool.png)

| Pair 类型 | Pair 数 | 前段均值 | 中后段均值 | 后段均值 | 终点均值 |
| --- | --- | --- | --- | --- | --- |
| 同方法同走法 | 4776 | 0.135 | 0.160 | 0.155 | 0.0858 |
| 同方法不同走法 | 2802 | 0.152 | 0.167 | 0.153 | 0.0699 |
| 不同方法 | 1329 | 0.158 | 0.193 | 0.177 | 0.0916 |

这张表最值得看的还是中后段：

- `同方法同走法`：`0.160`
- `同方法不同走法`：`0.167`
- `不同方法`：`0.193`

## 5. 不只看均值：逐题排序在多少题里成立

![](plots_paragraph_pool_10bin_v2/labeled500_pair_type_ordering_paragraph_pool.png)

| 检验 | 可比较题数 | 成立占比 |
| --- | --- | --- |
| 同方法不同走法 > 同方法同走法 | 215 | 64.7% |
| 不同方法 > 同方法 | 123 | 60.2% |
| 额外：不同方法 > 同方法不同走法 | 63 | 63.5% |

## 6. 这和 500 题几何规律怎么对上

![](plots_paragraph_pool_10bin_v2/global_within_between_gap_curve_paragraph_pool.png)

几何层面，在段落 mean-pool distance 口径下，500 题里 `223` 道多簇正确题的中后段分离余量均值是 `0.021`，正值占比是 `66.8%`。

## 7. 几道题内三类均值曲线例子

### `question_00442` 题内三类均值曲线

![](plots_paragraph_pool_10bin_v2/question_00442_tri_type_question_curve_paragraph_pool.png)

### `question_00487` 题内三类均值曲线

![](plots_paragraph_pool_10bin_v2/question_00487_tri_type_question_curve_paragraph_pool.png)

### `question_00161` 题内三类均值曲线

![](plots_paragraph_pool_10bin_v2/question_00161_tri_type_question_curve_paragraph_pool.png)

## 8. 三道经典题的 3D PCA 与 rollout 文本

下面三道题继续只承担直观解释作用，但这次把 pair 的 shared PCA 改成 3D，并把代表 rollout 文本直接附上，方便把几何图和真实文本动作对应起来。

这些 3D PCA 图都使用 `prompt-start + paragraph pooled states` 的共享 PCA。

### 8.1 `question_00405`：方法级探索强正例

> If no one shares an office, in how many ways can 3 people be assigned to 5 different offices? (Each person gets exactly one office).

#### 同一路线：A0 vs A5 （段落数 7 vs 7）

![](plots_paragraph_pool_10bin_v2/question_00405_pairtraj_pca3d_0.png)

#### 不同方法：A0 vs A1 （段落数 7 vs 8）

![](plots_paragraph_pool_10bin_v2/question_00405_pairtraj_pca3d_1.png)

![](plots_paragraph_pool_10bin_v2/question_00405_pair_intuitive_paragraph_pool.png)

#### 代表 rollout 标签表

| Rollout | Cluster | Method family | Style | Detail | Tokens | LLM 方法摘要 |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | A | direct_permutation_counting | standard | 3 | 255 | 按人依次分配办公室，使用5×4×3的连乘计数。 |
| A1 | B | choose_then_permute | detailed | 4 | 278 | 先选出3个办公室，再把3个人排列进去，按组合乘排列计数。 |
| A5 | A | direct_permutation_counting | standard | 3 | 227 | 按人依次分配办公室，使用5×4×3的连乘计数。 |

#### 代表 rollout 文本

#### A0 | cluster=A | family=direct_permutation_counting | style=standard | detail=3

LLM 摘要：按人依次分配办公室，使用5×4×3的连乘计数。

```text
To solve this problem, we need to determine the number of ways to assign 3 people to 5 different
offices, where no one shares an office and each person gets exactly one office.

First, consider the assignment of the first person. There are 5 different offices available for
the first person to be assigned to. So, there are 5 choices for the first person.

Next, consider the assignment of the second person. Since no one can share an office, the second
person cannot be assigned to the office already taken by the first person. Therefore, there are
4 remaining offices available for the second person. So, there are 4 choices for the second
person.

Finally, consider the assignment of the third person. The third person cannot be assigned to the
offices already taken by the first and second persons. Therefore, there are 3 remaining offices
available for the third person. So, there are 3 choices for the third person.

To find the total number of ways to assign the 3 people to the 5 offices, we multiply the number
of choices for each person:

\[ 5 \times 4 \times 3 = 60 \]

Therefore, the answer is \boxed{60}.
```

#### A1 | cluster=B | family=choose_then_permute | style=detailed | detail=4

LLM 摘要：先选出3个办公室，再把3个人排列进去，按组合乘排列计数。

```text
To solve the problem of assigning 3 people to 5 different offices where no one shares an office,
we can follow these steps:

First, we need to choose 3 out of the 5 offices for the 3 people. The number of ways to choose 3
offices from 5 is given by the combination formula \( \binom{5}{3} \):

\[
\binom{5}{3} = \frac{5!}{3!(5-3)!} = \frac{5!}{3!2!} = \frac{5 \times 4}{2 \times 1} = 10
\]

Next, we need to assign the 3 people to the 3 chosen offices. The number of ways to assign 3
people to 3 offices is given by the permutation of 3 items, which is \( 3! \):

\[
3! = 3 \times 2 \times 1 = 6
\]

Therefore, the total number of ways to assign 3 people to 5 different offices is the product of
the number of ways to choose the offices and the number of ways to assign the people to those
offices:

\[
10 \times 6 = 60
\]

Therefore, the answer is \boxed{60}.
```

#### A5 | cluster=A | family=direct_permutation_counting | style=standard | detail=3

LLM 摘要：按人依次分配办公室，使用5×4×3的连乘计数。

```text
To solve the problem of assigning 3 people to 5 different offices where no one shares an office,
we need to follow these steps:

First, we select an office for the first person. Since there are 5 offices available, there are
5 choices for the first person.

Next, we select an office for the second person. Since one office has already been taken by the
first person, there are now 4 offices left. So, there are 4 choices for the second person.

Finally, we select an office for the third person. With two offices already taken, there are now
3 offices left. So, there are 3 choices for the third person.

To find the total number of ways to assign the 3 people to the 5 offices, we multiply the number
of choices for each person:

5 (choices for the first person) * 4 (choices for the second person) * 3 (choices for the third
person) = 5 * 4 * 3 = 60.

Therefore, the answer is \boxed{60}.
```

### 8.2 `question_00387`：同方法内的动作组合探索强正例

> If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

#### 同一路线：A0 vs A1 （段落数 6 vs 6）

![](plots_paragraph_pool_10bin_v2/question_00387_pairtraj_pca3d_0.png)

#### 同方法不同走法：A0 vs A2 （段落数 6 vs 7）

![](plots_paragraph_pool_10bin_v2/question_00387_pairtraj_pca3d_1.png)

![](plots_paragraph_pool_10bin_v2/question_00387_pair_intuitive_paragraph_pool.png)

#### 代表 rollout 标签表

| Rollout | Cluster | Method family | Style | Detail | Tokens | LLM 方法摘要 |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | A | substitution_evaluation | detailed | 5 | 260 | 将 $x=-2$ 代入函数后逐步化简，计算平方、乘法并求和得到结果。 |
| A1 | A | substitution_evaluation | detailed | 5 | 248 | 将 $x=-2$ 代入函数并按顺序计算平方、乘法、加减，得到结果。 |
| A2 | B | substitution_evaluation | detailed | 5 | 313 | 先代入 $x=-2$，再分开计算平方与两次乘法，最后按顺序求和。 |

#### 代表 rollout 文本

#### A0 | cluster=A | family=substitution_evaluation | style=detailed | detail=5

LLM 摘要：将 $x=-2$ 代入函数后逐步化简，计算平方、乘法并求和得到结果。

```text
To find the value of \( f(-2) \) for the function \( f(x) = 5x^2 + 3x + 4 \), we need to
substitute \( x = -2 \) into the function and simplify the expression step by step.

First, substitute \( x = -2 \) into the function:
\[ f(-2) = 5(-2)^2 + 3(-2) + 4. \]

Next, calculate \( (-2)^2 \):
\[ (-2)^2 = 4. \]
So, the expression becomes:
\[ f(-2) = 5(4) + 3(-2) + 4. \]

Now, perform the multiplication:
\[ 5(4) = 20, \]
\[ 3(-2) = -6. \]
So, the expression simplifies to:
\[ f(-2) = 20 - 6 + 4. \]

Finally, perform the addition and subtraction:
\[ 20 - 6 = 14, \]
\[ 14 + 4 = 18. \]

Therefore, the answer is \boxed{18}.
```

#### A1 | cluster=A | family=substitution_evaluation | style=detailed | detail=5

LLM 摘要：将 $x=-2$ 代入函数并按顺序计算平方、乘法、加减，得到结果。

```text
To find the value of \( f(-2) \) for the function \( f(x) = 5x^2 + 3x + 4 \), we will substitute
\( x = -2 \) into the function and simplify step by step.

First, substitute \( x = -2 \) into the function:
\[ f(-2) = 5(-2)^2 + 3(-2) + 4 \]

Next, calculate \( (-2)^2 \):
\[ (-2)^2 = 4 \]
So, the expression becomes:
\[ f(-2) = 5(4) + 3(-2) + 4 \]

Then, perform the multiplication:
\[ 5(4) = 20 \]
\[ 3(-2) = -6 \]
So, the expression is now:
\[ f(-2) = 20 - 6 + 4 \]

Finally, perform the addition and subtraction:
\[ 20 - 6 = 14 \]
\[ 14 + 4 = 18 \]

Therefore, the answer is \boxed{18}.
```

#### A2 | cluster=B | family=substitution_evaluation | style=detailed | detail=5

LLM 摘要：先代入 $x=-2$，再分开计算平方与两次乘法，最后按顺序求和。

```text
To find the value of \( f(-2) \) for the function \( f(x) = 5x^2 + 3x + 4 \), we need to
substitute \( x = -2 \) into the function and simplify.

First, substitute \( x = -2 \) into the function:
\[ f(-2) = 5(-2)^2 + 3(-2) + 4. \]

Next, calculate \( (-2)^2 \):
\[ (-2)^2 = 4. \]
So the expression becomes:
\[ f(-2) = 5(4) + 3(-2) + 4. \]

Now, multiply \( 5 \) by \( 4 \):
\[ 5 \cdot 4 = 20. \]
So the expression is now:
\[ f(-2) = 20 + 3(-2) + 4. \]

Then, multiply \( 3 \) by \( -2 \):
\[ 3 \cdot (-2) = -6. \]
So the expression becomes:
\[ f(-2) = 20 - 6 + 4. \]

Finally, perform the addition and subtraction from left to right:
\[ 20 - 6 = 14, \]
and then
\[ 14 + 4 = 18. \]

Therefore, the answer is \boxed{18}.
```

### 8.3 `question_00037`：低探索 / 单路线基线

> A regular pentagon is rotated counterclockwise about its center. What is the minimum number of degrees it must be rotated until it coincides with its original position?

#### 同一路线：A0 vs A2 （段落数 4 vs 6）

![](plots_paragraph_pool_10bin_v2/question_00037_pairtraj_pca3d_0.png)

#### 语义略变但仍同路：A0 vs A3 （段落数 4 vs 4）

![](plots_paragraph_pool_10bin_v2/question_00037_pairtraj_pca3d_1.png)

![](plots_paragraph_pool_10bin_v2/question_00037_pair_intuitive_paragraph_pool.png)

#### 代表 rollout 标签表

| Rollout | Cluster | Method family | Style | Detail | Tokens | LLM 方法摘要 |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | A | direct_symmetry | standard | 3 | 204 | 利用正五边形的旋转对称性，直接用360°除以5得到最小旋转角。 |
| A2 | A | direct_symmetry | standard | 3 | 234 | 利用正五边形的旋转对称性，直接用360°除以5得到最小旋转角。 |
| A3 | A | symmetry_enumeration | standard | 3 | 219 | 先列出正五边形所有旋转对称角，再从中取最小的非零角72°。 |

#### 代表 rollout 文本

#### A0 | cluster=A | family=direct_symmetry | style=standard | detail=3

LLM 摘要：利用正五边形的旋转对称性，直接用360°除以5得到最小旋转角。

```text
To determine the minimum number of degrees a regular pentagon must be rotated counterclockwise
about its center to coincide with its original position, we can follow these steps:

A regular pentagon has five equal sides and five equal angles. When the pentagon is rotated
about its center, it will coincide with itself at certain angles, which are multiples of the
angle formed by dividing the full circle (360 degrees) by the number of sides. Since a regular
pentagon has 5 sides, the smallest rotation that will bring it back to its original position is
a fraction of the full circle that corresponds to one side.

The rotation angle that brings the pentagon back to its original position is:
\[ \frac{360^\circ}{5} = 72^\circ. \]
This means that after rotating the pentagon by 72 degrees, it will be in a position that is
identical to its original position.

Therefore, the answer is \boxed{72}.
```

#### A2 | cluster=A | family=direct_symmetry | style=standard | detail=3

LLM 摘要：利用正五边形的旋转对称性，直接用360°除以5得到最小旋转角。

```text
To determine the minimum number of degrees a regular pentagon must be rotated counterclockwise
about its center to coincide with its original position, we need to consider the symmetry and
rotational properties of the pentagon.

A regular pentagon has five equal sides and five equal angles. When rotated, it has rotational
symmetry, meaning it looks the same after certain rotations. The key is to find the smallest
angle of rotation that will map the pentagon onto itself.

To find this angle, we consider the full rotation of 360 degrees. Since a regular pentagon has
five identical rotational symmetries, the angle of rotation that will map the pentagon onto
itself is given by dividing 360 degrees by the number of sides (or vertices) of the pentagon.

\[
\text{Angle of rotation} = \frac{360^\circ}{5} = 72^\circ
\]

Therefore, the minimum number of degrees the pentagon must be rotated counterclockwise to
coincide with its original position is 72 degrees.

Therefore, the answer is \boxed{72}.
```

#### A3 | cluster=A | family=symmetry_enumeration | style=standard | detail=3

LLM 摘要：先列出正五边形所有旋转对称角，再从中取最小的非零角72°。

```text
To determine the minimum number of degrees a regular pentagon must be rotated counterclockwise
about its center to coincide with its original position, we need to consider the symmetry of the
pentagon and the properties of rotation.

A regular pentagon has five equal sides and five equal angles. When rotated, it will match its
original position if the rotation angle is a multiple of the internal rotational symmetry of the
pentagon. The internal rotational symmetry is determined by the fact that a regular pentagon has
five rotational symmetries, corresponding to rotations by 0°, 72°, 144°, 216°, and 288°.

The minimum rotation angle that will bring the pentagon back to its original position is the
smallest non-zero angle among these symmetries, which is 72°. This is because 72° is the
smallest angle that, when repeated enough times, will cover all 360° in integer steps.

Therefore, the answer is \boxed{72}.
```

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

## 附：`pair_type_ordering` 到底在比什么

当前这份 `15 hidden paragraph pool 10bin v2` 报告里的 `pair_type_ordering` 不是要求整条曲线每一个 progress 点都满足不等式，也不是直接比较某两条 rollout 的整条轨迹长度。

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

![](plots_paragraph_pool_10bin_v2/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 64.2% | 63.4% | 57.1% |
| 前段 | 56.7% | 61.0% | 50.8% |
| 中段 | 64.7% | 67.5% | 60.3% |
| 后段 | 60.9% | 52.8% | 46.0% |

这张图更适合汇报，因为它直接回答：规律是只在后段成立，还是前中后都大体成立。
