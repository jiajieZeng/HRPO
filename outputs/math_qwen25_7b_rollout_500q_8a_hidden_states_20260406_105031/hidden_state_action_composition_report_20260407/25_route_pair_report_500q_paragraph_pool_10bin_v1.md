# 500 题 Path 二分类 Pair 曲线报告（`\n\n` 段落 mean-pool 版，v1）

这份报告把原先的三类 pair 定义压成了一个更直接的二分类版本：只区分 `Same Path` 和 `Different Path`。

这里的 path 只由 hidden cluster 决定：

- `Same Path`：两条正确 rollout 落在同一个 hidden cluster。
- `Different Path`：两条正确 rollout 落在不同 hidden cluster。

也就是说，所有跨 cluster 的正确 rollout pair，在这份报告里统一归入 `Different Path`。

这版仍然提供完整资产：

- 报告文档：`25_route_pair_report_500q_paragraph_pool_10bin_v1.md`
- 图目录：`plots_route_pair_10bin_v1/`
- 绘图数值：`report_data/route_pair_report_500q_paragraph_pool_10bin_v1/`
- 生成脚本：`scripts/generate_route_pair_report_500q_paragraph_pool_10bin_v1.py`
- 复绘脚本：`scripts/plot_route_pair_report_500q_paragraph_pool_10bin_v1.py`

## 1. 统计口径

| 量 | 数值 |
| --- | --- |
| 进入 path pair 统计的题数 | 500 |
| 全量 rollout 数 | 4000 |
| 正确 rollout 数 | 2806 |
| 自动成多簇的正确题数 | 223 |
| 正确 rollout 平均段落数 | 8.348 |
| 正确 rollout 段落数中位数 | 7.000 |
| 正确 rollout 段落数范围 | 1 - 49 |
| 全部 rollout 真实段落数均值 | 8.707 |
| 全部 rollout 真实段落数中位数 | 8.000 |

和 semantic 三分类版不同，这里 path 统计不再依赖 `method_family` 标签，因此全部 `500` 题都可以直接进入 path-only 统计。

## 2. 段落对齐与 hidden 序列构造

- 先把文本里的字面量 `\n` 还原成真实换行。
- 再按空段 `\n\s*\n+` 切成段落。
- token 侧把 `Ċ` 和字面量 `\n` 都统一看成换行，只在累计至少两个换行时切段。
- 每段内部对对应 token hidden states 做 mean pool。
- 再把段落级 hidden 序列重采样到统一的 `10` 个 normalized progress 点。

这套修正后，在全 `4000` 条 rollout 上，token 侧段落数与文本侧真实段落数的 exact-match 是 `99.3%`，MAE 是 `0.020`；只看正确 rollout，则 exact-match 是 `99.3%`，MAE 是 `0.023`。

![](plots_route_pair_10bin_v1/paragraph_count_histogram.png)

## 3. Same Path vs Different Path

![](plots_route_pair_10bin_v1/labeled500_route_pair_curves.png)

图中的阴影带表示 `均值 ± 1 标准差`。

这张图最直接回答的问题是：在统一的段落进度上，不同路线之间的 latent-space 距离，是否整体高于同一路线内部的扰动。

## 3.1 先题内平均，再跨题平均

![](plots_route_pair_10bin_v1/labeled500_route_pair_curves_question_avg.png)

这张图先在题内求 `Same Path` / `Different Path` 的均值曲线，再把题当作单位跨题平均。当前阴影画的是 `均值 ± 1 标准差`，不是方差。

更适合作为论文主图的是下面这张：每个 progress 点都画 `across prompts` 的 `95% CI`，而不是 `std`。

![](plots_route_pair_10bin_v1/labeled500_route_pair_curves_question_avg_ci95.png)

Caption: For each prompt, we first compute the average pairwise latent distance for same-path and different-path trajectory pairs, and then average these values across prompts. Shaded regions denote 95% confidence intervals over prompts.

如果希望弱化重尾题目的影响，可以改看分位数区间版：阴影改成跨题的 `q25-q75`。

![](plots_route_pair_10bin_v1/labeled500_route_pair_curves_question_avg_iqr.png)

## 3.2 逐 progress 的题内成立率

![](plots_route_pair_10bin_v1/labeled500_route_ordering_fraction_curve.png)

这里统计的是：在每个 progress 点上，有多少题满足 `Different Path > Same Path`。

## 3.3 题内 gap 曲线

![](plots_route_pair_10bin_v1/labeled500_route_gap_curve.png)

这里直接画 `Different Path - Same Path`，方便弱化不同题目绝对尺度的差异。

最适合回答核心问题的是下面这张 `within-prompt gap + 95% CI`：

![](plots_route_pair_10bin_v1/labeled500_within_prompt_gap_curve_ci95.png)

Caption: We report the within-prompt separation gap between different-path and same-path trajectory pairs. Shaded regions denote 95% confidence intervals over prompts.

把它显式写成 `within-prompt gap`，就是每道题内先算 `Different Path - Same Path`，再跨题聚合。下面这张图的阴影也改成 `q25-q75`：

![](plots_route_pair_10bin_v1/labeled500_within_prompt_gap_curve_iqr.png)

## 4. 标量摘要

![](plots_route_pair_10bin_v1/labeled500_route_pair_summary.png)

| Path 类型 | Pair 数 | 前段均值 | 中后段均值 | 后段均值 | 终点均值 |
| --- | --- | --- | --- | --- | --- |
| 同 Path | 5574 | 0.138 | 0.164 | 0.158 | 0.0871 |
| 不同 Path | 3348 | 0.154 | 0.172 | 0.157 | 0.0732 |

- `Same Path` 中后段均值：`0.164`
- `Different Path` 中后段均值：`0.172`

## 5. 题内排序在多少题上成立

![](plots_route_pair_10bin_v1/labeled500_route_pair_ordering.png)

| 检验 | 可比较题数 | 成立占比 |
| --- | --- | --- |
| Different Path > Same Path | 223 | 66.8% |

进一步把整条、前段、中段、后段分开统计：

![](plots_route_pair_10bin_v1/labeled500_route_pair_ordering_stage_bars.png)

| 阶段 | Different Path > Same Path |
| --- | --- |
| 整条 | 65.5% |
| 前段 | 56.5% |
| 中段 | 63.7% |
| 后段 | 59.6% |

## 6. 与全局几何分离余量的对应

![](plots_route_pair_10bin_v1/global_within_between_gap_curve.png)

这张双 panel 图当前的阴影同样是 `均值 ± 1 标准差`。

如果还是希望保留这组 `same/different` 双 panel，对应的 `95% CI over prompts` 版本如下：

![](plots_route_pair_10bin_v1/global_within_between_gap_curve_ci95.png)

对应的分位数区间版如下：

![](plots_route_pair_10bin_v1/global_within_between_gap_curve_iqr.png)

在几何层面，`223` 道多簇正确题的中后段分离余量均值是 `0.021`，正值占比是 `66.8%`。

因此 path-only 版本的核心结论可以直接表述成：只要正确 rollout 在 hidden cluster 上真正分叉为不同 path，它们的段落级 latent-space 距离通常就会高于同一路径内部的扰动。

## 7. 几道题内二分类曲线例子

### `question_00442` 题内二分类均值曲线

![](plots_route_pair_10bin_v1/question_00442_route_binary_question_curve.png)

### `question_00487` 题内二分类均值曲线

![](plots_route_pair_10bin_v1/question_00487_route_binary_question_curve.png)

### `question_00161` 题内二分类均值曲线

![](plots_route_pair_10bin_v1/question_00161_route_binary_question_curve.png)

## 8. 三道经典题的 path 例子

### 8.1 `question_00405`：明显的多路径例子

> If no one shares an office, in how many ways can 3 people be assigned to 5 different offices? (Each person gets exactly one office).

#### 同一路径：A0 vs A5 （段落数 7 vs 7）

![](plots_route_pair_10bin_v1/question_00405_route_pairtraj_pca3d_0.png)

#### 不同路径：A0 vs A1 （段落数 7 vs 8）

![](plots_route_pair_10bin_v1/question_00405_route_pairtraj_pca3d_1.png)

![](plots_route_pair_10bin_v1/question_00405_route_pair_intuitive.png)

#### 代表 rollout 标签表

| Rollout | Cluster | Style | Detail | Tokens | LLM 摘要 |
| --- | --- | --- | --- | --- | --- |
| A0 | A | standard | 3 | 255 | 按人依次分配办公室，使用5×4×3的连乘计数。 |
| A1 | B | detailed | 4 | 278 | 先选出3个办公室，再把3个人排列进去，按组合乘排列计数。 |
| A5 | A | standard | 3 | 227 | 按人依次分配办公室，使用5×4×3的连乘计数。 |

#### 代表 rollout 文本

#### A0 | cluster=A | style=standard | detail=3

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

#### A1 | cluster=B | style=detailed | detail=4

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

#### A5 | cluster=A | style=standard | detail=3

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

### 8.2 `question_00387`：同题内出现不同路径的例子

> If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

#### 同一路径：A0 vs A1 （段落数 6 vs 6）

![](plots_route_pair_10bin_v1/question_00387_route_pairtraj_pca3d_0.png)

#### 不同路径：A0 vs A2 （段落数 6 vs 7）

![](plots_route_pair_10bin_v1/question_00387_route_pairtraj_pca3d_1.png)

![](plots_route_pair_10bin_v1/question_00387_route_pair_intuitive.png)

#### 代表 rollout 标签表

| Rollout | Cluster | Style | Detail | Tokens | LLM 摘要 |
| --- | --- | --- | --- | --- | --- |
| A0 | A | detailed | 5 | 260 | 将 $x=-2$ 代入函数后逐步化简，计算平方、乘法并求和得到结果。 |
| A1 | A | detailed | 5 | 248 | 将 $x=-2$ 代入函数并按顺序计算平方、乘法、加减，得到结果。 |
| A2 | B | detailed | 5 | 313 | 先代入 $x=-2$，再分开计算平方与两次乘法，最后按顺序求和。 |

#### 代表 rollout 文本

#### A0 | cluster=A | style=detailed | detail=5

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

#### A1 | cluster=A | style=detailed | detail=5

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

#### A2 | cluster=B | style=detailed | detail=5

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

### 8.3 `question_00037`：单路径基线例子

> A regular pentagon is rotated counterclockwise about its center. What is the minimum number of degrees it must be rotated until it coincides with its original position?

这题所有正确 rollout 都落在同一个 cluster，因此它只作为单路径基线，不展示 `Different Path` 正例。

#### 同一路径：A0 vs A2 （段落数 4 vs 6）

![](plots_route_pair_10bin_v1/question_00037_route_pairtraj_pca3d_0.png)

#### 同路径变体：A0 vs A3 （段落数 4 vs 4）

![](plots_route_pair_10bin_v1/question_00037_route_pairtraj_pca3d_1.png)

![](plots_route_pair_10bin_v1/question_00037_route_pair_intuitive.png)

#### 代表 rollout 标签表

| Rollout | Cluster | Style | Detail | Tokens | LLM 摘要 |
| --- | --- | --- | --- | --- | --- |
| A0 | A | standard | 3 | 204 | 利用正五边形的旋转对称性，直接用360°除以5得到最小旋转角。 |
| A2 | A | standard | 3 | 234 | 利用正五边形的旋转对称性，直接用360°除以5得到最小旋转角。 |
| A3 | A | standard | 3 | 219 | 先列出正五边形所有旋转对称角，再从中取最小的非零角72°。 |

#### 代表 rollout 文本

#### A0 | cluster=A | style=standard | detail=3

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

#### A2 | cluster=A | style=standard | detail=3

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

#### A3 | cluster=A | style=standard | detail=3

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

## 9. 对 intrinsic reward 的解释

如果不再强调语义方法标签，而只强调 path，本页结论可以压成更干净的训练解释：

- `Same Path` 表示组内扰动。
- `Different Path` 表示 hidden 轨迹已经真正分叉。
- reward 更应该奖励“在保持正确性的前提下，持续走出不同 path”的探索。

这时最自然的叙述不再是“方法多样性”，而是“有效路线多样性”。

