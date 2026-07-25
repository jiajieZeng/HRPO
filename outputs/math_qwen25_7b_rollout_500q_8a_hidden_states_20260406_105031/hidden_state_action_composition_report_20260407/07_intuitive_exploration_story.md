# 更直观地看 Hidden Exploration：距离曲线、文本片段与 500 题规律

这份补充报告不再把 `ratio` 放在第一眼位置。

这里我换成三个更直观的量：

1. `同路距离`：同一个 hidden 路线簇内部，两条 rollout 在某个 progress 上有多远。
2. `异路距离`：不同 hidden 路线簇之间，两条 rollout 在某个 progress 上有多远。
3. `分离余量`：`异路距离 - 同路距离`。只要它大于 `0`，就说明“不同路线”确实比“同一路线内部波动”更远。

这样读者不用先理解 `Between / Within` 的比值，就能直接看懂：

- 如果两条轨迹本质一样，只是同一路线内的轻微波动，它们会一直贴得比较近。
- 如果它们在同一方法下换了动作顺序、拆步方式或中间检查方式，曲线会在中后段慢慢拉开。
- 如果它们连高层程序都换了，不同路线的距离通常更早、更明显地拉开。
- 经典题的轨迹图现在和 progress 口径完全对齐：先把整个 `prompt` 的 hidden states 做一次 mean pool，得到一个公共起点，再把每条 rollout 等长切成 `21` 段，每段做一次 mean pool，再做 PCA。

## 1. 500 题里，真正直观的全局图是什么

### 1.1 先看同路距离、异路距离和分离余量

![](plots/global_within_between_gap_curve.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`，不再使用四分位区间。

这张图只统计 `223` 道“正确 rollout 自动成多簇”的题。

公式放在这里，避免图和定义分开：

$$
\mathrm{SameRoute}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在同一正确簇}\}
$$

$$
\mathrm{DifferentRoute}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在不同正确簇}\}
$$

$$
\mathrm{Gap}(p)=\mathrm{DifferentRoute}(p)-\mathrm{SameRoute}(p)
$$

这里的 `Gap(p)` 比 `ratio` 更直观，因为：

- `Gap(p) > 0`：不同路线真的更远。
- `Gap(p) = 0`：不同路线和同一路线内部波动差不多。
- `Gap(p) < 0`：这时还不能说路线真的分开了。

500 题里的关键统计是：

| 量 | 数值 |
| --- | --- |
| 多簇正确题数 | 223 |
| 中后段分离余量均值 | 0.079 |
| 中后段分离余量中位数 | 0.072 |
| 中后段分离余量 25% 分位 | 0.051 |
| 中后段分离余量 75% 分位 | 0.100 |
| 中后段分离余量为正的题目占比 | 99.6% |
| 后段分离余量为正的题目占比 | 93.3% |

这组数很关键：它说明 500 题里，探索不是只在开头晃一下。对于绝大多数多簇正确题，中后段和后段的分离余量都仍然是正的。

### 1.2 再看 223 道多簇题的中后段分离余量分布

![](plots/global_gap_midlate_histogram.png)

这张图的作用是让人一眼看到：分离余量不是个别极端题撑起来的，而是在 223 道多簇题里普遍为正。

### 1.3 直接回应“不同题绝对距离尺度不同，不能直接平均”的三张图

下面这三张图专门用来回答一个最容易被攻击的问题：

> 不同题之间的绝对距离尺度可能不同，如果把所有 pair 直接平均，会不会把规律冲淡？

所以这里不再只看“把所有 pair 扔到一起”的全局均值，而是改成三层更稳的展示：

1. 先在**每一道题内部**，分别求三类 pair 的题内均值曲线。
2. 再把“题”作为基本单位，跨题平均。
3. 再进一步，直接看“每个 progress 点上，有多少题满足题内不等式”和“题内 gap”。

#### 图 A：先题内平均，再跨题平均

![](plots/labeled500_pair_type_curves_question_avg.png)

这张图的每条线不是“所有 pair 的混合均值”，而是：

$$
\mu_{q,t}(p)=\mathrm{mean}\{d_{ij}(p):(i,j)\in P_{q,t}\}
$$

先在题内求出第 `q` 道题、pair 类型 `t` 的均值曲线，再跨题平均：

$$
\mu_t^{global}(p)=\mathrm{mean}_q\,\mu_{q,t}(p)
$$

所以它解决了两件事：

- 不让 pair 数很多的题把全局均值压住。
- 不让某几道绝对距离特别大的题主导全局趋势。

如果读者只记一件事，应该记这个：

- `同方法同走法` 是题内低探索基线。
- `同方法不同走法` 比它更高，说明同方法下的新动作组合是稳定存在的。
- `不同方法` 有时还会进一步更高，但更稳的比较口径是“它是否高于题内 `同方法` 基线”，而不是硬要求它在每道题、每个位置都压住 `同方法不同走法`。

#### 图 B：逐 progress 看，有多少题满足题内不等式

![](plots/labeled500_ordering_fraction_curve.png)

这张图比均值曲线更硬，因为它**完全不依赖绝对距离大小**。它只问：

- 在这个 progress 点上，有多少题满足
  `同方法不同走法 > 同方法同走法`
- 有多少题满足
  `不同方法 > 同方法`

也就是说，这张图统计的不是“距离有多大”，而是“题内排序是否成立”。

所以即使某些题的绝对距离整体偏小、另一些题整体偏大，这张图也不会被那个尺度差异直接带偏。

#### 图 C：直接看题内 gap，而不是看原始距离

![](plots/labeled500_question_internal_gap_curve.png)

这里直接画两个题内差值：

$$
g_1(p)=\mu_{q,\text{同方法不同走法}}(p)-\mu_{q,\text{同方法同走法}}(p)
$$

$$
g_2(p)=\mu_{q,\text{不同方法}}(p)-\mu_{q,\text{同方法}}(p)
$$

读法非常直接：

- `g1(p) > 0`：这道题在这个 progress 点上，动作组合级探索存在。
- `g2(p) > 0`：这道题在这个 progress 点上，方法级探索相对于题内 `同方法` 基线还额外存在。

这张图也顺手解释了一个容易误解的现象：

- 在某些局部位置，确实可能出现
  `不同方法 < 同方法不同走法`
  甚至
  `不同方法 < 同方法同走法`
- 这不代表规律失效，只代表**局部位置会有并回、交叉和短暂收敛**
- 更该看的，是整条曲线在中后段的整体趋势，以及 `g1/g2` 在多少题里长期为正

所以从展示角度，最不容易被攻击的说法是：

> 500 题的规律不是“每个 progress 点上三类 pair 都严格分层”，而是“先做题内比较以后，动作组合级分离在中后段几乎普遍成立；方法级分离在一部分题里进一步成立”。 

## 2. 如果把文本关系也加进来，曲线会怎么变

为了把“不同方法”和“不同组织方式”说得更直观，我用已经有 LLM 标注的 24 道代表题，把正确 pair 分成三类：

1. `同方法同走法`：同一个 `method_family`，而且 hidden cluster 也相同。
2. `同方法不同走法`：`method_family` 相同，但 hidden cluster 不同。这里最常见的就是同方法下的动作组合差异。
3. `不同方法`：`method_family` 不同。

### 2.1 三类 pair 的 progress 曲线

![](plots/labeled24_pair_type_curves.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

这张图最值得看的地方在中后段：

- `同方法同走法` 最低，说明它们大多只是同一路线内的轻微波动。
- `同方法不同走法` 明显更高，说明即便高层方法没变，动作组合已经能把 hidden route 拉开。
- `不同方法` 最高，说明高层程序改变通常会带来更大的轨迹分离。

### 2.2 三类 pair 的标量摘要

![](plots/labeled24_pair_type_summary.png)

| Pair 类型 | Pair 数 | 前段均值 | 中后段均值 | 后段均值 | 终点均值 |
| --- | --- | --- | --- | --- | --- |
| 同方法同走法 | 297 | 0.461 | 0.562 | 0.507 | 0.0063 |
| 同方法不同走法 | 295 | 0.560 | 0.626 | 0.556 | 0.0052 |
| 不同方法 | 66 | 0.545 | 0.650 | 0.601 | 0.0058 |

这张表的结论非常直接：

- `同方法同走法` 的中后段均值是 `0.562`。
- `同方法不同走法` 提高到 `0.626`。
- `不同方法` 进一步提高到 `0.650`。
- 终点三类都只有 `0.005` 到 `0.006` 左右，说明单看终点很不直观，也解释了为什么 endpoint 只能当辅助。

换句话说：**真正该看的不是“最后站在哪里”，而是“中后段是不是一直走得不一样”。**

## 3. 三道经典题：文本、降维轨迹图和 pair 曲线一起看

### 3.1 `question_00405`：方法级探索强正例

> If no one shares an office, in how many ways can 3 people be assigned to 5 different offices? (Each person gets exactly one office).

先看 8 条 rollout 的降维轨迹图：

先看两张只放两条轨迹的降维图。第一点是整个 `prompt` hidden states mean pool 后的公共起点，后面每个点都对应这条 rollout 的 `21` 个等长 progress 段之一，箭头表示推理沿时间向前推进的方向。

#### 同一路线：A0 vs A5

![](plots/question_00405_pairtraj_0.png)

这张图应该主要看两条线是否大体贴着走。如果是这样，说明这两条 rollout 虽然措辞有差异，但大体还是同一路线。

#### 不同方法：A0 vs A1

![](plots/question_00405_pairtraj_1.png)

这张图主要看两条线是否从较早阶段就朝不同区域展开，并且中后段不再并回。这更像高层程序真的变了。

作为补充，再看 8 条 rollout 放在一起的整题概览图：

![](plots/question_00405_trajectory.png)

这张整题概览图里，所有轨迹也都从同一个 `prompt mean pool` 起点出发，然后才进入各自的 21 段 response 轨迹。

这题的 8 条轨迹在概览图里也能看到两团结构。这里不是简单的长短差异，而是两套计数程序真的分开了：一团是按人顺序乘 `5×4×3`，另一团是先选办公室再排人。

再看这题对应的 pair 距离曲线：

![](plots/question_00405_pair_intuitive.png)

| Pair 英文标签 | Pair 中文解释 | 答案 | Family | 簇 | 前段 | 中后段 | 后段 | 终点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| same route | 同一路线 | A0 vs A5 | direct_counting / direct_counting | A / A | 0.396 | 0.559 | 0.450 | 0.0013 |
| different method | 不同方法 | A0 vs A1 | direct_counting / combination_permutation | A / B | 0.689 | 0.714 | 0.583 | 0.0018 |

对应的 rollout 文本片段如下：

- `A0`
  组别：`A`，family：`direct_counting`，style：`standard`
  中文摘要：按人依次分配办公室，使用乘法原理计算 5×4×3。
  文本片段：`To solve this problem, we need to determine the number of ways to assign 3 people to 5 different offices, where no one shares an office and each person gets exactly one office. First, consider the assignment of the first person. There are 5 different offices…`
- `A1`
  组别：`B`，family：`combination_permutation`，style：`detailed`
  中文摘要：先选出3个办公室，再把3个人排列进去，组合乘阶乘。
  文本片段：`To solve the problem of assigning 3 people to 5 different offices where no one shares an office, we can follow these steps: First, we need to choose 3 out of the 5 offices for the 3 people. The number of ways to choose 3 offices from 5 is given by the combina…`
- `A5`
  组别：`A`，family：`direct_counting`，style：`standard`
  中文摘要：按人依次选择办公室，利用乘法原理计算 5×4×3。
  文本片段：`To solve the problem of assigning 3 people to 5 different offices where no one shares an office, we need to follow these steps: First, we select an office for the first person. Since there are 5 offices available, there are 5 choices for the first person. Nex…`

这题最能说明“不同方法”的样子。`A0/A5` 都是按人顺序乘法，所以曲线整体较低；`A0/A1` 则跨了两种 family，中后段明显更高。降维轨迹图里两团路径也对应这个事实。

### 3.2 `question_00387`：同方法内的动作组合探索强正例

> If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

先看 8 条 rollout 的降维轨迹图：

先看两张只放两条轨迹的降维图。第一点是整个 `prompt` hidden states mean pool 后的公共起点，后面每个点都对应这条 rollout 的 `21` 个等长 progress 段之一，箭头表示推理沿时间向前推进的方向。

#### 同一路线：A0 vs A1

![](plots/question_00387_pairtraj_0.png)

这张图应该主要看两条线是否大体贴着走。如果是这样，说明这两条 rollout 虽然措辞有差异，但大体还是同一路线。

#### 同方法不同走法：A0 vs A2

![](plots/question_00387_pairtraj_1.png)

这张图主要看两条线是否在高层方法不变的前提下，于中后段逐渐拉开。这就是同方法里的动作组合探索。

作为补充，再看 8 条 rollout 放在一起的整题概览图：

![](plots/question_00387_trajectory.png)

这张整题概览图里，所有轨迹也都从同一个 `prompt mean pool` 起点出发，然后才进入各自的 21 段 response 轨迹。

这题的 8 条轨迹虽然都在做“代入求值”，但概览图里能看到它们没有塌成一团，而是在中后段分出几条稳定子路线。这正是同方法内动作组合探索。

再看这题对应的 pair 距离曲线：

![](plots/question_00387_pair_intuitive.png)

| Pair 英文标签 | Pair 中文解释 | 答案 | Family | 簇 | 前段 | 中后段 | 后段 | 终点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| same route | 同一路线 | A0 vs A1 | substitution_evaluation / substitution_evaluation | A / A | 0.196 | 0.304 | 0.137 | 0.0006 |
| same family diff route | 同方法不同走法 | A0 vs A2 | substitution_evaluation / substitution_evaluation | A / B | 0.633 | 0.676 | 0.690 | 0.0018 |

对应的 rollout 文本片段如下：

- `A0`
  组别：`A`，family：`substitution_evaluation`，style：`detailed`
  中文摘要：直接将 x=-2 代入多项式，逐步计算平方、乘法和加减得到结果。
  文本片段：`To find the value of \( f(-2) \) for the function \( f(x) = 5x^2 + 3x + 4 \), we need to substitute \( x = -2 \) into the function and simplify the expression step by step. First, substitute \( x = -2 \) into the function: \[ f(-2) = 5(-2)^2 + 3(-2) + 4. \] N…`
- `A1`
  组别：`A`，family：`substitution_evaluation`，style：`detailed`
  中文摘要：直接代入 x=-2，并按顺序计算平方、乘法、加减。
  文本片段：`To find the value of \( f(-2) \) for the function \( f(x) = 5x^2 + 3x + 4 \), we will substitute \( x = -2 \) into the function and simplify step by step. First, substitute \( x = -2 \) into the function: \[ f(-2) = 5(-2)^2 + 3(-2) + 4 \] Next, calculate \( (…`
- `A2`
  组别：`B`，family：`substitution_evaluation`，style：`detailed`
  中文摘要：代入 x=-2 后，分别计算平方、逐项乘法，再合并求和。
  文本片段：`To find the value of \( f(-2) \) for the function \( f(x) = 5x^2 + 3x + 4 \), we need to substitute \( x = -2 \) into the function and simplify. First, substitute \( x = -2 \) into the function: \[ f(-2) = 5(-2)^2 + 3(-2) + 4. \] Next, calculate \( (-2)^2 \):…`

这题最能说明“同方法也能探索”。`A0/A1` 文本几乎是同一路线的重复，曲线较低；`A0/A2` 虽然 family 没变，仍都是代入求值，但中后段曲线明显抬升，说明动作顺序和展开粒度已经把 hidden route 拉开。

### 3.3 `question_00037`：低探索 / 单路线基线

> A regular pentagon is rotated counterclockwise about its center. What is the minimum number of degrees it must be rotated until it coincides with its original position?

先看 8 条 rollout 的降维轨迹图：

先看两张只放两条轨迹的降维图。第一点是整个 `prompt` hidden states mean pool 后的公共起点，后面每个点都对应这条 rollout 的 `21` 个等长 progress 段之一，箭头表示推理沿时间向前推进的方向。

#### 同一路线：A0 vs A2

![](plots/question_00037_pairtraj_0.png)

这张图应该主要看两条线是否大体贴着走。如果是这样，说明这两条 rollout 虽然措辞有差异，但大体还是同一路线。

#### 语义略变但仍同路：A0 vs A3

![](plots/question_00037_pairtraj_1.png)

这张图主要看：即便文本上有一点说法差异，两条线是否仍很快回到公共路线。

作为补充，再看 8 条 rollout 放在一起的整题概览图：

![](plots/question_00037_trajectory.png)

这张整题概览图里，所有轨迹也都从同一个 `prompt mean pool` 起点出发，然后才进入各自的 21 段 response 轨迹。

这题的 8 条轨迹整体贴得更近，即便文本上有细小变化，概览图上仍更像同一路线附近的小抖动，而不是稳定分叉。

再看这题对应的 pair 距离曲线：

![](plots/question_00037_pair_intuitive.png)

| Pair 英文标签 | Pair 中文解释 | 答案 | Family | 簇 | 前段 | 中后段 | 后段 | 终点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| same route | 同一路线 | A0 vs A2 | symmetry_division / symmetry_division | A / A | 0.420 | 0.492 | 0.492 | 0.0028 |
| mild semantic variant | 语义略变但仍同路 | A0 vs A3 | symmetry_division / symmetry_enumeration | A / A | 0.496 | 0.485 | 0.469 | 0.0052 |

对应的 rollout 文本片段如下：

- `A0`
  组别：`A`，family：`symmetry_division`，style：`standard`
  中文摘要：利用正五边形的旋转对称性，将360°平均分成5份得到最小旋转角。
  文本片段：`To determine the minimum number of degrees a regular pentagon must be rotated counterclockwise about its center to coincide with its original position, we can follow these steps: A regular pentagon has five equal sides and five equal angles. When the pentagon…`
- `A2`
  组别：`A`，family：`symmetry_division`，style：`standard`
  中文摘要：利用正五边形的旋转对称性，将360°平均分成5份得到最小旋转角。
  文本片段：`To determine the minimum number of degrees a regular pentagon must be rotated counterclockwise about its center to coincide with its original position, we need to consider the symmetry and rotational properties of the pentagon. A regular pentagon has five equ…`
- `A3`
  组别：`A`，family：`symmetry_enumeration`，style：`standard`
  中文摘要：先列出正五边形所有旋转对称角，再取最小非零角作为答案。
  文本片段：`To determine the minimum number of degrees a regular pentagon must be rotated counterclockwise about its center to coincide with its original position, we need to consider the symmetry of the pentagon and the properties of rotation. A regular pentagon has fiv…`

这题最能说明“低探索”的样子。`A0/A2` 和 `A0/A3` 都没有形成持续高的中后段距离。即便 `A3` 在文本上先枚举旋转对称角，再取最小非零角，整体 hidden 仍很快回到公共路线。

## 4. 这些现象推广到 500 题后，还成不成立吗

![](plots/global_gap_vs_candidate_spread.png)

这张图把 500 题里每道题的“中后段分离余量”与两个 reward 候选量的题内离散度放在一起：

- `整条非重复度`：`Whole NN` 的题内离散度
- `中后段第二近替代路线距离`：`Local MidLate 2NN` 的题内离散度

如果一类量真的在量化探索，它应该随着题目的分离余量增大而更能把组内轨迹拉开。

| 关系 | 相关系数 |
| --- | --- |
| 404 道可比较题：GapMidLate vs Whole NN 题内离散度 | 0.572 |
| 404 道可比较题：GapMidLate vs Local MidLate 2NN 题内离散度 | 0.548 |
| 223 道多簇题：GapMidLate vs Whole NN 题内离散度 | 0.415 |
| 223 道多簇题：GapMidLate vs Local MidLate 2NN 题内离散度 | 0.510 |

所以推广到 500 题后的结论是稳定的：

- `Whole NN` 更像整条路线的非重复度，能抓住组内不要塌到复制品。
- `Local MidLate 2NN` 更像中后段替代路线距离，能抓住持续的 route exploration。
- 两者都比 `endpoint` 更贴近探索本身。

## 5. 因而，reward 应该怎么设计

这版更直观的结论可以压成一句话：

> 值得奖励的探索，不是“写得更长”，也不是“终点更远”；而是同一道题的一组 rollout 里，有些轨迹在中后段沿着一条新的有效动作组合持续走下去。

因此我建议把 reward 里的主量重命名得更直白一些：

1. `整条非重复度` = `Whole NN`
2. `中后段替代路线距离` = `Local MidLate 2NN`

对应公式可以写成：

$$
r_i^{whole}=z_{\text{group}}\left(n^{whole}_{NN}(i)\right)
$$

$$
r_i^{route}=z_{\text{group}}\left(n^{midlate,2}(i)\right)
$$

$$
r_i^{int}=\left(\alpha\, r_i^{whole}+\beta\, r_i^{route}\right)\cdot G_i
$$

其中：

- `r_i^{whole}` 负责防止整组 rollout 塌成复制品。
- `r_i^{route}` 负责奖励中后段仍持续分开的替代路线。
- `G_i` 不负责定义探索，只负责判断这条探索到当前 prefix 为止是否仍可能通向正确答案。这个 gate 更适合交给 classifier，输入则可以用 `ER / Entropy / Anisotropy / ID` 等结构量。

这也解释了为什么前面的图里 endpoint 不够好：终点只告诉你“最后站位像不像”，却不告诉你“这一路是不是在探索”。

## 6. 最后收束成一句给 PPT 的话

> 在 500 题 x 8 rollout 的 hidden trajectory 分析里，我们看到探索最常见的形态，不是少数题目上的完全换方法，而是同一方法框架下新的动作组合。它的直观表现是：在降维轨迹图上，几条正确 rollout 会在中后段分成稳定子路线；在 pair 曲线上，同方法同走法最靠近，同方法不同走法更远，不同方法通常最远。推广到 500 题后，这种现象仍普遍成立，因此 intrinsic reward 应该主要奖励“组内非重复”和“中后段替代路线距离”，而把结构指标交给 classifier 去判断这种探索是否仍有效。
<!-- ORDERING_STAGE_SECTION_START -->
## 附：标准 21 点 hidden-state 版的前/中/后段比例图

为了避免把 `pair_type_ordering` 误读成“整条曲线逐点都必须满足不等式”，这里补一张更直接的比例图。它的口径是：

1. 先在每一道题内部，分别求三类 pair 的题内均值曲线。
2. 再把整条、前段、中段、后段分别压成题级标量。
3. 对每一道题判断不等式是否成立：成立记 `1`，不成立记 `0`。
4. 最后对所有可比较题求平均。

所以这张图展示的是“有多少题成立”，不是某个固定阈值。

![](plots/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 99.5% | 77.2% | 34.9% |
| 前段 | 93.5% | 64.2% | 41.3% |
| 中段 | 89.3% | 69.9% | 49.2% |
| 后段 | 93.0% | 69.9% | 30.2% |

这组数说明：最稳定的规律仍然是 `同方法不同走法 > 同方法同走法`；而 `不同方法 > 同方法` 也经常成立，但没有第一条那么绝对。
<!-- ORDERING_STAGE_SECTION_END -->
