# question_00087

## 1. 题目与判读结论

> Find the largest value of $x$ that satisfies the equation $|5x-1|=x+3$.

- 正确 rollout：`8`
- 错误 rollout：`0`
- 自动正确簇数：`1`
- LLM 解法 family 数：`2`
- `TrajRatio`：`0.000`
- `LateRatio`：`0.000`
- `EndpointRatio`：`0.000`
- `RatioMidLate`：`0.000`
- `Area(max(ratio-1,0))`：`0.000`
- `Cluster-Family Alignment`：`0.375`

这题更像**低探索 / 单路线基线**。即便答案文本略有不同，hidden trajectory 仍很快回到同一路线上。这里也有少量组织差异，但这些差异没有发展成持续的动作组合分叉，因此不适合当作探索强正例。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00087_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00087_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00087_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00087_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| case_split_absolute_value | 7 |
| equation_two_cases | 1 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | A | case_split_absolute_value | detailed | 500 | 0.565 | 0.403 | 0.443 | 0.001 | 先说明绝对值要分情况，再逐步解每一类并检查条件，最后总结比较，展开较完整。 |
| A1 | 对 | A | case_split_absolute_value | detailed | 549 | 0.590 | 0.435 | 0.369 | 0.001 | 与0本质同法，都是标准分情况求解绝对值方程，步骤完整，细节略多但方法一致。 |
| A2 | 对 | A | case_split_absolute_value | detailed | 460 | 0.592 | 0.453 | 0.390 | 0.003 | 同样是分两种情况求解并筛选解，结构和0/1一致，只是把条件写得更明确。 |
| A3 | 对 | A | case_split_absolute_value | detailed | 492 | 0.597 | 0.428 | 0.453 | 0.001 | 与前几条相同，先化简不等式条件再分情况求解，仍属于标准分情况法。 |
| A4 | 对 | A | case_split_absolute_value | detailed | 489 | 0.605 | 0.466 | 0.405 | 0.001 | 仍是同一套路：绝对值分两案，求出两个候选解后取较大者，表达较完整。 |
| A5 | 对 | A | case_split_absolute_value | detailed | 610 | 0.636 | 0.460 | 0.481 | 0.001 | 方法上与其他分情况解绝对值完全一致，只是版式更分段、更长。 |
| A6 | 对 | A | equation_two_cases | standard | 384 | 0.535 | 0.355 | 0.356 | 0.001 | 不是先强调区间条件，而是直接用\|A\|=B推出A=B或A=-B，属于同一类两情形求解法。 |
| A7 | 对 | A | case_split_absolute_value | detailed | 522 | 0.535 | 0.341 | 0.317 | 0.001 | 与0/1/2/3/4/5同属分情况法，步骤非常完整，带有较多检查与说明。 |

## 5. 这题说明了什么

- 这题说明：如果 `RatioMidLate` 基本不抬，即便文本上看起来有一些不同说法，也还不足以算稳定探索。
- 对这种题，动作组合差异更多停留在局部扰动层，还没有形成一条持续的新 route。
- 因此它更适合做低探索基线，而不是高探索正例。
