# question_00161

## 1. 题目与判读结论

> Evaluate $\log_264$.

- 正确 rollout：`8`
- 错误 rollout：`0`
- 自动正确簇数：`3`
- LLM 解法 family 数：`4`
- `TrajRatio`：`1.223`
- `LateRatio`：`1.250`
- `EndpointRatio`：`0.854`
- `RatioMidLate`：`1.163`
- `Area(max(ratio-1,0))`：`0.308`
- `Cluster-Family Alignment`：`0.524`

这题更像**方法级探索为主，但夹杂动作组合差异**。`RatioMidLate=1.163` 说明中后段仍有持续分叉，`LLM family` 有 `4` 类，说明确实存在高层方法差异；但 `Alignment=0.524` 又提示，这些分叉并不全都能被语义方法完全解释，里面也混有同方法下的动作编排差异。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00161_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00161_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00161_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00161_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| power_listing | 4 |
| equation_matching | 2 |
| definition_substitution | 1 |
| factorization | 1 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | B | equation_matching | standard | 144 | 0.549 | 0.463 | 0.406 | 0.001 | 与答案5同属“写成同底幂并比较指数”的方法，步骤清楚但不算很展开。 |
| A1 | 对 | C | power_listing | detailed | 180 | 0.561 | 0.407 | 0.363 | 0.002 | 与答案3本质相同，都是通过枚举 2 的幂来定位 64，对过程展开较多。 |
| A2 | 对 | C | definition_substitution | detailed | 174 | 0.561 | 0.449 | 0.402 | 0.003 | 与答案0同属定义代入/同底幂比较，只是拆成了更明确的步骤，因此细节略多。 |
| A3 | 对 | A | power_listing | detailed | 199 | 0.056 | 0.069 | 0.016 | 0.000 | 与答案1同类，都是按幂次表枚举求值，表述较完整。 |
| A4 | 对 | A | power_listing | detailed | 200 | 0.056 | 0.069 | 0.016 | 0.000 | 和答案1、3属于同一种枚举幂次的方法，展开程度相近。 |
| A5 | 对 | B | equation_matching | standard | 127 | 0.549 | 0.412 | 0.345 | 0.001 | 与答案0同属通过同底幂相等来解，步骤精炼，表达方式不同但方法一致。 |
| A6 | 对 | B | power_listing | concise | 138 | 0.539 | 0.381 | 0.389 | 0.002 | 和答案1、3、4是同一种列举幂次法，但写法更简略，步骤也更少。 |
| A7 | 对 | C | factorization | detailed | 206 | 0.518 | 0.370 | 0.278 | 0.001 | 虽也用了比较指数，但先通过乘积展开得到 $2^6$，比直接写成幂更偏因式展开表达。 |

## 5. 这题说明了什么

- 这题说明方法级探索和动作组合级探索可以混在一起出现，不一定是纯净的单一类型。
- `family` 数很多，说明确有高层方法差异；但 `Alignment` 不是特别高，说明 hidden 分叉里也包含了同方法下的组织差异。
- `Local NN` 能帮助看出这些差异是在什么时候开始真正拉开的。
