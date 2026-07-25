# question_00037

## 1. 题目与判读结论

> A regular pentagon is rotated counterclockwise about its center. What is the minimum number of degrees it must be rotated until it coincides with its original position?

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

这题更像**低探索 / 单路线基线**。即便答案文本略有不同，hidden trajectory 仍很快回到同一路线上。也就是说，这里当然存在轻微的表述差异，但这些差异还没有形成稳定的动作组合分叉，更适合当作 collapse 基线，而不是探索强正例。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00037_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00037_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00037_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00037_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| symmetry_division | 7 |
| symmetry_enumeration | 1 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | A | symmetry_division | standard | 204 | 0.440 | 0.350 | 0.327 | 0.003 | 核心方法是用360°÷5，属于旋转对称性的直接除法说明。表达有步骤和解释，但不算特别展开。 |
| A1 | 对 | A | symmetry_division | detailed | 263 | 0.499 | 0.379 | 0.325 | 0.014 | 与0号本质同法，都是用360°÷5。此条解释更完整，补充了顶点如何对应到下一个顶点，因此细节略多。 |
| A2 | 对 | A | symmetry_division | standard | 234 | 0.415 | 0.335 | 0.369 | 0.001 | 同样是旋转对称性加360°÷5的标准解法，叙述较完整但没有列太多步骤。 |
| A3 | 对 | A | symmetry_enumeration | standard | 219 | 0.451 | 0.307 | 0.287 | 0.004 | 这里不是直接做除法为主，而是先枚举0°、72°、144°等对称角，再取最小非零值，方法表述上与直接除法略有区别。 |
| A4 | 对 | A | symmetry_division | detailed | 238 | 0.451 | 0.298 | 0.295 | 0.012 | 本质仍是360°÷5。比0号更像分点说明的解法，包含编号步骤，因此归为更详细一档。 |
| A5 | 对 | A | symmetry_division | standard | 226 | 0.415 | 0.297 | 0.320 | 0.009 | 与0号同为直接按边数把360°等分的解法，文字略简洁但仍有完整推导。 |
| A6 | 对 | A | symmetry_division | standard | 213 | 0.482 | 0.314 | 0.354 | 0.003 | 核心步骤是360°÷5。虽然有一些表述偏长，但实质解法仍是标准对称性除法。 |
| A7 | 对 | A | symmetry_division | standard | 220 | 0.503 | 0.367 | 0.379 | 0.001 | 与0号相同，都是先说明旋转对称，再用360°÷5得到答案，表达长度中等。 |

## 5. 这题说明了什么

- 这题说明：文本上有少量差异，不等于 hidden route 上已经形成可奖励的探索。
- 即便 family 有轻微差别，只要 `RatioMidLate` 不抬，就说明这些差别没有发展成稳定的动作组合分叉。
- 这类题最适合当作单路线 / collapse 基线，用来对照真正的探索题。
