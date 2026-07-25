# question_00442

## 1. 题目与判读结论

> Let $f(x) = 2^x.$ Find $\sqrt{f(f(f(f(1))))}.$

- 正确 rollout：`8`
- 错误 rollout：`0`
- 自动正确簇数：`3`
- LLM 解法 family 数：`2`
- `TrajRatio`：`1.686`
- `LateRatio`：`1.166`
- `EndpointRatio`：`0.932`
- `RatioMidLate`：`1.412`
- `Area(max(ratio-1,0))`：`1.070`
- `Cluster-Family Alignment`：`0.476`

这题更像**动作组合探索为主，夹杂少量方法差异**。`TrajRatio=1.686`、`RatioMidLate=1.412` 都不低，说明中后段确实持续分开；但 `Alignment=0.476` 不高，说明主要分叉并不是稳定地落在不同语义 family 上。更合理的解释是：同一“逐层代入 / 指数求值”大框架里，模型选择了不同的动作编排，例如是否显式插入指数性质化简、是否把每层结果拆开列出、以及说明顺序如何安排。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00442_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00442_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00442_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00442_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| iterated_function_evaluation | 7 |
| exponent_rule | 1 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | A | iterated_function_evaluation | standard | 229 | 0.269 | 0.157 | 0.126 | 0.000 | 与1本质同样是逐步代入求值，只是措辞略有差别；展开程度中等。 |
| A1 | 对 | B | iterated_function_evaluation | standard | 236 | 0.000 | 0.000 | 0.000 | 0.000 | 与0同属逐层代入法，步骤完整但没有额外抽象。 |
| A2 | 对 | A | iterated_function_evaluation | standard | 224 | 0.269 | 0.135 | 0.103 | 0.000 | 与0/1同方法，表达较规整，直接列出每一步值。 |
| A3 | 对 | C | iterated_function_evaluation | standard | 233 | 0.089 | 0.050 | 0.020 | 0.000 | 与前几条同为逐步代入，细节数量和结构基本一致。 |
| A4 | 对 | B | iterated_function_evaluation | standard | 226 | 0.205 | 0.084 | 0.021 | 0.001 | 同样是逐层求值，文字上用“find”替代“evaluate”，方法不变。 |
| A5 | 对 | A | exponent_rule | detailed | 239 | 0.364 | 0.349 | 0.349 | 0.013 | 与其他答案相比多了一步指数性质化简，不只是机械代入，因此方法标签单独归为指数运算。 |
| A6 | 对 | C | iterated_function_evaluation | standard | 234 | 0.089 | 0.077 | 0.047 | 0.000 | 与0/1/2/3/4/7同属逐层代入求值，结构一致。 |
| A7 | 对 | B | iterated_function_evaluation | standard | 236 | 0.000 | 0.000 | 0.000 | 0.000 | 与其余逐步代入答案同类，展开程度也接近。 |

## 5. 这题说明了什么

- 高 `RatioMidLate` 不必等到高 `Alignment` 才算探索；这题更合适的名称是**动作组合探索**。
- 这里的探索主要体现为：同一大方法内，不同的求值顺序、规则插入方式和展开粒度。
- 对 GRPO 来说，这类轨迹同样值得奖励，但最好再乘一个 classifier gate，确认这种分叉不是无效绕路。
