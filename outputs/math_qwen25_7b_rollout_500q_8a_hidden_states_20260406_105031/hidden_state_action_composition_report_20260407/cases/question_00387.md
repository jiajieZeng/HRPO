# question_00387

## 1. 题目与判读结论

> If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

- 正确 rollout：`8`
- 错误 rollout：`0`
- 自动正确簇数：`3`
- LLM 解法 family 数：`1`
- `TrajRatio`：`1.619`
- `LateRatio`：`1.500`
- `EndpointRatio`：`1.770`
- `RatioMidLate`：`1.584`
- `Area(max(ratio-1,0))`：`0.692`
- `Cluster-Family Alignment`：`0.500`

这题更像**动作组合探索为主**。虽然 `LLM family` 只有 `1` 类 `substitution_evaluation`，但 `TrajRatio=1.619`、`RatioMidLate=1.584` 都不低，说明 hidden route 的中后段分叉是真实存在的。更合理的解释是：模型在同一“代入求值”框架内，选择了不同的动作组合，例如先把两项乘法显式拆开、是否逐步列出中间结果、哪一步做文字解释、以及整体展开的粒度。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00387_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00387_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00387_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00387_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| substitution_evaluation | 8 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | A | substitution_evaluation | detailed | 260 | 0.268 | 0.113 | 0.119 | 0.000 | 与多数答案同属“代入求值”方法，步骤展开较完整，包含每一步中间结果。 |
| A1 | 对 | A | substitution_evaluation | detailed | 248 | 0.268 | 0.207 | 0.062 | 0.000 | 和0本质相同，只是措辞和排版略有不同，步骤同样完整。 |
| A2 | 对 | B | substitution_evaluation | detailed | 313 | 0.510 | 0.358 | 0.195 | 0.002 | 与0/1同类，额外把 5×4 和 3×(-2) 分开写得更细。 |
| A3 | 对 | A | substitution_evaluation | standard | 241 | 0.377 | 0.221 | 0.316 | 0.001 | 方法与0相同，但文字更紧凑，细节略少于0/1/2。 |
| A4 | 对 | C | substitution_evaluation | standard | 267 | 0.480 | 0.397 | 0.270 | 0.000 | 和3同属代入求值，步骤清楚但比详细版略简洁。 |
| A5 | 对 | C | substitution_evaluation | standard | 268 | 0.480 | 0.375 | 0.234 | 0.003 | 与3/4本质同法，表达上稍有变化，细节层级相近。 |
| A6 | 对 | A | substitution_evaluation | standard | 251 | 0.292 | 0.284 | 0.289 | 0.000 | 与前面答案同样是代入求值，语言略不同，没有实质方法差异。 |
| A7 | 对 | B | substitution_evaluation | standard | 289 | 0.510 | 0.360 | 0.254 | 0.001 | 和其他答案同属同一方法，只是先算 5×4 再算 3×(-2) 的写法更显式。 |

## 5. 这题说明了什么

- 这题说明：即便语义 family 完全不变，hidden trajectory 仍然可以因为动作编排差异而形成稳定探索。
- 这种探索不是“假”，而是同方法框架内的新路径，尤其适合用 hidden-state pairwise 指标去量化。
- `Local NN` 的价值是把这种动作组合探索的发生阶段暴露出来，而不是只给一个整条平均值。
