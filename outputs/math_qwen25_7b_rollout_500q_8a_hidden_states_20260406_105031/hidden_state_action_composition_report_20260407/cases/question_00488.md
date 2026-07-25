# question_00488

## 1. 题目与判读结论

> A shirt's sale price is marked $\$14.40$, which is $60\%$ off the original price. How many dollars was the original price of the shirt?

- 正确 rollout：`8`
- 错误 rollout：`0`
- 自动正确簇数：`3`
- LLM 解法 family 数：`1`
- `TrajRatio`：`1.427`
- `LateRatio`：`2.069`
- `EndpointRatio`：`1.416`
- `RatioMidLate`：`1.707`
- `Area(max(ratio-1,0))`：`0.631`
- `Cluster-Family Alignment`：`0.500`

这题更像**动作组合探索为主**。虽然 `LLM family` 只有 `1` 类 `percent_equation`，但 `RatioMidLate=1.707` 很高，说明中后段 route 分叉非常明显。这里的差异更像：是否先把“60% off”转成“付 40%”、是否先设方程再解释百分比含义、以及每一步是否显式写出中间变量和文字说明。也就是说，hidden state 在这里捕捉到的是同一百分比方程法内部的不同动作组合。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00488_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00488_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00488_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00488_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| percent_equation | 8 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | A | percent_equation | standard | 189 | 0.375 | 0.310 | 0.336 | 0.000 | 与1、2、4、5、6、7本质同一方法：百分比转方程后直接除以0.40。0号比1号略多一步说明，因此归为标准。 |
| A1 | 对 | A | percent_equation | standard | 183 | 0.315 | 0.229 | 0.147 | 0.000 | 与0号同类，只是措辞和排版略不同，步骤完全一致。 |
| A2 | 对 | B | percent_equation | standard | 200 | 0.276 | 0.260 | 0.258 | 0.000 | 与0号同一解法，表达上更明确地写出“expressed as”，但核心步骤相同。 |
| A3 | 对 | A | percent_equation | standard | 187 | 0.315 | 0.264 | 0.159 | 0.001 | 与其他答案同为百分比设方程法，只是变量记号换成x，步骤一致。 |
| A4 | 对 | B | percent_equation | standard | 197 | 0.484 | 0.327 | 0.172 | 0.001 | 与0号同法，结构和计算都相同，仅措辞略有变化。 |
| A5 | 对 | B | percent_equation | standard | 197 | 0.276 | 0.198 | 0.105 | 0.000 | 与0号同类，虽然省略了乘号写法更简洁，但方法没有变化。 |
| A6 | 对 | C | percent_equation | standard | 213 | 0.468 | 0.378 | 0.403 | 0.005 | 与其他答案同样是百分比方程法，只是多了一句“we know that”式的解释。 |
| A7 | 对 | C | percent_equation | standard | 221 | 0.468 | 0.290 | 0.346 | 0.001 | 与前面答案同属设方程求百分比的解法，仅叙述略有差别，没有本质变化。 |

## 5. 这题说明了什么

- 这题是动作组合探索的强正例：`family` 单一，但中后段 hidden route 持续分开。
- 对数学题来说，这类“同一方法内的新动作组合”本身就很有价值，因为很多题本来就没有太多完全不同的高层方法。
- `Local NN` 和 `Local MidLate 2NN` 比整条均值更适合把这种中后段分叉量化出来。
