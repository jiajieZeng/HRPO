# question_00405

## 1. 题目与判读结论

> If no one shares an office, in how many ways can 3 people be assigned to 5 different offices? (Each person gets exactly one office).

- 正确 rollout：`7`
- 错误 rollout：`1`
- 自动正确簇数：`2`
- LLM 解法 family 数：`3`
- `TrajRatio`：`1.460`
- `LateRatio`：`1.587`
- `EndpointRatio`：`2.047`
- `RatioMidLate`：`1.703`
- `Area(max(ratio-1,0))`：`0.528`
- `Cluster-Family Alignment`：`1.000`

这题更像**方法级探索为主**。`RatioMidLate=1.703` 说明中后段仍持续分开，`Alignment=1.000` 说明 hidden 簇和语义 family 几乎完全同向分化。这里的主要分叉已经上升到“逐人顺序计数”与“先选办公室再分配人员”这样的高层程序差异，而不只是表达顺序不同。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00405_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00405_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00405_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00405_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| combination_permutation | 4 |
| direct_counting | 3 |
| independent_choices | 1 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | A | direct_counting | standard | 255 | 0.498 | 0.373 | 0.264 | 0.001 | 与第3条本质同为逐人顺序计数，只是表述更简洁，直接列出每个人可选办公室数并相乘。 |
| A1 | 对 | B | combination_permutation | detailed | 278 | 0.324 | 0.150 | 0.068 | 0.000 | 与第2条同属先选办公室再分配人员的方法，结构一致，展开程度略有差异。 |
| A2 | 对 | B | combination_permutation | standard | 278 | 0.324 | 0.162 | 0.012 | 0.000 | 和第1条同样采用“选办公室 + 排人员”的组合/排列分步法，说明更直接。 |
| A3 | 对 | A | direct_counting | detailed | 209 | 0.430 | 0.321 | 0.300 | 0.001 | 与第0条同为按人顺序计数，但第3条包含编号列表式展开，细节更多。 |
| A4 | 对 | B | combination_permutation | detailed | 313 | 0.442 | 0.298 | 0.247 | 0.001 | 与第1、2条同类，都是先组合后排列；这条补充了“不计顺序”的解释，展开更充分。 |
| A5 | 对 | A | direct_counting | standard | 227 | 0.430 | 0.331 | 0.323 | 0.001 | 与第0条同为逐人计数法，表达风格接近，但这条把乘法过程写得更完整一些。 |
| A6 | 错 | A | independent_choices | detailed | 276 | 0.501 | 0.369 | 0.369 | 0.002 | 方法上与其他答案不同，属于把选择视为独立重复的思路；虽然结论错误，但标签只记录方法类型。 |
| A7 | 对 | B | combination_permutation | detailed | 289 | 0.382 | 0.246 | 0.108 | 0.001 | 和第1、2、4条同属组合乘排列的方法，步骤齐全，结构非常相近。 |

## 5. 这题说明了什么

- 这题是方法级探索的强正例，因为 hidden 分叉和 family 分叉高度一致。
- 对这类题，动作组合差异当然也存在，但主导分叉已经是“不同计数程序”。
- `Local NN` 的价值在于定位：这种方法级分叉是从前段就拉开，还是在中后段才真正变得稳定。
