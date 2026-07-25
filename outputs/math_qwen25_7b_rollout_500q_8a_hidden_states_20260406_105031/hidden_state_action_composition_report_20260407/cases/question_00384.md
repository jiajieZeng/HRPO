# question_00384

## 1. 题目与判读结论

> Simplify the following expression in $x$: $$19x + 1 - 4x - 81.$$

- 正确 rollout：`8`
- 错误 rollout：`0`
- 自动正确簇数：`2`
- LLM 解法 family 数：`2`
- `TrajRatio`：`1.580`
- `LateRatio`：`2.104`
- `EndpointRatio`：`1.921`
- `RatioMidLate`：`2.415`
- `Area(max(ratio-1,0))`：`1.717`
- `Cluster-Family Alignment`：`1.000`

这题更像**方法级探索为主**。关键不只是 `TrajRatio` 高，而是 `RatioMidLate=2.415` 很高，`Alignment=1.000` 也几乎满分，说明 hidden 簇分化和语义 family 分化是同向的。也就是说，这里的分叉已经不只是动作编排不同，而是上升到了“先直接合并”与“先重排再合并”这类高层程序差异。

## 2. 证据图

### Shared Trajectory

![trajectory](../plots/question_00384_trajectory.png)

### Pairwise Ratio Curve

![ratio_curve](../plots/question_00384_ratio_curve.png)

这张图里三条线的意思是：

- `Within`：同一个正确簇内部的平均距离。
- `Between`：不同正确簇之间的平均距离。
- `Ratio=Between/Within`：相对分离强度。`1` 只是中性参考线，表示组间和组内差不多；高于 `1` 说明组间更远，低于 `1` 说明组内本身就已经很散。

### Local NN Curve

![local_nn_curve](../plots/question_00384_local_nn_curve.png)

这张图看的是每条 rollout 在每个 shared progress 点上，离最近邻 rollout 还有多远。和整条 `NN Trajectory` 不同，这里最近邻可以随着 progress 改变，因此更能看出“哪一段真的开始分开”。

### Raw Structure by Correct Cluster

![cluster_structure](../plots/question_00384_cluster_structure.png)

这张图把 `ER / Entropy / Anisotropy / ID` 按正确簇聚合后画出来，看的不是对错，而是不同簇在结构状态上的分化方式。

## 3. LLM family 分布

| Family | Count |
| --- | --- |
| combine_like_terms | 6 |
| reorder_then_combine_like_terms | 2 |

## 4. rollout 证据表

| Answer | 对错 | 组 | LLMFamily | LLMStyle | Tok | WholeNN | MidLateNN | LateNN | EndpointNN | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 对 | A | combine_like_terms | standard | 171 | 0.449 | 0.303 | 0.081 | 0.000 | 与1号答案同属“合并同类项”方法，步骤完整但表达稍更展开，先说明同类项再分别计算。 |
| A1 | 对 | A | combine_like_terms | standard | 161 | 0.311 | 0.318 | 0.233 | 0.001 | 与0号答案本质同法，都是先合并 x 项再合并常数项，表述结构非常接近。 |
| A2 | 对 | A | combine_like_terms | detailed | 171 | 0.401 | 0.255 | 0.178 | 0.000 | 和1号答案同为合并同类项，只是额外分段更明显、步骤说明更细，因此归为更详细版本。 |
| A3 | 对 | A | combine_like_terms | standard | 166 | 0.312 | 0.337 | 0.250 | 0.001 | 与1号答案同方法，都是常规的同类项合并；展开程度略有不同但核心流程一致。 |
| A4 | 对 | A | combine_like_terms | standard | 162 | 0.311 | 0.165 | 0.068 | 0.000 | 与1号答案同属合并同类项，步骤与表达方式接近，属于同一方法族。 |
| A5 | 对 | B | reorder_then_combine_like_terms | detailed | 206 | 0.363 | 0.340 | 0.279 | 0.001 | 与6号答案同为先重排表达式再合并同类项；5号额外展示了重组后的式子，细节更丰富。 |
| A6 | 对 | B | reorder_then_combine_like_terms | detailed | 201 | 0.363 | 0.373 | 0.276 | 0.001 | 与5号答案同本质方法，都是先重排再合并；整体步骤完整，属于较详细写法。 |
| A7 | 对 | A | combine_like_terms | standard | 169 | 0.312 | 0.363 | 0.234 | 0.000 | 与1号答案同样是标准的合并同类项流程，结构一致，只是措辞略有变化。 |

## 5. 这题说明了什么

- `RatioMidLate` 很高，而且 `Alignment=1.000`，所以这题是标准的**方法级探索**正例。
- 这里当然也包含动作组织差异，但主要分叉已经上升到高层程序层，而不只是拆步和措辞层。
- `Local NN` 仍有价值，因为它能告诉你这两类方法是在什么时候真正拉开的。
