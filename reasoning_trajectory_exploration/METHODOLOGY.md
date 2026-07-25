# Reasoning Trajectory Exploration 方法文档

这套分析针对的是已经拼接 prompt 的
`question_shared_newline_mean_pool_before_pca` 轨迹。

核心目标不是只看“最后答对还是答错”，而是把以下几件事拆开：

1. 终点是否落在相近的表示区域。
2. 中途轨迹是否真的走过了相近的 reasoning path。
3. 这些差异是否只是 PCA 可视化假象，还是在降维前 hidden space 里也成立。
4. 哪些量可以直接变成鼓励探索、避免路径坍塌的 intrinsic reward。

## 1. 基本对象

对某一道题的第 `a` 条答案：

- prompt 向量：`p_a in R^d`
- newline mean-pool 后的 response 段向量：
  `h_{a,1}, ..., h_{a,T_a} in R^d`
- 把 prompt 段拼在最前面后，得到 hidden trajectory：
  `H_a = [p_a, h_{a,1}, ..., h_{a,T_a}]`
- 对同一题所有答案一起做 shared PCA 后，得到 2D 轨迹：
  `X_a = [x_{a,0}, x_{a,1}, ..., x_{a,T_a}]`
  其中 `x_{a,0}` 是 prompt 点。

## 2. 终点聚类

终点聚类只关心最后一个段向量，不关心中途是怎么走过来的。

### 2.1 共享 PCA 平面上的终点距离

`d_end^2D(a,b) = ||x_{a,T_a} - x_{b,T_b}||_2`

这是图上肉眼看到的“终点离得近不近”。

### 2.2 降维前 hidden 终点距离

`d_end^H(a,b) = 1 - cos(h_{a,T_a}, h_{b,T_b})`

这一步的作用是校验：

- 如果 2D 图里看起来聚在一起，`d_end^H` 也小，那就说明它不只是投影巧合。
- 如果 2D 很近但 `d_end^H` 不近，说明这个终点 cluster 需要谨慎解释。

### 2.3 终点聚类规则

对一个距离矩阵 `D`，先定义每个答案的最近邻距离：

`n_a = min_{b != a} D(a,b)`

然后用自适应阈值：

`tau = median({n_a}) * alpha`

这里：

- 终点聚类的 `alpha = 1.35`

再建图：

- 如果 `D(a,b) <= tau`，就在 `a,b` 之间连边。
- 图的连通分量就是 cluster。

所以终点聚类实际上有两套：

1. `E2D`：用 `d_end^2D`
2. `EH`：用 `d_end^H`

## 3. 轨迹聚类

轨迹聚类关心的是整条 path，而不是只看最后一个点。

## 3.1 离散导数和方向

在 2D 轨迹里：

`v_{a,t} = x_{a,t} - x_{a,t-1}`

`u_{a,t} = v_{a,t} / ||v_{a,t}||_2`

这里：

- `v_{a,t}` 是离散导数。
- `u_{a,t}` 是局部方向。

解释：

- 如果两条轨迹的 `u_{a,t}` 差很多，说明它们在该阶段的 reasoning move 不一样。
- 如果某一阶段的方向差异集中变大，说明那一段更像 branch point。

## 3.2 重采样

不同答案的 newline 段数不同，所以先按弧长把轨迹统一重采样到 `M` 个阶段。

令累计弧长：

`s_{a,t} = sum_{i=1}^t ||v_{a,i}||_2`

按总弧长归一化后，在均匀网格上做插值，得到：

`tilde{x}_{a,0}, ..., tilde{x}_{a,M}`

以及重采样后的方向：

`tilde{u}_{a,1}, ..., tilde{u}_{a,M}`

脚本默认 `M = 6`。

## 3.3 2D trajectory distance

脚本对每对答案 `(a,b)` 计算三部分：

### 位置差异

`D_pos^2D(a,b) = mean_m ||tilde{x}_{a,m} - tilde{x}_{b,m}||_2`

### 方向差异

`D_dir^2D(a,b) = (1/M) * sum_{m=1}^M (1 - cos(tilde{u}_{a,m}, tilde{u}_{b,m}))`

### 路径长度差异

设整条 2D polyline 的长度为 `L_a`，则：

`D_len^2D(a,b) = |L_a - L_b|`

### 组合距离

脚本先把位置项和长度项按 pairwise median 做尺度归一化，再组合：

`D_traj^2D(a,b) = D_pos^2D(a,b) / s_pos + D_dir^2D(a,b) + 0.25 * D_len^2D(a,b) / s_len`

这里：

- `s_pos` 是所有非零 `D_pos^2D` 的 median
- `s_len` 是所有非零 `D_len^2D` 的 median

这意味着：

- 位置差异和方向差异同等重要。
- 长度差异只作为弱正则项，不主导聚类。

## 3.4 降维前 hidden trajectory distance

对 hidden trajectory `H_a` 也做相同的重采样，得到：

`tilde{h}_{a,0}, ..., tilde{h}_{a,M}`

和 hidden-space 的方向：

`tilde{g}_{a,m} = tilde{h}_{a,m} - tilde{h}_{a,m-1}`

### hidden 点位差异

`D_pos^H(a,b) = mean_m (1 - cos(tilde{h}_{a,m}, tilde{h}_{b,m}))`

### hidden 方向差异

`D_dir^H(a,b) = (1/M) * sum_{m=1}^M (1 - cos(tilde{g}_{a,m}, tilde{g}_{b,m}))`

### hidden trajectory 组合距离

`D_traj^H(a,b) = D_pos^H(a,b) + 0.5 * D_dir^H(a,b)`

这里把 hidden 点位差异放更高权重，是因为 hidden 轨迹本身已经在原空间里，方向项只做补充。

轨迹聚类也有两套：

1. `T2D`：用 `D_traj^2D`
2. `TH`：用 `D_traj^H`

轨迹聚类阈值同样采用最近邻中位数乘常数，但这里：

- `alpha = 1.25`

因为轨迹距离的变化通常比终点距离更大，阈值稍紧更容易看到分叉。

## 4. 阶段级分叉量

对 2D 轨迹，在阶段 `m` 的两条轨迹方向差异定义为：

`D_stage^m(a,b) = 1 - cos(tilde{u}_{a,m}, tilde{u}_{b,m})`

如果两个 cluster 分别为 `C_i, C_j`，则它们在阶段 `m` 的平均分叉强度为：

`D_stage^m(C_i,C_j) = mean_{a in C_i, b in C_j} D_stage^m(a,b)`

这个量用于回答：

- 到底是第几段开始分叉？
- 分叉发生在“列式阶段”“代换阶段”“验算阶段”还是“最后组织答案阶段”？

## 5. 轨迹弯折程度

定义转向角：

`turn_{a,t} = arccos(cos(v_{a,t}, v_{a,t+1}))`

平均转向角：

`kappa_a = mean_t turn_{a,t}`

解释：

- `kappa_a` 小：轨迹更直，reasoning 顺序更稳定。
- `kappa_a` 大：轨迹有更多折返、插入步骤、或局部修正。

## 6. 聚类和文本怎么对齐

每个 plotted point 都对应一个 newline segment，所以每条答案都能同时拿到：

- 该段的 hidden vector
- shared PCA 下的 2D 点
- 该段的原始文本

因此报告里会同时给：

1. cluster 的成员和预测答案
2. cluster 内部共有的 response motifs
3. cluster 的代表答案
4. 代表答案在早期 / 中期 / 后期的段落摘录
5. cluster 对之间分叉最强阶段的原文摘录

这样就能把“几何形状上的分叉”映射回“文本上的微观 reasoning 差异”。

## 7. 要怎么读这些结果

这类短数学题一般没有很多完全不同的大解法，所以更常见的是：

- 同一大框架，但中间检查顺序不同
- 同一大框架，但某个局部换元/验算方式不同
- 同一大框架，但某一步算错了
- 同一大框架，但最后答案格式偏掉

因此：

- 终点 cluster 更像“最后落在什么状态”
- trajectory cluster 更像“中途走过了什么过程”

如果一个终点 cluster 被 trajectory cluster 拆开，说明：

- “同样的最后状态”可能来自不同过程

如果一个 trajectory cluster 里混有多个最终答案，说明：

- “同一条大路径”里发生了后段局部分叉

这也是后续设计 intrinsic reward 时，必须同时考虑 endpoint novelty 和 trajectory novelty 的原因。
