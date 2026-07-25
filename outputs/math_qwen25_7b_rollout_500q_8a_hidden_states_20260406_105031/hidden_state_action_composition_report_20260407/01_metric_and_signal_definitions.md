# 指标与信号定义

这页有一个总原则要先说明：  
下面这些 `trajectory / novelty / ratio` 指标，首先衡量的是 **hidden route 的分化**。  
这种分化既可能对应“方法不同”，也可能对应“同方法下动作组合不同”。  
是否已经上升到“语义方法变化”，要结合文本和 family 标注判断，不能直接从距离本身跳结论。

## 1. 原始结构指标

- `ER / Effective Rank`：对当前 prefix hidden state 矩阵的谱做归一化后得到的有效维度数。值越高，说明表示质量没有只压在极少数方向上。
- `Entropy`：同样来自谱分布，表示能量分散程度。
- `Anisotropy`：表示 hidden state 是否朝少数共同方向塌缩。值越高，方向越集中。
- `ID / Intrinsic Dimension`：局部内在维度估计，想看的是“prefix 表示需要多少自由度来展开”。

## 2. 路径指标

- `CosDistSum`：相邻 hidden state 余弦距离的累计和。
- `AvgCosDistSum`：`CosDistSum / 点数`。如果要排除“只是更长”带来的影响，要优先看平均版。
- `EndpointDist / Endpoint NN`：只看最终 hidden state 的距离。

## 3. 旧的整条轨迹 novelty

对一条 rollout `i` 和另一条 rollout `j`，先在 21 个 shared progress 点上算距离，再取平均：

$$
d_{traj}(i,j)=\frac{1}{21}\sum_{p\in\{0,0.05,\dots,1\}} \left(1-\cos(h_i(p), h_j(p))\right)
$$

旧的 `NN Trajectory Novelty` 是：

$$
n^{whole}_{NN}(i)=\min_{j\neq i} d_{traj}(i,j)
$$

它的优点是直观，缺点是粒度粗，因为它要求“同一个最近邻”覆盖整条轨迹。

## 4. 这次新增的局部 novelty

在每个 shared progress 点 `p` 上，允许最近邻改变：

$$
n_{local}(i,p)=\min_{j\neq i} \left(1-\cos(h_i(p), h_j(p))\right)
$$

然后再做分段平均：

$$
n^{early}(i)=\mathrm{mean}_{p\le 0.30} n_{local}(i,p)
$$

$$
n^{mid}(i)=\mathrm{mean}_{0.35\le p\le 0.65} n_{local}(i,p)
$$

$$
n^{late}(i)=\mathrm{mean}_{p\ge 0.70} n_{local}(i,p)
$$

$$
n^{midlate}(i)=\mathrm{mean}_{0.35\le p\le 1.00} n_{local}(i,p)
$$

这样做的意义是：探索不一定表现为“整条都换了一个最近邻”，也可能是中后段才真正分叉。

如果你担心最近邻只是同簇复制品，还可以看第二近邻版本：

$$
n^{midlate,2}(i)=\mathrm{mean}_{0.35\le p\le 1.00} \operatorname{2ndMin}_{j\neq i} d_p(i,j)
$$

它的作用是排除掉那个最近的复制答案，去看“第二近的备选路线”是否仍然离得够远。

## 5. 正确簇的 pairwise ratio curve

对同一道题，在正确 rollout 自动聚类之后，按每个 progress 点分别算：

$$
\mathrm{Within}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在同一正确簇}\}
$$

$$
\mathrm{Between}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在不同正确簇}\}
$$

$$
\mathrm{Ratio}(p)=\frac{\mathrm{Between}(p)}{\mathrm{Within}(p)}
$$

这里的 `1` 不是绝对阈值，只是中性参照线。`Ratio(p)>1` 只表示在这个 progress 点上，组间比组内更远。

## 6. 为什么这次同时看 `whole` 和 `local`

- `whole NN` 更适合做组内 anti-collapse，因为它奖励“整条路线不重复”。
- `local NN` 更适合解释探索发生在什么阶段。
- `local 2NN` 更适合在存在簇内复制品时，衡量“排除最近复制品后的真实分离”。
- `Ratio curve` 不是 answer-level 奖励，而是 question-level 证据：它告诉我们“这道题的正确解法分叉到底是否持续存在”。 
