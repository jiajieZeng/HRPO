# Intrinsic Reward 设计草案

这份文档的目标不是给一个唯一正确的 reward，而是把前面分析里可量化的量整理成适合 GRPO 的结构。

你的目标是：

- 鼓励同一道题下出现更多不同 reasoning trajectory
- 避免所有样本坍塌到一条很窄的路径
- 又不要把“纯随机胡写”当成高探索

因此 reward 最好分成四层。

## 1. 终点新颖度

终点新颖度衡量的是：这个样本最后落点是不是和别的样本不一样。

推荐使用 hidden 终点最近邻距离：

`r_end(a) = min_{b != a} d_end^H(a,b)`

也就是：

`r_end(a) = min_{b != a} (1 - cos(h_{a,T_a}, h_{b,T_b}))`

理由：

- 用 hidden 而不是 2D，更不容易被 PCA 投影误导。
- 用最近邻而不是平均值，更接近“这个点是不是在复制已有样本”。

## 2. 轨迹新颖度

轨迹新颖度衡量的是：这条样本中途的 reasoning process 是否和别的样本不同。

推荐分成两项。

### 2.1 2D trajectory novelty

`r_traj2d(a) = mean_{b != a} D_traj^2D(a,b)`

### 2.2 hidden trajectory novelty

`r_trajH(a) = mean_{b != a} D_traj^H(a,b)`

解释：

- `r_traj2d` 更接近图上的 branch shape，便于解释。
- `r_trajH` 更稳，更适合真正进 reward。

如果你只保留一项，优先保留 `r_trajH`。

## 3. 分叉阶段奖励

并不是所有的轨迹差异都同样有价值。

如果差异只出现在最后一句 boxed 格式，奖励不应该很大。
如果差异出现在中段关键 branch point，奖励应该更高。

先找全局高方差阶段集合 `M*`：

`Var_stage(m) = mean_{a<b} D_stage^m(a,b)`

取方差最高的前 `K` 个阶段，形成 `M*`。

然后对每条答案定义 branch-stage reward：

`r_branch(a) = mean_{m in M*} mean_{b != a} D_stage^m(a,b)`

如果某条答案在关键阶段明显偏离已有路径，它的 `r_branch` 就会更高。

这项 reward 比单纯的 endpoint novelty 更贴近“探索了不同 reasoning 过程”。

## 4. Anti-Collapse 奖励

如果一大批样本都掉进同一个 trajectory cluster，就说明发生了路径坍塌。

对样本 `a` 所在的 trajectory cluster 记为 `C(a)`，batch size 为 `N`，则：

`r_collapse(a) = log(N / |C(a)|)`

解释：

- 如果 `|C(a)|` 很大，说明这条样本属于主流拥挤路径，bonus 小。
- 如果 `|C(a)|` 很小，说明这条样本处在少见 cluster，bonus 大。

这项可以直接抑制 mode collapse。

## 5. 推荐的组合形式

最直接的版本：

`r_int(a) = lambda_1 * z(r_end(a)) + lambda_2 * z(r_trajH(a)) + lambda_3 * z(r_branch(a)) + lambda_4 * z(r_collapse(a))`

其中 `z(.)` 是 robust 标准化，例如：

`z(x) = (x - median(x)) / (MAD(x) + eps)`

推荐原因：

- 不同题、不同 batch 的尺度差异会很大
- 直接线性相加前最好先做 robust normalization

## 6. 更稳的版本：加质量门控

如果你担心模型学会“乱写来骗多样性 reward”，可以加一个质量门控项 `g(a)`：

`r_int_gate(a) = g(a) * r_int(a)`

门控项可以有三种常见做法。

### 6.1 用外部任务 reward 门控

`g(a) = clip(r_task(a), 0, 1)`

如果你已经有 correctness reward，这是最直接的。

### 6.2 用格式 / completion 有效性门控

例如必须满足：

- 有明确的 `Therefore, the answer is \boxed{...}.`
- response 不是空
- reasoning steps 结构合法

这适合在训练早期 correctness 还很低的时候使用。

### 6.3 用软门控

`g(a) = sigmoid(beta * (r_task(a) - c))`

这样不会把“略有探索但暂时没答对”的样本完全砍掉。

## 7. 训练时更推荐奖励哪个 cluster

如果分析里出现以下现象：

### 情况 A

同一个最终答案出现在多个 trajectory cluster。

解释：

- 这是最值得奖励的情况。
- 因为它对应“同答不同过程”。

推荐：

- 提高 `r_trajH`
- 提高 `r_branch`
- 终点奖励 `r_end` 只作为辅项

### 情况 B

同一个 trajectory cluster 里混有多个最终答案。

解释：

- 这更像“同一路径，后段局部算错或格式偏掉”。

推荐：

- 不要单纯因为 rare endpoint 就给很高奖励
- 更应该看 `r_branch` 是否来自中段关键阶段，而不是末段

### 情况 C

2D trajectory cluster 和 hidden trajectory cluster 一致性高。

解释：

- 说明路径分叉比较真实，不是图像投影幻觉。

推荐：

- 可以放心把 trajectory novelty 当成主要 intrinsic reward

## 8. 我更建议的实际公式

如果你要一个我认为最稳的版本，我建议先用：

`r_int(a) = g(a) * [0.20 * z(r_end(a)) + 0.45 * z(r_trajH(a)) + 0.25 * z(r_branch(a)) + 0.10 * z(r_collapse(a))]`

理由：

- 终点差异只占 20%，避免奖励“只在最后一句偏掉”的样本。
- hidden trajectory 占 45%，因为它最接近真实 reasoning path。
- branch-stage 占 25%，专门鼓励关键阶段分叉。
- anti-collapse 占 10%，只做轻量均衡，不要过强到把噪声 cluster 全抬上去。

## 9. 如果你想做 cluster-level reward

也可以不按连续距离打分，而是先聚类，再给 cluster 奖励。

例如：

`r_cluster(a) = log(K / freq(C(a)))`

其中：

- `K` 是 trajectory cluster 总数
- `freq(C(a)) = |C(a)| / N`

然后再乘质量门控：

`r_cluster_gate(a) = g(a) * r_cluster(a)`

这种做法更粗，但更稳，也更容易解释。

## 10. 什么时候不要奖励

有几种 rare trajectory 不该直接给高分：

1. 只在最后 boxed 格式不同，但中途几乎完全一样。
2. 只有最后一个算术数字错了，前面过程完全复制。
3. hidden trajectory 跟主簇很像，只是 2D 图上投影拉开。

因此推荐把以下条件之一作为抑制项：

- 如果 `r_trajH` 很低，只靠 `r_end` 高，不给高分。
- 如果分叉主要集中在最后一个阶段，降低 `r_branch` 权重。
- 如果 cluster 只是格式 cluster，而不是 reasoning cluster，单独降权。

## 11. 最小可落地版本

如果你现在想尽快在 GRPO 里接起来，我建议先实现这四个量：

1. `endpoint_nearest_hidden_cosine`
2. `trajectory_distance_hidden_mean`
3. `branch_stage_score`
4. `anti_collapse_bonus`

这四个量现在已经在每题的 `analysis.json` 和报告里给出来了。

最小版 reward：

`r_int_min(a) = g(a) * [0.5 * z(trajectory_distance_hidden_mean) + 0.3 * z(branch_stage_score) + 0.2 * z(anti_collapse_bonus)]`

这个版本已经足够开始做“鼓励不同 reasoning 轨迹”的实验。
