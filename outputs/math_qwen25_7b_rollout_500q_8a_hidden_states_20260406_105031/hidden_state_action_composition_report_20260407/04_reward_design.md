# 基于动作组合探索的 reward 设计

## 1. 目标

这次 reward 设计的目标不再写成“逼模型找新方法”，而是更准确地写成：

1. 组内不要塌到唯一路径
2. 允许模型在同一题里走出新的有效动作组合
3. 如果这些新动作组合已经上升到方法级分叉，也应该继续奖励
4. 这种探索必须尽量是有效的，而不是纯乱走

## 2. 不再推荐的做法

- 直接奖励 `Raw ER`
- 直接奖励 `Raw CosDistSum`
- 直接奖励 `EndpointDist`
- 把很多结构量线性硬加

这些做法的问题还是一样：

- 要么太像长度代理
- 要么太像终点快照
- 要么解释链条不够清楚

## 3. 这次更合理的两层探索量

### 3.1 整条非重复基线：`Whole NN`

$$
r^{whole}_i = z_{\mathrm{group}}\left(\min_{j\neq i} d_{traj}(i,j)\right)
$$

它回答的是：

> 在同一道题的一组 rollout 里，这条答案的整条 hidden route 是不是复制品

这项的作用不是“发现新方法”，而是保住组内非重复性。  
它能覆盖：

- 方法级探索
- 动作组合级探索

### 3.2 中后段持续分叉：`Local MidLate 2NN`

$$
r^{route}_i = z_{\mathrm{group}}\left(\mathrm{mean}_{0.35\le p\le 1.0} \operatorname{2ndMin}_{j\neq i} d_p(i,j)\right)
$$

它回答的是：

> 排除最近复制品以后，这条 rollout 在中后段是否仍然沿着一条和主要替代路线不同的路径在走

这项比 `Whole NN` 更细，更像 prefix intrinsic reward 该抓的东西。

## 4. 有效性 gate：prefix classifier

训练 classifier 估计：

$$
g_i(p)=P(\text{最终正确}\mid \text{当前 prefix})
$$

然后把它在中后段汇总成：

$$
G_i = \mathrm{mean}_{0.35\le p\le 1.0} g_i(p)
$$

它的职责很明确：

- 不负责定义探索
- 只负责判断这条探索到这里是否仍然有效

这正对应前面报告里的结构结论：  
`ER / Entropy / ID / Anisotropy` 更像有效性状态特征，而不是主 exploration score。

## 5. 最小可用版本

我现在更推荐从这个版本开始：

$$
r^{int}_i = \left(\alpha r^{whole}_i + \beta r^{route}_i\right)\cdot \mathrm{stopgrad}(G_i)
$$

初始建议：

- `\alpha = 0.3`
- `\beta = 0.7`

这样做的原因是：

- `r^{whole}` 负责保住组内 non-collapse，也把动作组合探索纳进来
- `r^{route}` 负责强调中后段持续分叉
- `G_i` 负责把无效分叉压下去

## 6. 为什么这次不再把 `Whole NN` 压得很小

上一版里，`Whole NN` 更像一个很小的 baseline。  
这次不建议再把它压得过低，原因是理念已经变了：

- 如果你承认“同方法内的新动作组合”也是探索
- 那么整条 route 的非重复本身就有价值

当然，它仍然不能单独定义“是不是高质量探索”，所以必须和 `r^{route}` 以及 `G_i` 配合。

## 7. endpoint 为什么仍然只能做辅助

endpoint 有用，但它只回答：

> 最后站在不一样的位置了吗？

它回答不了：

> 这条轨迹在中后段有没有持续地走出新的动作组合？

所以 endpoint 最多只能做很小的 bonus，不能做主项。

## 8. 如果以后要再细分

如果你后面想进一步区分“方法级探索”和“动作组合级探索”，可以在分析层继续用 `Alignment` 或 family 标注做分型。  
但在线 reward 这里，我不建议一开始就引入语义 family 判别器。

更稳的分工是：

- pairwise trajectory 指标：定义探索
- prefix classifier：判断探索是否有效
- family 标注：离线分析探索属于哪一层

## 9. 训练顺序

1. 先用 `prefix_features.csv + derived_answer_metrics.csv` 训练轻量 classifier。
2. 先做 `r^{whole}` 单独 ablation。
3. 再做 `r^{route}` 单独 ablation。
4. 再做 `(\alpha r^{whole} + \beta r^{route}) * G_i`。
5. endpoint 只在最后做很小的附加实验。

## 10. 这一版的核心句子

> intrinsic reward 不该只奖励“新方法”，而应该奖励“新的有效动作组合”；方法级探索只是动作组合探索里更高层的一种。
