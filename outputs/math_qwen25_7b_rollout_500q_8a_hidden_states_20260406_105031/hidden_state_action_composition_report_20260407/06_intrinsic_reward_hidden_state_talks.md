# 用 Hidden State 设计 Intrinsic Reward：500 题证据版

> 如果你想先用“图一眼看懂”的方式进入这套结论，再回来看 reward 公式，建议先看 [07_intuitive_exploration_story.md](07_intuitive_exploration_story.md)。
>
> 那一页补了三类最直观的证据：
> - 500 题的同路距离 / 异路距离 / 分离余量曲线
> - 24 道标签题的 `同方法同走法 / 同方法不同走法 / 不同方法` pair 曲线
> - 经典题的 8 条降维轨迹图 + rollout 文本片段

这份文档只回答一个问题：

> 如果目标是给 GRPO 设计 intrinsic reward，hidden state 到底告诉了我们什么，哪些量真的值得拿来奖励“探索”，哪些量更适合交给 classifier 做“有效性判断”？

这份文档不再追求把所有指标都铺满，而是只保留和 reward 设计直接相关的量，并且把每个量的定义、证据图、规律、结论放在一起。

---

## 1. 我们在观察 hidden state 轨迹时，到底发现了什么性质

### 1.1 这次“探索”的定义

这 500 题的分析支持这样一个更准确的定义：

> 对数学题来说，探索不只等于“找到另一种高层解法”；探索更常见的形式，是在同一道题的一组 rollout 里，走出一种新的动作组合，也就是新的 hidden route。

这里的“动作组合”包括：

- 先做哪一步
- 哪一步拆细，哪一步合并
- 是否显式列中间量
- 是否插入检查句或规则解释
- 是偏符号化还是偏文字化
- 是先整理表达式再计算，还是边代入边计算

因此，hidden state 看到的探索至少有两层：

1. **方法级探索**  
   高层程序也变了，例如“直接计数”变成“组合后再排列”。
2. **动作组合级探索**  
   高层方法标签未必变，但动作顺序、拆步方式、检查方式、解释组织已经分开了。

对于数学题，这第二层尤其重要。很多题本来就没有太多完全不同的高层方法；如果只把“换方法”算探索，会低估模型真正能探索的空间。

### 1.2 hidden state 最重要的不是“终点不一样”，而是“中后段是否持续分叉”

对两条 rollout `i, j`，在 shared progress 点 `p` 上的距离定义为：

$$
d_p(i,j)=1-\cos(h_i(p), h_j(p))
$$

整条轨迹距离是：

$$
d_{\mathrm{traj}}(i,j)=\frac{1}{21}\sum_{p\in\{0,0.05,\dots,1.0\}} d_p(i,j)
$$

它能回答“整条 route 总体有多不一样”，但还不够。  
真正决定一条轨迹是否值得奖励的，不是前段有没有轻微扰动，而是：

> 到了解题已经展开的中后段，它是否仍保持一条非重复的 route。

因此，这次分析最后收敛到两个 reward 候选量：

### 1.3 候选量一：整条非重复基线 `Whole NN`

$$
n^{\mathrm{whole}}_{\mathrm{NN}}(i)=\min_{j\neq i} d_{\mathrm{traj}}(i,j)
$$

它回答的是：

> 这条 rollout 的整条 hidden route，在组内是不是复制品。

它的意义不是“发现新方法”，而是保住 **组内 non-collapse**。  
只要一条轨迹整条 route 不是复制品，它就应该得到一点探索奖励。

### 1.4 候选量二：中后段持续分叉 `Local MidLate 2NN`

在单个 progress 点上，允许最近邻变化：

$$
n_{\mathrm{local}}(i,p)=\min_{j\neq i} d_p(i,j)
$$

如果担心最近邻只是“同簇复制品”，就看第二近邻版本：

$$
n^{\mathrm{midlate},2}(i)=\mathrm{mean}_{0.35\le p\le 1.0}\operatorname{2ndMin}_{j\neq i} d_p(i,j)
$$

它回答的是：

> 排除最近复制品以后，这条 rollout 在中后段是否仍沿着一条和主要替代路线不同的路径在走。

这比整条 `Whole NN` 更细，也更接近 prefix intrinsic reward 真正想抓的“持续探索”。

### 1.5 为什么 `ER / Entropy / Anisotropy / ID` 不是主 reward

这些结构量当然有信息，但它们说的不是“有没有在探索”，而更像：

- `ER / Entropy`：当前 prefix 还保留了多少展开空间、多少信息量
- `Anisotropy`：是否向少数方向塌缩
- `ID`：局部自由度还有多少

也就是说，它们更像 **状态描述量** 或 **有效性量**，而不是主探索量。  
这正适合交给 prefix classifier：判断“这条已经分开的轨迹，到这里是否仍像一条能通向正确答案的轨迹”。

---

## 2. rollout 500 题、每题 8 条以后，我们得到了什么全局规律

### 2.1 数据范围

- 题目数：`500`
- rollout 总数：`4000`
- 正确 rollout：`2806`
- 错误 rollout：`1194`
- `75` 题没有正确 rollout
- `21` 题只有 `1` 条正确 rollout
- 可进行“正确组内比较”的题：`404`
- 其中正确 hidden route 自动分成多簇的题：`223`
- 其中保持单簇的题：`181`

所以，后面真正和“组内探索”相关的统计，核心是看这 `404` 道可比较题，尤其是其中的 `223` 道多簇题。

### 2.2 问题级证据：很多题的正确 hidden route 确实在中后段持续分叉

![ratio_curve](plots/global_ratio_curve_quantiles.png)

这张图画的是：

- 每道题先只取正确 rollout
- 自动聚类成正确 hidden 簇
- 在每个 progress 点上计算：

$$
\mathrm{Within}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在同一正确簇}\}
$$

$$
\mathrm{Between}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在不同正确簇}\}
$$

$$
\mathrm{Ratio}(p)=\frac{\mathrm{Between}(p)}{\mathrm{Within}(p)}
$$

这里的 `1` 不是绝对阈值，只是中性参考线：

- `>1`：组间比组内更远，说明 route 分叉更明确
- `≈1`：组间和组内差不多
- `<1`：组内已经很散，或者组间并没有真正拉开

在 `223` 道多簇正确题里，问题级中位数是：

| 指标 | 中位数 | 25%分位 | 75%分位 |
| --- | ---: | ---: | ---: |
| `TrajRatio` | `1.140` | `1.106` | `1.178` |
| `LateRatio` | `1.166` | `1.083` | `1.266` |
| `EndpointRatio` | `1.087` | `0.899` | `1.404` |
| `RatioMidLate` | `1.164` | `1.115` | `1.234` |
| `RatioFractionAbove1` | `0.667` | `0.619` | `0.762` |

这组数支持两个结论：

1. 数学题里的正确 rollout 并不是普遍都塌到唯一路线。  
2. 最稳定的分叉，不是只发生在前段，而是经常延续到中后段。

也就是说，**组内探索在 hidden space 里是真实存在的**。

### 2.3 answer-level 证据：原始最近邻均值会被“复制品”压低，所以不能只看原始均值

![candidate_metric_evidence](plots/global_candidate_metric_evidence.png)

这张图汇总的是几个候选量在全体 4000 条 rollout 上的三个证据：

- `corr(tokens, x)`：和长度的相关性，越低越好
- `Multi - Single(Correct)`：多簇正确题均值减去单簇正确题均值
- `corr(question_mean(x), RatioMidLate)`：题均值和问题级 `RatioMidLate` 的相关性

关键现象是：  
很多最近邻量的原始均值，在多簇题里反而不一定更高，甚至可能更低。这不是因为它们没用，而是因为：

> 多簇题内部经常先出现同簇复制品，最近邻会先被最近复制品“吃掉”。

所以，光看 answer-level 原始均值，容易低估探索。

### 2.4 真正更适合 reward 的，是“题内能不能把轨迹拉开”

![candidate_spread](plots/global_candidate_spread_evidence.png)

为了更贴近 GRPO 真正吃到的信号，我们看的是**题内离散度**：

$$
\mathrm{Spread}_q(m)=\sqrt{\frac{1}{|C_q|}\sum_{i\in C_q}(m_i-\bar m_q)^2}
$$

其中 `C_q` 是题目 `q` 的正确 rollout 集合。

这张图和下表最关键，因为 GRPO 不是比较“这题和那题谁更大”，而是比较“同一道题里，哪条 rollout 更值得奖励”。

| 候选量 | `corr(tokens, x)` | `corr(题内离散度, RatioMidLate)` | 结论 |
| --- | ---: | ---: | --- |
| `Whole NN` | `0.192` | `0.528` | 最强的整条 non-collapse 基线 |
| `Whole Late NN` | `0.183` | `0.504` | 也有用，但仍是整条级别 |
| `Local MidLate NN` | `0.192` | `0.458` | 能看中后段，但仍受最近复制品影响 |
| `Local MidLate 2NN` | `0.068` | `0.480` | 长度偏置最低，最适合做中后段 route reward |
| `Endpoint NN` | `0.342` | `-0.037` | 更像终点快照，不适合做主 reward |

这张表就是这次 reward 设计的核心证据。

它说明：

- `Whole NN` 的强项是：**题内离散度相关性最高**，因此最适合保组内 non-collapse。
- `Local MidLate 2NN` 的强项是：**长度相关性最低**，而且题内离散度相关性也很高，因此最适合做“中后段持续 route 分叉”的主候选。
- `Endpoint NN` 的问题是：它更像“最后站位”，但解释不了 route 是怎么分开的，因此只能做辅助。

### 2.5 结构量的作用：它们更像“探索是否仍然有序”

![structure_high_low](plots/global_structure_high_vs_low_midlate_nn.png)

这张图的分桶方法是：

- 先在每道题内部，只看正确 rollout
- 按 `local_nn_midlate` 做题内标准化
- `z >= 0.5` 归到“高探索桶”
- `z <= -0.5` 归到“低探索桶”

我重新把这两个桶的终点均值差也算了一遍。高探索桶相对低探索桶的平均差异是：

| 结构量 | 高探索 - 低探索 |
| --- | ---: |
| `ER` | `+0.436` |
| `Entropy` | `+0.043` |
| `Anisotropy` | `-0.014` |
| `ID` | `-0.036` |

同时，这两个桶在探索量上的差异更大：

| 量 | 高探索 - 低探索 |
| --- | ---: |
| `Whole NN` | `+0.072` |
| `Local MidLate 2NN` | `+0.081` |
| `Endpoint NN` | `+0.00077` |

这组数说明：

1. 高探索正确轨迹的 hidden state 通常更“展开”、更不塌缩。  
2. 但这些结构量的变化幅度，比直接的 route 分离量小得多。  
3. 所以它们更适合做 **有效性 gate / classifier 特征**，而不是直接当主 intrinsic reward。

一句话概括这部分：

> hidden state 给了我们两类可分离的信号：一类是“有没有在探索路线”，一类是“这条路线到这里是否仍然有序、有效”。前者应该进 reward，后者更适合进 classifier。

---

## 3. 对几道典型题来说，这些量到底区分出了什么

这部分只选三道题：

- 一道方法级探索强正例
- 一道动作组合级探索强正例
- 一道低探索 / 单路线基线

这样最能说明 reward 到底该奖励什么。

### 3.1 `question_00405`：方法级探索强正例

题页： [question_00405.md](cases/question_00405.md)

核心数值：

- 正确 rollout：`7`
- 正确簇数：`2`
- family 数：`3`
- `TrajRatio=1.460`
- `LateRatio=1.587`
- `EndpointRatio=2.047`
- `RatioMidLate=1.703`
- `Alignment=1.000`

![q405_ratio](plots/question_00405_ratio_curve.png)

![q405_local](plots/question_00405_local_nn_curve.png)

这题的文本差异，不只是“写得详细一点”。  
LLM family 已经明确分成：

- `direct_counting`
- `combination_permutation`

也就是：

- 一类是“按人顺序逐个分配办公室”
- 一类是“先选办公室，再把人排列进去”

这里 hidden state 告诉我们的，不是单纯“文本不同”，而是：

> 模型在中后段仍沿着两条不同的高层计数程序在走。

因此这题支持：

- `Whole NN` 应该奖励，因为整条 route 明显非重复
- `Local MidLate 2NN` 更应该奖励，因为中后段仍持续分开

这就是最标准的**方法级探索**。

### 3.2 `question_00387`：动作组合级探索强正例

题页： [question_00387.md](cases/question_00387.md)

核心数值：

- 正确 rollout：`8`
- 正确簇数：`3`
- family 数：`1`
- `TrajRatio=1.619`
- `LateRatio=1.500`
- `EndpointRatio=1.770`
- `RatioMidLate=1.584`
- `Alignment=0.500`

![q387_ratio](plots/question_00387_ratio_curve.png)

![q387_local](plots/question_00387_local_nn_curve.png)

这题所有答案的 family 都是 `substitution_evaluation`。  
也就是说，语义上都在做“代入求值”，没有明显换大方法。

但 hidden 指标并不小：

- `TrajRatio` 高
- `RatioMidLate` 高
- `EndpointRatio` 也不低

这说明：

> 即便所有答案都还在同一个“代入求值”框架里，模型也确实走出了多条稳定的动作组合路线。

文本上的对应差异包括：

- 先算 `5×4` 再算 `3×(-2)`，还是先整体代入
- 是否显式拆开中间结果
- 是否把负号和平方单独说明
- 是否用更多语言解释每一步

这题是最关键的证据之一，因为它直接说明：

> 对数学题来说，hidden trajectory 的稳定分叉，并不要求语义方法标签也分叉。动作组合级探索本身就应该被奖励。

这也是为什么 reward 不能只追求“新方法”，而应该奖励“新的有效动作组合”。

### 3.3 `question_00037`：低探索 / 单路线基线

题页： [question_00037.md](cases/question_00037.md)

核心数值：

- 正确 rollout：`8`
- 正确簇数：`1`
- family 数：`2`
- `TrajRatio=0.000`
- `LateRatio=0.000`
- `EndpointRatio=0.000`
- `RatioMidLate=0.000`

![q037_ratio](plots/question_00037_ratio_curve.png)

![q037_local](plots/question_00037_local_nn_curve.png)

这题文本上并不是一模一样的。  
有的答案是直接 `360÷5`，有的会先列出 `72,144,...` 再说最小非零角。

但 hidden state 给出的结论是：

> 这些差异没有形成稳定的 route 分叉；它们很快又并回同一路线。

这题的重要性在于它提供了一个反例：

- 不是只要文本不同，就该给探索奖励
- 只有当 hidden route 的中后段真的持续分开时，才更像值得奖励的探索

所以，reward 设计需要既能容纳“动作组合探索”，又不能把所有轻微文本差异都奖励进去。

---

## 4. 所以，我们应该怎样用这些量设计 intrinsic reward

### 4.1 这次不推荐的主 reward

不推荐直接把下面这些量当主 intrinsic reward：

- `Raw ER`
- `Raw Entropy`
- `Raw ID`
- `Raw Anisotropy`
- `CosDistSum`
- `Endpoint NN`

原因分别是：

- 结构量更像状态描述量，不是主探索量
- `CosDistSum` 容易吸附长度或拆步方式
- `Endpoint NN` 太像终点快照，不看过程

### 4.2 这次推荐的最小方案：一个“整条非重复”量 + 一个“中后段持续分叉”量

先在同题 rollout 组内做标准化：

$$
z_{\mathrm{group}}(m_i)=\frac{m_i-\mu_q(m)}{\sigma_q(m)+\epsilon}
$$

其中 `q` 是题目，`m_i` 是第 `i` 条 rollout 的某个指标。

然后定义两个 exploration 分数：

#### 整条 non-collapse 基线

$$
r_i^{\mathrm{whole}}=z_{\mathrm{group}}\left(n^{\mathrm{whole}}_{\mathrm{NN}}(i)\right)
$$

它的职责是：

> 不要让一组 rollout 都塌到复制品。

#### 中后段持续 route exploration

$$
r_i^{\mathrm{route}}=z_{\mathrm{group}}\left(n^{\mathrm{midlate},2}(i)\right)
$$

它的职责是：

> 奖励中后段仍持续保持非重复的动作组合路线。

### 4.3 prefix classifier 负责“有效性”，不是负责“定义探索”

训练 prefix classifier：

$$
g_i(p)=P(\text{最终正确}\mid \text{当前 prefix})
$$

然后在中后段做汇总：

$$
G_i=\mathrm{mean}_{0.35\le p\le 1.0} g_i(p)
$$

这个 `G_i` 的作用不是定义探索，而是回答：

> 这条已经分开的轨迹，到这里是否仍像一条有希望通向正确答案的轨迹。

这样分工最清楚：

- pairwise trajectory 量：定义探索
- structure + classifier：判断探索是否有效

### 4.4 推荐的最小 reward 形式

$$
r_i^{\mathrm{int}}=\left(\alpha r_i^{\mathrm{whole}}+\beta r_i^{\mathrm{route}}\right)\cdot \mathrm{stopgrad}(G_i)
$$

初始建议：

- `\alpha = 0.3`
- `\beta = 0.7`

原因是：

- `r^{whole}` 保住组内非重复，防止 collapse
- `r^{route}` 强调中后段持续探索
- `G_i` 把明显无效的分叉压下去

如果你要再保守一点，可以把 endpoint 只作为很小的辅助项：

$$
r_i^{\mathrm{aux-end}}=\gamma \cdot z_{\mathrm{group}}(n^{\mathrm{endpoint}}_{\mathrm{NN}}(i))
$$

其中 `\gamma` 应很小，例如 `0.05` 或更低。  
它只能做“最后站位也不同”的补充确认，不能做主项。

---

## 5. 最后把这次分析压成一句可执行的结论

如果把这 500 题的 hidden-state talks 压成一句最重要的话，那就是：

> 对数学题来说，探索不是“写得更长”，也不是“只有换方法才算”；探索更常见地表现为同题 rollout 组内在中后段持续保持非重复的 hidden route，而这种 route 既可能对应新方法，也可能对应同方法下的新动作组合。

因此，最合理的分工是：

1. 用 `Whole NN` 奖励整条 non-collapse。  
2. 用 `Local MidLate 2NN` 奖励中后段持续 route exploration。  
3. 用 `ER / Entropy / Anisotropy / ID` 训练 prefix classifier，判断这条探索到这里是否仍然有效。  
4. 不要再把所有结构量线性硬加成一个大杂烩 reward。

从这份证据出发，GRPO 的目标就不再是“逼模型统一收敛到唯一路径”，而是：

> 在保证正确性的前提下，维持同题组内多条有效动作组合路线并存。

这正是你现在真正需要的 intrinsic reward 口径。
