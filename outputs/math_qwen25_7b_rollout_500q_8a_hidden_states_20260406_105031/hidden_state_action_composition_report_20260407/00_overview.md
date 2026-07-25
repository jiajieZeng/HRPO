# 500Q Hidden State Talks 总览（动作组合探索版）

> 如果你现在要截图、汇报，或者想先用更直观的方式理解“探索到底长什么样”，建议先看 [07_intuitive_exploration_story.md](07_intuitive_exploration_story.md)。
>
> 那一页把 `ratio` 降成辅助量，改成先看：
> 1. 同路距离
> 2. 异路距离
> 3. 分离余量 `Gap = 异路距离 - 同路距离`
> 4. 经典题的 8 条降维轨迹图
> 5. rollout 文本片段和对应 pair 曲线

## 1. 这版报告改了什么口径

这版最重要的改动只有一句话：

> 数学题里的探索，不只包括“换一种数学方法”，也包括“在同一方法框架内，换一种动作组合、组织顺序、展开粒度、符号化方式和中间检查方式”。

前一版里，`hidden trajectory` 分开但 `family` 没明显分开的题，经常被降成“只是组织差异”。  
这版不再这么处理。现在统一把探索分成两层：

1. **方法级探索**  
   语义 family 也分开了，例如“先重排再合并” vs “直接合并”，或“直接计数” vs “组合后排列”。
2. **动作组合级探索**  
   大的数学方法标签可能没变，但 rollout 的动作编排已经分开了，例如：
   - 先代入再整理，还是先拆项再代入
   - 是否把一步拆成多步
   - 是否显式列中间量
   - 是否插入规则说明、检查句、条件筛选
   - 是否偏符号化，还是偏文字解释

对 GRPO 来说，这两类都属于**可奖励的组内探索**。  
区别只在于：前者更像“换路线”，后者更像“同一路线上的新走法”。

## 2. 数据规模

- 题目数：`500`
- rollout 数：`4000`
- 正确 rollout：`2806`
- 错误 rollout：`1194`
- 正确自动成多簇的题数：`223`

这里的“多簇”指的是：同一道题的正确 rollout 在 hidden trajectory 上自动分成了不止一个簇。  
它不是“人工认定一定有多种数学解法”，而是“这道题内部确实出现了多条稳定的 hidden route”。

## 3. 先把这页反复出现的术语说清楚

### 3.1 `progress`

每条 rollout 都被压到 `21` 个 shared progress 点：

$$
p \in \{0, 0.05, 0.10, \dots, 1.00\}
$$

所以图里的横轴 `Progress`，表示“解题过程走到了整条 rollout 的哪个相对位置”，不是文本里的自然段编号。

### 3.2 整条轨迹距离 `d_{traj}`

对两条 rollout `i, j`，先在这 `21` 个 progress 点分别取 hidden state，再算余弦距离，然后取平均：

$$
d_{traj}(i,j)=\frac{1}{21}\sum_{p}(1-\cos(h_i(p), h_j(p)))
$$

它回答的是：两条 rollout 的整条 hidden 轨迹总体有多不一样。  
注意，这个“不一样”首先是 **route / 动作组合层面** 的不一样，不自动等于“数学方法不同”。

### 3.3 局部最近邻距离 `Local NN`

在单个 progress 点 `p` 上，一条 rollout 到组内最近邻的距离定义为：

$$
n_{local}(i,p)=\min_{j \neq i}(1-\cos(h_i(p), h_j(p)))
$$

它回答的是：在这个具体位置，这条 rollout 有没有脱离“最像它的那条轨迹”。

报告里常用的中后段版本是：

$$
n^{midlate}(i)=\mathrm{mean}_{0.35 \le p \le 1.00} n_{local}(i,p)
$$

如果担心最近邻只是“同簇复制品”，再看第二近邻版本：

$$
n^{midlate,2}(i)=\mathrm{mean}_{0.35 \le p \le 1.00}\operatorname{2ndMin}_{j \neq i} d_p(i,j)
$$

它更接近“排除掉最近复制品之后，这条 rollout 到第二近替代路线还有多远”。

### 3.4 正确簇分离比值 `Ratio(p)`

对同一道题，只在正确 rollout 内部算两类距离：

$$
\mathrm{Within}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在同一正确簇}\}
$$

$$
\mathrm{Between}(p)=\mathrm{mean}\{d_p(i,j): i,j \text{ 在不同正确簇}\}
$$

$$
\mathrm{Ratio}(p)=\frac{\mathrm{Between}(p)}{\mathrm{Within}(p)}
$$

这里的 `1` 不是绝对阈值，只是中性参照线：

- `Ratio(p) > 1`：这个 progress 点上，组间比组内更远。
- `Ratio(p) = 1`：组间和组内差不多。
- `Ratio(p) < 1`：组内本身已经很散，或者组间没有真正拉开。

中后段均值写成：

$$
\mathrm{RatioMidLate}=\mathrm{mean}_{0.35 \le p \le 1.00}\mathrm{Ratio}(p)
$$

它描述的不是“方法不同”，而是：**这道题在求解后半段，是否存在持续的 route 分叉。**

### 3.5 题内离散度

对题目 `q` 和某个 answer-level 指标 `m`，题内离散度定义为：

$$
\mathrm{Spread}_q(m)=\sqrt{\frac{1}{|C_q|}\sum_{i \in C_q}(m_i-\bar m_q)^2}
$$

其中 `C_q` 是这道题的正确 rollout 集合，`\bar m_q` 是这道题内部的平均值。

这个量很关键，因为 GRPO 的 intrinsic reward 不是拿来比较“这道题和那道题谁大”，而是拿来比较“同一道题里哪条 rollout 更值得奖励”。

### 3.6 `Cluster-Family Alignment`

24 道代表题里，我额外用了 LLM 对 8 条答案做语义 family 标注。  
为了看 hidden cluster 和语义 family 是否同向分化，定义：

$$
\mathrm{Alignment}=0.5 \times (\mathrm{簇内同family比例}+\mathrm{簇间异family比例})
$$

它的作用是**给探索分型**：

- `Alignment` 高：更接近方法级探索
- `Alignment` 中低：更接近动作组合级探索

这里也要强调：  
`Alignment` 低，不等于“没有探索”；只表示这类探索没有明显上升到“语义 family 改变”这一层。

## 4. 这版的探索分型

### 4.1 方法级探索

判读特征：

- `RatioMidLate` 高
- hidden 正确簇分得开
- `Alignment` 也高
- rollout 文本里确实能看到不同解题方法或不同高层程序

代表题：

- [question_00384](cases/question_00384.md)
- [question_00405](cases/question_00405.md)
- [question_00161](cases/question_00161.md)

### 4.2 动作组合级探索

判读特征：

- `RatioMidLate` 也高
- hidden 正确簇同样分得开
- 但 `Alignment` 不高，或者语义 family 基本单一
- rollout 文本里更多看到的是动作顺序、拆步力度、符号化方式、中间检查和解释组织的差异

这类题以前容易被低估。  
这版明确改口：**它属于动作组合级探索。**

代表题：

- [question_00442](cases/question_00442.md)
- [question_00387](cases/question_00387.md)
- [question_00488](cases/question_00488.md)

### 4.3 低探索 / 单路线

判读特征：

- `RatioMidLate` 接近 `1` 或几乎没有抬升
- hidden 轨迹即便前段略有扰动，也很快并回同一路线
- 文本上可能仍有轻微差别，但没有形成稳定的 route 分叉

代表题：

- [question_00037](cases/question_00037.md)
- [question_00087](cases/question_00087.md)

## 5. 全局证据图

### 5.1 正确簇的 `Ratio(p)` 曲线

![ratio_curve](plots/global_ratio_curve_quantiles.png)

这张图只统计 **正确自动成多簇** 的题，也就是 `223` 道“正确 rollout 至少形成两个 hidden 簇”的题。

图中内容：

- 横轴：`Progress`
- 纵轴：`Ratio(p)=Between(p)/Within(p)`
- 实线：所有多簇正确题在该 progress 点上的均值
- 阴影：`25%` 到 `75%` 分位带
- 虚线 `y=1`：中性参照线，不是硬阈值

这张图支持的结论：

- 500 题里，持续分叉并不是只出现在最前段。
- `TrajRatio` 中位数是 `1.140`
- `LateRatio` 中位数是 `1.166`
- `RatioMidLate` 中位数是 `1.164`

所以更值得奖励的探索，不是“开头稍微换句话”，而是**到中后段仍保持非重复的 route**。  
这个 route 既可能对应新方法，也可能对应同方法内的新动作组合。

### 5.2 `Local NN`：正确 vs 错误

![local_nn_status](plots/global_local_nn_by_status.png)

图中内容：

- 横轴：`Progress`
- 纵轴：`Local NN Dist = n_{local}(i,p)`
- 绿线：正确 rollout 在每个 progress 点上的均值
- 红线：错误 rollout 在每个 progress 点上的均值

这张图说明的不是“哪个更探索”，而是：**hidden 分叉在什么阶段发生**。

怎么读：

- 只有前段有尖峰，后面回落：更像前面铺垫、措辞、列式方式不同。
- 中后段还持续较高：更像 route 还在继续分开。

因此这张图只给阶段信息，不直接当 reward。

### 5.3 `Local NN`：单簇正确题 vs 多簇正确题

![local_nn_multi](plots/global_local_nn_single_vs_multi.png)

这里比较的是：

- 蓝线：最终只有 `1` 个正确 hidden 簇的题
- 红线：最终形成 `2` 个或更多正确 hidden 簇的题

要点是：这里的“多簇”只表示 **hidden route 更丰富**，不等于“肯定有多种语义方法”。

这张图的重要性在于：

- 如果一个指标真在看探索，它应该更贴近多簇题。
- 但原始最近邻值常常反而不升，原因是多簇题内部经常先出现同簇复制品，最近邻会被最近复制品压低。

这也是为什么后面要看**题内离散度**，而不是只看原始均值。

### 5.4 高探索桶 vs 低探索桶

![local_nn_high](plots/global_local_nn_high_vs_low.png)

这里先在每道题内部，对正确 rollout 的 `local_nn_midlate` 做题内 z-score，然后比较：

- 红线：各自题内更偏离常规路线的正确 rollout
- 蓝线：各自题内更靠近常规路线的正确 rollout

这张图说明：

- “探索”更适合用**题内相对量**来定义，而不是跨题绝对值。
- 高探索桶的抬升主要发生在中后段。

这正是 prefix-level intrinsic reward 想抓住的东西。

### 5.5 高探索桶 vs 低探索桶的结构曲线

![structure_high_low](plots/global_structure_high_vs_low_midlate_nn.png)

图里四个子图分别是：

- `ER`
- `Entropy`
- `Anisotropy`
- `ID`

它们回答的问题不是“这是不是探索”，而是：**当一条正确 rollout 更偏探索时，它的 hidden state 结构状态会怎么变。**

终点差异是：

- `ER +0.365`
- `Entropy +0.037`
- `Anisotropy -0.012`
- `ID -0.056`

怎么解释：

- 高探索正确轨迹常见的是更高的 `ER / Entropy`，表示表示空间没有过早压扁。
- `Anisotropy` 略低，说明方向塌缩更少。
- `ID` 略低，更像“在收束到较少但仍有效的自由度”，不代表更差。

所以结构指标更像**有效性和状态质量特征**，不适合直接替代探索主信号。

### 5.6 候选指标原始证据图

![candidate_evidence](plots/global_candidate_metric_evidence.png)

这张图的三列分别是：

1. `corr(tokens, metric)`  
   指标和长度的相关性。越高，越容易被“写得更长”污染。
2. `Multi - Single (Correct)`  
   多簇正确题的均值减去单簇正确题的均值。  
   这里只是看 hidden route 丰富度，不是看语义方法。
3. `corr(metric, RatioMidLate)`  
   该指标的题均值和 `RatioMidLate` 的相关性。

关键证据：

- `Whole NN`：长度相关 `0.192`
- `Local MidLate NN`：长度相关 `0.192`
- `Local MidLate 2NN`：长度相关只有 `0.068`
- `Endpoint NN`：长度相关 `0.342`

这张图说明：

- `Local MidLate 2NN` 明显比最近邻版本更不吸附长度。
- `Endpoint NN` 太像终点快照，长度污染也更重。
- 原始均值里出现负号，不等于指标没用，往往只是被簇内复制品压低了。

### 5.7 候选指标的题内离散度证据图

![题内离散度证据图](plots/global_candidate_spread_evidence.png)

这张图比上一张更接近 GRPO 真的会用到的口径，因为它看的是：

- 这个指标在同一道题里，能不能把 8 条 rollout 拉开
- 这种“被拉开”的程度，是否和持续分叉一起上升

两列分别是：

1. `corr(题内离散度, RatioMidLate)`
2. `题内离散度: Multi - Single`

关键证据：

- `Whole NN` 的题内离散度相关性最高，达到 `0.528`
- `Whole Late NN` 是 `0.504`
- `Local MidLate 2NN` 是 `0.480`
- `Endpoint NN` 是 `-0.037`

这张图支持的结论是：

- `Whole NN` 很适合做题内 anti-collapse 基线，也对动作组合探索敏感。
- `Local MidLate 2NN` 很适合做更细的中后段 route exploration 候选。
- `Endpoint NN` 只适合做辅助诊断。

### 5.8 24 道语义标注题的轨迹-语义对照图

![alignment](plots/selected24_alignment_vs_ratio_midlate.png)

这张图只看 24 道做过 LLM 语义标注的代表题。

- 横轴：`RatioMidLate`
- 纵轴：`Cluster-Family Alignment`

这张图的用途不是把探索二分成“真”或“假”，而是把探索分型：

- **右上角**：`RatioMidLate` 高，`Alignment` 也高  
  更像方法级探索
- **右下角**：`RatioMidLate` 高，但 `Alignment` 中低  
  更像动作组合级探索
- **左侧**：`RatioMidLate` 不高  
  更像低探索 / 单路线

这张图是这版理念转向的核心证据：  
**hidden 轨迹分开但 family 不分开，不该被否定；它更合理的解释是“同方法内的动作组合分化”。**

## 6. 这轮更扎实的结论

### 6.1 500 题里，探索至少有两层

第一层是**方法级探索**：

- hidden route 分叉
- 中后段持续分开
- 语义 family 也分化

第二层是**动作组合级探索**：

- hidden route 同样分叉
- 中后段同样持续分开
- 但 family 仍基本单一，或者对齐度不高
- rollout 文本体现出动作顺序、拆步力度、符号化方式和中间检查方式的变化

对于数学题，这第二层尤其重要，因为很多题本来就没有很多完全不同的高层方法。

### 6.2 `Whole NN` 的角色不是“方法发现器”，而是组内非重复基线

- 它不该再被解释成“原始值越大，方法探索越强”。
- 但它的题内离散度和 `RatioMidLate` 的相关性最高，达到 `0.528`。
- 所以它最适合做 **题内 non-collapse / non-duplication 基线**。

这个“非重复”既能覆盖方法级探索，也能覆盖动作组合级探索。

### 6.3 `Local MidLate 2NN` 更适合抓中后段持续分叉

- 它的长度相关性只有 `0.068`
- 题内离散度和 `RatioMidLate` 的相关性是 `0.480`
- 它显式排除了最近复制品

因此它更适合拿来定义：  
**这条 rollout 在中后段，是否仍走在一条和主要替代路线不同的路径上。**

### 6.4 `ER / Entropy / Anisotropy / ID` 更适合判断探索是否仍有效

- 它们有信息，但更像状态描述，不是探索主量
- 高探索正确轨迹常见模式是：`ER` 更高、`Entropy` 更高、`Anisotropy` 更低、`ID` 略低

所以它们更适合交给 prefix classifier，回答：

> 这条已经分开的轨迹，到这里是否仍像一条有效的探索路径？

## 7. 代表题入口

### 方法级探索为主

| Question | Clusters | Families | TrajRatio | RatioMidLate | Alignment |
| --- | --- | --- | --- | --- | --- |
| [question_00384](cases/question_00384.md) | 2 | 2 | 1.580 | 2.415 | 1.000 |
| [question_00405](cases/question_00405.md) | 2 | 3 | 1.460 | 1.703 | 1.000 |
| [question_00161](cases/question_00161.md) | 3 | 4 | 1.223 | 1.163 | 0.524 |

### 动作组合探索为主

| Question | Clusters | Families | TrajRatio | RatioMidLate | Alignment |
| --- | --- | --- | --- | --- | --- |
| [question_00442](cases/question_00442.md) | 3 | 2 | 1.686 | 1.412 | 0.476 |
| [question_00387](cases/question_00387.md) | 3 | 1 | 1.619 | 1.584 | 0.500 |
| [question_00488](cases/question_00488.md) | 3 | 1 | 1.427 | 1.707 | 0.500 |

### 低探索 / 单路线基线

| Question | Clusters | Families | TrajRatio | RatioMidLate | Alignment |
| --- | --- | --- | --- | --- | --- |
| [question_00037](cases/question_00037.md) | 1 | 2 | 0.000 | 0.000 | 0.375 |
| [question_00087](cases/question_00087.md) | 1 | 2 | 0.000 | 0.000 | 0.375 |

## 8. 当前最合理的 reward 方向

现在不应该再把探索写成“只有多方法才算探索”。  
更合理的定义是：

> 组内探索 = 同一道题的 rollout 组内，某条轨迹在中后段保持非重复，并且这种非重复对应了一种新的有效动作组合。

对应到 reward，我现在更推荐的最小方案是三层：

1. `Whole NN`  
   作用：题内 non-collapse / non-duplication 基线  
   覆盖：方法级探索 + 动作组合级探索

2. `Local MidLate 2NN`  
   作用：中后段持续 route 分叉主信号  
   覆盖：更细粒度的路径探索

3. `Classifier(prefix)`  
   作用：判断这种探索是否仍有效  
   覆盖：可用性，不负责定义探索

如果只用一句话概括这轮 500 题 hidden-state 结论：

> 值得奖励的探索，不是“写得更长”，也不是“终点更远”；而是在同题 rollout 组内，中后段 hidden trajectory 持续保持非重复，这种非重复既可能对应新方法，也可能对应同方法下的新动作组合。
