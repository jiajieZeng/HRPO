# Hidden State Talks：从 500 题里读出什么性质算探索（动作组合版）

## 1. 这次“探索”的定义不再只看语义方法

基于这 500 题，我现在更倾向于把探索定义成：

> 在同一道题的 rollout 组内，一条 hidden trajectory 在中后段持续保持非重复，并且这种非重复对应了一种新的动作组合。

这里的“动作组合”包括：

- 运算顺序
- 列式顺序
- 是否先拆项再化简
- 是否显式列中间值
- 是否加入规则说明、条件筛选、检查句
- 符号化表达和文字解释的搭配方式

所以探索至少分成两层：

1. **方法级探索**  
   大的数学程序不同，语义 family 也会跟着分开。
2. **动作组合级探索**  
   大方法标签未必变，但 hidden route 已经分开，文本上也能看到动作编排差异。

这两层都应该被保留。  
前者更像“换路线”，后者更像“同路线上的新走法”。

## 2. 三类现象

### 2.1 方法级探索

代表题：[question_00405](cases/question_00405.md)、[question_00384](cases/question_00384.md)、[question_00161](cases/question_00161.md)

共同特征：

- `RatioMidLate` 持续高于 `1`
- 正确簇在中后段仍持续分开
- LLM family 也不止一个
- hidden cluster 和 family 的对齐度较高

这类题说明：  
hidden 轨迹分叉已经上升到“不同数学程序 / 不同高层路线”这一层。

### 2.2 动作组合级探索

代表题：[question_00442](cases/question_00442.md)、[question_00387](cases/question_00387.md)、[question_00488](cases/question_00488.md)

共同特征：

- `RatioMidLate` 也持续高于 `1`
- 正确簇同样分开
- 但 family 单一，或者 family 对齐度并不高
- rollout 文本里更多看到的是：
  - 先做哪一步
  - 哪一步拆细
  - 是否显式列中间量
  - 是否插入检查和解释
  - 符号推导和文字解释的比例

这类题以前很容易被低估成“只有组织差异”。  
这版明确改口：**这属于动作组合级探索。**

对数学题尤其如此，因为很多题本来就没有很多完全不同的高层解法。  
这时模型仍能探索的，往往就是不同的动作编排。

### 2.3 低探索 / 塌缩

代表题：[question_00037](cases/question_00037.md)、[question_00087](cases/question_00087.md)

共同特征：

- `RatioMidLate` 不抬
- hidden trajectory 很快并回公共路线
- 文本上即便有轻微差别，也没有形成持续的 route 分叉

这类题更适合当作 collapse / 单路线基线。

## 3. 为什么这次要把 `Whole NN` 和 `Local MidLate 2NN` 分开用

`Whole NN` 的问题是，它把整条轨迹压成一个数。  
如果一条 rollout 在前半段和别人不一样，后半段又回到公共路线，它仍然可能得到不低的整条 novelty。

但它也有价值：

- 它对“整条路线是否重复”非常敏感
- 它的题内离散度和 `RatioMidLate` 的相关系数最高，达到 `0.528`

因此 `Whole NN` 更适合做：

> 题内 non-collapse / non-duplication 基线

也就是，只要某条正确 rollout 在组内不是复制品，它就能得到一定奖励。  
这对方法级探索和动作组合级探索都成立。

更细的量是 `Local MidLate 2NN`：

$$
n^{midlate,2}(i)=\mathrm{mean}_{0.35\le p\le 1.0} \operatorname{2ndMin}_{j\neq i} d_p(i,j)
$$

它的意义是：

- 不看整条平均
- 只看中后段
- 并且排除最近复制品

因此它更接近你真正想鼓励的东西：

> 解题已经展开以后，这条 rollout 是否仍在走一条与主要替代路线不同的路径

## 4. 结构指标在这里到底扮演什么角色

这次 500 题看下来，我仍然不建议把 `ER / Entropy / ID / Anisotropy` 直接塞成主 intrinsic reward。

原因不是它们没信息，而是它们更像“状态描述”：

- `Entropy / ER` 更像当前 prefix 是否仍保留展开空间
- `Anisotropy` 更像是否往单一方向塌缩
- `ID` 更像当前 prefix 还保留多少自由度

这次题内高低探索分桶后的终点差异是：

- `ER`：高探索组比低探索组高 `+0.365`
- `Entropy`：高探索组高 `+0.037`
- `Anisotropy`：高探索组低 `-0.012`
- `ID`：高探索组低 `-0.056`

这些量更适合回答：

> 这条已经分开的轨迹，到这里是否仍然有效？

这正是 prefix classifier 更擅长做的事。

## 5. 更准确的 hidden-state 口径

如果只用一句话概括这 500 题的 hidden-state talks，我会写成：

> 探索不是“写得更长”，也不是“只有换方法才算”；探索更像是在同题 rollout 组内，hidden trajectory 在中后段持续保持非重复，而这种非重复既可能表现为新方法，也可能表现为同方法下的新动作组合。
