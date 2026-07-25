# 分段 novelty 与动作组合探索证据

## 1. 为什么必须新增分段视角

旧的 `NN Trajectory` 取的是整条轨迹均值，适合粗粒度 anti-collapse。  
但如果你要给 prefix intrinsic reward，它的粒度还是太粗：

- 它会把“前面分开、后面并回”的轨迹也算进去
- 它看不出分叉究竟发生在什么阶段
- 它也分不清“方法级探索”和“动作组合级探索”

所以这次要把粒度下放到 progress，并把 `RatioMidLate`、`Local MidLate 2NN` 和语义 family 对照起来看。

## 2. 全局图

### 2.1 Ratio curve

![ratio_curve](plots/global_ratio_curve_quantiles.png)

这张图给出的是问题级证据：  
500 题里，存在多簇正确 route 的题，不是只在前段有小扰动，而是在中后段仍然保持分离。

### 2.2 Local NN by Correctness

![local_nn_status](plots/global_local_nn_by_status.png)

这张图给阶段感：  
hidden route 到底是在前段就分开，还是中后段才真正分开。

### 2.3 Local NN: Single vs Multi Cluster

![local_nn_multi](plots/global_local_nn_single_vs_multi.png)

这里的 `Multi` 和 `Single`，只指 hidden correct cluster 的数量，不指语义方法数量。  
它主要告诉我们：哪些指标能更好地对应“题内 route 丰富度”。

### 2.4 Candidate Spread Evidence

![candidate_spread](plots/global_candidate_spread_evidence.png)

这张图比原始均值更重要，因为 GRPO 需要的是题内可比较量。  
题内离散度越能随着 `RatioMidLate` 上升，越适合做组内 intrinsic reward。

### 2.5 Alignment vs RatioMidLate

![alignment](plots/selected24_alignment_vs_ratio_midlate.png)

这张图专门用来给“探索”分型：

- `RatioMidLate` 高，`Alignment` 也高：更像方法级探索
- `RatioMidLate` 高，但 `Alignment` 中低：更像动作组合级探索
- `RatioMidLate` 不高：更像低探索 / 单路线

它的意义不是把右下角判成“假”，而是告诉我们：

> hidden route 已经分开了，只是这种分开还主要停留在动作编排层，而没有完全上升到语义方法层。

## 3. 候选指标证据表

| Metric | corr(tokens, x) | Multi-Single(Correct) | corr(x, RatioMidLate) |
| --- | --- | --- | --- |
| Whole NN | 0.192 | -0.041 | -0.401 |
| Whole MeanPeer | 0.080 | -0.009 | -0.099 |
| Whole Late NN | 0.183 | -0.050 | -0.463 |
| Local Mean NN | 0.269 | -0.033 | -0.429 |
| Local MidLate NN | 0.192 | -0.029 | -0.374 |
| Local MidLate 2NN | 0.068 | -0.017 | -0.180 |
| Local MidLate MeanPeer | -0.017 | -0.006 | -0.056 |
| Local Late NN | 0.203 | -0.036 | -0.424 |
| Local Peak NN | -0.042 | -0.008 | -0.055 |
| Endpoint NN | 0.342 | -0.001 | -0.164 |

## 4. 为什么还要再看题内离散度

如果只看最近邻的原始均值，很多指标会出现负号。  
这不是因为它们没用，而是因为多簇题里每条答案常常都先有一个很近的同簇邻居，最近邻会被簇内复制品“吃掉”。

因此还必须看 **题内离散度**：

| Metric | corr(std_in_question, RatioMidLate) | Std: Multi-Single |
| --- | --- | --- |
| Whole NN | 0.528 | 0.030 |
| Whole MeanPeer | 0.463 | 0.010 |
| Whole Late NN | 0.504 | 0.041 |
| Local Mean NN | 0.505 | 0.022 |
| Local MidLate NN | 0.458 | 0.022 |
| Local MidLate 2NN | 0.480 | 0.018 |
| Local MidLate MeanPeer | 0.402 | 0.009 |
| Local Late NN | 0.477 | 0.030 |
| Local Peak NN | 0.328 | 0.024 |
| Endpoint NN | -0.037 | -0.000 |

## 5. 这两张表该怎么读

### 5.1 `corr(tokens, x)`

如果太高，说明这个指标容易吸附长度。  
从这列看：

- `Local MidLate 2NN = 0.068`，明显更稳
- `Endpoint NN = 0.342`，更像终点快照

### 5.2 `Multi-Single(Correct)`

这里只是在比较：

> 多簇正确题的均值，减去单簇正确题的均值

它衡量的是 hidden route 丰富度，不是“多方法程度”。  
这一列出现负号，不代表没有探索，只说明最近邻原始值容易被簇内复制品压低。

### 5.3 `corr(x, RatioMidLate)`

这列也不能直接解释成“和多方法的相关性”，更准确地说，它是在看：

> 这个指标的题均值，和问题级的持续 route 分叉程度是否同向

因此它既会对方法级探索敏感，也会对动作组合级探索敏感。

### 5.4 `corr(std_in_question, RatioMidLate)`

这列最重要，因为它更接近 GRPO 真的会吃到的组内排序信息。  
如果某个指标在题内被拉开的程度，确实会随着 `RatioMidLate` 上升，那它就更适合做 intrinsic reward 候选。

## 6. 从“动作组合探索”口径重新读这些证据

### 6.1 `Whole NN`

- 原始均值不该直接解释成“方法发现器”
- 但题内离散度相关性最高，达到 `0.528`

所以它最适合定义：

> 这条 rollout 在整条 route 上是不是非重复

这个“非重复”覆盖两类探索：

- 方法级探索
- 动作组合级探索

### 6.2 `Local MidLate 2NN`

- 长度相关性低，只有 `0.068`
- 题内离散度相关性高，达到 `0.480`
- 显式排除了最近复制品

所以它更适合定义：

> 在中后段，这条 rollout 是否仍沿着一条和主要替代路线不同的路径在走

这比整条 `NN` 更像 prefix reward 需要的量。

### 6.3 `Endpoint NN`

- 长度相关性偏高
- 题内离散度相关性基本没有，`-0.037`

所以它只能做辅助，不适合做主项。

### 6.4 `Alignment`

`Alignment` 不是在线 reward 主量。  
它的作用是分析时给探索分型：

- 高 `RatioMidLate` + 高 `Alignment`：方法级探索
- 高 `RatioMidLate` + 低到中等 `Alignment`：动作组合级探索

因此这次的结论不是“只有右上角才算探索”，而是：

> 右上角是方法级探索，右下角是动作组合级探索，两者都可奖励。

## 7. 这轮筛选后的判断

- `Whole NN`：很适合做组内 anti-collapse 和整条路线非重复基线。
- `Local MidLate 2NN`：更适合做 prefix-level 的持续 route exploration 候选。
- `Endpoint NN`：只能做很小的辅助。
- `ER / Entropy / ID / Anisotropy`：更适合作为有效性特征，不宜直接做主 reward。
