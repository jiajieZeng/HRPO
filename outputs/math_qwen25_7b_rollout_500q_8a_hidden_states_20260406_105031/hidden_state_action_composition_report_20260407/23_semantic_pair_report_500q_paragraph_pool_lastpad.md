# 500 题语义版 Pair 曲线报告（`\n\n` 段落 mean-pool + 题内 last-padding 版）

这份文档重新分析 `15_semantic_pair_report_500q_paragraph_pool_10bin.md` 的口径，但不再把每条 rollout 重采样到固定 `10` 个 progress 点。

新的 reward 可实现口径是：

- 每条回答仍然按答案文本里的 `\n\n` 段落边界切分。
- 每个段落内部对对应 response hidden states 做 mean-pool，得到段落级 hidden state。
- 对同一道题的一组 `8` 条 rollout，取最长段落数 `L_q` 作为共同时间轴。
- 段落数短于 `L_q` 的 rollout，用自己的最后一个段落 hidden state 在右侧重复补齐到 `L_q`。
- 只在正确 rollout pair 之间计算三类语义 pair 距离。

这个口径更贴近 GRPO 里一组 rollout 在线计算 reward 的方式：短答案结束后，它的状态可以理解成停留在最后一个 reasoning/action state，而不是被强行插值到固定 progress。

## 1. 统计范围

| 量 | 数值 |
| --- | --- |
| LLM 标注题数 | 500 |
| 用于语义 pair 统计的题数 | 499 |
| 因缺失标签而跳过的题数 | 1 |
| 全量题数 | 500 |
| 全量 rollout 数 | 4000 |
| 正确 rollout 数 | 2806 |
| 正确 rollout 平均段落数 | 8.352 |
| 正确 rollout 段落数中位数 | 7.000 |
| 全部 rollout 真实段落数均值 | 8.707 |
| 全部 rollout 真实段落数中位数 | 8.000 |
| 题内最长段落数均值 | 14.422 |
| 题内最长段落数中位数 | 13.000 |
| 题内最长段落数范围 | 5 - 49 |

跳过题：
- `question_00082`：缺失 `A1, A2, A3, A4, A5, A7` 的语义标签

## 2. 这版和 `15` 的差别

`15` 的做法是把每条段落序列按完成比例重采样到固定 `10` 点，所以所有答案都有同样长度的 progress 曲线。

`23` 的做法是每道题保留自己的组内最长段落长度 `L_q`，短 rollout 用最后一段补齐。这样有两个后果：

- 横轴变成 `padded paragraph step`，不是 normalized progress。
- 越靠后的 step，只有本来 `L_q` 足够长的题会参与跨题平均，所以图里单独画了 support 曲线。

如果要把这个用于 reward，`23` 的口径更直接：同一题同一组 rollout 只需要知道各自段落 state 和组内最长长度，不需要事后重采样。

## 3. 全量 pair 的 step 曲线

![](plots_paragraph_pool_lastpad/labeled500_pair_type_curves_lastpad.png)

左图是所有正确 pair 在补齐后段落 step 上的距离均值，阴影是 `均值 ± 1 标准差`；右图是每个 step 还有多少 pair 参与统计。

这张图回答的是：如果短 rollout 在结束后停留在最后一段，三类 pair 的距离随段落 step 怎样变化。

## 4. 先题内平均，再跨题平均

![](plots_paragraph_pool_lastpad/labeled500_pair_type_curves_question_avg_lastpad.png)

这张图先在每道题内部求三类 pair 的均值曲线，再跨题按 step 聚合。它比直接混合所有 pair 更能抵抗不同题距离尺度不同的问题。

## 5. 每个 step 上，有多少题满足题内不等式

![](plots_paragraph_pool_lastpad/labeled500_ordering_fraction_curve_lastpad.png)

这张图逐 step 统计题内不等式成立率。因为每道题的 `L_q` 不同，右侧 support 曲线很重要：尾部 step 的题数会下降，所以尾部比例不应过度解读。

## 6. 直接画题内 gap

![](plots_paragraph_pool_lastpad/labeled500_question_internal_gap_curve_lastpad.png)

这里直接画题内差值：`gap1 = 同方法不同走法 - 同方法同走法`，`gap2 = 不同方法 - 同方法`。正值越稳定，越说明该层探索在题内距离上真的拉开。

## 7. 标量摘要和题内排序

![](plots_paragraph_pool_lastpad/labeled500_pair_type_summary_lastpad.png)

| Pair 类型 | Early | MidLate | Late | Endpoint |
| --- | --- | --- | --- | --- |
| 同方法同走法 | 0.145 | 0.214 | 0.172 | 0.0858 |
| 同方法不同走法 | 0.150 | 0.219 | 0.169 | 0.0699 |
| 不同方法 | 0.170 | 0.235 | 0.184 | 0.0916 |

![](plots_paragraph_pool_lastpad/labeled500_pair_type_ordering_lastpad.png)

| 比较 | 可比较题数 | 成立占比 |
| --- | --- | --- |
| 同方法不同走法 > 同方法同走法 | 215 | 56.3% |
| 不同方法 > 同方法 | 123 | 48.8% |
| 额外：不同方法 > 同方法不同走法 | 63 | 49.2% |

这张排序图统一使用每道题自己的 `MidLate` 段落 step 均值，不把缺类题算进分母。

## 8. 前段 / 中段 / 后段排序比例

![](plots_paragraph_pool_lastpad/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 57.2% (215) | 48.0% (123) | 50.8% (63) |
| 前段 | 60.0% (215) | 64.2% (123) | 52.4% (63) |
| 中段 | 53.0% (215) | 49.6% (123) | 41.3% (63) |
| 后段 | 48.8% (215) | 43.9% (123) | 39.7% (63) |

这张图比单个 `MidLate` 标量更适合解释 reward：如果中后段仍然保持较高成立率，说明探索不是只在开头换一种写法，而是在推理过程中仍然保留了不同动作组合。

## 9. 和 `15` 的直接对比：last-padding 更可部署，但中后段信号更弱

`15` 和 `23` 都使用同一套 `\n\n` 段落 hidden mean-pool。区别只在段落数不齐时怎么处理：

- `15`：把每条 rollout 的段落序列重采样到固定 `10` 个 normalized progress 点。
- `23`：每道题用组内最长段落数 `L_q`，短 rollout 用最后一段补齐到 `L_q`。

| 口径 | 同方法同走法 MidLate | 同方法不同走法 MidLate | 不同方法 MidLate | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 |
| --- | --- | --- | --- | --- | --- |
| `15` 固定 10 点重采样 | 0.160 | 0.167 | 0.193 | 64.7% | 60.2% |
| `23` 题内 last-padding | 0.214 | 0.219 | 0.235 | 56.3% | 48.8% |

这个对比说明：

- last-padding 会把短 rollout 的最后状态延长到后面的 step，因此后段会混入“已经结束的短答案状态”和“仍在继续推理的长答案状态”。
- 这使得距离整体变大，但语义排序反而更弱；特别是 `不同方法 > 同方法` 在 MidLate 只剩 `48.8%`，不能再说成稳定成立。
- 前段仍然比较有信号：阶段图里 `同方法不同走法 > 同方法同走法` 是 `60.0%`，`不同方法 > 同方法` 是 `64.2%`。
- 中后段和后段在 last-padding 口径下不适合单独作为强结论，因为尾部 step 的 support 下降，而且短 rollout 已经不再产生新动作，只是在重复最后状态。

所以，`23` 更适合回答“reward 在线实现时能不能这样补齐”。答案是可以实现，但 reward 不应直接用最后一步距离；更合理的是用前中段或 MidLate 的题内相对统计，并且要配合 support / 有效性 gate。

## 10. 代表题

### `question_00442`

![](plots_paragraph_pool_lastpad/question_00442_tri_type_question_curve_lastpad.png)

这张图只看单题内部，横轴是这道题自己的补齐段落 step。它展示的是 reward 在线计算时最接近的题内比较方式。

### `question_00487`

![](plots_paragraph_pool_lastpad/question_00487_tri_type_question_curve_lastpad.png)

这张图只看单题内部，横轴是这道题自己的补齐段落 step。它展示的是 reward 在线计算时最接近的题内比较方式。

### `question_00161`

![](plots_paragraph_pool_lastpad/question_00161_tri_type_question_curve_lastpad.png)

这张图只看单题内部，横轴是这道题自己的补齐段落 step。它展示的是 reward 在线计算时最接近的题内比较方式。

## 11. 结论

- `23` 保留了 `15` 的 `\n\n` 段落 hidden mean-pool，但把固定 `10` 点重采样换成了题内 last-padding。
- 这版更适合讨论 reward 实现，因为同题组内所有 rollout 被放到同一个最长段落时间轴上，短 rollout 结束后停留在最后状态。
- `同方法不同走法 > 同方法同走法` 的 MidLate 逐题成立率是 `56.3%`。
- `不同方法 > 同方法` 的 MidLate 逐题成立率是 `48.8%`。
- Step 曲线尾部的 support 会下降，而且短 rollout 的后段是重复最后状态，所以不建议只盯最后一个 step。
- 对 reward 来说，last-padding 可以作为工程实现，但主奖励最好放在题内相对距离的前中段 / MidLate 统计上，并用 classifier 或有效性 gate 判断这条分叉是否仍能通向正确答案。
