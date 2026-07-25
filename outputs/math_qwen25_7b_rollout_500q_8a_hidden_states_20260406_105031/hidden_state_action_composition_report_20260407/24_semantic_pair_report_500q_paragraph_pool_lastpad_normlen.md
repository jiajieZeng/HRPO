# 500 题语义版 Pair 曲线报告（`\n\n` 段落 mean-pool + 题内 last-padding + 归一化长度版）

这份文档延续 `23_semantic_pair_report_500q_paragraph_pool_lastpad.md`，但额外做了一步：

> 先在每道题内部按组内最长段落数做 last-padding，再把得到的 pair / question 曲线对齐到固定 `10` 个 normalized length bins。

这样做的动机很直接：`23` 的 raw step 横轴里，段落更长的题会自然贡献更多后段 step；如果 `same-family-same-route` 普遍更长，那么后段平均里就更容易出现“`diff-family` 比不过”的假象。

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
| 题内最长段落数均值 | 14.422 |
| 题内最长段落数中位数 | 13.000 |
| 归一化长度 bins | 10 |

## 2. `24` 和 `23` 的差别

`23` 的横轴是 raw padded step，长题在后段自然占更多位置。

`24` 的做法是：

- 每道题先保留 `23` 的 last-padding 语义。
- 然后把每条 pair 曲线、每道题的三类均值曲线压到固定 `10` 个 normalized length bins。
- 所有题在后段都只贡献同样数量的 bins，不再因为原始段落更长而“多投票”。

这一步不是回到 `15`。`15` 是 rollout 级归一化；`24` 是 question/pair 级归一化，先保留 last-padding，再做长度归一化。

## 3. 全量 pair 的 normalized-length 曲线

![](plots_paragraph_pool_lastpad_normlen/labeled500_pair_type_curves_lastpad_normlen.png)

这里所有正确 pair 都被对齐到 `10` 个 normalized bins，所以不存在 raw step 尾部 support 下降的问题。

## 4. 先题内平均，再跨题平均

![](plots_paragraph_pool_lastpad_normlen/labeled500_pair_type_curves_question_avg_lastpad_normlen.png)

这张图最适合直接回答用户的担心：如果 `same-family-same-route` 只是因为更长而在 raw step 后段更占优势，那么做完 normalized length 后，这种优势应该明显减弱。

## 5. 每个 normalized bin 上，有多少题满足题内不等式

![](plots_paragraph_pool_lastpad_normlen/labeled500_ordering_fraction_curve_lastpad_normlen.png)

因为每道题现在都有完整的 `10` 个 bins，这里的 ordering fraction 不再受 raw support 尾部下降影响。

## 6. 直接画题内 gap

![](plots_paragraph_pool_lastpad_normlen/labeled500_question_internal_gap_curve_lastpad_normlen.png)

这里继续看 `gap1 = 同方法不同走法 - 同方法同走法` 和 `gap2 = 不同方法 - 同方法`，但这次两条曲线已经剥掉了 raw length 的后段偏置。

## 7. 标量摘要和题内排序

![](plots_paragraph_pool_lastpad_normlen/labeled500_pair_type_summary_lastpad_normlen.png)

| Pair 类型 | Early | MidLate | Late | Endpoint |
| --- | --- | --- | --- | --- |
| 同方法同走法 | 0.162 | 0.207 | 0.152 | 0.0858 |
| 同方法不同走法 | 0.168 | 0.211 | 0.147 | 0.0699 |
| 不同方法 | 0.188 | 0.230 | 0.165 | 0.0916 |

![](plots_paragraph_pool_lastpad_normlen/labeled500_pair_type_ordering_lastpad_normlen.png)

| 比较 | 可比较题数 | 成立占比 |
| --- | --- | --- |
| 同方法不同走法 > 同方法同走法 | 215 | 56.3% |
| 不同方法 > 同方法 | 123 | 47.2% |
| 额外：不同方法 > 同方法不同走法 | 63 | 50.8% |

## 8. 前段 / 中段 / 后段排序比例

![](plots_paragraph_pool_lastpad_normlen/labeled500_pair_type_ordering_stage_bars_lastpad_normlen.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 57.7% (215) | 50.4% (123) | 50.8% (63) |
| 前段 | 59.1% (215) | 63.4% (123) | 52.4% (63) |
| 中段 | 53.0% (215) | 48.8% (123) | 44.4% (63) |
| 后段 | 51.2% (215) | 44.7% (123) | 41.3% (63) |

## 9. 和 `23` 的直接对比：归一化长度是否修正了后段偏置

| 口径 | 同方法同走法 MidLate | 同方法不同走法 MidLate | 不同方法 MidLate | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- | --- | --- | --- |
| `23` raw last-padding | 0.214 | 0.219 | 0.235 | 56.3% | 48.8% | 49.2% |
| `24` last-pad + normalized length | 0.207 | 0.211 | 0.230 | 56.3% | 47.2% | 50.8% |

如果 `24` 里 `diff-family` 的排序占比明显高于 `23`，就说明用户指出的问题是对的：`23` 的后段判断里，确实混入了长度主导的偏置。

## 10. 代表题

### `question_00442`

![](plots_paragraph_pool_lastpad_normlen/question_00442_tri_type_question_curve_lastpad_normlen.png)

这张图看的是：同一题里，做完 last-padding 后再压到 normalized length，三类曲线的相对顺序是否比 `23` 更稳定。

### `question_00487`

![](plots_paragraph_pool_lastpad_normlen/question_00487_tri_type_question_curve_lastpad_normlen.png)

这张图看的是：同一题里，做完 last-padding 后再压到 normalized length，三类曲线的相对顺序是否比 `23` 更稳定。

### `question_00161`

![](plots_paragraph_pool_lastpad_normlen/question_00161_tri_type_question_curve_lastpad_normlen.png)

这张图看的是：同一题里，做完 last-padding 后再压到 normalized length，三类曲线的相对顺序是否比 `23` 更稳定。

## 11. 结论

- `24` 保留了 `23` 的工程语义：先题内 last-pad，再比较三类 pair。
- 但它把 raw padded step 改成了固定 `10` 个 normalized bins，所以每道题在后段只贡献同样数量的观察，不会因为更长就更有话语权。
- `同方法不同走法 > 同方法同走法` 的 MidLate 逐题成立率是 `56.3%`。
- `不同方法 > 同方法` 的 MidLate 逐题成立率是 `47.2%`。
- `额外：不同方法 > 同方法不同走法` 的 MidLate 逐题成立率是 `50.8%`。
- 如果这几个数比 `23` 提升，尤其是后段排序提升，就能说明 raw length 的确在 `23` 里压低了 `diff-family` 的后段表现。
- 因而，对 reward 来说，`24` 会比 `23` 更适合作为“保留 last-padding 工程语义、同时消除长度偏置”的折中版本。
