# 500 题语义版 Pair 曲线报告（Qwen3 文本 paragraph pooled 10bin 版）

这份文档对应 `15_semantic_pair_report_500q_paragraph_pool_10bin.md`，但不再用 hidden state。
现在只用本地 `/root/autodl-fs/models/Qwen3-Embedding-8B` 的 `Qwen3-Embedding-8B` 对每个段落文本做嵌入。
具体做法是：先把文本里的字面量 `\n` 还原成换行，再按空段切段；每段单独编码；再把段落序列按完成比例对齐到统一的 `10` 个 progress 点。

## 1. 统计范围

| 量 | 数值 |
| --- | --- |
| LLM 标注题数 | 500 |
| 用于语义 pair 统计的题数 | 499 |
| 因缺失标签而跳过的题数 | 1 |
| 全量题数 | 500 |
| 全量 rollout 数 | 4000 |
| 正确 rollout 数 | 2806 |
| 自动成多簇的正确题数 | 223 |

跳过题：
- `question_00082`：缺失 `A1, A2, A3, A4, A5, A7` 的语义标签

## 2. 段落数分布

![](plots_text_paragraph_pool_10bin_qwen3/paragraph_count_histogram.png)

| 量 | 数值 |
| --- | --- |
| 正确 rollout 平均段落数 | 8.347 |
| 正确 rollout 段落数中位数 | 7.000 |
| 正确 rollout 段落数范围 | 1 - 49 |

## 3. 500 题语义 pair 的 progress 曲线

![](plots_text_paragraph_pool_10bin_qwen3/labeled500_pair_type_curves.png)

图中的阴影带表示各个 progress 点上的 `均值 ± 1 标准差`。

![](plots_text_paragraph_pool_10bin_qwen3/labeled500_pair_type_curves_question_avg.png)

这张图先在题内求三类 pair 的均值曲线，再跨题平均，更适合抵抗不同题绝对尺度不同的问题。

![](plots_text_paragraph_pool_10bin_qwen3/labeled500_ordering_fraction_curve.png)

这张图逐 progress 统计题内不等式成立率，核心看两条：`同方法不同走法 > 同方法同走法`、`不同方法 > 同方法`。

![](plots_text_paragraph_pool_10bin_qwen3/labeled500_question_internal_gap_curve.png)

gap 图直接画题内差值：`gap1 = 同方法不同走法 - 同方法同走法`，`gap2 = 不同方法 - 同方法同走法`。

![](plots_text_paragraph_pool_10bin_qwen3/labeled500_pair_type_summary.png)

| Pair 类型 | Pair 数 | Early | MidLate | Late | Endpoint |
| --- | --- | --- | --- | --- | --- |
| 同方法同走法 | 4776 | 0.221 | 0.225 | 0.189 | 0.0964 |
| 同方法不同走法 | 2802 | 0.224 | 0.218 | 0.173 | 0.0769 |
| 不同方法 | 1329 | 0.270 | 0.274 | 0.213 | 0.0983 |

![](plots_text_paragraph_pool_10bin_qwen3/labeled500_pair_type_ordering.png)

| 比较 | 比例 |
| --- | --- |
| 同方法不同走法 > 同方法同走法 | 58.6% |
| 不同方法 > 同方法 | 70.5% |
| 额外：不同方法 > 同方法不同走法 | 69.8% |

![](plots_text_paragraph_pool_10bin_qwen3/global_within_between_gap_curve.png)

中后段分离余量均值是 `0.024`，正值占比是 `57.4%`。

## 4. 代表题

### question_00442

![](plots_text_paragraph_pool_10bin_qwen3/question_00442_tri_type_question_curve.png)

| Answer | Cluster | Family | 文本片段 |
| --- | --- | --- | --- |
| A0 | A | direct_iteration | Given the function \( f(x) = 2^x \), we need to find \( \sqrt{f(f(f(f(1))))} \). First, we evaluate \( f(1) \): \[ f(1) = 2^1 = 2 \] Next, we evaluate \( f(f(1)) \): \[ f(f(1)) = f(2) = 2^2 = 4 \] Then, we evaluate \( f… |
| A1 | B | direct_iteration | Given the function \( f(x) = 2^x \), we need to find \( \sqrt{f(f(f(f(1))))} \). First, we evaluate \( f(1) \): \[ f(1) = 2^1 = 2 \] Next, we evaluate \( f(f(1)) \), which is \( f(2) \): \[ f(2) = 2^2 = 4 \] Then, we ev… |
| A2 | A | direct_iteration | Given the function \( f(x) = 2^x \), we need to find \( \sqrt{f(f(f(f(1))))} \). First, we evaluate \( f(1) \): \[ f(1) = 2^1 = 2 \] Next, we evaluate \( f(f(1)) = f(2) \): \[ f(2) = 2^2 = 4 \] Then, we evaluate \( f(f(… |
| A3 | C | direct_iteration | Given \( f(x) = 2^x \), we need to find \( \sqrt{f(f(f(f(1))))} \). First, we evaluate \( f(1) \): \[ f(1) = 2^1 = 2 \] Next, we evaluate \( f(f(1)) \), which is \( f(2) \): \[ f(2) = 2^2 = 4 \] Then, we evaluate \( f(f… |

### question_00487

![](plots_text_paragraph_pool_10bin_qwen3/question_00487_tri_type_question_curve.png)

| Answer | Cluster | Family | 文本片段 |
| --- | --- | --- | --- |
| A0 | A | sum_formula_division | To find the modulo 4 remainder of the sum \(1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12\), we can follow these steps: First, let's calculate the sum of the numbers from 1 to 12. The formula for the sum of the first… |
| A1 | B | sum_formula_division | To determine the modulo 4 remainder of the sum \(1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12\), we can follow these steps: First, let's calculate the sum of the numbers from 1 to 12. The sum of the first \(n\) natu… |
| A2 | B | sum_formula_division | To find the modulo 4 remainder of the sum \(1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12\), we can follow these steps: \nFirst, let's calculate the sum of the numbers from 1 to 12. The sum of the first \(n\) positiv… |
| A3 | A | sum_formula_division | To determine the modulo 4 remainder of the sum \(1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12\), we will follow these steps: First, let's calculate the sum of the numbers from 1 to 12. The formula for the sum of the… |

### question_00161

![](plots_text_paragraph_pool_10bin_qwen3/question_00161_tri_type_question_curve.png)

| Answer | Cluster | Family | 文本片段 |
| --- | --- | --- | --- |
| A0 | B | exponent_matching | To evaluate \(\log_2 64\), we need to determine the power to which the base 2 must be raised to obtain 64. In other words, we need to find \(x\) such that: \[2^x = 64\] We know that 64 can be expressed as a power of 2:… |
| A1 | C | power_listing | To evaluate \(\log_2 64\), we need to determine what power of 2 gives us 64. First, let's express 64 as a power of 2. \nWe know that: \(2^1 = 2\) \(2^2 = 4\) \(2^3 = 8\) \(2^4 = 16\) \(2^5 = 32\) \(2^6 = 64\) So, we see… |
| A2 | C | definition_substitution | To evaluate \(\log_2 64\), we need to determine the exponent to which the base 2 must be raised to obtain 64. Step 1: Identify the base and the number. The base is 2 and the number is 64. Step 2: Express 64 as a power o… |
| A3 | A | power_listing | To evaluate \(\log_2 64\), we need to determine the power to which the base 2 must be raised to obtain 64. In other words, we need to find \(x\) such that \(2^x = 64\). Let's consider the powers of 2: \[ 2^1 = 2 \] \[ 2… |

## 结论

- 这版已经完全不使用 hidden state，而是只用 `Qwen3-Embedding-8B` 对 rollout 文本做分段嵌入。
- 在 `text paragraph pooled` 口径下，500 题里最稳定的规律仍然先看题内相对关系，而不是看绝对距离阈值。
- `同方法不同走法 > 同方法同走法` 的题内成立率是 `58.6%`。
- `不同方法 > 同方法` 的题内成立率是 `70.5%`。

<!-- ORDERING_STAGE_SECTION_START -->
## 附：`pair_type_ordering` 到底在比什么

当前这份 `21 text Qwen3 paragraph 10bin 版` 报告里的 `pair_type_ordering` 不是逐点要求整条曲线都满足不等式，而是先做题内均值，再做题级成立率统计。

这张补充图展示的是**严格阶段版**比较：前段/中段/后段/整条都各自先取该阶段均值，再在题内判断不等式是否成立。

- `同方法不同走法 > 同方法同走法`：比较这两类在同一阶段的题内均值
- `不同方法 > 同方法`：这里的“同方法”沿用旧图口径，只拿 `同方法同走法` 做基线
- `不同方法 > 同方法不同走法`：额外观察

注意：这张图里的 `整条` 是**严格整条**定义。
而文本版原报告前面的 `pair_type_ordering` 条形图不是这个定义：它把 `同方法同走法` 取整条均值，但把 `同方法不同走法` 和 `不同方法` 取中后段均值。
所以这里的 `整条` 数值不要求和前面原条形图里的比例完全相同；它们回答的是两个不同问题。

![](plots_text_paragraph_pool_10bin_qwen3/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 63.7% | 71.3% | 60.3% |
| 前段 | 58.6% | 65.6% | 52.4% |
| 中段 | 60.5% | 77.9% | 66.7% |
| 后段 | 52.6% | 59.0% | 55.6% |
<!-- ORDERING_STAGE_SECTION_END -->
