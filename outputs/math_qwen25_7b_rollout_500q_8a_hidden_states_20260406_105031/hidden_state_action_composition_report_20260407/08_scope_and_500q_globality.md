# 08. 数据来源与 500 题全局口径说明

这页只做一件事：把当前几份报告里“哪些结论真的是 500 题全局规律，哪些只是 24 道题的语义解释样本”说清楚，避免口径混在一起。

## 1. 先说结论

当前这套分析里，**hidden trajectory 的全局规律已经是 500 题口径**。  
只有“把 hidden 分叉翻译成方法差异 / 组织差异 / 动作组合差异”这一步，当前还是靠已经做过 LLM 标注的 `24` 道代表题来解释。

换句话说：

- `500` 题负责回答：hidden state 在组内到底有没有稳定分叉规律。
- `24` 题负责回答：这些分叉在文本上大致对应什么语义现象。

所以现在最严谨的读法不是“整份报告都只靠 24 题”，而是：

> **几何规律来自 500 题，语义解释来自 24 题。**

## 2. 哪些结论已经是 500 题全局统计

下面这些数字都来自 `500` 题、`4000` 条 rollout 的全局数据，而不是 24 题子样本。

数据入口：

- [global_summary.json](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/first_round_exploration_bundle_20260407/report_data/global_summary.json)
- [intuitive_exploration_summary.json](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/report_data/intuitive_exploration_summary.json)
- [candidate_metric_evidence.json](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/report_data/candidate_metric_evidence.json)
- [candidate_metric_spread_evidence.json](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/report_data/candidate_metric_spread_evidence.json)

### 2.1 全局样本规模

| 量 | 数值 |
| --- | --- |
| 题目数 | 500 |
| rollout 数 | 4000 |
| 正确 rollout 数 | 2806 |
| 错误 rollout 数 | 1194 |
| 正确率 | 0.7015 |
| 正确 rollout 自动成多簇的题数 | 223 |

这说明后面的“路线分叉”讨论，不是极少数题目的偶然现象，而是在 500 题里对 `223` 道多簇正确题统一统计出来的。

### 2.2 `07_intuitive_exploration_story.md` 里，哪些图是 500 题全局

这些图和它们旁边的结论，都是 500 题全局：

- [global_within_between_gap_curve.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/plots/global_within_between_gap_curve.png)
- [global_gap_midlate_histogram.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/plots/global_gap_midlate_histogram.png)
- [global_gap_vs_candidate_spread.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/plots/global_gap_vs_candidate_spread.png)

对应的关键统计也是 500 题全局：

| 量 | 数值 |
| --- | --- |
| 多簇正确题数 | 223 |
| 中后段分离余量均值 | 0.0788 |
| 中后段分离余量中位数 | 0.0725 |
| 中后段分离余量 25% 分位 | 0.0512 |
| 中后段分离余量 75% 分位 | 0.0995 |
| 中后段分离余量为正的题占比 | 99.6% |
| 后段分离余量为正的题占比 | 93.3% |

这套量回答的是：

> 在真正扩到 500 题之后，正确 rollout 的 hidden route 分叉是不是还普遍存在？

答案是：**是，而且主要出现在中后段，并且非常普遍。**

### 2.2.1 为了避免“不同题绝对尺度不同”的攻击，现在优先看这三张图

这三张图都来自 [09_semantic_pair_report_500q.md](09_semantic_pair_report_500q.md)，但它们解决的是整个报告体系共同的问题，所以这里单独列出来：

- [labeled500_pair_type_curves_question_avg.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/plots/labeled500_pair_type_curves_question_avg.png)
- [labeled500_ordering_fraction_curve.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/plots/labeled500_ordering_fraction_curve.png)
- [labeled500_question_internal_gap_curve.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/plots/labeled500_question_internal_gap_curve.png)

![](plots/labeled500_pair_type_curves_question_avg.png)

这张图先在题内求三类 pair 的均值曲线，再跨题平均，所以不会让 pair 数很多的题压住其他题。

![](plots/labeled500_ordering_fraction_curve.png)

这张图更进一步，连绝对距离本身都不依赖了，只统计“每个 progress 点上，有多少题满足题内排序关系”。

![](plots/labeled500_question_internal_gap_curve.png)

这张图直接画题内差值：

- `gap1 = 同方法不同走法 - 同方法同走法`
- `gap2 = 不同方法 - 同方法不同走法`

所以这三张图组合起来，能更严谨地回答：

- 为什么不能只看把所有 pair 混到一起的均值
- 为什么“先题内、再跨题”更稳
- 为什么局部交叉不等于规律失效

后面 `10/11/12/13` 这些不同 pooling 口径的文档，也都应该按这个逻辑去读：  
它们各自的原始曲线告诉你“这个 pooling 下距离长什么样”，而这三张图告诉你“500 题规律怎样在题内比较后仍然成立”。

### 2.3 候选 intrinsic reward 指标的全局证据，也是 500 题统计

下面这些相关性和差值，不是 24 题，而是对 500 题全局题级统计做的：

| 候选量 | 与题级中后段分离余量的相关 | 多簇题减单簇题 |
| --- | --- | --- |
| Whole NN 的题内离散度 | 0.528 | 0.0303 |
| Whole Late NN 的题内离散度 | 0.5036 | 0.0414 |
| Local Mean NN 的题内离散度 | 0.5046 | 0.0216 |
| Local MidLate NN 的题内离散度 | 0.4584 | 0.0218 |
| Local MidLate 2NN 的题内离散度 | 0.4796 | 0.0180 |
| Endpoint NN 的题内离散度 | -0.0366 | -0.0004 |

这些值来自 [candidate_metric_spread_evidence.json](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/report_data/candidate_metric_spread_evidence.json)。

它们说明：

- `Whole NN` 和 `Local MidLate 2NN` 之所以被保留下来，是因为它们在 **500 题** 上就和“题内是否存在真实分叉”有稳定关系。
- `Endpoint NN` 在 500 题上几乎不工作，所以它只能当辅助。

### 2.4 `alternative_similarity_report_20260407` 里，哪些结论也是 500 题全局

下面这些是 500 题全局，不是 24 题：

- [global_gap_compare.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/alternative_similarity_report_20260407/plots/global_gap_compare.png)
- [global_gap_hist_compare.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/alternative_similarity_report_20260407/plots/global_gap_hist_compare.png)
- [candidate_spread_compare.png](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/alternative_similarity_report_20260407/plots/candidate_spread_compare.png)

对应统计：

| 量 | cosine | centered cosine |
| --- | --- | --- |
| 多簇题数 | 223 | 223 |
| 中后段 gap 均值 | 0.0788 | 0.0563 |
| 中后段 gap > 0 占比 | 99.6% | 90.1% |

以及题级候选量比较：

| 候选量 | 与 cosine gap 的相关 |
| --- | --- |
| Whole NN spread (cos) | 0.572 |
| Whole NN spread (centered cos) | 0.442 |
| ER spread | 0.011 |
| Entropy spread | -0.056 |
| Anisotropy spread | -0.099 |
| ID spread | 0.059 |

这说明“结构量不能替代 pairwise route metric”的结论，本身也是 500 题统计支撑的。

## 3. 哪些部分当前只是 24 道代表题的语义解释

下面这些地方，当前确实不是 500 题全局语义标注，而是 `24` 道已经过 LLM 标注的代表题样本：

- [07_intuitive_exploration_story.md](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407/07_intuitive_exploration_story.md) 里的 “2. 如果把文本关系也加进来，曲线会怎么变”
- [alternative_similarity_report_20260407/00_report.md](/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/alternative_similarity_report_20260407/00_report.md) 里的 “4. 在 24 道语义标注题里，替代指标怎么分三类 pair”

这一层的作用不是给 500 题下全局语义结论，而是给 hidden 几何现象找一个**可解释的语义锚点**。

也就是说，这 24 题回答的是：

- 当 hidden route 分叉时，文本上到底更像什么？
- 是高层方法变了？
- 还是高层方法没变，但动作组合、拆步顺序、检查顺序变了？

所以它们更像“解释层”，不是“全局统计层”。

## 4. 当前最严谨的表述应该怎么说

如果要在论文、答辩或 PPT 里写得严谨，建议这样表述：

1. `500` 题 hidden 轨迹分析表明：在 `223` 道多簇正确题中，正确 rollout 的中后段 hidden route 普遍存在稳定分叉。
2. 这种分叉与 `Whole NN`、`Whole Late NN`、`Local MidLate 2NN` 这类题内离散度指标稳定相关。
3. 在 `24` 道带文本语义标注的代表题上，这种 hidden 分叉通常对应两类语义现象：
   - 高层方法不同
   - 高层方法相同，但动作组合 / 组织方式不同
4. 因此，当前更稳的结论不是“500 题已经证明了多少种文本方法 family”，而是：
   - **500 题已经证明了 hidden exploration 的几何规律**
   - **24 题给出了这些几何规律的文本语义解释**

## 5. 如果你真的要把“方法 family 的全局规律”也扩到 500 题，应该怎么做

这个可以做，但需要单独补一步：把 `500` 题都跑一遍 LLM 文本标注。

脚本已经有：

- [label_rollout_answers_with_llm.py](/root/autodl-tmp/HRPO/analysis_scripts/label_rollout_answers_with_llm.py)

它本来就是按“**每道题 8 个答案一起输入**”的方式设计的，所以一题只需要一次 API 请求。  
如果你要把语义层也扩到 500 题，下一步就是跑：

```bash
python /root/autodl-tmp/HRPO/analysis_scripts/label_rollout_answers_with_llm.py \
  --run-dir /root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --output-file /root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/llm_labels_500q.json \
  --overwrite
```

跑完以后，才可以把“三类 pair 曲线”的语义统计也扩成真正的 500 题口径。

## 6. 这一页的最终结论

所以，对你刚才那个担心，最准确的回答是：

- **是的，当前有一部分确实只用了 24 道标注题。**
- **但不是整份报告都只基于 24 题。**
- **核心 hidden exploration 规律、候选 reward 指标、centered cosine 替代分析，都已经是 500 题全局统计。**
- **现在缺的只是“把文本语义层也从 24 题扩到 500 题”。**

因此，现阶段最严的说法应该是：

> 当前报告已经在 500 题上建立了 hidden exploration 的全局几何规律；24 题只是把这些规律翻译成方法差异与组织差异的直观例子，而不是这些规律本身的唯一证据。
<!-- ORDERING_STAGE_SECTION_START -->
## 附：标准 21 点 hidden-state 版的前/中/后段比例图

这里补一张最适合回答“规律是不是只靠平均出来”的图。它不是直接比较所有 pair 的混合均值，而是：

1. 先在每道题内部，分别求三类 pair 的题内均值曲线。
2. 再把整条、前段、中段、后段分别压成题级标量。
3. 逐题判断不等式是否成立。
4. 最后统计成立题目的比例。

因此，这张图直接展示的是“题内规律在多少题上成立”。

![](plots/labeled500_pair_type_ordering_stage_bars.png)

| 阶段 | 同方法不同走法 > 同方法同走法 | 不同方法 > 同方法 | 额外：不同方法 > 同方法不同走法 |
| --- | --- | --- | --- |
| 整条 | 99.5% | 77.2% | 34.9% |
| 前段 | 93.5% | 64.2% | 41.3% |
| 中段 | 89.3% | 69.9% | 49.2% |
| 后段 | 93.0% | 69.9% | 30.2% |

这张图支撑的核心说法是：`同方法不同走法 > 同方法同走法` 不是局部现象，而是在整条、前段、中段、后段都大体成立；`不同方法 > 同方法` 也经常成立，但明显没有第一条稳。
<!-- ORDERING_STAGE_SECTION_END -->
