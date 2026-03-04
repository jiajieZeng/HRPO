# GSM8K 推理与 Latent Reasoning 深入解说（重点解释 6.x）

> 目标：把“`generate`、`is_inference`、`is_thinking`、`thinking_residual`、训练 loss 计算范围”讲清楚。

## 0. 先建立一个直觉

这个项目里有两条“同时存在”的链路：

1. **显式 token 链**：标准自回归解码，每步都要选下一个 token。
2. **隐式 latent 链**：每步额外维护一个 latent state（`last_thinking_states`），并在 thinking 阶段与当前 token embedding 混合。

所以它不是“二选一”，而是“**token 正常生成 + latent 辅助调制**”。

---

## 1. `generate` 扩展了哪些参数，作用是什么

**证据：`transformers/generation/utils.py`**

```python
# transformers/generation/utils.py:1974-1990
1974 def generate(
...
1987     processing_class: Optional["PreTrainedTokenizerBase"] = None,
1988     return_thinking_embeds: bool = False,
1989     is_inference: bool = False,
1990     **kwargs,
```

```python
# transformers/generation/utils.py:2329-2339
2329 result = self._sample(
...
2336     processing_class=processing_class,
2337     return_thinking_embeds=return_thinking_embeds,
2338     is_inference=is_inference,
2339     **model_kwargs,
```

解释：

- `is_inference`：控制下一 token 的选取策略（贪婪 or 采样）。
- `return_thinking_embeds`：训练时是否把 thinking 相关张量带回给 loss 侧使用。

---

## 2. 每一步解码到底在做什么（最关键）

## 2.1 每步都在产生 token 概率并选 token

```python
# transformers/generation/utils.py:3324-3329,3351-3356
3324 next_token_logits = outputs.logits[:, -1, :].clone().float()
3328 next_token_scores = logits_processor(input_ids, next_token_logits)
3351 probs = nn.functional.softmax(next_token_scores, dim=-1)
3352 if is_inference:
3353     next_tokens = torch.argmax(probs, dim=-1)
3354 else:
3355     next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
```

解释：

- `is_inference=True` -> `argmax`（贪婪）
- `is_inference=False` -> multinomial 采样

## 2.2 选出的 token 会被拼到序列末尾（标准自回归）

```python
# transformers/generation/utils.py:3363,3383-3385
3363 input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
...
3383 unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
3384 this_peer_finished = unfinished_sequences.max() == 0
3385 cur_len += 1
```

这段非常关键：说明**token 仍按标准方式一枚一枚增长**，latent reasoning 不会替代 token 生成。

## 2.3 什么时候算“thinking 阶段”

入口把 `answer_start` 设为 `####`：

```python
# hrpo_gsm8k.py:119
119 model.answer_start = ANSWER_START
```

```python
# eval_gsm8k.py:79
79 model.answer_start = ANSWER_START
```

生成循环中根据“已生成文本里是否出现 `####`”来判定：

```python
# transformers/generation/utils.py:3367-3368
3367 strs = processing_class.batch_decode(input_ids[:, input_len:])
3368 is_thinking = [self.answer_start not in s for s in strs]
```

- 没出现 `####`：`is_thinking=True`
- 出现过 `####`：`is_thinking=False`

## 2.4 latent state 在每步怎么更新

```python
# transformers/generation/utils.py:3369-3372
3369 last_thinking_states = torch.einsum(
3370     'bv,vd->bd', probs, self.get_input_embeddings().weight
3371 )
3372 last_thinking_states /= torch.sqrt((probs ** 2).sum(-1, keepdim=True)).to(last_thinking_states.dtype)
```

这是用当前步 `probs` 对词向量矩阵做加权，得到一个“分布意义下的期望 embedding”作为 latent state。

## 2.5 latent state 如何送进下一步 forward

```python
# transformers/generation/utils.py:3303-3305
3303 # prepare is_thinking and last_thinking_states for latent reasoning
3304 model_inputs.update({"is_thinking": is_thinking} if is_thinking is not None else {})
3305 model_inputs.update({"last_thinking_states": last_thinking_states} if last_thinking_states is not None else {})
```

---

## 3. 模型内部怎么“混合”当前 token embedding 与 latent state

Qwen2 里定义了门控混合：

```python
# transformers/models/qwen2/modeling_qwen2.py:645-651
645 r_t = torch.sigmoid(self.thinking_residual_gate_r(embeds))
647 i_t = torch.sigmoid(self.thinking_residual_gate_i(embeds))
649 a_t = self.thinking_residual_Lambda(r_t)
651 return a_t * embeds + torch.sqrt(1 - a_t.pow(2) + eps) * (i_t * residual), a_t
```

可理解为：

- `a_t` 越大 -> 更偏向原始 token embedding
- `a_t` 越小 -> 更偏向 latent residual

推理 fast-forward 只在 `is_thinking=True` 的样本上替换 embedding：

```python
# unsloth/models/llama.py:940-950
940 is_thinking = kwargs.get('is_thinking')
941 last_thinking_states = kwargs.get('last_thinking_states')
942 if is_thinking is not None and last_thinking_states is not None:
944     X_hat, a_t = self.model.thinking_residual(
945         X, last_thinking_states.unsqueeze(1),
946     )
948     embeds_ratio[~torch.tensor(is_thinking)] = 1.
949     X[is_thinking] = X_hat[is_thinking].to(X.dtype)
```

注意 `embeds_ratio[~is_thinking]=1.`：说明答案阶段不混合。

---

## 4. 训练时：token 输出有没有减少？loss 算哪些 token？

## 4.1 训练时也先做 generate，再算奖励/优势

```python
# trl/trainer/grpo_trainer.py:563-569
563 with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
564     prompt_completion_ids, thinking_embeds, thinking_mask, embeds_ratio = unwrapped_model.generate(
565         prompt_ids, attention_mask=prompt_mask,
566         generation_config=self.generation_config,
567         processing_class=self.processing_class,
568         return_thinking_embeds=True,
569     )
```

说明训练阶段依然有完整 token 生成过程。

## 4.2 completion mask：只对 completion 有效，并在首个 EOS 后屏蔽

```python
# trl/trainer/grpo_trainer.py:576-581
576 # Mask everything after the first EOS token
577 is_eos = completion_ids == self.processing_class.eos_token_id
578 eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
579 eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
580 sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
581 completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
```

## 4.3 你这套代码的实际运行是 Unsloth patch 后的 GRPO loss

```python
# unsloth/models/rl_replacements.py:446-454,463,480-483
446 def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
451     prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
452     completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
453     thinking_embeds, thinking_mask = inputs["thinking_embeds"], inputs["thinking_mask"]
454     input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
463     per_token_logps = self._get_per_token_logps(model, input_ids, thinking_embeds, attention_mask, logits_to_keep)
480     loss, completion_length, mean_kl = grpo_accumulated_loss(
481         self, _input_ids, _thinking_embeds, thinking_mask, logits_to_keep, completion_mask, advantages,
482         n_chunks = self.args.unsloth_num_chunks,
483     )
```

## 4.4 token-level loss 的核心公式明确用了 `mask`

```python
# unsloth/models/rl_replacements.py:259-267
259 loss_i = torch.exp(new - new.detach()) * advantages.unsqueeze(1)
260 loss_i = -(loss_i - beta * kl_i)
262 mask = mask.to(torch.float32)
266 loss_per_reward = (loss_i * mask).sum(1) / n_mask_per_reward
267 loss = loss_per_reward.mean()
```

含义：completion token 都参与（受 `completion_mask` 控制，EOS 后不计）。

---

## 5. 评测时：只生成 + 比答案，不计算训练 loss

```python
# eval_gsm8k.py:143-152,162-166,189-194
143 outputs = model.generate(..., is_inference=is_inference)
162 extracted = extract_from_response(response)
163 generated_answer = process_gsm8k_answer(extracted)
164 true_answer = extract_hash_answer(batch_data['answer'][j])
...
189 accuracy = correct / total if total > 0 else 0
190 metrics = {
191     'accuracy': accuracy,
192     'correct': correct,
193     'total': total,
194     'model_path': adapter_path,
```

评测脚本没有 optimizer/backward/loss 逻辑，只有生成与准确率统计。

---

## 6. 直接回答你的两个问题

## 问题 1

> 是不是一直都在输出 token？hybrid 的意思是不是门控控制 latent state 和 token embedding 混合，而且训练久了 latent 混入越来越多？

答案分两句：

1. **是，一直都在输出 token。**
   - 证据是每步 `input_ids = torch.cat([... next_tokens ...])`（`generation/utils.py:3363`）。
2. **hybrid 的确是“门控混合 latent state 与当前 embedding”**，但“随着训练时间越来越多”不是硬规则。
   - 门控混合是事实（`modeling_qwen2.py:645-651`）。
   - 是否“越来越多”取决于学到的 `a_t / i_t / r_t`，是数据与优化结果，不保证单调。

补充：

- 训练脚本会初始化 `Lambda` 到接近保留原 embedding 的区间（`r_min/r_max`），但后续可学习调整：

```python
# hrpo_gsm8k.py:141-143
141 model.model.model.thinking_residual_Lambda.reset_lambda_parameters(
142     r_min = args.residual_r_min, r_max = args.residual_r_max,
143 )
```

## 问题 2

> 自回归生成有没有因为 latent reasoning 减少 token 输出？算 loss 时是不是整个 completion 都算（log prob/logits）？训练和 eval 分开讲。

### 训练

- **不会减少 token 输出**：仍是标准自回归逐 token 解码（`generation/utils.py:3363`）。
- **loss 作用在 completion token 上**（不是 prompt token），并由 `completion_mask` 控制（EOS 后屏蔽）。
  - 证据：`completion_mask` 构造（`grpo_trainer.py:576-581`）。
  - 证据：loss 公式里 `(loss_i * mask)`（`rl_replacements.py:266`）。

### Eval

- **同样是逐 token 生成**，latent reasoning 只改变 hidden/embedding 混合，不改变“是否产 token”的机制。
- **不算训练 loss**，只做生成答案与真值比对，输出 accuracy（`eval_gsm8k.py:143-194`）。

---

## 7. 一句话总结

`latent reasoning` 在这里是“**不打断自回归 token 生成**的隐式状态混合机制”：token 该出照样出，区别只是 thinking 阶段每步输入到主干网络的 embedding 被门控地注入了一部分 latent state。
