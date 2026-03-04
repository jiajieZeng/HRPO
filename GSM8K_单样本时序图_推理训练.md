# GSM8K 单样本时序图：推理与训练（含 `is_thinking` 切换点）

> 这份文档专门回答“一个样本从第 1 步到最后一步到底发生了什么”。

## 1. 先看总图（简化）

```text
[Prompt(system+user)]
        |
        v
  generate 循环 (t=1..N)
    - 算 logits/probs
    - 选 next_token (argmax 或采样)
    - 追加到 input_ids
    - 由已生成文本判断 is_thinking (是否出现 ####)
    - 更新 last_thinking_states
    - 下一步把 is_thinking / last_thinking_states 喂回模型
        |
        +--> (eval) 只统计正确率
        |
        +--> (train) 生成 completion 后再算 reward/advantage/loss
```

关键事实：**token 每步都在产出**，latent reasoning 是“每步 forward 前的 embedding 混合”，不是替代 token 解码。

---

## 2. Eval 单样本时序（逐步）

## 2.1 Step 0：构建 prompt

```python
# eval_gsm8k.py:116-122
116 prompts = [
117     [
118         {'role': 'system', 'content': SYSTEM_PROMPT},
119         {'role': 'user', 'content': q.strip()},
120     ]
121     for q in batch_data['question']
122 ]
```

```python
# eval_gsm8k.py:126-130
126 tokenizer.apply_chat_template(
127     p,
128     tokenize=False,
129     add_generation_prompt=True
130 )
```

## 2.2 Step t（每个解码步）固定发生的 8 件事

| 步骤 | 代码证据 | 发生了什么 |
|---|---|---|
| 1. 前向得到当前步 logits | `generation/utils.py:3324` | 取当前最后位置的 `outputs.logits[:, -1, :]` |
| 2. 转成概率分布 | `generation/utils.py:3351` | `probs = softmax(scores)` |
| 3. 选 next token | `generation/utils.py:3352-3356` | `is_inference=True` 用 `argmax`，否则采样 |
| 4. 把 token 接到序列后面 | `generation/utils.py:3363` | `input_ids = cat(input_ids, next_tokens)` |
| 5. 用当前已生成文本判定 thinking 状态 | `generation/utils.py:3367-3368` | 如果已出现 `####`，`is_thinking=False` |
| 6. 计算新的 latent state | `generation/utils.py:3369-3372` | `last_thinking_states` 由 `probs @ embedding_matrix` 得到 |
| 7. 下一步前把 latent 控制量喂回模型 | `generation/utils.py:3304-3305` | 把 `is_thinking/last_thinking_states` 放入 `model_inputs` |
| 8. 若仍是 thinking，混合 embedding | `unsloth/models/llama.py:940-950` | `X_hat = thinking_residual(X, last_thinking_states)`，仅 `is_thinking=True` 样本替换 |

对应核心代码：

```python
# transformers/generation/utils.py:3351-3363
3351 probs = nn.functional.softmax(next_token_scores, dim=-1)
3352 if is_inference:
3353     next_tokens = torch.argmax(probs, dim=-1)
3354 else:
3355     next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
3363 input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
```

```python
# transformers/generation/utils.py:3367-3372
3367 strs = processing_class.batch_decode(input_ids[:, input_len:])
3368 is_thinking = [self.answer_start not in s for s in strs]
3369 last_thinking_states = torch.einsum('bv,vd->bd', probs, self.get_input_embeddings().weight)
3372 last_thinking_states /= torch.sqrt((probs ** 2).sum(-1, keepdim=True)).to(last_thinking_states.dtype)
```

```python
# unsloth/models/llama.py:940-950
940 is_thinking = kwargs.get('is_thinking')
941 last_thinking_states = kwargs.get('last_thinking_states')
944 X_hat, a_t = self.model.thinking_residual(X, last_thinking_states.unsqueeze(1))
948 embeds_ratio[~torch.tensor(is_thinking)] = 1.
949 X[is_thinking] = X_hat[is_thinking].to(X.dtype)
```

## 2.3 `####` 出现前后的切换（示意）

假设模型逐步生成：

```text
t=1: "Let's"
t=2: " think"
...
t=8: " ####"
t=9: " 42"
```

- `t=1..7`：还没出现 `####` -> `is_thinking=True`，执行混合。
- `t>=8`：已经出现 `####` -> `is_thinking=False`，停止混合（`embeds_ratio=1`）。

---

## 3. Train 单样本时序（逐步）

训练不是“直接拿标注答案做 CE”，而是“先采样生成，再算 GRPO”。

## 3.1 Step A：先生成 completion（同样逐 token）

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

这里 `return_thinking_embeds=True`，会把 thinking 轨迹返回。

```python
# transformers/generation/utils.py:3417-3426
3417 if return_thinking_embeds:
3425     return input_ids, torch.cat(thinking_embeds, dim=1), torch.cat(thinking_mask, dim=1), torch.cat(embeds_ratio, dim=1)
```

## 3.2 Step B：构建 completion_mask（EOS 后不计）

```python
# trl/trainer/grpo_trainer.py:576-581
576 is_eos = completion_ids == self.processing_class.eos_token_id
581 completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
```

## 3.3 Step C：reward -> advantages

```python
# trl/trainer/grpo_trainer.py:629-630,640-647
629 output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
630 rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)
...
640 mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
646 advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
```

## 3.4 Step D：算 GRPO loss（你这里是 Unsloth patch 版）

```python
# unsloth/models/rl_replacements.py:451-454,463,480-483
451 prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
452 completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
453 thinking_embeds, thinking_mask = inputs["thinking_embeds"], inputs["thinking_mask"]
454 input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
463 per_token_logps = self._get_per_token_logps(model, input_ids, thinking_embeds, attention_mask, logits_to_keep)
480 loss, completion_length, mean_kl = grpo_accumulated_loss(... completion_mask, advantages ...)
```

loss 公式里明确按 token 计算并乘 `mask`：

```python
# unsloth/models/rl_replacements.py:259-267
259 loss_i = torch.exp(new - new.detach()) * advantages.unsqueeze(1)
260 loss_i = -(loss_i - beta * kl_i)
266 loss_per_reward = (loss_i * mask).sum(1) / n_mask_per_reward
267 loss = loss_per_reward.mean()
```

`mask=completion_mask`，所以是 completion 范围（EOS 后屏蔽）。

---

## 4. 你问的两个问题（简明回答）

## Q1

> 是不是一直都在输出 token，只是 hybrid 在中间控制 latent state 和 embedding 混合？会不会训练越久混入越多？

回答：

1. **是，一直输出 token。**
   - 证据：`generation/utils.py:3363` 每步都 `cat next_tokens`。
2. **hybrid 的定义是对的**：门控混合 `token embedding + latent residual`。
   - 证据：`modeling_qwen2.py:645-651`。
3. **“训练越久混入越多”不保证单调。**
   - 因为 `a_t/i_t/r_t` 是学习出来的，可能对不同任务/样本/位置增减不同。

## Q2

> latent reasoning 会不会减少 token 输出？loss 是不是整个 completion 都算？训练和 eval 分开说。

- 训练：
  1. **不会减少 token 输出机制**（仍逐 token 生成）。
  2. **loss 按 completion token 计算**，由 `completion_mask` 控制，EOS 后不算。
- Eval：
  1. 同样逐 token 生成。
  2. 只算 accuracy，不做训练 loss/backward。

证据：

```python
# eval_gsm8k.py:143-152,189-194
143 outputs = model.generate(..., is_inference=is_inference)
...
189 accuracy = correct / total if total > 0 else 0
190 metrics = {'accuracy': accuracy, 'correct': correct, 'total': total, ...}
```

---

## 5. 一句话版（便于记忆）

**这套 latent reasoning 不是“少吐 token”，而是“每步照常吐 token，同时在 `####` 前用门控把 latent state 混进当前 embedding”。**


有保存，而且会在 LoRA 评测时被用到。

你说的“两个可学习东西”对应的是这两个门：
- `thinking_residual_gate_r`
- `thinking_residual_gate_i`

另外还有一个可学习的 `thinking_residual_Lambda`。  
训练里明确把这三者放进 `modules_to_save`（不是 LoRA 分解参数）：
- [hrpo_gsm8k.py:132](/root/autodl-tmp/HRPO/hrpo_gsm8k.py:132)
- [hrpo_gsm8k.py:135](/root/autodl-tmp/HRPO/hrpo_gsm8k.py:135)

你的 checkpoint 里也能看到配置声明：
- [checkpoint-934/adapter_config.json:21](/root/autodl-tmp/HRPO/experiments/Qwen2.5-1.5B-Instruct-gsm8k-group4-lora32-rmin0.98-temp0.5/checkpoint-934/adapter_config.json:21)

并且 `adapter_model.safetensors` 里确实有这些键（我已验证）：
- `...thinking_residual_gate_r.weight/bias`
- `...thinking_residual_gate_i.weight/bias`
- `...thinking_residual_Lambda.Lambda`

**eval 怎么用：**
1. 先加载 base model，再 `load_adapter(checkpoint_path)`，这一步把 LoRA + 上述门控参数一起加载：
   - [eval_gsm8k.py:88](/root/autodl-tmp/HRPO/eval_gsm8k.py:88)
   - [eval_gsm8k.py:89](/root/autodl-tmp/HRPO/eval_gsm8k.py:89)
2. LoRA 模式下设置 `model.answer_start="####"`，生成时会追踪 `is_thinking` 和 `last_thinking_states`：
   - [eval_gsm8k.py:82](/root/autodl-tmp/HRPO/eval_gsm8k.py:82)
   - [transformers/generation/utils.py:3368](/root/autodl-tmp/HRPO/transformers/generation/utils.py:3368)
3. 推理前向里调用 `thinking_residual(...)`，实际用到 `gate_r/gate_i/Lambda` 做混合：
   - [unsloth/models/llama.py:944](/root/autodl-tmp/HRPO/unsloth/models/llama.py:944)

所以结论是：这些额外门控参数不仅保存了，而且在 `--checkpoint_path` 的 LoRA eval 中会自动参与推理。