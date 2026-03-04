# GSM8K 训练与评测流程代码分析（从 `hrpo_gsm8k.py` / `eval_gsm8k.py` 入口）

## 1. 结论先行

1. 训练和评测都使用**同一套对话式 prompt 结构**：`system + user`，其中 `system` 强制要求先推理再在 `####` 后给最终答案。
2. 训练不是 SFT 的“喂标准答案标签直接回归”，而是：
   - 先根据 prompt 采样生成 completion；
   - 再用 reward 函数比较生成答案与真值；
   - 用 GRPO loss（带 KL）更新策略。
3. 评测是“直接 prompt -> generate response -> 抽取 `####` 后答案 -> 与真值比较”。
4. `latent reasoning` 是通过 `thinking_residual` 在 embedding 空间做门控混合实现的：
   - 在 `####` 出现前（thinking 阶段）持续混合上一步 latent 状态；
   - 出现 `####` 后停止混合（进入答案阶段）。
5. 因此它仍是单次自回归生成流程，不是外部工具调用式多阶段推理。

---

## 2. 入口与运行时补丁关系

### 2.1 训练入口在导入 `trl` 前先打 `PatchFastRL`

**证据：`hrpo_gsm8k.py`**

```python
# hrpo_gsm8k.py:4-8,17
4  import unsloth
5  from unsloth import is_bfloat16_supported
6  from unsloth import FastLanguageModel, PatchFastRL
7  PatchFastRL("GRPO", FastLanguageModel)
...
17 from trl import GRPOConfig, GRPOTrainer
```

这说明实际训练中用到的 `GRPOTrainer` 会先被 Unsloth 动态 patch。

### 2.2 PatchFastRL 确实会替换 TRL 的 Trainer 类

**证据：`unsloth/models/rl.py`**

```python
# unsloth/models/rl.py:740-743
740 def PatchFastRL(algorithm = None, FastLanguageModel = None):
741     if FastLanguageModel is not None: PatchRL(FastLanguageModel)
742     patch_trl_rl_trainers()
743     if type(algorithm) is str and algorithm.islower():
```

```python
# unsloth/models/rl.py:729-736
729 def patch_trl_rl_trainers():
730     import trl.trainer
731     all_trainers = dir(trl.trainer)
732     all_trainers = [x for x in all_trainers if x.islower() and x.endswith("_trainer")]
733     for trainer in all_trainers:
734         _patch_trl_rl_trainers(trainer)
```

```python
# unsloth/models/rl.py:563-571
563 # Patch Trainer
564 exec(f"trl.{RLTrainer_name} = created_module.Unsloth{RLTrainer_name}", ...)
565 exec(f"trl.trainer.{RLTrainer_name} = created_module.Unsloth{RLTrainer_name}", ...)
566 exec(f"trl.trainer.{trainer_file}.{RLTrainer_name} = created_module.Unsloth{RLTrainer_name}", ...)
...
569 exec(f"trl.{RLConfig_name} = created_module.Unsloth{RLConfig_name}", ...)
```

---

## 3. 训练时 Prompt 是怎样的

### 3.1 System Prompt 定义

**证据：`utils.py`**

```python
# utils.py:4-12
4  ANSWER_START = "####"
6  SYSTEM_PROMPT = (
7      "A conversation between User and Assistant. The user asks a question, and "
8      "the assistant solves it. The assistant first thinks about the reasoning "
9      "process in the mind and then provides the user with the answer. The "
10     "final answer is provided after the " + ANSWER_START + " tag, i.e., "
11     "{reasoning process} " + ANSWER_START + " {answer}."
12 )
```

### 3.2 GSM8K 训练样本被处理为 `prompt + answer`

**证据：`utils.py`**

```python
# utils.py:338-346
338 prompts = [[
339     {"role": "system", "content": SYSTEM_PROMPT},
340     {"role": "user", "content": q.strip()},
341 ] for q in batch["question"]]
...
343 return {
344     "prompt": prompts,
345     "answer": [normalize_answer(a) for a in batch["answer"]]
346 }
```

### 3.3 训练入口确实调用该预处理并传给 GRPOTrainer

**证据：`hrpo_gsm8k.py`**

```python
# hrpo_gsm8k.py:99-100,174-183
99  return dataset.map(process_gsm8k, batched=True,
100                    batch_size=chunk_size, load_from_cache_file=False)
...
174 dataset = preprocess_gsm8k('train', chunk_size=500, dataset_root=args.dataset_root)
175 trainer = GRPOTrainer(
176     model = model,
177     processing_class = tokenizer,
178     reward_funcs = [
179         get_reward_func(process_gsm8k_answer),
180     ],
181     args = training_args,
182     train_dataset = dataset,
183 )
```

### 3.4 GRPO 训练内部把 `prompt` 套 chat template 再 tokenization

**证据：`trl/trainer/grpo_trainer.py`**

```python
# trl/trainer/grpo_trainer.py:522-526
522 prompts = [x["prompt"] for x in inputs]
523 prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
524 prompt_inputs = self.processing_class(
525     prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
526 )
```

**证据：`trl/data_utils.py`（prompt-only 且最后角色是 user 时加 generation prompt）**

```python
# trl/data_utils.py:93-109
93  if "prompt" in example:
94      last_role = example["prompt"][-1]["role"]
95      if last_role == "user":
96          add_generation_prompt = True
...
103     prompt = tokenizer.apply_chat_template(
104         example["prompt"],
...
108         add_generation_prompt=add_generation_prompt,
109     )
```

---

## 4. 训练时 generate 与 loss 路径

### 4.1 训练时会从 prompt 生成 completion（不是直接用参考答案做 teacher forcing）

**证据：`trl/trainer/grpo_trainer.py`**

```python
# trl/trainer/grpo_trainer.py:563-569,572-575
563 with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
564     prompt_completion_ids, thinking_embeds, thinking_mask, embeds_ratio = unwrapped_model.generate(
565         prompt_ids, attention_mask=prompt_mask,
566         generation_config=self.generation_config,
567         processing_class=self.processing_class,
568         return_thinking_embeds=True,
569     )
...
572 prompt_length = prompt_ids.size(1)
573 prompt_ids = prompt_completion_ids[:, :prompt_length]
574 completion_ids = prompt_completion_ids[:, prompt_length:]
```

### 4.2 reward 用“生成 completion + 真值 answer”计算

**证据：`utils.py`**

```python
# utils.py:40-46,52
40 def reward_func(completions, answer, **kwargs) -> list[float]:
41     responses = [completion[0]["content"] for completion in completions]
43     ans = [process_answer_func(a) for a in answer]
44     extracted = [extract_from_response(r) for r in responses]
45     predictions = [process_answer_func(r) for r in extracted]
46     accuracy = [True if r == a else False for r, a in zip(predictions, ans)]
52     rewards = [1.0 if a and m else 0.0 for a, m in zip(accuracy, matches)]
```

### 4.3 Unsloth patch 后的 GRPO loss 显式使用 `thinking_embeds/thinking_mask`

**证据：`unsloth/models/rl_replacements.py`**

```python
# unsloth/models/rl_replacements.py:446-454,463,480-483
446 def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
...
451     prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
452     completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
453     thinking_embeds, thinking_mask = inputs["thinking_embeds"], inputs["thinking_mask"]
454     input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
...
463     per_token_logps = self._get_per_token_logps(model, input_ids, thinking_embeds, attention_mask, logits_to_keep)
...
480     loss, completion_length, mean_kl = grpo_accumulated_loss(
481         self, _input_ids, _thinking_embeds, thinking_mask, logits_to_keep, completion_mask, advantages,
482         n_chunks = self.args.unsloth_num_chunks,
483     )
```

---

## 5. 评测时 Prompt 与 generate

### 5.1 评测 prompt 构造与训练一致（system + user）

**证据：`eval_gsm8k.py`**

```python
# eval_gsm8k.py:115-122
115 # Prepare prompts using the same format as training
116 prompts = [
117     [
118         {'role': 'system', 'content': SYSTEM_PROMPT},
119         {'role': 'user', 'content': q.strip()},
120     ]
121     for q in batch_data['question']
122 ]
```

```python
# eval_gsm8k.py:125-132
125 formatted_prompts = [
126     tokenizer.apply_chat_template(
127         p,
128         tokenize=False,
129         add_generation_prompt=True
130     )
131     for p in prompts
132 ]
```

### 5.2 评测 generate 调用

**证据：`eval_gsm8k.py`**

```python
# eval_gsm8k.py:143-152
143 outputs = model.generate(
144     prompt_ids, attention_mask=prompt_mask,
145     generation_config=GenerationConfig(
146         do_sample=True,
147         temperature=temperature,
148         max_new_tokens=512,
149     ),
150     processing_class=tokenizer,
151     is_inference=is_inference,
152 )
```

### 5.3 `is_inference` 由命令行 `--greedy` 控制，默认 True

**证据：`eval_gsm8k.py`**

```python
# eval_gsm8k.py:210-213,255
210 parser.add_argument("--greedy", dest="greedy", action="store_true")
211 parser.add_argument("--no-greedy", dest="greedy", action="store_false")
212 parser.set_defaults(greedy=True)
...
255 is_inference=args.greedy,
```

---

## 6. 推理与 latent reasoning 机制

### 6.1 `generate` 已扩展自定义参数 `is_inference` / `return_thinking_embeds`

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

### 6.2 `is_inference=True` 时走 argmax；否则 multinomial 采样

**证据：`transformers/generation/utils.py`**

```python
# transformers/generation/utils.py:3351-3356
3351 probs = nn.functional.softmax(next_token_scores, dim=-1)
3352 if is_inference:
3353     next_tokens = torch.argmax(probs, dim=-1)
3354 else:
3355     next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
```

### 6.3 通过 `answer_start`（即 `####`）判断是否仍在 thinking 阶段

**证据：入口设置 `answer_start`**

```python
# hrpo_gsm8k.py:119
119 model.answer_start = ANSWER_START
```

```python
# eval_gsm8k.py:79
79 model.answer_start = ANSWER_START
```

**证据：生成循环里判断 is_thinking**

```python
# transformers/generation/utils.py:3367-3371
3367 strs = processing_class.batch_decode(input_ids[:, input_len:])
3368 is_thinking = [self.answer_start not in s for s in strs]
3369 last_thinking_states = torch.einsum(
3370     'bv,vd->bd', probs, self.get_input_embeddings().weight
3371 )
```

### 6.4 `is_thinking / last_thinking_states` 被送入模型前向

**证据：`transformers/generation/utils.py`**

```python
# transformers/generation/utils.py:3303-3305
3303 # prepare is_thinking and last_thinking_states for latent reasoning
3304 model_inputs.update({"is_thinking": is_thinking} if is_thinking is not None else {})
3305 model_inputs.update({"last_thinking_states": last_thinking_states} if last_thinking_states is not None else {})
```

### 6.5 模型侧的 `thinking_residual` 混合公式

**证据：`transformers/models/qwen2/modeling_qwen2.py`**

```python
# transformers/models/qwen2/modeling_qwen2.py:599-607,645-651
599 def thinking_residual(self, embeds, residual, eps=1e-8):
...
604     r_t = σ(W_r · embeds)
605     i_t = σ(W_i · embeds)
606     a_t = Λ(r_t)
607     x_hat = a_t * embeds + √(1 - a_t² + ε) * (i_t * residual)
...
645 r_t = torch.sigmoid(self.thinking_residual_gate_r(embeds))
647 i_t = torch.sigmoid(self.thinking_residual_gate_i(embeds))
649 a_t = self.thinking_residual_Lambda(r_t)
651 return a_t * embeds + torch.sqrt(1 - a_t.pow(2) + eps) * (i_t * residual), a_t
```

### 6.6 推理阶段仅在 `is_thinking=True` 的样本上应用混合

**证据：`unsloth/models/llama.py`（inference fast forward）**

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

### 6.7 训练阶段也会在 `thinking_mask=True` 的 token 上做混合

**证据：`unsloth/models/llama.py`（train fast forward）**

```python
# unsloth/models/llama.py:663-669
663 thinking_mask = kwargs.get('thinking_mask')
664 if thinking_mask is not None:
665     new_inputs_embeds = inputs_embeds.clone()
666     new_inputs_embeds[thinking_mask] = self.thinking_residual(
667         inputs_embeds[thinking_mask], thinking_embeds[thinking_mask],
668     )[0].to(inputs_embeds.dtype)
669     inputs_embeds = new_inputs_embeds
```

### 6.8 生成时可返回 thinking 相关张量给训练用

**证据：`transformers/generation/utils.py`**

```python
# transformers/generation/utils.py:3417-3426
3417 if return_thinking_embeds:
3418     thinking_embeds.append(self.get_input_embeddings()(input_ids[:, -1:]))
3419     thinking_mask.append(torch.zeros_like(input_ids[:, -1:], dtype=torch.bool, device=input_ids.device))
3422     embeds_ratio.append(torch.ones_like(input_ids[:, -1:], dtype=torch.float32, device=input_ids.device))
3425     return input_ids, torch.cat(thinking_embeds, dim=1), torch.cat(thinking_mask, dim=1), torch.cat(embeds_ratio, dim=1)
```

---

## 7. “是否是直接 prompt，然后生成 response？”

结论分两层：

1. **评测阶段：是。**
   - 直接把 prompt（system+user，经 chat template）输入 `model.generate`，得到 response，再抽取 `####` 后答案比对真值。
2. **训练阶段：不是 SFT 式“直接用标注 response 做监督”**，而是 RL 式：
   - prompt -> 采样生成 completion；
   - 用 `answer` 仅做 reward 计算；
   - 用 GRPO objective 更新策略。

同时，生成过程内部叠加了 latent reasoning（`thinking_residual`），但它仍然发生在**同一条自回归生成链**里。
