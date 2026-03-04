# HRPO 代码实现分析（以 Qwen2.5 为例，含行号）

> **关键前提**：Qwen2.5 系列模型的 HuggingFace `model_type` 仍然是 `"qwen2"`。因此代码中所有对 Qwen2 的修改都直接作用于 Qwen2.5。项目中 `transformers/models/llama/` 下的同构修改是给 Llama 系列用的，**复现 Qwen2.5 只需要关注 `qwen2` 路径**。

---

## 0. 文件总览

| 文件 | 职责 |
|---|---|
| `hrpo_gsm8k.py` | 训练入口：加载模型、注入 LoRA + 门控模块、启动 GRPO 训练 |
| `utils.py` | `ANSWER_START = "####"`、系统提示、reward 函数 |
| `patch.py` | 为 thinking_residual 门控参数设置独立学习率 |
| `transformers/models/qwen2/modeling_qwen2.py` | **核心①** 在 `Qwen2Model` 中新增 thinking_residual 门控模块与混合公式 |
| `unsloth/models/qwen2.py` | Qwen2 的 Unsloth 加速入口；将 Qwen2 各层 forward 替换为 `llama.py` 中的快速实现 |
| `unsloth/models/llama.py` | **核心②** Unsloth 快速 forward（训练 & 推理），包含 thinking_residual 混合逻辑 |
| `transformers/generation/utils.py` | **核心③** `generate()` / `_sample()` 中新增 latent reasoning 的逐步生成逻辑 |
| `trl/trainer/grpo_trainer.py` | **核心④** 修改 `_prepare_inputs()` 调用 `generate(return_thinking_embeds=True)` 并传递 thinking 张量 |
| `unsloth/models/rl_replacements.py` | **核心⑤** 运行时重写的 `compute_loss()`，将 thinking_embeds 融入 GRPO 损失计算 |
| `unsloth/models/rl.py` | `PatchFastRL("GRPO", ...)` 触发对 TRL 的运行时 monkey-patch |
| `eval_gsm8k.py` | 推理评估脚本 |

---

## 1. 入口与初始化（`hrpo_gsm8k.py`）

### 1.1 运行时 patch TRL

```4:4:hrpo_gsm8k.py
PatchFastRL("GRPO", FastLanguageModel)
```

这一行会：
1. 调用 `unsloth/models/rl.py:740` 的 `PatchFastRL()`
2. 对 `trl.trainer.grpo_trainer` 中的 `GRPOTrainer` 各方法进行**源码级重写**（读取源码字符串 → 替换 → `exec` 回填），包括 `_prepare_inputs`、`_get_per_token_logps`、`compute_loss` 等
3. 将 `unsloth/models/rl_replacements.py` 中定义的替换函数注册到对应的 trainer 上

### 1.2 加载模型 & 注入 LoRA + thinking_residual

```104:135:hrpo_gsm8k.py
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = args.model_name,
        # ...
    )
    model.answer_start = ANSWER_START

    # ... LoRA 注入
    model = FastLanguageModel.get_peft_model(
        model,
        r = args.lora_rank,
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        modules_to_save = [
            "thinking_residual_gate_r",
            "thinking_residual_gate_i",
            "thinking_residual_Lambda",
        ], 
        # ...
    )
    model.model.model.thinking_residual_Lambda.reset_lambda_parameters(
        r_min = args.residual_r_min, r_max = args.residual_r_max,
    )
```

- `model.answer_start = ANSWER_START`（即 `"####"`）：后续 generation 中用来判断"是否还在 thinking 阶段"
- `modules_to_save`：把 3 个 thinking_residual 门控模块标记为**全参数可训练**（不使用 LoRA，而是 PEFT 的 `modules_to_save` 机制）
- `reset_lambda_parameters(r_min, r_max)`：初始化 Λ 参数，使初始的 a_t 值在 `[r_min, r_max]` 范围

### 1.3 独立学习率（`patch.py`）

```5:45:patch.py
def patch_trainer_optimizer(trainer, lr_thinking_residual_gate=1e-4, thinking_residual_Lambda=1e-3):
    # ...
    # 参数组1&2: 常规 LoRA 参数（含/不含 weight_decay）→ 使用 args.learning_rate
    # 参数组3:   thinking_residual_gate_r / gate_i → lr_thinking_residual_gate (默认 1e-4)
    # 参数组4:   thinking_residual_Lambda          → thinking_residual_Lambda  (默认 1e-3)
```

`thinking_residual` 模块使用独立的（通常更大的）学习率。

---

## 2. Latent Reasoning 的核心实现（模型层）

### 2.1 `Qwen2Model` 中新增的门控模块

文件：`transformers/models/qwen2/modeling_qwen2.py`

**`ThinkingResidualLambda`** 模块（L469-490）：

```469:490:transformers/models/qwen2/modeling_qwen2.py
class ThinkingResidualLambda(nn.Module):
    c = 8.0

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.Lambda = nn.Parameter(torch.randn(config.hidden_size))

    def reset_lambda_parameters(self, r_min=0.9, r_max=0.999):
        with torch.no_grad():
            nn.init.uniform_(self.Lambda, a=r_min, b=r_max)
            self.Lambda.data.copy_(
                - torch.log((self.Lambda ** (-1. / self.c) ) - 1)
            )

    def forward(self, r_t):
        a_t = torch.exp(
            - self.c * nn.functional.softplus(-self.Lambda, beta=1, threshold=20) * r_t
        )
        return a_t
```

**`Qwen2Model.__init__`** 中新增的三个模块（L517-519）：

```517:519:transformers/models/qwen2/modeling_qwen2.py
        self.thinking_residual_gate_r = nn.Linear(config.hidden_size, config.hidden_size)
        self.thinking_residual_gate_i = nn.Linear(config.hidden_size, config.hidden_size)
        self.thinking_residual_Lambda = ThinkingResidualLambda(config)
```

**`thinking_residual()` 混合公式**（L530-534）：

```530:534:transformers/models/qwen2/modeling_qwen2.py
    def thinking_residual(self, embeds, residual, eps=1e-8):
        r_t = torch.sigmoid(self.thinking_residual_gate_r(embeds))
        i_t = torch.sigmoid(self.thinking_residual_gate_i(embeds))
        a_t = self.thinking_residual_Lambda(r_t)
        return a_t * embeds + torch.sqrt(1 - a_t.pow(2) + eps) * (i_t * residual), a_t
```

公式含义：
- `embeds`：当前 token 的嵌入向量
- `residual`：上一步的"隐状态期望"（latent thinking states）
- `r_t = σ(W_r · embeds)`：重置门
- `i_t = σ(W_i · embeds)`：输入门
- `a_t = Λ(r_t)`：衰减系数（控制当前 token embedding 的保留比例）
- **输出** = `a_t * embeds + √(1 - a_t² + ε) * (i_t * residual)`：token 嵌入与 latent 状态的混合

> 注意：`transformers/models/llama/modeling_llama.py` L491-556 有**完全相同**的实现，是给 Llama 系列用的。Qwen2.5 不走那条路径。

### 2.2 Unsloth 快速 forward 中的混合逻辑

Qwen2.5 通过 Unsloth 框架加载时，`unsloth/models/qwen2.py` 的 `FastQwen2Model.pre_patch()` 会将 Qwen2 的 forward 替换为 `unsloth/models/llama.py` 中的快速实现：

```52:57:unsloth/models/qwen2.py
        Qwen2Attention      .forward = LlamaAttention_fast_forward
        Qwen2SdpaAttention  .forward = LlamaAttention_fast_forward
        Qwen2FlashAttention2.forward = LlamaAttention_fast_forward
        Qwen2DecoderLayer   .forward = LlamaDecoderLayer_fast_forward
        Qwen2Model          .forward = LlamaModel_fast_forward
        Qwen2ForCausalLM    .forward = CausalLM_fast_forward(LlamaModel_fast_forward_inference)
```

因此**实际的 forward 逻辑全部在 `unsloth/models/llama.py` 中**。

#### 训练前向：`LlamaModel_fast_forward`（llama.py L581-690+）

关键修改：

```606:669:unsloth/models/llama.py
    # 同时存在 input_ids 和 inputs_embeds 时，inputs_embeds 作为 thinking 残差
    if input_ids is not None and inputs_embeds is not None:
        thinking_embeds = inputs_embeds
        # ...

    # Embed positions
    if input_ids is not None:
        inputs_embeds = self.embed_tokens(input_ids)

    # 训练时：按 thinking_mask 选择性地在 thinking token 位置执行混合
    thinking_mask = kwargs.get('thinking_mask')
    if thinking_mask is not None:
        new_inputs_embeds = inputs_embeds.clone()
        new_inputs_embeds[thinking_mask] = self.thinking_residual(
            inputs_embeds[thinking_mask], thinking_embeds[thinking_mask],
        )[0].to(inputs_embeds.dtype)
        inputs_embeds = new_inputs_embeds
```

- **训练时**：`input_ids` 传入原始 token id，`inputs_embeds` 传入 `thinking_embeds`（采样阶段收集的 latent states）
- `thinking_mask` 是 bool 张量，标记哪些位置是 "thinking token"（`####` 之前的 token）
- 只在 `thinking_mask == True` 的位置执行 `thinking_residual()` 混合

#### 推理前向：`LlamaModel_fast_forward_inference`（llama.py L924-1028）

关键修改：

```940:949:unsloth/models/llama.py
    is_thinking = kwargs.get('is_thinking')
    last_thinking_states = kwargs.get('last_thinking_states')
    if is_thinking is not None and last_thinking_states is not None:
        thinking_embeds = last_thinking_states
        X_hat, a_t = self.model.thinking_residual(
            X, last_thinking_states.unsqueeze(1),
        )
        embeds_ratio = a_t.mean(-1).squeeze()
        embeds_ratio[~torch.tensor(is_thinking)] = 1.
        X[is_thinking] = X_hat[is_thinking].to(X.dtype)
```

- **推理时**：逐 token 生成，每步都把 `last_thinking_states`（上一步概率加权嵌入期望）混合到当前 token embedding
- 当 `is_thinking == False`（已输出 `####` 进入答案阶段），不再做混合（`embeds_ratio` 置 1）

返回值中将 thinking 信息打包到 `hidden_states` 字段回传给 generation 循环：

```1022:1027:unsloth/models/llama.py
    return BaseModelOutputWithPast(
        last_hidden_state = X,
        past_key_values = next_decoder_cache,
        hidden_states = [] if is_thinking is None else [thinking_embeds, is_thinking, embeds_ratio],
        attentions = [],
    )
```

#### `CausalLM_fast_forward`（llama.py L1031-1140+）

包装函数，分发到训练前向或推理前向：
- 有 `past_key_values` → 调用 `fast_forward_inference`（推理，逐 token）
- 无 `past_key_values` → 调用 `LlamaModel_fast_forward`（训练，全序列）

训练时的特殊路径（L1098-1107）：当环境变量 `UNSLOTH_RETURN_HIDDEN_STATES=1` 时，返回 hidden_states 而非 logits（用于 GRPO 的高效损失计算）。

---

## 3. 生成阶段的 Latent Reasoning（`transformers/generation/utils.py`）

### 3.1 `generate()` 新增参数

```1987:1989:transformers/generation/utils.py
        processing_class: Optional["PreTrainedTokenizerBase"] = None,
        return_thinking_embeds: bool = False,
        is_inference: bool = False,
```

这些参数传递给 `_sample()`：

```2329:2338:transformers/generation/utils.py
            result = self._sample(
                input_ids,
                # ...
                processing_class=processing_class,
                return_thinking_embeds=return_thinking_embeds,
                is_inference=is_inference,
                **model_kwargs,
            )
```

### 3.2 `_sample()` 中的 thinking 逻辑

**初始化**（L3287-3294）：

```3287:3294:transformers/generation/utils.py
        is_thinking, last_thinking_states = None, None
        thinking_embeds = [self.get_input_embeddings()(input_ids)] if return_thinking_embeds else []
        thinking_mask = [
            torch.zeros_like(input_ids, dtype=torch.bool, device=input_ids.device)
        ] if return_thinking_embeds else []
        embeds_ratio = [
            torch.ones_like(input_ids, dtype=torch.float32, device=input_ids.device)
        ] if return_thinking_embeds else []
```

- `thinking_embeds`：收集每步的 latent states（训练时作为 `inputs_embeds` 传入 forward）
- `thinking_mask`：标记每个位置是否是 thinking token
- `embeds_ratio`：记录 `a_t` 的值（用于后续 logging）

**每步 decode 注入 thinking 状态**（L3303-3305）：

```3303:3305:transformers/generation/utils.py
            model_inputs.update({"is_thinking": is_thinking} if is_thinking is not None else {})
            model_inputs.update({"last_thinking_states": last_thinking_states} if last_thinking_states is not None else {})
```

**token 采样**（L3352-3356）：

```3352:3356:transformers/generation/utils.py
            if is_inference:
                next_tokens = torch.argmax(probs, dim=-1)
            else:
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
```

- `is_inference=True`：argmax（贪婪解码），用于评估
- `is_inference=False`：multinomial 采样，用于训练时的 GRPO 采样

**计算 latent thinking states**（L3367-3381）：

```3367:3381:transformers/generation/utils.py
            strs = processing_class.batch_decode(input_ids[:, input_len:])
            is_thinking = [self.answer_start not in s for s in strs]
            last_thinking_states = torch.einsum(
                'bv,vd->bd', probs, self.get_input_embeddings().weight
            )
            last_thinking_states /= torch.sqrt((probs ** 2).sum(-1, keepdim=True)).to(last_thinking_states.dtype)

            if return_thinking_embeds and outputs.hidden_states is not None:
                thinking_embeds.append(outputs.hidden_states[0].unsqueeze(1))
                thinking_mask.append(
                    torch.tensor(outputs.hidden_states[1], device=input_ids.device).unsqueeze(1)
                )
                embeds_ratio.append(
                    torch.tensor(outputs.hidden_states[2], device=input_ids.device).unsqueeze(1)
                )
```

- `is_thinking`：解码到目前为止的文本中是否已出现 `####`。出现了就标记为 `False`（进入答案阶段）
- `last_thinking_states = Σ(p_i * embed_i) / ||p||`：当前步概率分布对词嵌入的加权平均（归一化）→ 这就是**latent reasoning 向量**，下一步会被混合到 token embedding 中
- `outputs.hidden_states[0/1/2]`：从推理 forward 返回的 `[thinking_embeds, is_thinking, embeds_ratio]`

**返回值**（L3417-3425）：

```3417:3425:transformers/generation/utils.py
            if return_thinking_embeds:
                thinking_embeds.append(self.get_input_embeddings()(input_ids[:, -1:]))
                thinking_mask.append(...)
                embeds_ratio.append(...)
                return input_ids, torch.cat(thinking_embeds, dim=1), torch.cat(thinking_mask, dim=1), torch.cat(embeds_ratio, dim=1)
```

返回 4 元组：`(token_ids, thinking_embeds, thinking_mask, embeds_ratio)`，这些在训练时被 GRPO trainer 使用。

---

## 4. 训练侧修改（GRPO Trainer）

### 4.1 采样阶段：收集 thinking 张量

文件：`trl/trainer/grpo_trainer.py`

在 `_prepare_inputs()` 中（L563-569）：

```563:569:trl/trainer/grpo_trainer.py
            with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                prompt_completion_ids, thinking_embeds, thinking_mask, embeds_ratio = unwrapped_model.generate(
                    prompt_ids, attention_mask=prompt_mask, 
                    generation_config=self.generation_config,
                    processing_class=self.processing_class,
                    return_thinking_embeds=True,
                )
```

返回字典中打包 thinking 信息（L686-696）：

```686:696:trl/trainer/grpo_trainer.py
        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "thinking_embeds": thinking_embeds,
            "thinking_mask": thinking_mask,
            "embeds_ratio": embeds_ratio,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
        }
```

### 4.2 损失计算：运行时重写的 `compute_loss()`

文件：`unsloth/models/rl_replacements.py`

**重写的 `compute_loss()`**（L446-507）：

```446:483:unsloth/models/rl_replacements.py
    def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
        # ...
        thinking_embeds, thinking_mask = inputs["thinking_embeds"], inputs["thinking_mask"]
        # ...
        per_token_logps = self._get_per_token_logps(model, input_ids, thinking_embeds, attention_mask, logits_to_keep)

        if per_token_logps is not None:
            loss, completion_length, mean_kl = grpo_compute_loss_slow(...)
        else:
            # Unsloth 高效路径
            loss, completion_length, mean_kl = grpo_accumulated_loss(
                self, _input_ids, _thinking_embeds, thinking_mask, logits_to_keep, completion_mask, advantages,
                n_chunks = self.args.unsloth_num_chunks,
            )
```

**`grpo_accumulated_loss()`**（L380-430）—— 高效路径的核心：

```398:418:unsloth/models/rl_replacements.py
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    # ...
    with torch.amp.autocast(device_type = "cuda", dtype = mixed_dtype):
        # 旧策略（参考模型）：禁用 adapter，不传 thinking_embeds
        with torch.inference_mode(), trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper = False).disable_adapter():
            old_hidden_states = trainer.model(input_ids = input_ids, logits_to_keep = logits_to_keep + 1).logits

        # 新策略：传入 thinking_embeds 和 thinking_mask，执行混合
        if thinking_embeds is not None: thinking_embeds = thinking_embeds.clone()
        if thinking_mask is not None: thinking_mask = thinking_mask.clone()
        new_hidden_states = trainer.model(input_ids = input_ids, inputs_embeds = thinking_embeds, thinking_mask = thinking_mask, logits_to_keep = logits_to_keep + 1).logits
        
        # 用自定义 autograd Function 计算 GRPO 损失
        loss, completion_length, mean_kl = UnslothEfficientGRPO.apply(
            new_hidden_states, old_hidden_states, lm_head,
            completion_input_ids, completion_mask, advantages, trainer.beta,
            trainer.accelerator.scaler,
            n_chunks, 
        )
```

关键区别：
- **旧策略**（参考模型）：`disable_adapter()` 后的纯基座模型 forward，**不注入** thinking_embeds
- **新策略**（当前模型）：LoRA adapter 生效 + 传入 `thinking_embeds` 和 `thinking_mask`，触发 `LlamaModel_fast_forward` 中的 thinking_residual 混合

这样新策略的 hidden states 包含了 latent reasoning 混合后的信息，旧策略则没有。GRPO 的 advantage-weighted loss 就会鼓励模型学习有效的 latent reasoning。

**附加指标记录**（L491-506）：

```491:506:unsloth/models/rl_replacements.py
        embeds_ratio = inputs["embeds_ratio"]
        embeds_ratio_mask = embeds_ratio < 1.
        mean_embeds_ratio = embeds_ratio[embeds_ratio_mask].mean()
        mean_hidden_ratio = torch.sqrt(1 - embeds_ratio[embeds_ratio_mask] ** 2).mean()
        # ...
        self._metrics[mode]["embeds_ratio"].append(mean_embeds_ratio.item())
        self._metrics[mode]["hidden_ratio"].append(mean_hidden_ratio.item())
```

- `embeds_ratio`：a_t 的均值（当前 token embedding 的权重）
- `hidden_ratio`：√(1 - a_t²)（latent residual 的权重）

### 4.3 GRPO 损失函数

```237:277:unsloth/models/rl_replacements.py
def grpo_compute_loss(old_logits, new_logits, input_ids, mask, beta, advantages):
    # ...
    # Reverse KL: kl_i = exp(old - new) - (old - new) - 1
    kl_i = torch.exp(old - new) - (old - new) - 1.0
    # Policy gradient loss: exp(new - new.detach()) * advantages
    loss_i = torch.exp(new - new.detach()) * advantages.unsqueeze(1)
    loss_i = -(loss_i - beta * kl_i)
    # Per-response mean
    loss = ((loss_i * mask).sum(1) / mask.sum(1)).mean()
    return loss, completion_length, mean_kl
```

---

## 5. 推理评估（`eval_gsm8k.py`）

```88:97:eval_gsm8k.py
        outputs = model.generate(
            prompt_ids, attention_mask=prompt_mask, 
            generation_config=GenerationConfig(
                do_sample=True,
                temperature=temperature,
                max_new_tokens=512,
            ),
            processing_class=tokenizer,
            is_inference=is_inference,
        )
```

评估时 `is_inference=True` → argmax 解码，不返回 thinking_embeds，但模型内部仍然执行 latent reasoning 混合（通过推理 forward 中的 `is_thinking` / `last_thinking_states`）。

---

## 6. 完整数据流

```
hrpo_gsm8k.py
  │
  ├─ PatchFastRL("GRPO") ──→ monkey-patch TRL 的 GRPOTrainer
  │                            ├─ _prepare_inputs → 添加 autocast
  │                            ├─ _get_per_token_logps → Unsloth 高效路径
  │                            └─ compute_loss → 融入 thinking_embeds 的自定义损失
  │
  ├─ FastLanguageModel.from_pretrained("Qwen2.5-...")
  │    └─ FastQwen2Model.pre_patch()
  │        └─ 将 Qwen2Model.forward / Qwen2ForCausalLM.forward 替换为
  │           llama.py 中的 LlamaModel_fast_forward / CausalLM_fast_forward
  │
  ├─ FastLanguageModel.get_peft_model(modules_to_save=[gate_r, gate_i, Lambda])
  │    └─ llama.py L2457-2478: 确保 thinking_residual 模块可训练
  │
  └─ GRPOTrainer.train()
       │
       ├─ _prepare_inputs():
       │    ├─ model.generate(return_thinking_embeds=True) ──→ generation/utils.py _sample()
       │    │    ├─ 每步 decode:
       │    │    │   ├─ model_inputs 注入 is_thinking + last_thinking_states
       │    │    │   ├─ 推理 forward (LlamaModel_fast_forward_inference):
       │    │    │   │   └─ thinking_residual(X, last_thinking_states) 混合
       │    │    │   ├─ token 采样 (multinomial)
       │    │    │   ├─ 判断 is_thinking: "####" 是否已出现
       │    │    │   └─ 计算 last_thinking_states: Σ(p_i * embed_i) / ||p||
       │    │    └─ 返回 (input_ids, thinking_embeds, thinking_mask, embeds_ratio)
       │    ├─ 计算 ref_per_token_logps（参考模型, 不含 thinking 混合）
       │    ├─ 计算 rewards → advantages
       │    └─ 返回包含 thinking 张量的字典
       │
       └─ compute_loss() [重写版]:
            ├─ 旧策略: disable_adapter forward（不含 thinking 混合）→ old_hidden_states
            ├─ 新策略: forward(input_ids, inputs_embeds=thinking_embeds, thinking_mask) → new_hidden_states
            │   └─ LlamaModel_fast_forward L663-669: 在 thinking_mask 位置执行 thinking_residual()
            ├─ UnslothEfficientGRPO: chunk 级 GRPO loss（reverse KL + advantage）
            └─ 记录 embeds_ratio / hidden_ratio 指标
```

---

## 7. 一句话总结

HRPO 在标准 GRPO 基础上，为 `Qwen2Model`（Qwen2.5 实际使用的模型类）添加了 3 个可学习门控模块（`gate_r`, `gate_i`, `Lambda`），在每个 token 位置将"上一步概率分布加权的隐状态期望"混合到当前 token embedding 中（仅 thinking 阶段），从而实现 **token 级 + latent 级的混合推理**，并将这条混合链路完整接入了 `generate → _prepare_inputs → compute_loss` 的 GRPO 训练闭环。

---

## 8. 常见问题解答（Q&A）

### Q1: HRPO 有没有实现多跳推理（reason → 检索 → reason 循环）？

**结论：没有实现。HRPO 代码中不存在任何多跳检索（multi-hop retrieval）逻辑。**

详细分析：

1. **生成阶段（`transformers/generation/utils.py` → `_sample()`）**：整个生成循环是一个标准的自回归 token-by-token 采样过程。每一步只做：forward → 采样 token → 计算 `last_thinking_states`（概率加权词嵌入期望）→ 混合到下一步的 token embedding。循环中 **没有** 任何"检测到模型输出了检索请求 → 暂停生成 → 调用外部检索器 → 将检索结果注回 context → 继续生成"的逻辑。

2. **RAG 任务（`hrpo_rag.py` + `utils.py:process_rag()`）**：这个任务看似涉及"检索增强"，但实际上检索结果是 **预先离线准备好的、静态拼接在 prompt 里的**。具体流程：
   - 数据集 `RAG_Train_Merged` 中每条样本已包含 `question`、`contexts`（预检索的文档列表）和 `golden_answers`
   - `process_rag()` 把 top-k 个 context 文本直接拼到 prompt 中：`"Context (which may or may not be relevant):\n{contexts}\n\nQuestion: {question}"`
   - 模型只需基于这个拼接好的 prompt 生成一个回答，**训练/推理时不会调用任何检索器**

3. **`transformers/models/rag/` 目录**：这是 HuggingFace transformers 官方自带的 RAG 模型实现（`RagModel`, `RagRetriever` 等），HRPO 项目完全没有使用这些类。它们只是因为 HRPO 使用了完整的本地 transformers 目录而存在。

4. **"thinking" 只是 latent 空间的隐式推理**：HRPO 的 `is_thinking` 标志仅控制"是否还在 `####` 之前"——即是否继续做 `thinking_residual` 门控混合。一旦输出 `####`，混合停止，进入答案阶段。这个过程是连续的单次生成，**不存在中断生成去做检索的机制**。

> **如果需要多跳推理**（reason → search → reason），需要自行实现 agent 循环或 ReAct 式框架，这不在当前 HRPO 代码范围内。

---

### Q2: HRPO 的推理是怎么推理的？是不是每个 prompt 直接生成一个 response 就算了？

**训练时**：每个 prompt 生成 **`num_generations`（即 `--group_size`）个** response，然后做组内奖励归一化。**推理/评估时**：每个 prompt 只生成 **1 个** response。

#### 训练阶段的推理流程（GRPO 采样）

```
一个 prompt → 复制 group_size 份 → 每份独立采样生成一个 completion → 得到 group_size 个 response
→ 计算每个 response 的 reward → 组内归一化得到 advantages → 计算 GRPO loss
```

具体代码路径：

1. **数据采样器（`RepeatRandomSampler`）**：`grpo_trainer.py` L468 使用 `RepeatRandomSampler` 将每个 prompt 重复 `num_generations` 次，确保同一个 prompt 在一个 batch 中出现 G 次。

2. **生成（`_prepare_inputs()` → `model.generate()`）**：`grpo_trainer.py` L563-569，对整个 batch（包含重复的 prompt）调用一次 `generate()`。由于采样温度 > 0，multinomial 采样会为相同 prompt 产生不同的 completion。同时收集 `thinking_embeds`、`thinking_mask`、`embeds_ratio`。

3. **Reward 计算**：`grpo_trainer.py` L609-630，对每个 completion 调用 reward 函数（精确匹配 + 格式检查），返回 0/1 奖励。

4. **组内归一化**：`grpo_trainer.py` L640-646：
   ```python
   mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
   std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
   advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
   ```
   同一 prompt 的 G 个 response 构成一组，组内 z-score 归一化得到 advantages。

5. **Loss 计算（`compute_loss()`）**：用 advantages 加权的策略梯度损失 + KL 散度惩罚。新策略（LoRA + thinking_residual 混合）与旧策略（纯基座模型）对比。

#### 评估阶段的推理流程

评估时（`eval_gsm8k.py`）每个 prompt 只生成 1 个 response：

```python
# eval_gsm8k.py L88-97
outputs = model.generate(
    prompt_ids, attention_mask=prompt_mask, 
    generation_config=GenerationConfig(
        do_sample=True,
        temperature=temperature,
        max_new_tokens=512,
    ),
    processing_class=tokenizer,
    is_inference=is_inference,  # True → argmax 贪婪解码
)
```

- `is_inference=True` 时使用 argmax 解码（不是 multinomial 采样）
- 不传 `return_thinking_embeds=True`，所以不收集 thinking 张量（但模型内部仍执行 latent reasoning 混合）
- 解码后提取 `####` 后面的答案与 ground truth 比对

#### 生成过程中每一步的 latent reasoning

无论训练还是评估，生成过程中每一步都执行：

1. 当前 token embedding 通过 `thinking_residual()` 与上一步的 `last_thinking_states` 混合
2. 混合后的 embedding 送入 transformer 层得到 logits
3. 根据 logits 的概率分布计算下一步的 `last_thinking_states = Σ(p_i * embed_i) / ||p||`
4. 检查已生成文本中是否出现 `####`，若出现则停止混合（`is_thinking = False`）

**核心点**：所有推理都是"一次性生成"——模型从 prompt 开始，连续自回归生成直到 EOS 或达到 `max_completion_length`，中间不会暂停、不会交互、不会检索。HRPO 的创新在于生成过程中在 **embedding 层面** 做了隐式的 latent reasoning 混合，而不是在 **token 层面** 做多轮交互。

---

### Q3: 怎么配置显存利用率和显卡数量？

#### 3.1 显卡数量配置

HRPO 项目**当前设计为单 GPU 训练**。通过 `CUDA_VISIBLE_DEVICES` 环境变量指定使用哪张卡：

```bash
# 使用 GPU 0（默认）
CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py ...

# 使用 GPU 1
CUDA_VISIBLE_DEVICES=1 python hrpo_gsm8k.py ...
```

在 `train_local.sh` 中通过 `CUDA_DEVICES` 变量控制：

```bash
CUDA_DEVICES="${CUDA_DEVICES:-0}"     # 默认使用 GPU 0
# ...
CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" python hrpo_gsm8k.py ...
```

**多卡训练**：代码中 `use_vllm = False`，且 Unsloth 框架本身对多卡分布式支持有限。如果确实需要多卡，理论上可以通过 HuggingFace Accelerate 的 `accelerate launch` 启动，但需要注意：

- `GRPOConfig` 继承自 `TrainingArguments`，支持 `deepspeed` 和 `fsdp` 参数
- 但 HRPO 的 Unsloth monkey-patch 逻辑（运行时替换 forward、compute_loss 等）在多卡场景下未经验证，可能存在兼容性问题
- `num_generations`（`--group_size`）必须能被 `全局 batch size = num_processes × per_device_train_batch_size` 整除

如果要尝试多卡（**风险自负**）：

```bash
# 2 卡 DDP（未经 HRPO 官方验证）
accelerate launch --num_processes 2 --multi_gpu hrpo_gsm8k.py \
    --model_name /path/to/model \
    --per_device_train_batch_size 4 \
    --group_size 4
```

#### 3.2 显存利用率调优

HRPO 没有一个直接的"显存利用率百分比"参数（`vllm_gpu_memory_utilization` 仅在 `use_vllm=True` 时生效，而 HRPO 使用 `use_vllm=False`）。显存使用主要由以下参数控制：

| 参数 | 影响 | 降低显存的方向 |
|------|------|--------------|
| `--group_size` | 每个 prompt 采样的候选数，**对显存影响最大** | 从 8 降到 4 或 2 |
| `--per_device_train_batch_size` | 每 GPU 的 batch 大小 | 从 8 降到 4、2、1 |
| `--gradient_accumulation_steps` | 梯度累积步数 | 增大可补偿 batch 缩小（不影响显存） |
| `--max_completion_length` | 最大生成长度 | 从 1024 降到 512 |
| `--max_prompt_length` | 最大 prompt 长度 | 从 1024 降到 512 |
| `--lora_rank` | LoRA 秩 | 从 32 降到 16 |
| `load_in_4bit` / `load_in_8bit` | 量化加载基座模型 | 代码中默认 `False`，可改为 `True` 节省显存 |
| `use_gradient_checkpointing` | 梯度检查点 | 已设为 `"unsloth"`（开启），节省显存 |

**显存不足 (OOM) 时的优先调整顺序**：

```
1. 降低 --group_size（4 → 2）
2. 降低 --per_device_train_batch_size（8 → 4 → 2 → 1）
3. 增大 --gradient_accumulation_steps（补偿有效 batch size）
4. 降低 --max_completion_length（1024 → 512）
5. 降低 --lora_rank（32 → 16）
6. 开启 4bit 量化：修改代码中 load_in_4bit = True
```

**不同模型 + 显卡的推荐配置**：

| 模型 | 显存 | 推荐配置 |
|------|------|---------|
| Qwen2.5-1.5B | 24 GB (3090/4090) | `--group_size 4 --per_device_train_batch_size 4 --gradient_accumulation_steps 8` |
| Qwen2.5-1.5B | 40 GB (A100-40G) | `--group_size 4 --per_device_train_batch_size 8 --gradient_accumulation_steps 4` |
| Qwen2.5-1.5B | 80 GB (A100-80G/A800) | `--group_size 8 --per_device_train_batch_size 16 --gradient_accumulation_steps 2` |
| Qwen2.5-3B | 40 GB (A100-40G) | `--group_size 4 --per_device_train_batch_size 4 --gradient_accumulation_steps 8` |
| Qwen2.5-3B | 80 GB (A100-80G/A800) | `--group_size 4 --per_device_train_batch_size 8 --gradient_accumulation_steps 4` |

> **注意**：`有效 batch size = per_device_train_batch_size × gradient_accumulation_steps × num_processes`。调小 batch 时同步增大累积步数，保持有效 batch size 不变，训练效果才不会受影响。

---

### Q4: 有 validation 吗？多少步 validate 一次？多少步保存一次 checkpoint？

#### 结论：**没有 validation。只有定期保存 checkpoint。**

#### 4.1 没有 Validation

从 `hrpo_gsm8k.py` 的 `GRPOConfig` 和 `GRPOTrainer` 构造可以看到：

- **没有设置** `eval_strategy`、`eval_steps`、`evaluation_strategy` 中的任何一个参数
- **没有传入** `eval_dataset` — `GRPOTrainer` 只接收了 `train_dataset`：
  ```python
  # hrpo_gsm8k.py L175-183
  trainer = GRPOTrainer(
      model = model,
      processing_class = tokenizer,
      reward_funcs = [get_reward_func(process_gsm8k_answer)],
      args = training_args,
      train_dataset = dataset,   # ← 只有 train_dataset
      # 没有 eval_dataset
  )
  ```
- `TrainingArguments` 默认 `eval_strategy="no"`，所以**训练过程中不会执行任何 validation**

`train.log` 也印证了这一点：日志中没有出现任何 "Eval"、"evaluation"、"Running Eval"、"eval_loss" 等字样，只有每一步的训练 loss 和 metrics。

#### 4.2 Checkpoint 保存配置

```python
# hrpo_gsm8k.py L167-168
save_steps = 250,
save_total_limit = 3,
```

| 配置项 | 值 | 含义 |
|--------|-----|------|
| `save_steps` | **250** | 每 250 步保存一次 checkpoint |
| `save_total_limit` | **3** | 最多保留 3 个 checkpoint（旧的自动删除） |
| `save_strategy` | `"steps"`（默认） | 按步数保存（因为设置了 `save_steps`） |

#### 4.3 当前运行的实际数据（来自 `train.log`）

| 项目 | 值 |
|------|-----|
| 数据集 | GSM8K train（7,473 条） |
| 总步数 | **934 步**（7473 样本 ÷ 有效 batch 32 × 4 gradient_accum ÷ group_size 重复 ≈ 934） |
| 每步 log | **每 1 步**（`logging_steps=1`） |
| Checkpoint 保存 | 第 **250、500、750** 步各保存一次（总步数 934，最后训练结束还会保存一次） |
| Validation | **无** |
| 当前进度 | 日志中已记录 37 步的 metrics，训练仍在进行中 |
| 每步耗时 | 约 45-70 秒/步（A800 80GB，Qwen2.5-1.5B） |
| 预计总时长 | 约 934 × 55s ≈ **14 小时** |

#### 4.4 如果想加上 Validation

如果需要在训练中加入 validation，需要修改 `hrpo_gsm8k.py`：

```python
# 1. 准备验证集
train_dataset = preprocess_gsm8k('train', chunk_size=500, dataset_root=args.dataset_root)
eval_dataset = preprocess_gsm8k('test', chunk_size=500, dataset_root=args.dataset_root)

# 2. 在 GRPOConfig 中添加 eval 配置
training_args = GRPOConfig(
    # ... 现有配置 ...
    eval_strategy = "steps",       # 按步数评估
    eval_steps = 250,              # 每 250 步评估一次（和 save_steps 对齐）
    per_device_eval_batch_size = 8,
)

# 3. 传入 eval_dataset
trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [get_reward_func(process_gsm8k_answer)],
    args = training_args,
    train_dataset = train_dataset,
    eval_dataset = eval_dataset,   # ← 新增
)
```

> ⚠️ **注意**：GRPOTrainer 的 eval 会对验证集也做 generate + reward 计算，**非常耗时**。加上 validation 会显著增加总训练时间。如果只是想看模型效果，建议训练完成后用 `eval_gsm8k.py` 单独评估。
