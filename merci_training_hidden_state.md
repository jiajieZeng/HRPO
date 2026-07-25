# MERCI README 训练入口、训练/推理引擎与 CFN hidden state 说明

## 1. 以 README 为起点，训练是怎么启动的

README 的 Quick Start 直接给了 4 个训练入口：

- 数学推理 GRPO: `bash ./examples/MERCI/train_qwen2.5_math_grpo_cfn.sh`
- 数学推理 DAPO: `bash ./recipe/dapo/example/run_qwen2.5_math_dapo_cfn.sh`
- SQL 生成 GRPO: `bash ./examples/MERCI/train_llama3_sql_grpo_cfn.sh`
- SQL 生成 DAPO: `bash ./examples/MERCI/train_llama3_sql_dapo_cfn.sh`

代码位置：

- `README.md:43-56`

代码段：

```md
## 📖 Quick Start

# Training for Mathematical Reasoning
# GRPO
bash ./examples/MERCI/train_qwen2.5_math_grpo_cfn.sh
# DAPO
bash ./recipe/dapo/example/run_qwen2.5_math_dapo_cfn.sh

# Training for SQL Generation
# GRPO
bash ./examples/MERCI/train_llama3_sql_grpo_cfn.sh
# DAPO
bash ./examples/MERCI/train_llama3_sql_dapo_cfn.sh
```

沿着这 4 个脚本继续往下追，真正的 Python 训练入口是：

- GRPO 路径进入 `verl.trainer.main_ppo`
- DAPO 路径进入 `recipe.dapo.main_dapo`

对应代码：

- `examples/MERCI/train_qwen2.5_math_grpo_cfn.sh:35-96`
- `recipe/dapo/example/run_qwen2.5_math_dapo_cfn.sh:75-153`
- `examples/MERCI/train_llama3_sql_grpo_cfn.sh:137-194`
- `examples/MERCI/train_llama3_sql_dapo_cfn.sh:141-225`

关键代码段：

```bash
# examples/MERCI/train_qwen2.5_math_grpo_cfn.sh
python3 -m verl.trainer.main_ppo \
    ...
```

```bash
# recipe/dapo/example/run_qwen2.5_math_dapo_cfn.sh
python3 -m recipe.dapo.main_dapo \
    ...
```

```bash
# examples/MERCI/train_llama3_sql_grpo_cfn.sh
python -m verl.trainer.main_ppo \
    ...
```

```bash
# examples/MERCI/train_llama3_sql_dapo_cfn.sh
python3 -m recipe.dapo.main_dapo \
    ...
```

## 2. 这个项目训练的引擎和推理的引擎分别是什么

### 2.1 结论

- 调度/分布式训练框架：`verl + Ray`
- 默认训练后端：`FSDP`
- README 这 4 条 MERCI 训练脚本使用的 rollout/推理引擎：`vLLM`
- 代码里也支持 `SGLang`，但 README 这几条 MERCI 脚本没有走 `sglang`

### 2.2 为什么可以这样判断

#### A. 调度层是 `Ray`

怎么做的：

- `main_ppo` 和 `main_dapo` 都会 `ray.init(...)`
- 然后创建远程 `TaskRunner`，再在 `TaskRunner` 里组装 Actor/Critic/Exploration worker

代码段行号：

- `verl/trainer/main_ppo.py:55-76`
- `recipe/dapo/main_dapo.py:38-56`

代码段 block：

```python
# verl/trainer/main_ppo.py
if not ray.is_initialized():
    ray.init(
        runtime_env=PPO_RAY_RUNTIME_ENV,
        num_cpus=config.ray_init.num_cpus,
    )

runner = TaskRunner.remote()
ray.get(runner.run.remote(config))
```

```python
# recipe/dapo/main_dapo.py
if not ray.is_initialized():
    ray.init(
        runtime_env={
            "env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_LOGGING_LEVEL": "WARN"}
        },
        num_cpus=config.ray_init.num_cpus,
    )

runner = TaskRunner.remote()
ray.get(runner.run.remote(config))
```

#### B. 默认训练后端是 `FSDP`

怎么做的：

- `ppo_trainer.yaml` 默认把 actor 配成 `dp_actor`，critic 配成 `dp_critic`
- `dp_actor.yaml` 和 `dp_critic.yaml` 里都写了 `strategy: fsdp`
- `main_ppo.py` / `main_dapo.py` 根据 `actor.strategy` 选择 `verl.workers.fsdp_workers`

代码段行号：

- `verl/trainer/config/ppo_trainer.yaml:8-34`
- `verl/trainer/config/actor/dp_actor.yaml:16-18`
- `verl/trainer/config/critic/dp_critic.yaml:16-17`
- `verl/trainer/main_ppo.py:128-153`
- `recipe/dapo/main_dapo.py:83-99`

代码段 block：

```yaml
# verl/trainer/config/ppo_trainer.yaml
defaults:
  - actor@actor_rollout_ref.actor: dp_actor
  - ref@actor_rollout_ref.ref: dp_ref
  - rollout@actor_rollout_ref.rollout: rollout
  - critic@critic: dp_critic
  - reward_model@reward_model: dp_reward_model
  - exploration_model@exploration_model: dp_exploration_model
```

```yaml
# verl/trainer/config/actor/dp_actor.yaml
strategy: fsdp
```

```yaml
# verl/trainer/config/critic/dp_critic.yaml
strategy: fsdp
```

```python
# verl/trainer/main_ppo.py
if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
    from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, ExplorationWorker
```

#### C. README 训练脚本实际用的推理/rollout 引擎是 `vLLM`

怎么做的：

- 默认 rollout 配置就是 `name: vllm`
- README 里的 MERCI 脚本也都显式设置了 `actor_rollout_ref.rollout.name=vllm`
- FSDP worker 在 `_build_rollout` 里根据 `rollout.name` 分发到 `hf` / `vllm` / `sglang`

代码段行号：

- `verl/trainer/config/rollout/rollout.yaml:1-5`
- `examples/MERCI/train_qwen2.5_math_grpo_cfn.sh:59-66`
- `recipe/dapo/example/run_qwen2.5_math_dapo_cfn.sh:112-126`
- `examples/MERCI/train_llama3_sql_grpo_cfn.sh:158-164`
- `examples/MERCI/train_llama3_sql_dapo_cfn.sh:180-186`
- `verl/workers/fsdp_workers.py:471-558`

代码段 block：

```yaml
# verl/trainer/config/rollout/rollout.yaml
name: vllm
mode: sync
```

```bash
# examples/MERCI/train_qwen2.5_math_grpo_cfn.sh
actor_rollout_ref.rollout.name=vllm \
```

```python
# verl/workers/fsdp_workers.py
rollout_name = self.config.rollout.name
if rollout_name == "hf":
    ...
elif rollout_name == "vllm":
    from verl.workers.rollout.vllm_rollout import vLLMRollout
    ...
elif rollout_name == "sglang":
    from verl.workers.rollout.sglang_rollout import SGLangRollout
    ...
```

## 3. hidden state 是怎么拿到的、怎么保存的

先给结论：

- 当前代码里，hidden state 是在线前向时从一份 `AutoModelForCausalLM` 的最后一层拿出来的
- 它不是先单独落盘再喂给另一个模型
- 它拿到后会立刻送进一个 `trainable_head` 做投影，变成 CFN 输出，再被换算成 token-level intrinsic uncertainty
- 真正持久化到磁盘的是 `ExplorationModel/CFN` 的参数 checkpoint：`model.pt`
- 当前仓库里没有看到“把每个样本的 raw hidden state 单独保存成文件”的实现

### 3.1 先构建一份 CFN 用的 base model

怎么做的：

- `ExplorationWorker._build_model()` 里重新加载一份 `AutoModelForCausalLM`
- 然后把它包进 `CFNModel(base_model=base_model, output_dim=self.coin_flip_dim)`

代码段行号：

- `verl/workers/fsdp_workers.py:1693-1710`

代码段 block：

```python
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

local_path = copy_to_local(self.cfn_config.path)
...
base_model = AutoModelForCausalLM.from_pretrained(local_path)

exploration_model = CFNModel(
    base_model=base_model,
    output_dim=self.coin_flip_dim,
)
```

### 3.2 hidden state 是怎么拿到的

怎么做的：

- 在 `CFNModel.forward()` 里调用 `self.base_model(..., output_hidden_states=True)`
- 然后直接取 `outputs.hidden_states[-1]`
- 也就是最后一层 hidden state
- 这一步包在 `torch.no_grad()` 里，所以 CFN 训练不会回传梯度到这份 base model

hidden state 张量格式：

- `last_hidden_state.shape = (batch_size, sequence_length, hidden_size)`

代码段行号：

- `verl/models/cfn_model.py:22-45`

代码段 block：

```python
def forward(self, input_ids, attention_mask=None):
    with torch.no_grad():
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # last_hidden_state: (batch_size, sequence_length, hidden_size)
        last_hidden_state = outputs.hidden_states[-1]

    projected_output = self.trainable_head(last_hidden_state)
    return torch.clamp(projected_output, min=-5.0, max=5.0)
```

### 3.3 hidden state 拿到以后怎么用

怎么做的：

- 最后一层 hidden state 进入 `trainable_head` 线性层
- 输出维度是 `coin_flip_dim`
- 然后做 L2 范数平方，得到每个 token 的 bonus
- 最后只截取 response 部分，形成 `intrinsic_uncertainty`

中间张量格式：

- `projected_output / cfn_outputs.shape = (batch_size, sequence_length, coin_flip_dim)`
- `token_level_bonus.shape = (batch_size, response_len)`

代码段行号：

- `verl/models/cfn_model.py:18-20`
- `verl/workers/fsdp_workers.py:1774-1792`

代码段 block：

```python
# verl/models/cfn_model.py
hidden_size = 3584 # qwen2.5-7b
self.trainable_head = nn.Linear(hidden_size, output_dim)
```

```python
# verl/workers/fsdp_workers.py
cfn_outputs_list = []
with torch.autocast(device_type=device_name, dtype=torch.bfloat16):
    for micro_batch in micro_batches:
        cfn_outputs_mb = self.exploration_model(
            input_ids=micro_batch["input_ids"],
            attention_mask=micro_batch["attention_mask"]
        )
        cfn_outputs_list.append(cfn_outputs_mb)
    cfn_outputs = torch.cat(cfn_outputs_list, dim=0)

    squared_magnitude = torch.norm(cfn_outputs, p=2, dim=2)**2
    bonuses = (1.0 / self.coin_flip_dim) * squared_magnitude
    token_level_bonus = bonuses[:, -response_len:] * response_mask
    avg_loss = self._train_step_cfn(cfn_outputs)

output = DataProto.from_dict(
    tensors={"intrinsic_uncertainty": token_level_bonus.detach()},
    meta_info={"metrics": {"exploration/cfn_loss": avg_loss}}
).to("cpu")
```

### 3.4 训练时它是怎么“保存”的

这里要区分“内存里传递”和“磁盘上落盘”。

#### A. 内存里

怎么做的：

- `token_level_bonus` 被放进 `DataProto`
- key 叫 `intrinsic_uncertainty`
- trainer 再用它合成 `intrinsic_rewards`

这一步不是文件保存，而是训练流程中的 tensor 传递。

代码段行号：

- `verl/workers/fsdp_workers.py:1789-1793`
- `verl/trainer/ppo/ray_trainer.py:1584-1600`
- `recipe/dapo/dapo_ray_trainer.py:214-232`

代码段 block：

```python
# verl/workers/fsdp_workers.py
output = DataProto.from_dict(
    tensors={"intrinsic_uncertainty": token_level_bonus.detach()},
    meta_info={"metrics": {"exploration/cfn_loss": avg_loss}}
).to("cpu")
```

```python
# verl/trainer/ppo/ray_trainer.py
exploration_output = self.exploration_wg.compute_bonus_and_update(batch)
...
batch.batch["intrinsic_rewards"] = torch.sqrt(
    (exploration_output.batch["intrinsic_uncertainty"] * (batch.batch["valid_mask"] & batch.batch["intrinsic_mask"]).float()).sum(-1)
    / batch.batch["response_mask"].sum(-1)
) * format_mask_.float()
```

#### B. 磁盘上

怎么做的：

- trainer 保存 checkpoint 时，会单独给 exploration model 建目录
- `ExplorationWorker.save_checkpoint()` 取完整 `state_dict`
- 然后用 `torch.save(...)` 保存成 `model.pt`

磁盘格式：

- 路径格式：`{trainer.default_local_dir}/global_step_{step}/exploration/model.pt`
- 文件格式：PyTorch `state_dict` 序列化文件

关键点：

- 保存的是 exploration model / CFN 的参数
- 不是每条样本的 raw hidden state

代码段行号：

- `verl/trainer/ppo/ray_trainer.py:1055-1099`
- `verl/workers/fsdp_workers.py:1810-1819`
- `verl/trainer/ppo/ray_trainer.py:1150-1166`
- `verl/workers/fsdp_workers.py:1824-1835`

代码段 block：

```python
# verl/trainer/ppo/ray_trainer.py
local_global_step_folder = os.path.join(
    self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
)

if self.use_exploration_model:
    exploration_local_path = os.path.join(local_global_step_folder, "exploration")
    self.exploration_wg.save_checkpoint(exploration_local_path)
```

```python
# verl/workers/fsdp_workers.py
with FSDP.state_dict_type(self.exploration_model, StateDictType.FULL_STATE_DICT):
    model_state_dict = self.exploration_model.state_dict()

if torch.distributed.get_rank() == 0:
    os.makedirs(local_path, exist_ok=True)
    torch.save(model_state_dict, os.path.join(local_path, "model.pt"))
```

```python
# verl/workers/fsdp_workers.py
model_path = os.path.join(local_path, "model.pt")
model_state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
with FSDP.state_dict_type(self.exploration_model, StateDictType.FULL_STATE_DICT):
    self.exploration_model.load_state_dict(model_state_dict)
```

### 3.5 直接回答“hidden state 怎么保存的”

直接答案：

1. `raw hidden state` 本身没有被单独保存成 `.pt/.npy/.pkl` 文件。
2. 训练时它只在 `CFNModel.forward()` 的前向里短暂存在，随后马上被投影成 `cfn_outputs`。
3. 真正跨进程传的是 `intrinsic_uncertainty`，格式是 `DataProto(tensors={"intrinsic_uncertainty": ...})`。
4. 真正落盘的是 exploration model 的参数 checkpoint，文件名是 `model.pt`，格式是 PyTorch `state_dict`。

## 4. 两个实现注意点

### 4.1 `CFNModel` 的 `hidden_size` 是写死的

当前 `CFNModel` 里 `hidden_size` 是硬编码的：

- `verl/models/cfn_model.py:17-20`

代码段：

```python
# hidden_size = 4096 # llama3-8b
hidden_size = 3584 # qwen2.5-7b
self.trainable_head = nn.Linear(hidden_size, output_dim)
```

这意味着当前实现明显是按 `Qwen2.5-7B` 的 hidden size 写的；如果严格跑 README 里的 Llama3 SQL 训练脚本，这一层是否与 Llama3 的 hidden size 对齐，需要额外确认。

### 4.2 README 里的 SQL 脚本参数层级，和 `ExplorationWorker` 读取字段的层级不完全一致

怎么做的：

- `ExplorationWorker` 当前直接读的是 `self.config.model.path`、`self.config.model.learning_rate`、`self.config.model.micro_batch_size_per_gpu`
- 但 README 对应的 SQL 脚本把这些值写在了 `exploration_model.model.cfn_config.*`

代码段行号：

- `verl/workers/fsdp_workers.py:1658-1659`
- `verl/workers/fsdp_workers.py:1696`
- `verl/workers/fsdp_workers.py:1712`
- `verl/workers/fsdp_workers.py:1772`
- `examples/MERCI/train_llama3_sql_grpo_cfn.sh:176-181`
- `examples/MERCI/train_llama3_sql_dapo_cfn.sh:196-201`

代码段 block：

```python
# verl/workers/fsdp_workers.py
self.cfn_config = self.config.model
self.coin_flip_dim = self.cfn_config.coin_flip_dim
...
local_path = copy_to_local(self.cfn_config.path)
...
learning_rate = self.cfn_config.learning_rate
...
micro_batches = data.batch.split(self.cfn_config.micro_batch_size_per_gpu)
```

```bash
# examples/MERCI/train_llama3_sql_grpo_cfn.sh
exploration_model.enable=True \
exploration_model.model.method=cfn \
exploration_model.model.cfn_config.learning_rate=1.0e-4 \
exploration_model.model.cfn_config.path=$MODEL_PATH \
exploration_model.model.cfn_config.micro_batch_size_per_gpu=4 \
exploration_model.model.pretrain_path=$CFN_MODEL_PATH \
```

这说明：

- 数学版 CFN 脚本的字段写法和当前 `ExplorationWorker` 更一致
- SQL 版 README 脚本是否能直接按当前 worker 配置结构跑通，需要你再核一下这一层配置
