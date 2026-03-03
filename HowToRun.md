# 1
```
# 创建 Python 3.12 的环境（匹配你之前的 PyTorch 需求）
conda create -n hrpo python=3.12 -y

# 激活环境
conda activate hrpo
```

# 2
```
pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

# 3
```

# 安装 FlashInfer (针对 torch 2.5 和 cu124)
pip install flashinfer-python==0.2.3+cu124torch2.5 -f https://flashinfer.ai/whl/cu124/torch2.5/flashinfer-python/

# 安装项目所需的其它基础库
pip install accelerate==1.5.2 \
    bitsandbytes==0.45.3 \
    datasets==3.4.1 \
    einops==0.8.1 \
    peft==0.15.0 \
    sentencepiece==0.2.0 \
    wandb==0.19.8 \
    propcache==0.3.0 \
    multiprocess==0.70.16 \
    vllm==0.7.3
```
# 4
```
# 进入你的项目根目录
cd /root/autodl-tmp/HRPO

# 将当前目录临时加入路径（每次新开终端都要执行，或者写入 ~/.bashrc）
export PYTHONPATH=$(pwd):$PYTHONPATH

# 验证路径：确保输出的是 /root/autodl-tmp/HRPO/transformers/xxx
python -c "import transformers; print(transformers.__file__)"
python -c "import transformers,trl,unsloth; print(transformers.__file__); print(trl.__file__); print(unsloth.__file__)"
# 在终端输入 python，然后粘贴以下代码：
from datasets import load_dataset
import os

save_path = "./data/gsm8k"
os.makedirs(save_path, exist_ok=True)
ds = load_dataset("gsm8k", "main")
ds['train'].to_json(os.path.join(save_path, "train.jsonl"))
ds['test'].to_json(os.path.join(save_path, "test.jsonl"))
exit()
```


# 5
```
CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py \
  --model_name Qwen/Qwen2.5-3B-Instruct \
  --residual_r_min 0.98 \
  --group_size 4 \
  --dataset_root ./data/gsm8k

CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --residual_r_min 0.98 \
  --group_size 4 \
  --dataset_root ./data/gsm8k
```

# 6 (可选：离线本地模型 + 本地数据集)
```
# 禁止从 Hugging Face 在线拉取
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled

CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py \
  --model_name /root/autodl-tmp/models/Qwen2.5-3B-Instruct \
  --residual_r_min 0.98 \
  --group_size 4 \
  --dataset_root /root/autodl-tmp/datasets/gsm8k
```

`--dataset_root` 支持：
- `datasets.save_to_disk` 导出的目录（推荐）
- 或包含 `train*.json/jsonl/parquet/csv` 的目录
- 或单个 `train.jsonl/json/parquet/csv` 文件

# 7（推荐）直接运行完整训练 Shell（本地模型+本地数据集）
项目根目录已提供：
`/root/autodl-tmp/HRPO/train_local.sh`

直接运行：
```
cd /root/autodl-tmp/HRPO
bash train_local.sh
```

可选：通过环境变量覆盖默认路径/参数（含 wandb）
```
cd /root/autodl-tmp/HRPO
export MODEL_PATH=/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct
export DATASET_ROOT=/root/autodl-tmp/datasets/gsm8k
export CUDA_DEVICES=0
export GROUP_SIZE=4
export RESIDUAL_R_MIN=0.98

# 如果你要开启 wandb，设置 key；不设置则自动禁用 wandb
export WANDB_API_KEY=你的key

bash train_local.sh
```
