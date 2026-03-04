# HRPO AutoDL 完整部署指南

> **目标**：在 AutoDL 平台上从零开始，选择正确镜像、创建虚拟环境、安装所有依赖、下载模型和数据，最终成功运行 HRPO 训练与评估。

---

## 目录

1. [AutoDL 镜像选择](#1-autodl-镜像选择)
2. [创建 Conda 虚拟环境](#2-创建-conda-虚拟环境)
3. [安装 PyTorch（匹配 CUDA 版本）](#3-安装-pytorch匹配-cuda-版本)
4. [安装核心依赖](#4-安装核心依赖)
5. [处理本地魔改包（transformers / trl / unsloth）](#5-处理本地魔改包transformers--trl--unsloth)
6. [下载模型权重](#6-下载模型权重)
7. [准备数据集](#7-准备数据集)
8. [设置环境变量](#8-设置环境变量)
9. [启动训练](#9-启动训练)
10. [启动评估](#10-启动评估)
11. [一键安装脚本](#11-一键安装脚本)
12. [常见问题排查](#12-常见问题排查)
13. [显存与机型推荐](#13-显存与机型推荐)

---

## 1. AutoDL 镜像选择

### 推荐镜像（首选）

| 选项 | 镜像 | 理由 |
|------|------|------|
| **★ 首选** | **PyTorch 2.5.1 / CUDA 12.1 / Python 3.12** | `requirements.txt` 中的 flashinfer、torchaudio、torchvision 等 wheel 均为 `cu121` 版本，选此镜像可直接安装无需改 URL |
| 备选 A | PyTorch 2.5.1 / CUDA 12.4 / Python 3.12 | 也可以，但 flashinfer 等需用 `cu124` 的 wheel（本文档会给出对应命令） |
| 备选 B | PyTorch 2.5.0 / CUDA 12.1 / Python 3.12 | PyTorch 小版本差异，基本兼容 |

### 为什么是这些版本？

| 依赖 | 版本要求 | 来源 |
|------|---------|------|
| Python | ≥ 3.11（推荐 3.12） | README.md |
| PyTorch | ≥ 2.4.1，项目使用 2.5.1 | requirements.txt |
| CUDA | 11.8 / 12.1 / 12.4 / 12.6 均可 | `unsloth/_auto_install.py` 明确列出 |
| transformers | 本地魔改版 v4.50.3 | 项目自带 `transformers/` 目录 |
| trl | 本地魔改版 v0.15.2 | 项目自带 `trl/` 目录 |
| unsloth | 本地魔改版 | 项目自带 `unsloth/` 目录 |

### AutoDL 开机设置

1. 登录 [AutoDL](https://www.autodl.com/)，选择 GPU 机型（参见[第 13 节](#13-显存与机型推荐)）
2. 在「基础镜像」中选择 **PyTorch → 2.5.1 → CUDA 12.1 → Python 3.12**
3. 数据盘选择 **≥ 50GB**（模型权重 + 数据集 + checkpoint）
4. 开机后，代码请放到 `/root/autodl-tmp/HRPO`（数据盘，重启不丢失）

---

## 2. 创建 Conda 虚拟环境

AutoDL 镜像自带 conda。新建一个干净的 Python 3.12 环境，避免与系统包冲突：

```bash
# 创建虚拟环境
conda create -n hrpo python=3.12 -y

# 激活环境（后续所有步骤都在此环境中执行）
conda activate hrpo
```

> **提示**：每次 SSH 重新连接后，都需要先执行 `conda activate hrpo`。
> 可以在 `~/.bashrc` 末尾追加 `conda activate hrpo` 实现自动激活。

---

## 3. 安装 PyTorch（匹配 CUDA 版本）

### 方案 A：CUDA 12.1 镜像（首选）

```bash
pip install torch==2.5.1 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121
```

### 方案 B：CUDA 12.4 镜像

```bash
pip install torch==2.5.1 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
```

### 验证安装

```bash
python -c "
import torch
print('PyTorch version:', torch.__version__)
print('CUDA version:   ', torch.version.cuda)
print('GPU available:  ', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU name:       ', torch.cuda.get_device_name(0))
    print('GPU memory:     ', round(torch.cuda.get_device_properties(0).total_mem / 1024**3, 1), 'GB')
"
```

期望输出示例：
```
PyTorch version: 2.5.1+cu121
CUDA version:    12.1
GPU available:   True
GPU name:        NVIDIA A800 80GB PCIe
GPU memory:      79.1 GB
```

---

## 4. 安装核心依赖

### 4.1 安装 unsloth_zoo（必须！）

项目本地有 `unsloth/` 目录，但它在运行时会检查 `unsloth_zoo` 是否通过 pip 安装。**缺少此包则训练直接报错**。

```bash
pip install --upgrade --no-cache-dir unsloth_zoo
```

### 4.2 安装 FlashInfer

FlashInfer 的 wheel 需要与你的 CUDA + PyTorch 版本严格匹配：

**CUDA 12.1（首选）：**
```bash
pip install flashinfer-python==0.2.3+cu121torch2.5 \
    -f https://flashinfer.ai/whl/cu121/torch2.5/flashinfer-python/
```

**CUDA 12.4：**
```bash
pip install flashinfer-python==0.2.3+cu124torch2.5 \
    -f https://flashinfer.ai/whl/cu124/torch2.5/flashinfer-python/
```

### 4.3 安装 xformers

```bash
pip install xformers==0.0.28.post3
```

### 4.4 安装训练所需的其他包

```bash
pip install \
    accelerate==1.5.2 \
    bitsandbytes==0.45.3 \
    datasets==3.4.1 \
    einops==0.8.1 \
    peft==0.15.0 \
    sentencepiece==0.2.0 \
    wandb==0.19.8 \
    vllm==0.7.3 \
    hf_transfer \
    tyro \
    triton==3.1.0 \
    packaging \
    numpy==1.26.4 \
    safetensors==0.5.3 \
    huggingface-hub==0.30.0 \
    tokenizers==0.21.1 \
    scipy==1.15.2 \
    propcache==0.3.0 \
    multiprocess==0.70.16 \
    dill==0.3.8 \
    tqdm \
    PyYAML \
    regex \
    requests
```

### 4.5 安装评估所需的额外包（如需运行 eval 脚本）

```bash
pip install \
    scikit-learn==1.6.1 \
    pandas==2.2.3 \
    RapidFuzz==3.12.2
```

---

## 5. 处理本地魔改包（transformers / trl / unsloth）

本项目包含 **三个本地修改过的包**：

| 目录 | 原始版本 | 说明 |
|------|---------|------|
| `transformers/` | v4.50.3 | 添加了 HRPO 门控逻辑（`thinking_residual_gate_r/i/Lambda`） |
| `trl/` | v0.15.2 | 修改了 GRPO 训练器以支持混合隐空间推理 |
| `unsloth/` | 自定义 | 整合 LoRA + HRPO 残差门控 |

**必须使用本地版本，不能用 pip 的官方版本！**

但 `unsloth_zoo` 会通过 `importlib.metadata` 查询 transformers 的 pip 元数据，
如果完全卸载 pip 的 transformers 会导致 `PackageNotFoundError`。

**正确做法**：用 `--no-deps` 安装**版本号对齐**的 pip 包（只提供元数据），
然后通过 `PYTHONPATH` 让本地修改版的代码优先加载：

```bash
# 先卸载可能存在的错误版本
pip uninstall transformers trl -y 2>/dev/null

# 再装回与本地代码版本号一致的包（仅提供元数据，--no-deps 不拉依赖）
pip install transformers==4.50.3 --no-deps
pip install trl==0.15.2 --no-deps
```

另外，`accelerate` 会拉入 `torchao`，高版本 torchao 和 torch 2.5.1 不兼容（`torch.int1` 不存在），
需要降级：

```bash
pip install torchao==0.6.1 --no-deps
```

> **核心机制**：通过 `PYTHONPATH` 让 Python 优先从项目根目录导入本地的 transformers / trl / unsloth，
> 而非 pip 安装的全局版本。pip 包只提供元数据，不影响实际导入。详见[第 8 步](#8-设置环境变量)。

---

## 6. 下载模型权重

HRPO 支持以下模型，根据显存选择：

| 模型 | 大小 | 推荐显存 |
|------|------|---------|
| `Qwen/Qwen2.5-1.5B-Instruct` | ~3 GB | ≥ 24 GB |
| `Qwen/Qwen2.5-3B-Instruct` | ~6 GB | ≥ 40 GB |
| `meta-llama/Llama-3.2-1B-Instruct` | ~2.5 GB | ≥ 24 GB |
| `meta-llama/Llama-3.2-3B-Instruct` | ~6 GB | ≥ 40 GB |

### 方法 A：使用 AutoDL 学术加速（国内推荐，最快）

AutoDL 内置了 HuggingFace 镜像节点，开启学术加速后速度很快：

```bash
# 设置 HuggingFace 镜像（AutoDL 学术资源加速）
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1

pip install -U huggingface_hub hf_transfer

# 下载 Qwen2.5-1.5B-Instruct（约 3GB）
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct

# （可选）下载 Qwen2.5-3B-Instruct（约 6GB）
# huggingface-cli download Qwen/Qwen2.5-3B-Instruct \
#     --local-dir /root/autodl-tmp/models/Qwen2.5-3B-Instruct
```

### 方法 B：使用 ModelScope（国内备选）

```bash
pip install modelscope

python -c "
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen2.5-1.5B-Instruct',
                  local_dir='/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct')
"
```

### 验证下载

```bash
ls -lh /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct/
# 应看到 model-00001-of-*.safetensors 等文件
# Qwen2.5-1.5B-Instruct 总大小约 3GB
```

---

## 7. 准备数据集

### GSM8K（数学推理 — 入门推荐）

**方法 A：使用项目自带的下载脚本**

```bash
cd /root/autodl-tmp/HRPO
export HF_ENDPOINT=https://hf-mirror.com

python download_gsm8k.py --output_dir /root/autodl-tmp/datasets/gsm8k
```

**方法 B：Python 手动下载**

```bash
export HF_ENDPOINT=https://hf-mirror.com

python -c "
from datasets import load_dataset
import os
save_path = '/root/autodl-tmp/datasets/gsm8k'
os.makedirs(save_path, exist_ok=True)
ds = load_dataset('openai/gsm8k', 'main')
ds['train'].to_json(os.path.join(save_path, 'train.jsonl'))
ds['test'].to_json(os.path.join(save_path, 'test.jsonl'))
ds.save_to_disk(os.path.join(save_path, 'hf_disk'))
print('Done! Saved to:', save_path)
"
```

**方法 C：不下载，让脚本自动在线拉取**

如果不指定 `--dataset_root`，训练脚本会自动从 HuggingFace 下载 `openai/gsm8k`。
但建议提前下载好，避免训练时网络波动导致失败。

### 验证数据集

```bash
ls -lh /root/autodl-tmp/datasets/gsm8k/
# 应看到 train.jsonl、test.jsonl 或 hf_disk/ 目录
```

---

## 8. 设置环境变量

每次开始训练前，需要设置以下环境变量：

```bash
cd /root/autodl-tmp/HRPO

# 【关键】将项目根目录加入 PYTHONPATH，确保使用本地的 transformers/trl/unsloth
export PYTHONPATH=$(pwd):$PYTHONPATH

# 防止 libgomp 报错
export OMP_NUM_THREADS=1

# 如果使用本地模型和数据（推荐离线模式，避免训练中途联网失败）
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# 如果不使用 Weights & Biases，禁用它（避免弹出登录提示）
export WANDB_MODE=disabled
```

### 验证 PYTHONPATH 和导入顺序

```bash
python -c "
import unsloth, transformers, trl
print('unsloth     :', unsloth.__file__)
print('transformers:', transformers.__file__)
print('trl         :', trl.__file__)
print()
print('All imports OK!')
"
```

**期望输出**（所有路径必须指向 `/root/autodl-tmp/HRPO/` 下的本地版本）：

```
unsloth     : /root/autodl-tmp/HRPO/unsloth/__init__.py
transformers: /root/autodl-tmp/HRPO/transformers/__init__.py
trl         : /root/autodl-tmp/HRPO/trl/__init__.py

All imports OK!
```

> ⚠️ 如果 transformers 或 trl 的路径指向 `site-packages`，说明 pip 安装的版本没有卸载干净，
> 请回到[第 5 步](#5-处理本地魔改包transformers--trl--unsloth)执行卸载。

---

## 9. 启动训练

### 方式 A：直接运行命令（推荐新手）

```bash
cd /root/autodl-tmp/HRPO
export PYTHONPATH=$(pwd):$PYTHONPATH
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled

# 在 GPU 0 上训练 GSM8K（Qwen2.5-1.5B-Instruct）
CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py \
    --model_name /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct \
    --dataset_root /root/autodl-tmp/datasets/gsm8k \
    --residual_r_min 0.98 \
    --group_size 4 \
    --lora_rank 32 \
    --temperature 0.5
```

### 方式 B：使用项目自带的 train_local.sh

```bash
cd /root/autodl-tmp/HRPO
export PYTHONPATH=$(pwd):$PYTHONPATH

# 可通过环境变量覆盖默认配置
MODEL_PATH=/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct \
DATASET_ROOT=/root/autodl-tmp/datasets/gsm8k \
WANDB_MODE=disabled \
bash train_local.sh
```

### 方式 C：在线模式（直接从 HuggingFace 拉模型 + 数据）

```bash
cd /root/autodl-tmp/HRPO
export PYTHONPATH=$(pwd):$PYTHONPATH
export OMP_NUM_THREADS=1
export HF_ENDPOINT=https://hf-mirror.com
export WANDB_MODE=disabled

CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --residual_r_min 0.98 \
    --group_size 4
```

### 其他任务训练

```bash
# MATH 数据集
CUDA_VISIBLE_DEVICES=0 python hrpo_math.py \
    --model_name /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct \
    --residual_r_min 0.98 \
    --group_size 4

# MMLU 数据集（需要先合并数据集，参见 README）
CUDA_VISIBLE_DEVICES=0 python hrpo_mmlu.py \
    --model_name /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct \
    --dataset_root /path/to/merged/mmlu

# RAG 数据集（需要先合并数据集，参见 README）
CUDA_VISIBLE_DEVICES=0 python hrpo_rag.py \
    --model_name /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct \
    --dataset_root /path/to/merged/rag
```

### 关键超参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_name` | `Qwen/Qwen2.5-1.5B-Instruct` | HuggingFace 模型名或本地路径 |
| `--group_size` | 4 | 每个 query 采样的候选回复数（越大显存越高） |
| `--residual_r_min` | 0.99 | HRPO 门控初始化的最小半径 Λ |
| `--residual_r_max` | 0.999 | HRPO 门控初始化的最大半径 Λ |
| `--lora_rank` | 32 | LoRA 秩 |
| `--temperature` | 0.5 | 采样温度 |
| `--lr` | 5e-6 | 学习率 |
| `--gradient_accumulation_steps` | 4 | 梯度累积步数 |
| `--per_device_train_batch_size` | 8 | 每 GPU batch size |
| `--max_prompt_length` | 1024 | 最大 prompt 长度 |
| `--max_completion_length` | 1024 | 最大生成长度 |

> 如果显存不足 (OOM)，优先降低 `--group_size` 和 `--per_device_train_batch_size`。

---

## 10. 启动评估

训练完成后，checkpoint 保存在 `./experiments/` 目录下。

```bash
cd /root/autodl-tmp/HRPO
export PYTHONPATH=$(pwd):$PYTHONPATH
export OMP_NUM_THREADS=1

# 评估 GSM8K
CUDA_VISIBLE_DEVICES=0 python eval_gsm8k.py \
    --checkpoint_path ./experiments/Qwen2.5-1.5B-Instruct-gsm8k-group4-lora32-rmin0.98-temp0.5 \
    --batch_size 16 \
    --greedy

# 评估 MATH
CUDA_VISIBLE_DEVICES=0 python eval_math.py \
    --checkpoint_path PATH/TO/CHECKPOINT \
    --batch_size 16 \
    --greedy

# 评估 ARC-C
CUDA_VISIBLE_DEVICES=0 python eval_arcc.py \
    --checkpoint_path PATH/TO/CHECKPOINT \
    --batch_size 16

# 评估 MMLU (SuperGLUE-style)
CUDA_VISIBLE_DEVICES=0 python eval_mmlust.py \
    --checkpoint_path PATH/TO/CHECKPOINT \
    --batch_size 16

# 评估 RAG
CUDA_VISIBLE_DEVICES=0 python eval_rag.py \
    --checkpoint_path PATH/TO/CHECKPOINT \
    --batch_size 16
```

评估结果会写入对应的 `checkpoint_path` 目录中。

---

## 11. 一键安装脚本

将以下内容保存为 `setup_hrpo.sh`，可在新环境中一次性完成全部安装。

```bash
#!/bin/bash
# HRPO 一键安装脚本
# 使用方法：conda activate hrpo && bash setup_hrpo.sh [cuda_version]
# cuda_version: 121 (默认) 或 124

set -e

CUDA_VER="${1:-121}"  # 默认 CUDA 12.1

echo "=========================================="
echo "  HRPO 一键安装  (CUDA ${CUDA_VER})"
echo "=========================================="

# ---------- 1. PyTorch ----------
echo ""
echo "[1/6] Installing PyTorch (cu${CUDA_VER})..."
if [ "$CUDA_VER" = "121" ]; then
    pip install torch==2.5.1 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 \
        --index-url https://download.pytorch.org/whl/cu121
elif [ "$CUDA_VER" = "124" ]; then
    pip install torch==2.5.1 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 \
        --index-url https://download.pytorch.org/whl/cu124
else
    echo "[ERROR] Unsupported CUDA version: ${CUDA_VER}. Use 121 or 124."
    exit 1
fi

# ---------- 2. unsloth_zoo ----------
echo ""
echo "[2/6] Installing unsloth_zoo..."
pip install --upgrade --no-cache-dir unsloth_zoo

# ---------- 3. FlashInfer ----------
echo ""
echo "[3/6] Installing FlashInfer (cu${CUDA_VER})..."
if [ "$CUDA_VER" = "121" ]; then
    pip install flashinfer-python==0.2.3+cu121torch2.5 \
        -f https://flashinfer.ai/whl/cu121/torch2.5/flashinfer-python/
elif [ "$CUDA_VER" = "124" ]; then
    pip install flashinfer-python==0.2.3+cu124torch2.5 \
        -f https://flashinfer.ai/whl/cu124/torch2.5/flashinfer-python/
fi

# ---------- 4. xformers ----------
echo ""
echo "[4/6] Installing xformers..."
pip install xformers==0.0.28.post3

# ---------- 5. Other dependencies ----------
echo ""
echo "[5/6] Installing other dependencies..."
pip install \
    accelerate==1.5.2 \
    bitsandbytes==0.45.3 \
    datasets==3.4.1 \
    einops==0.8.1 \
    peft==0.15.0 \
    sentencepiece==0.2.0 \
    wandb==0.19.8 \
    vllm==0.7.3 \
    hf_transfer \
    tyro \
    triton==3.1.0 \
    packaging \
    numpy==1.26.4 \
    safetensors==0.5.3 \
    huggingface-hub==0.30.0 \
    tokenizers==0.21.1 \
    scipy==1.15.2 \
    propcache==0.3.0 \
    multiprocess==0.70.16 \
    dill==0.3.8 \
    tqdm \
    PyYAML \
    regex \
    requests \
    scikit-learn==1.6.1 \
    pandas==2.2.3 \
    RapidFuzz==3.12.2

# ---------- 6. Fix pip transformers/trl/torchao ----------
echo ""
echo "[6/6] Aligning pip metadata for local packages..."
pip uninstall transformers trl -y 2>/dev/null || true
pip install transformers==4.50.3 --no-deps
pip install trl==0.15.2 --no-deps
pip install torchao==0.6.1 --no-deps

# ---------- Done ----------
echo ""
echo "=========================================="
echo "  Installation complete!"
echo "=========================================="
python -c "
import torch
print(f'  PyTorch:  {torch.__version__}')
print(f'  CUDA:     {torch.version.cuda}')
print(f'  GPU:      {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')
"
echo ""
echo "Next steps:"
echo "  1. Download model:  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct"
echo "  2. Download data:   python download_gsm8k.py --output_dir /root/autodl-tmp/datasets/gsm8k"
echo "  3. Set PYTHONPATH:  export PYTHONPATH=/root/autodl-tmp/HRPO:\$PYTHONPATH"
echo "  4. Run training:    bash train_local.sh"
echo "=========================================="
```

### 使用方式

```bash
# 先创建并激活环境
conda create -n hrpo python=3.12 -y
conda activate hrpo

cd /root/autodl-tmp/HRPO

# CUDA 12.1（默认）
bash setup_hrpo.sh

# 或 CUDA 12.4
bash setup_hrpo.sh 124
```

---
---

## 完整流程快速回顾

```
┌─────────────────────────────────────────────────────────────────────┐
│  AutoDL 选镜像: PyTorch 2.5.1 + CUDA 12.1 + Python 3.12           │
│                                                                     │
│  conda create -n hrpo python=3.12 -y && conda activate hrpo        │
│           │                                                         │
│           ▼                                                         │
│  bash setup_hrpo.sh           ← 一键安装所有依赖                     │
│           │                                                         │
│           ▼                                                         │
│  下载模型  (huggingface-cli / modelscope)                            │
│           │                                                         │
│           ▼                                                         │
│  下载数据集 (download_gsm8k.py / datasets API)                      │
│           │                                                         │
│           ▼                                                         │
│  export PYTHONPATH=/root/autodl-tmp/HRPO:$PYTHONPATH                │
│           │                                                         │
│           ▼                                                         │
│  CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py \                     │
│      --model_name /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct \  │
│      --dataset_root /root/autodl-tmp/datasets/gsm8k \               │
│      --residual_r_min 0.98 --group_size 4                           │
│           │                                                         │
│           ▼                                                         │
│  训练完成，checkpoint 在 ./experiments/ 目录                          │
│           │                                                         │
│           ▼                                                         │
│  python eval_gsm8k.py --checkpoint_path ./experiments/xxx --greedy  │
└─────────────────────────────────────────────────────────────────────┘
```
