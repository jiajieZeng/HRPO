按这个项目，建议这样部署（可直接复制）：

1. 创建环境（推荐 Python 3.11）
```bash
cd /root/autodl-tmp/HRPO
conda create -n hrpo python=3.11 -y
conda activate hrpo
python -V
```

2. 安装 PyTorch（按 CUDA 版本选一个）
```bash
# CUDA 12.1（推荐）
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 如果你是 CUDA 12.4，可改用 cu124 对应源
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

3. 安装项目依赖（先清理 `requirements.txt` 里的本机路径包）
```bash
pip install -U pip setuptools wheel
grep -v "@ file://" requirements.txt > requirements.clean.txt
pip install -r requirements.clean.txt
pip install unsloth_zoo
```

4. 训练前环境变量（避免 wandb 卡住）
```bash
export WANDB_MODE=offline
export UNSLOTH_DISABLE_AUTO_UPDATES=1
```

5. 自检
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import unsloth; print('unsloth import ok')"
```

6. 开始训练（README 示例）
```bash
CUDA_VISIBLE_DEVICES=0 python hrpo_gsm8k.py \
  --model_name Qwen/Qwen2.5-3B-Instruct \
  --residual_r_min 0.98 \
  --group_size 8
```

补充两点：
- 必须有 NVIDIA GPU，`unsloth` 在无 GPU 环境会直接报错。  
- 请从仓库根目录运行脚本（要用到本地改过的 `transformers/trl/unsloth`）。  

如果你愿意，我可以下一步给你一份“一键脚本版” `setup_env.sh`。