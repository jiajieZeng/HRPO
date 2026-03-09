import builtins
_original_import = builtins.__import__   # 保存原始 __import__

import unsloth
from unsloth import is_bfloat16_supported
from unsloth import FastLanguageModel, PatchFastRL
PatchFastRL("GRPO", FastLanguageModel)

# unsloth_zoo 的 deepseek_v3_moe 会用 patched_import 替换 builtins.__import__，
# 导致 torch.compile(fullgraph=True) 在追踪时遇到不支持的 builtin 而报错。
# 本项目不使用 DeepSeek V3，恢复原始 __import__ 即可解决。
builtins.__import__ = _original_import

import os
import argparse
from pathlib import Path
from trl import GRPOConfig, GRPOTrainer
from datasets import load_dataset, load_from_disk, Dataset, DatasetDict
from patch import patch_trainer_optimizer
from utils import *

os.environ["WANDB_PROJECT"] = "latent-reasoning"


def _load_local_dataset(split: str, dataset_root: str) -> Dataset:
    """从本地路径加载指定 split 的数据集，支持 HF save_to_disk 与常见文件格式。"""
    path = Path(dataset_root).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"dataset_root does not exist: {path}")

    # 如果传入的是单个文件，直接作为候选文件加载
    if path.is_file():
        files = [str(path)]
    else:
        try:
            # 优先按 Hugging Face datasets.save_to_disk 的目录格式读取
            maybe_dataset = load_from_disk(str(path))
            if isinstance(maybe_dataset, DatasetDict):
                if split not in maybe_dataset:
                    raise ValueError(f"split '{split}' not found in {path}")
                dataset = maybe_dataset[split]
            else:
                dataset = maybe_dataset
            return dataset
        except Exception:
            # 若不是 save_to_disk 目录，则按文件名模式递归匹配 split 文件
            patterns = [
                f"**/{split}.jsonl",
                f"**/{split}.json",
                f"**/{split}.parquet",
                f"**/{split}.csv",
                f"**/{split}-*.parquet",
                f"**/{split}-*.jsonl",
                f"**/{split}_*.parquet",
            ]
            files = []
            for pattern in patterns:
                files.extend(str(p) for p in path.glob(pattern))
            files = sorted(set(files))

    if not files:
        raise ValueError(
            f"Cannot find local {split} files under {path}. "
            "Supported: json/jsonl/parquet/csv, or datasets.save_to_disk directory."
        )

    # 根据文件后缀选择对应的 datasets 读取器
    suffixes = {Path(f).suffix.lower() for f in files}
    if suffixes.issubset({".json", ".jsonl"}):
        dataset = load_dataset("json", data_files={split: files})[split]
    elif suffixes == {".parquet"}:
        dataset = load_dataset("parquet", data_files={split: files})[split]
    elif suffixes == {".csv"}:
        dataset = load_dataset("csv", data_files={split: files})[split]
    else:
        raise ValueError(f"Mixed or unsupported dataset files: {sorted(suffixes)}")

    return dataset


def preprocess_gsm8k(split="train", chunk_size=1000, dataset_root=None) -> Dataset:
    """加载并预处理 GSM8K 数据，输出可直接用于 GRPO 训练的 Dataset。"""
    # 优先使用本地数据；未提供本地路径时回退到 Hugging Face 在线数据集
    if dataset_root:
        dataset = _load_local_dataset(split=split, dataset_root=dataset_root)
    else:
        dataset = load_dataset('openai/gsm8k', 'main')[split]

    # 预处理前先校验关键字段，避免 map 阶段报错
    required_cols = {"question", "answer"}
    missing_cols = required_cols - set(dataset.column_names)
    if missing_cols:
        raise ValueError(
            f"Dataset missing required columns: {sorted(missing_cols)}. "
            f"Found: {dataset.column_names}"
        )

    # 分批执行 process_gsm8k，关闭缓存以保证每次运行都重新处理
    return dataset.map(process_gsm8k, batched=True, 
                       batch_size=chunk_size, load_from_cache_file=False)


def main(args):
    """训练入口：构建模型与训练器，加载数据并启动 GRPO 训练。"""
    use_thinking_residual = bool(args.use_thinking_residual)
    mode_tag = "hrpo" if use_thinking_residual else "grpo"

    # 实验目录按关键超参数命名，避免不同配置互相覆盖
    exp_name = (f"./experiments/{args.model_name.split('/')[-1]}-gsm8k-group{args.group_size}"
                f"-lora{args.lora_rank}-rmin{args.residual_r_min}-temp{args.temperature}-{mode_tag}")
    if os.path.exists(exp_name) and len(os.listdir(exp_name)) > 0:
        print(f"Experiment {exp_name} already exists. Exiting...")
        exit()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = args.model_name,
        max_seq_length = args.max_prompt_length + args.max_completion_length,
        load_in_4bit = False,
        load_in_8bit = False,
        fast_inference = False,
    )
    if use_thinking_residual:
        model.answer_start = ANSWER_START

    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    modules_to_save = None
    if use_thinking_residual:
        modules_to_save = [
            "thinking_residual_gate_r",
            "thinking_residual_gate_i",
            "thinking_residual_Lambda",
        ]

    # 为基础模型注入 LoRA 适配器，并保留残差门控相关模块可训练
    model = FastLanguageModel.get_peft_model(
        model,
        r = args.lora_rank,
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        modules_to_save = modules_to_save,
        lora_alpha = args.lora_rank * 2,
        use_gradient_checkpointing = "unsloth",
        random_state = args.seed,
    )
    if use_thinking_residual:
        model.model.model.thinking_residual_Lambda.reset_lambda_parameters(
            r_min = args.residual_r_min, r_max = args.residual_r_max,
        )

    # GRPO 训练参数配置
    training_args = GRPOConfig(
        use_vllm = False,
        learning_rate = args.lr,
        beta = args.beta,
        adam_beta1 = 0.9,
        adam_beta2 = 0.99,
        weight_decay = args.weight_decay,
        warmup_ratio = args.warmup_ratio,
        lr_scheduler_type = args.lr_scheduler_type,
        optim = args.optimizer,
        max_grad_norm = args.max_grad_norm,
        logging_steps = 1,
        bf16 = is_bfloat16_supported(),
        fp16 = not is_bfloat16_supported(),
        temperature = args.temperature,
        num_generations = args.group_size,
        gradient_accumulation_steps = args.gradient_accumulation_steps,
        per_device_train_batch_size = args.per_device_train_batch_size,
        max_prompt_length = args.max_prompt_length,
        max_completion_length = args.max_completion_length,
        num_train_epochs = 1,
        save_steps = 250,
        save_total_limit = 3,
        report_to = "wandb",
        output_dir = exp_name,
    )

    # 仅使用训练集；reward 函数基于答案后处理逻辑计算
    dataset = preprocess_gsm8k('train', chunk_size=500, dataset_root=args.dataset_root)
    trainer = GRPOTrainer(
        model = model,
        processing_class = tokenizer,
        reward_funcs = [
            get_reward_func(process_gsm8k_answer),
        ],
        args = training_args,
        train_dataset = dataset,
    )
    trainer.use_thinking_residual = use_thinking_residual
    if use_thinking_residual:
        patch_trainer_optimizer(
            trainer,
            args.lr_residual_gate,
            args.lr_residual_Lambda,
        )
    # 启动训练
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_rank", type=int, default=32)

    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.005)
    parser.add_argument("--residual_r_min", type=float, default=0.99)
    parser.add_argument("--residual_r_max", type=float, default=0.999)
    parser.add_argument("--lr_residual_gate", type=float, default=1e-4)
    parser.add_argument("--lr_residual_Lambda", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--optimizer", type=str, default="paged_adamw_8bit")
    parser.add_argument("--max_grad_norm", type=float, default=0.1)

    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_completion_length", type=int, default=1024)

    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Local GSM8K path (file or directory). If omitted, will download openai/gsm8k.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use_thinking_residual",
        type=int,
        default=0,
        choices=[0, 1],
        help="1: HRPO latent reasoning; 0: vanilla GRPO path.",
    )
    args = parser.parse_args()

    # "Qwen/Qwen2.5-1.5B-Instruct"
    # "Qwen/Qwen2.5-3B-Instruct"
    # "meta-llama/Llama-3.2-1B-Instruct"
    # "meta-llama/Llama-3.2-3B-Instruct"

    main(args)
