import unsloth
from unsloth import FastLanguageModel

import os
import json
import torch
from datetime import datetime
from pathlib import Path
from datasets import load_dataset, load_from_disk, Dataset, DatasetDict
from transformers import GenerationConfig
from tqdm import tqdm

from utils import *


def _load_local_gsm8k_test(dataset_root: str) -> Dataset:
    """从本地路径加载 GSM8K 测试集，支持 save_to_disk 目录和常见文件格式。"""
    path = Path(dataset_root).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"dataset_root does not exist: {path}")

    if path.is_file():
        files = [str(path)]
    else:
        try:
            maybe_dataset = load_from_disk(str(path))
            if isinstance(maybe_dataset, DatasetDict):
                if "test" not in maybe_dataset:
                    raise ValueError(f"split 'test' not found in {path}")
                return maybe_dataset["test"]
            return maybe_dataset
        except Exception:
            patterns = [
                "**/test.jsonl",
                "**/test.json",
                "**/test.parquet",
                "**/test.csv",
                "**/test-*.parquet",
                "**/test-*.jsonl",
                "**/test_*.parquet",
            ]
            files = []
            for pattern in patterns:
                files.extend(str(p) for p in path.glob(pattern))
            files = sorted(set(files))

    if not files:
        raise ValueError(
            f"Cannot find local test files under {path}. "
            "Supported: json/jsonl/parquet/csv, or datasets.save_to_disk directory."
        )

    suffixes = {Path(f).suffix.lower() for f in files}
    if suffixes.issubset({".json", ".jsonl"}):
        return load_dataset("json", data_files={"test": files})["test"]
    if suffixes == {".parquet"}:
        return load_dataset("parquet", data_files={"test": files})["test"]
    if suffixes == {".csv"}:
        return load_dataset("csv", data_files={"test": files})["test"]
    raise ValueError(f"Mixed or unsupported dataset files: {sorted(suffixes)}")


def evaluate_model(
    model_path: str,
    adapter_path: str = None,
    temperature: float = 0.5,
    is_inference: bool = True,
    batch_size: int = 4,
    num_samples: int = None,
    save_results: bool = True,
    dataset_root: str = None,
):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path,
        max_seq_length = 1024,
        load_in_4bit = False,
        fast_inference = False,
    )
    # 关键区别：
    # - LoRA(HRPO)评测：使用 "####" 作为 thinking -> answer 的切换标记
    # - Base model 评测：禁用该切换，避免进入未训练的 latent residual 推理分支
    use_hrpo_inference = adapter_path is not None
    model.answer_start = ANSWER_START if use_hrpo_inference else ""
    print(f"Generation mode: {'hrpo_lora' if use_hrpo_inference else 'base_model'}")
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    if adapter_path:
        model.load_adapter(adapter_path)
    model = FastLanguageModel.for_inference(model)

    if dataset_root:
        dataset = _load_local_gsm8k_test(dataset_root)
        print(f"Loaded local GSM8K test set from: {Path(dataset_root).expanduser().resolve()}")
    else:
        dataset = load_dataset('openai/gsm8k', 'main')['test']
        print("Loaded GSM8K test set from HuggingFace: openai/gsm8k")

    if num_samples and len(dataset) > num_samples:
        dataset = dataset.shuffle(seed=42).select(range(num_samples))
    total_samples = len(dataset)
    print(f"Loaded {total_samples} samples")

    results = []
    correct = 0
    total = 0

    progress_bar = tqdm(
        total=total_samples,
        desc="Processing samples",
        unit="examples",
        dynamic_ncols=True,
    )
    progress_bar.set_postfix({'acc': '0.00%', 'correct': '0'})

    # Process samples in batches
    for i in range(0, total_samples, batch_size):
        batch_data = dataset[i:i + batch_size]
        current_batch_size = len(batch_data['question'])

        # Prepare prompts using the same format as training
        prompts = [
            [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': q.strip()},
            ]
            for q in batch_data['question']
        ]

        # Convert chat prompts to the required format
        formatted_prompts = [
            tokenizer.apply_chat_template(
                p,
                tokenize=False,
                add_generation_prompt=True
            )
            for p in prompts
        ]

        prompt_inputs = tokenizer(
            formatted_prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        prompt_ids = prompt_ids.to(model.device)
        prompt_mask = prompt_mask.to(model.device)
        prompt_length = prompt_ids.size(1)

        # Generate responses
        outputs = model.generate(
            prompt_ids, attention_mask=prompt_mask, 
            generation_config=GenerationConfig(
                do_sample=True,  # for temperature, top-k, etc.
                temperature=temperature,
                max_new_tokens=512,
            ),
            processing_class=tokenizer,
            is_inference=is_inference,
        )

        # Process each generated response
        for j, output in enumerate(outputs):
            response = tokenizer.decode(output[prompt_length:])
            response = response.split(
                tokenizer.special_tokens_map['eos_token']
            )[0]

            # Extract the generated answer using XML tags
            extracted = extract_from_response(response)
            generated_answer = process_gsm8k_answer(extracted)
            true_answer = extract_hash_answer(batch_data['answer'][j])
            true_answer = process_gsm8k_answer(true_answer)
            print(generated_answer, true_answer, generated_answer == true_answer)

            # Store the result
            result = {
                'question': batch_data['question'][j],
                'true_answer': true_answer,
                'generated_answer': generated_answer,
                'full_response': response,
                'correct': generated_answer == true_answer
            }
            results.append(result)

            if generated_answer == true_answer:
                correct += 1
            total += 1

        progress_bar.update(current_batch_size)
        progress_bar.set_postfix({
            'acc': f'{(correct/total)*100:.2f}%',
            'correct': f'{correct}/{total}',
        })

    progress_bar.close()
    accuracy = correct / total if total > 0 else 0
    metrics = {
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'model_path': model_path,
        'adapter_path': adapter_path,
        'timestamp': datetime.now().isoformat()
    }

    if save_results:
        if adapter_path:
            save_path = adapter_path + "/eval_results.json"
        else:
            model_name = Path(model_path).name
            save_dir = Path("experiments") / "base_eval" / model_name
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = str(save_dir / "eval_results.json")
        with open(save_path, 'w') as f:
            json.dump({'metrics': metrics, 'results': results}, f, indent=2)
        print(f"\nResults saved to {save_path}")

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--greedy", dest="greedy", action="store_true")
    parser.add_argument("--no-greedy", dest="greedy", action="store_false")
    parser.set_defaults(greedy=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="LoRA checkpoint path. Leave empty to evaluate base model only.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Base model path or model id. If omitted, infer from checkpoint path.",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Local GSM8K dataset path. If omitted, uses openai/gsm8k online.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature. If omitted and checkpoint_path exists, infer from checkpoint name; otherwise use 0.5.",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint_path
    if checkpoint_path is not None and not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(f"checkpoint_path does not exist: {checkpoint_path}")

    base_model = args.model_path
    base_models = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
    if base_model is None and checkpoint_path is not None:
        for model in base_models:
            if model.split('/')[-1] in checkpoint_path:
                base_model = model
                break
    if base_model is None:
        raise ValueError(
            "Cannot infer base model from checkpoint_path. "
            "Please pass --model_path explicitly."
        )

    if args.temperature is not None:
        temperature = args.temperature
    elif checkpoint_path is not None:
        temperature = float(checkpoint_path.split('-temp')[-1].split('/')[0])
    else:
        temperature = 0.5

    print(checkpoint_path, base_model, temperature)

    if checkpoint_path is None:
        print(f"Starting GSM8k base-model evaluation on {base_model}")
        metrics = evaluate_model(
            model_path=base_model,
            adapter_path=None,
            temperature=temperature,
            is_inference=args.greedy,
            batch_size=args.batch_size,
            num_samples=None,
            save_results=True,
            dataset_root=args.dataset_root,
        )
    elif 'eval_results.json' not in os.listdir(checkpoint_path):
        print(f"Starting GSM8k evaluation on {checkpoint_path}")
        metrics = evaluate_model(
            model_path=base_model,
            adapter_path=checkpoint_path,
            temperature=temperature,
            is_inference=args.greedy,
            batch_size=args.batch_size,
            num_samples=None,
            save_results=True,
            dataset_root=args.dataset_root,
        )
    else:
        print(f"Skip evaluation because eval_results.json already exists: {checkpoint_path}")
