# Fixed MATH question manifest

`math_500_questions.jsonl` 是原始 hidden-state 实验实际使用的 500 道 MATH 题目的轻量快照。

每行包含：

- `problem`、`answer`、`solution`：可直接由 `gsm8k_analysis.dataset` 作为 MATH 数据读取；
- `subject`、`level`、`unique_id`：原始题目元数据；
- `original_question_index`、`original_dataset_index`：原 rollout 的顺序和数据集位置。

文件不包含 rollout 文本、prompt hidden state、response hidden state、图或模型输出。

重新导出：

```bash
python export_math_question_manifest.py \
  --run-dir outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031 \
  --output-file data/math_500_questions.jsonl
```

