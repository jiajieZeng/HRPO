`hrpo_rag.py` 里用的是“离线检索结果 + 生成式回答”的 RAG，不是在线检索器。

**1) 你实际喂给模型的 prompt**
- 系统提示词定义在 [utils.py:6](/root/autodl-tmp/HRPO/utils.py)
- RAG 用户提示词模板定义在 [utils.py:379](/root/autodl-tmp/HRPO/utils.py)

等价模板是：

```text
System:
A conversation between User and Assistant. The user asks a question, and the assistant solves it. ...
... {reasoning process} #### {answer}.

User:
Context (which may or may not be relevant):
{context_1(首行去掉引号后，按换行用::::拼接)}
{context_2}
{context_3}

Question: {question}
```

说明：
- 只取 `contexts[:3]`（topk=3）。
- 回答格式被要求含 `####`，最终答案在 `####` 后。

**2) RAG 训练流程（你运行 `hrpo_rag.py` 时）**
- 从 `--dataset_root` 读取已合并数据集（默认 `../RAG_Train_Merged`）[hrpo_rag.py:22](/root/autodl-tmp/HRPO/hrpo_rag.py)
- `process_rag` 把样本转成 `prompt`（system+user）和 `answer=golden_answers` [utils.py:379](/root/autodl-tmp/HRPO/utils.py)
- GRPO 训练时每题采样 `group_size` 个回答并打奖励 [hrpo_rag.py:95](/root/autodl-tmp/HRPO/hrpo_rag.py)
- 奖励函数 `reward_func_rag`：  
  1. 提取 `####` 后答案  
  2. 与 `golden_answers` 任一标准答案匹配（归一化后）  
  3. 且输出里只出现一次 `####`  
  满足给 1，否则 0 [utils.py:78](/root/autodl-tmp/HRPO/utils.py)

**3) “怎么检索”**
- 这个脚本里**没有** BM25/向量库/FAISS 在线检索逻辑。
- 它直接使用数据集中自带的 `contexts` 字段，并截前 3 条。  
也就是：检索是你在“合并数据集”阶段离线做好的，不在 `hrpo_rag.py` 内做。

**4) “怎么多跳回答”**
- 这里没有“检索-推理-再检索”的显式多跳循环。
- 多跳能力来自：给定多段 context（可能含噪声）+ 模型在一次生成里做链式推理并输出 `#### answer`。
- `eval_rag.py` 也是同一套 prompt 方式 [eval_rag.py:26](/root/autodl-tmp/HRPO/eval_rag.py)。

如果你愿意，我可以下一步给你画一版“从原始 query 到离线检索到训练”的完整数据流，并标出你该在哪个环节改成“在线多跳检索”。