# 代表题索引（动作组合探索版）

## 方法级探索为主

这些题的共同点是：`RatioMidLate` 高，hidden 正确簇持续分开，而且 family 也明显分化。

| Question | Clusters | Families | TrajRatio | RatioMidLate | Alignment |
| --- | --- | --- | --- | --- | --- |
| [question_00405](cases/question_00405.md) | 2 | 3 | 1.460 | 1.703 | 1.000 |
| [question_00384](cases/question_00384.md) | 2 | 2 | 1.580 | 2.415 | 1.000 |
| [question_00161](cases/question_00161.md) | 3 | 4 | 1.223 | 1.163 | 0.524 |

## 动作组合探索为主

这些题的共同点是：`RatioMidLate` 也高，但 family 单一或对齐度不高。  
它们应理解成同方法框架内的动作组合探索。

| Question | Clusters | Families | TrajRatio | RatioMidLate | Alignment |
| --- | --- | --- | --- | --- | --- |
| [question_00442](cases/question_00442.md) | 3 | 2 | 1.686 | 1.412 | 0.476 |
| [question_00387](cases/question_00387.md) | 3 | 1 | 1.619 | 1.584 | 0.500 |
| [question_00488](cases/question_00488.md) | 3 | 1 | 1.427 | 1.707 | 0.500 |

## 低探索 / 单路线基线

这些题的共同点是：`RatioMidLate` 几乎不抬，hidden trajectory 很快并回公共路线。

| Question | Clusters | Families | TrajRatio | RatioMidLate | Alignment |
| --- | --- | --- | --- | --- | --- |
| [question_00037](cases/question_00037.md) | 1 | 2 | 0.000 | 0.000 | 0.375 |
| [question_00087](cases/question_00087.md) | 1 | 2 | 0.000 | 0.000 | 0.375 |
