# 评测报告（val / val_v1）

> 生成时间：2026-12-12 14:04　｜　由 `experiments/ragas/evaluate.py` 一条命令生成

## 1. 结论

**判定：✅ 通过**

- 通过条数（≥4 分）：**18/20**
- 均值：**4.600**

## 2. 门禁明细

```
> 模式：回归（期望通过）

| 检查项 | 值 | 阈值 | 判定 | 说明 |
|---|---|---|---|---|
| context_recall | 0.967 | 0.80 | ✅ | 0.967 vs 阈值 0.80（基线 0.95 − 噪声 0.075） |
| context_precision | 0.829 | 0.36 | ✅ | 0.829 vs 阈值 0.36（基线 0.674 − 噪声 0.152） |
| answer_relevancy | 0.856 | 0.74 | ✅ | 0.856 vs 阈值 0.74（基线 0.813 − 噪声 0.036） |
| faithfulness | 1.000 | — | — | threshold=null，跳过连续判定（fallback: pass_count） |
| score | 4.600 | 4.20 | ✅ | 4.600 vs 阈值 4.20（基线 4.8 − 噪声 0.3） |
| 通过条数（score >= 4） | 18 | 16 | ✅ | 18/20 = 90%（Wilson [70%, 97%]），阈值 ≥16 条 |

> ⚠ pairwise.enabled=true 但没传 --pairs，位置偏差未检查

**判定：✅ 通过**
```

## 3. 分数分布

| 分数 | 1 | 5 |
|---|---|---|
| 条数 | 2 | 18 |

## 4. RAGAS 四指标

| 指标 | 均值 | 有效样本 | 备注 |
|---|---|---|---|
| `faithfulness` | 1.000 | 20/20 | — |
| `answer_relevancy` | 0.856 | 20/20 | — |
| `context_precision` | 0.829 | 20/20 | — |
| `context_recall` | 0.967 | 20/20 | — |

## 5. 本次运行的口径

| 项 | 值 |
|---|---|
| 生成模型 | deepseek / deepseek-flash |
| judge 模型 | deepseek / deepseek-chat |
| 样本集 | val（n=20） |
| prompt | 内置 RAG_PROMPT（rag.py） |
| contexts 来源 | 实时检索 |
| 配对差值判据 | 未启用（只走绝对阈值） |
| 调用次数（估） | 20 次生成 + 80 次指标 + 20 次判分 |
| 产物文件 | `pipeline_deepseek_hybrid_val.jsonl` / `scores_val_v1_hybrid_val.jsonl` / `judge_scores_val_v1.jsonl` / `meta_val_v1_hybrid_val.json` |

> 报告里的每个数字都来自 `.cache/` 下的产物文件，不是手抄的日志。
