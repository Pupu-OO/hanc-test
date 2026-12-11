# 评测报告（regression / demo）

> 生成时间：2026-12-10 18:18　｜　由 `experiments/ragas/evaluate.py` 一条命令生成

## 1. 结论

**判定：❌ 阻断**

- 通过条数（≥4 分）：**8/20**
- 均值：**2.600**

## 2. 门禁明细

```
> 模式：回归（期望通过）

| 检查项 | 值 | 阈值 | 判定 | 说明 |
|---|---|---|---|---|
| context_recall | 0.950 | 0.80 | ✅ | 0.950 vs 阈值 0.80（基线 0.95 − 噪声 0.075） |
| context_precision | 0.659 | 0.36 | ✅ | 0.659 vs 阈值 0.36（基线 0.674 − 噪声 0.152） |
| answer_relevancy | 0.821 | 0.74 | ✅ | 0.821 vs 阈值 0.74（基线 0.813 − 噪声 0.036） |
| faithfulness | 0.684 | — | — | threshold=null，跳过连续判定（fallback: pass_count） |
| score | 2.600 | 4.20 | ❌ | 2.600 vs 阈值 4.20（基线 4.8 − 噪声 0.3） |
| 通过条数（score >= 4） | 8 | 16 | ❌ | 8/20 = 40%（Wilson [22%, 61%]），阈值 ≥16 条 |
| 配对·score | -2.200 | 0.00 | ❌ | Δ=-2.200，95% CI [-3.000, -1.400]，n=20 对 → 显著下降；**题目难度已抵消，这是本次改动造成的真实变化** |
| 配对·context_recall | 0.000 | 0.00 | ✅ | Δ=+0.000，95% CI [+0.000, +0.000]，n=20 对 → 无显著变化；**题目难度已抵消，这是本次改动造成的真实变化** |
| 配对·context_precision | -0.015 | 0.00 | ✅ | Δ=-0.015，95% CI [-0.045, +0.000]，n=20 对 → 无显著变化；**题目难度已抵消，这是本次改动造成的真实变化** |
| 配对·answer_relevancy | 0.005 | 0.00 | ✅ | Δ=+0.005，95% CI [-0.052, +0.061]，n=20 对 → 无显著变化 |
| 配对·faithfulness | -0.299 | 0.00 | ⚠ | Δ=-0.299，95% CI [-0.503, -0.100]，n=20 对 → 显著下降 |

> ⚠ pairwise.enabled=true 但没传 --pairs，位置偏差未检查

**判定：❌ 阻断（触发硬门禁）**
```

## 3. 分数分布

| 分数 | 1 | 5 |
|---|---|---|
| 条数 | 12 | 8 |

## 4. RAGAS 四指标

| 指标 | 均值 | 有效样本 | 备注 |
|---|---|---|---|
| `faithfulness` | 0.684 | 20/20 | — |
| `answer_relevancy` | 0.821 | 20/20 | — |
| `context_precision` | 0.659 | 20/20 | — |
| `context_recall` | 0.950 | 20/20 | — |

## 5. 本次运行的口径

| 项 | 值 |
|---|---|
| 生成模型 | deepseek / deepseek-flash |
| judge 模型 | deepseek / deepseek-chat |
| 样本集 | regression（n=20） |
| prompt | D:\Python\hanc-test\experiments\ragas\prompts\rag_prompt_bad.txt |
| contexts 来源 | 实时检索 |
| 配对差值判据 | 启用（基线 `judge_scores_base.jsonl`） |
| 调用次数（估） | 20 次生成 + 80 次指标 + 20 次判分 |
| 产物文件 | `pipeline_deepseek_3f420f15_hybrid_regression.jsonl` / `scores_demo_hybrid_regression.jsonl` / `judge_scores_demo.jsonl` / `meta_demo_hybrid_regression.json` |

> 报告里的每个数字都来自 `.cache/` 下的产物文件，不是手抄的日志。
