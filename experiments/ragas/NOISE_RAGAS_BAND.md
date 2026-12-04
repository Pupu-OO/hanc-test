# 噪声区间与建议门禁阈值

> 数据：scores_reg_v2_hybrid_regression.jsonl
> 形态：单次结果（bootstrap 估计）　|　阈值公式：基线 − 2×噪声

| 指标 | 均值 | n | 无效 | 95% 区间 | 噪声 | 噪声来源 | **建议阈值** |
|---|---|---|---|---|---|---|---|
—（噪声为 0）
|
| `answer_relevancy` | 0.816 | 20 | 0 | [0.776, 0.855] | 0.040 | 单次结果的 bootstrap 区间半宽 | **0.73**
|
| `context_precision` | 0.674 | 20 | 0 | [0.520, 0.825] | 0.152 | 单次结果的 bootstrap 区间半宽 | **0.36**
|
| `context_recall` | 0.950 | 20 | 0 | [0.850, 1.000] | 0.075 | 单次结果的 bootstrap 区间半宽 | **0.80**
|

> ⚠ **饱和指标**：`faithfulness` 的噪声为 0（样本上完全没有波动，通常是全满分）。
> 这时「基线 − k×噪声」会退化成「等于基线」——**任何一条不达标就触发**，
> 等于没有门禁。这类指标必须改用**通过条数**判据：
> 基线 30/30 时，「掉到 ≤29 条」才算真信号
> （30/30 的基线没有统计分辨率，需要更多样本才能定出触发点）。

## 怎么用

```yaml
metrics:
  - name: faithfulness
    baseline: 1.000
    noise: 0.000
    threshold: null   # 噪声为 0，不设连续阈值
    action: block
  - name: answer_relevancy
    baseline: 0.816
    noise: 0.040
    threshold: 0.73
    action: warn
  - name: context_precision
    baseline: 0.674
    noise: 0.152
    threshold: 0.36
    action: block
  - name: context_recall
    baseline: 0.950
    noise: 0.075
    threshold: 0.80
    action: block
```

> **必须写进报告的一句话**：这个阈值是在 n=20 的样本上估出来的，样本扩到 40–80 后要重算——样本量变了，最小可检测差异也变。
