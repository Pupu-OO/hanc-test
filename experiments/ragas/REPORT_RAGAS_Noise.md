# 噪声区间与建议门禁阈值

> 数据：scores_ds_score_metrics_hybrid.jsonl
> 形态：单次结果（bootstrap 估计）　|　阈值公式：基线 − 2×噪声

> 阈值取 基线 − 2×噪声，单侧误报率约 4×10⁻⁵。 之所以这么保守：单次 bootstrap 只估抽样误差，
> 估不了重跑之间的抖动（judge 温度、服务端版本）， k=2 是给这个未知量留的余量。代价是漏报率升高——只能抓住大幅退化。

| 指标 | 均值 | n | 无效 | 95% 区间 | 噪声 | 噪声来源 | **建议阈值** |
|---|---|---|---|---|---|---|---|
| `faithfulness` | 0.978 | 30 | 0 | [0.944, 1.000] | 0.028 | 单次结果的 bootstrap 区间半宽 | **0.92**
|
| `answer_relevancy` | 0.838 | 30 | 0 | [0.808, 0.869] | 0.030 | 单次结果的 bootstrap 区间半宽 | **0.77**
|
| `context_precision` | 0.757 | 30 | 0 | [0.625, 0.868] | 0.121 | 单次结果的 bootstrap 区间半宽 | **0.51**
|
| `context_recall` | 0.944 | 30 | 0 | [0.856, 1.000] | 0.072 | 单次结果的 bootstrap 区间半宽 | **0.79**
|

## 怎么用

```yaml
metrics:
  - name: faithfulness
    baseline: 0.978
    noise: 0.028
    threshold: 0.92
    action: block
  - name: answer_relevancy
    baseline: 0.838
    noise: 0.030
    threshold: 0.77
    action: warn
  - name: context_precision
    baseline: 0.757
    noise: 0.121
    threshold: 0.51
    action: block
  - name: context_recall
    baseline: 0.944
    noise: 0.072
    threshold: 0.79
    action: block
```

> **必须写进报告的一句话**：这个阈值是在 n=30 的样本上估出来的，样本扩到 40–80 后要重算——样本量变了，最小可检测差异也变。
