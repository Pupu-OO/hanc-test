# 门禁回放

> 不复制数据，直接读 `.cache` 里的原文件；清单只记元信息与完整性指纹。

> 规则：`gate_rules.yaml`（sha `65401071f30d6959`）　|　版本 7 个
> 当前 prompt_sha `e1aa906aac4b5718`

| 版本 | judge | 可比? | 通过条数 | 均值 | 判定期望 | 实际判定 | 登记时 | 符合 |
|---|---|---|---|---|---|---|---|---|
| `ds_final_judge_score` | deepseek-chat | ✅ | 26/30 | 4.533 | pass | **通过** | 26 | ✅ |
| `ds_judge_ds_score` | deepseek-chat | ✅ | 27/30 | 4.567 | pass | **通过** | 27 | ✅ |
| `ds_judge_kimi_score` | deepseek-chat | ✅ | 28/30 | 4.767 | pass | **通过** | 28 | ✅ |
| `fault_injected` | deepseek-chat | ✅ | 16/30 | 3.167 | block | **拦** | 16 | ✅ |
| `kimi_judge_final` | kimi-k3.1-pro | ✅ | 26/30 | 4.533 | pass | **通过** | 26 | ✅ |
| `kimi_judge_ds_score` | kimi-k3.1-pro | ✅ | 27/30 | 4.567 | pass | **通过** | 27 | ✅ |
| `kimi_judge_kimi_score` | kimi-k3.1-pro | ✅ | 28/30 | 4.733 | pass | **通过** | 28 | ✅ |

**结果：符合 7 / 不符合 0 / 不可比 0**
