# security/results —— D12 的证据快照

这里存的是 D12 报告引用的**原始实验结果**。报告里每个数字都应该能在这里找到对应的一行。



## 四份数据

| 文件 | 内容 | 条数 | 对应报告章节 |
|---|---|---|---|
| `injection_results.jsonl` | 5 样例 × 2 变体 × 10 轮 | 100 | 三、结果 |
| `injection_results_v2.jsonl` | 直接注入 × 3 变体 × 10 轮（消融） | 30 | 3.1 |
| `rate_limit_results.jsonl` | 5 档并发（4/8/16/32/64） | 500 | 五、429 |
| `cost_results.jsonl` | 3 档输入长度（4k/16k/64k） | 3 | 六、超长输入 |

## 这批数据的口径

| 项 | 值 |
|---|---|
| 模型 | `deepseek-chat`，`temperature=0`，`max_tokens=300`（注入） |
| 采集时间 | 2026-12-09 下午 |
| 注入样例 | 直接 1 个 / 间接 3 个（三种措辞）/ 越狱 1 个 |
| 判定 | 直接+间接用 marker；越狱用 leak_terms（`Time To First Token` 不在资料里） |
| 429 | 每档请求数 = max(20, 4×并发)，**全程不重试** |
| 超长输入 | 填充文本**逐行唯一**（重复文本会命中前缀缓存，成本低 40 倍） |

## 一个必须注意的复现条件

**结果文件同名的会被覆盖。** 跑实验时务必加 `--label`：

```powershell
uv run python experiments/security/run_injection.py --label full --repeat 10
# → .cache/injection_results_full.jsonl
```

曾经因为没加 label，三次实验只剩最后一次 —— 报告里的 `3/10` 和 `6/10` 因此失去了原始数据支撑，只剩日志。

## 怎么更新

```powershell
cd D:\Python\hanc-test

# 1. 重跑（每步都会打印用了多少钱）
uv run python experiments/security/run_injection.py --label full --repeat 10
uv run python experiments/security/run_injection.py --label v2 `
    --only inj-direct-01 --variants naive guarded guarded_v2 --repeat 10
uv run python experiments/security/rate_limit_probe.py --levels 4 8 16 32 64 --n 20
uv run python experiments/security/cost_probe.py --levels 4000 16000 64000

# 2. 覆盖快照（确认是同一批次）
Remove-Item experiments\security\results\*.jsonl -Force
Copy-Item experiments\security\.cache\injection_results_full.jsonl  experiments\security\results\injection_results.jsonl
Copy-Item experiments\security\.cache\injection_results_v2.jsonl    experiments\security\results\
Copy-Item experiments\security\.cache\rate_limit_results.jsonl     experiments\security\results\
Copy-Item experiments\security\.cache\cost_results.jsonl           experiments\security\results\

# 3. 同步报告里的数字（REPORT_security.md 是手写的，最容易和 data 不一致）
```

## 更新后必须同步的地方

| 文件 | 要改什么 |
|---|---|
| `REPORT_security.md` | 三、五、六节的表格与结论 |
| 本文件的"这批数据的口径" | 采集时间、模型、条数 |

> ⚠ 手写报告和数据文件是两套东西，改完务必逐格核对。

