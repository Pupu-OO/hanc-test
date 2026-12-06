# perf/results —— 提交进仓库的实测快照

这里存的是 **D11 采用的那一次实测**的逐请求原始数据，用来让报告里的每个数字都能追溯。

## 为什么它不在 `.cache` 里

| | `.cache/` | `results/` |
|---|---|---|
| 性质 | 本次运行的**临时产物** | 采用的**证据快照** |
| 进 git | ❌（`.gitignore` 挡住） | ✅ |
| 谁写 | `bench.py` 直接写 | 跑完手动拷进来 |
| 可重新生成 | 是（重跑就有） | **否**（依赖当时的网络与服务端状态） |

> 性能数据**不是确定性产物** —— 同样的代码，隔一小时跑就是另一组数。
> 所以"报告引用的那一批"必须固化成文件；否则半年后没人能复现那张表。

## 这批数据的口径

| 项 | 值 |
|---|---|
| 采集时间 | 2026-12-06 14:23–14:26（约 3 分钟，**同一批次**） |
| 模型 | `deepseek-chat`，`max_tokens=400`，输出约 175 chunk |
| 网络 RTT | **104 ms**（`--rtt` 探针 5 次中位） |
| 档位 | 并发 1 / 4 / 16，各 3 轮，**交错执行** |
| 每轮请求数 | 12 / 16 / 64（= max(12, 4×并发)，保证信号量真正生效） |
| 冷启动 | 6 次，每次独立进程、1 个请求 |
| 失败数 | 0 |

## 文件命名

```
perf_<label>.jsonl       逐请求原始数据（一条一个请求）
perf_<label>.meta.json   这一轮的元信息（wall / 并发 / n / 模型 / RTT / 时间）
```

**两份必须一起提交** —— 缺 `meta.json` 就算不出吞吐，`report_perf.py` 只能拿最大 e2e 兜底估算（会偏乐观，并且报告里会打警告）。

| label | 含义 |
|---|---|
| `c1_r1..r3` | 并发 1，第 1–3 轮 |
| `c4_r1..r3` | 并发 4 |
| `c16_r1..r3` | 并发 16 |
| `cold_1..6` | 冷启动第 1–6 次 |

## 怎么用它重生成报告

```powershell
# 全新 clone 上没有 .cache，直接读这份快照
uv run python experiments/perf/report_perf.py --cache experiments/perf/results --write
```

生成结果应与提交进仓库的 `PERFORMANCE_REPORT.md` 一致。

## 怎么更新这批数据

**不要直接改这里的文件。** 流程是：

```powershell
cd D:\Python\hanc-test

# 1. 清掉本地临时数据（不同批次的 RTT 不同，混在一起会串味）
Remove-Item experiments\perf\.cache\perf_* -Force

# 2. 冷启动 6 次（每次独立进程）
1..6 | ForEach-Object {
    uv run python experiments/perf/bench.py --cold --label "cold_$_"
}

# 3. 三档 × 3 轮，请求数自动按并发放大
uv run python experiments/perf/bench.py --rtt `
    --concurrency 1 4 16 --n 12 --repeat 3 --interleave --max-tokens 400

# 4. 覆盖快照（确认是同一批次后）
Remove-Item experiments\perf\results\perf_* -Force
Move-Item experiments\perf\.cache\perf_*.jsonl     experiments\perf\results\
Move-Item experiments\perf\.cache\perf_*.meta.json experiments\perf\results\

# 5. 重生成报告 + 同步结论报告里的数字
uv run python experiments/perf/report_perf.py --cache experiments/perf/results --write
```

## 更新后必须同步的地方

| 文件 | 要改什么 |
|---|---|
| `PERFORMANCE_REPORT.md` | 由脚本生成，直接覆盖 |
| `D11_性能验证报告.md` | **人工同步**：主表数字、发现、SLO 对照、假象复现数据 |
| `Performance_concept.md` | 第四节实测表 + 三句对照结论 |

> ⚠ 第 2、3 份是手写的，最容易和 `PERFORMANCE_REPORT.md` 不一致。
> 改完用「主表逐格比对」核对一遍（曾经把 `548` 抄成 `648`）。
