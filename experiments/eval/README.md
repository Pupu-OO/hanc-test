# D5 评测集与一致性校验 —— 执行说明

一页看完：这套文件各自干什么、按什么顺序跑、出错先看哪里。

## 文件职责

| 文件 | 作用 | 依赖 |
|---|---|---|
| `build_evalset.py` | 20 条（D4） + 10 条（D5 新增） → **30 条正式评测集**，补上 `difficulty` / `tags` / `scoring` | 只依赖 `samples.jsonl` + `data/` |
| `new_samples.jsonl` | D5 新增的 10 条：时间日期 3、拒答 3、边界 2、格式陷阱 2 | — |
| `scorers.py` | **两个正交维度**（content 内容 / format_ok 格式）× 6 种题型，全项目唯一的判分入口 | 纯标准库 |
| `ANNOTATION_GUIDE.md` | 标注规范：三档定义、六条通用原则、分类口径、10 条边界案例 | — |
| `annotate.py` | 人工盲标工具：题目 / 期望 / 模型回答并排，输入 `1` `0.5` `0`，每条立即落盘 | `evalset_v1.jsonl` + `results/` |
| `rule_labels.py` | 用两把合成尺子批量打分 → 标签文件 + `scores_detail.jsonl` | `scorers.py` |
| `kappa.py` | 一致性指标：**Cohen's kappa + Gwet's AC1**（后者专治全对时的退化） | 纯标准库 |
| `analyze_diff.py` | 分歧明细：人工 vs 规则不一致的样本，按题型聚合 + 判断谁更宽 | `labels_*` |
| `calibrate.py` | **尺子校准（负对照）**：人为污染正确答案，看尺子能否抓出。模型全对时唯一可用的证据 | `scorers.py` |
| `report.py` | 出 Markdown 报告，第 6 节同列 **kappa / AC1 / 校准捕获率** 三件证据 | 以上全部 |

## 执行顺序（五步）

```powershell
cd D:\Python\hanc-test

# ① 生成 30 条评测集（不需要 API key）
uv run python experiments/eval/build_evalset.py
#   预期：总条数 = 38 / 六类样本齐备 / 难度分布 8-18-12

# ② 确认实验 runner 没问题（不发请求、不花钱）
uv run python experiments/run.py --dry-run
#   预期：预检通过：20 条样本 × 5 版；longctx 渲染长度 lc01=886 lc02=769 lc03=878

③ 跑实验（花钱，先 --limit 3 冒烟）
uv run python experiments/run.py --provider deepseek --limit 3 --run-id smoke-01
uv run python experiments/run.py --provider deepseek --run-id exp02-t0

# ④ 人工盲标 30 条（关键：此时不要看规则打分）
uv run python experiments/eval/annotate.py

# ⑤ 规则打分 + 尺子校准 + 三件证据一起出
uv run python experiments/eval/rule_labels.py
uv run python experiments/eval/calibrate.py        # 负对照：尺子能抓到多少污染
uv run python experiments/eval/analyze_diff.py     # 人工 vs 规则的分歧明细
uv run python experiments/eval/report.py           # 第 6 节同列 kappa / AC1 / 捕获率
```

## 为什么要三件证据

模型几乎全对时，人工标注也会全给满分，此时 **Cohen's kappa 必然退化为 0**（`pe ≈ po`）。
单看 kappa 会得出"尺子不可用"的错误结论。所以 `report.py` 第 6 节同时给三样：

| 证据 | 回答什么问题 | 退化时怎么办 |
|---|---|---|
| **kappa** | 尺子和人一致吗 | 退化则看 AC1 |
| **AC1**（Gwet） | 同上，但对分布偏斜不敏感 | 始终有效 |
| **校准捕获率** | 尺子能抓出多少人为污染 | **永远有效**，不依赖模型犯错 |

判门禁的标准：**AC1 ≥ 0.61 且 所有污染的捕获率 = 100%**。

## 怎么读结果

`rule_labels.py` 会打印两行分布，例如：

```
loose  分布: {1.0: 15, 0.5: 2, 0.0: 3}
strict 分布: {1.0: 2, 0.5: 2, 0.0: 16}
```

同一个回答，宽松尺子判 15 条对，严格尺子只判 2 条对。**这不是 bug，是两种判分哲学**：

- `loose` 回答内容对不对（容忍"解释型回答"、代码块、字段名改写）
- `strict` 内容对 **且** 格式合规（要求纯净 JSON、类型精确）

哪把能进 D10 的 CI 门禁，由 `kappa.py` 的输出决定：

| kappa | 结论 |
|---|---|
| ≥ 0.61 | 可以进门禁 |
| 0.41–0.60 | 只能做趋势观察，不能阻断 |
| ≤ 0.40 | 不可用，先改判分规则 |

## 三条标注纪律（写在 GUIDE 里，这里再强调）

1. **盲标**：标的时候不要看规则打分结果，否则你会不自觉对齐它，kappa 假高
2. **不看模型名**：不要因为"这是 1.5B"手松、因为"这是大模型"手紧
3. **一次标完 30 条再回头改**：中途改标准会让前后不一致，而且你分不清是标准问题还是执行问题

## 常见错误对照

| 报错 | 原因 | 解决 |
|---|---|---|
| `缺少 evalset_v1.jsonl` | 没跑 ① | 先 `build_evalset.py` |
| `没有找到模型回答` | `results/` 里没有对应 sample_id | 先跑 ③ |
| `预检失败：... 仅 N 字符` | `run.py` 用了 `s["input"]` 而不是 `build_prompt` | 用本目录配套的 `experiments/run.py` |
| `未知样本类型 'refuse'` | 用的是旧评分器 | 用本目录的 `eval/scorers.py`（已含 refuse 分支） |
| `ModuleNotFoundError: httpx` | 直接用了系统 python | 一律 `uv run python ...` |

## 目录结构

```
experiments/
├── data/                     longctx 三份素材
├── results/                  实验输出（JSONL，每行一条）
├── eval/
│   ├── ANNOTATION_GUIDE.md
│   ├── README.md             ← 本文件
│   ├── build_evalset.py
│   ├── new_samples.jsonl
│   ├── evalset_v1.jsonl      ← build 生成
│   ├── scorers.py
│   ├── annotate.py
│   ├── rule_labels.py
│   ├── kappa.py
│   └── labels_*.jsonl        ← 标注/打分产出
├── prompts.py                5 版 prompt
├── run.py                    实验运行器
├── samples.jsonl             D4 的 20 条
└── validate.py               T3/T4 校验
```
