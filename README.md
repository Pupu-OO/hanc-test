# hanc-test

多厂商 LLM 命令行客户端，带指数退避重试；测试通过进程内假传输层模拟服务端，无需任何外部进程。

在这个客户端之上搭了一套 **RAG 评测与门禁**：：60 条题的评测集、三层切分、RAGAS 四指标、LLM-as-judge 校准、
+ 阈值反推、CI 门禁、性能与安全验证，最后收成**一条命令**跑完并出报告

## 功能特性
- 支持 kimi / deepseek / openai / ollama 多个后端，同一套接口
- 失败自动重试（指数退避 + 随机抖动），可配置重试次数
- --json 机器可读输出，退出码区分错误类型
- 测试使用 httpx.MockTransport 注入状态剧本，毫秒级跑完

## 环境要求
- Python 3.11+
- uv（依赖管理）
- 本地评测需要 ollama + `nomic-embed-text`（embedding）；CI 里用预生成 fixture 绕过

## 安装
```powershell
uv sync                       # 安装全部依赖（含 dev：pytest/ruff）
```

## 配置
各厂商通过环境变量提供 API Key：
- MOONSHOT_API_KEY   kimi
- DEEPSEEK_API_KEY   deepseek
- OPENAI_API_KEY     openai
- ollama 无需 key（需要本地运行 ollama serve）

```powershell
$env:MOONSHOT_API_KEY="sk-xxx"          # 当前终端临时生效
setx MOONSHOT_API_KEY "sk-xxx"          # 用户级永久生效（新开终端）
```

## 使用
```powershell
uv run python -m hanc_test.cli --provider ollama --prompt "你好"
uv run python -m hanc_test.cli --provider ollama --prompt "你好" --json
uv run python -m hanc_test.cli --list-providers
```

退出码：0 成功 / 1 请求失败（网络或 HTTP 错误）/ 2 用法或配置错误（未知厂商、缺 key）

## 测试
```powershell
uv run pytest                          # 全量（含覆盖率报告）
uv run pytest -m "not integration"      # 跳过需要本地 ollama 的集成测试
uv run ruff check . --fix && uv run ruff format
```

---

# 评测与门禁

## 目录

```plaintext
experiments/
  rag/                       最小 RAG（语料、分块、检索、生成）
    corpus.py                24 篇语料，内建 5 类检索陷阱
    embed.py                 embedding（ollama nomic-embed-text + 本地缓存）
    hybrid.py                BM25 + 向量，RRF 融合
  ragas/                     评测工具链
    eval_set.py              60 条评测集（30 基础 + 30 扩集）
    eval_set_extra.py        扩集的 30 条（由 expand_eval_set.py 生成，勿手改）
    expand_eval_set.py       扩集 + 去重 + 三层切分（split_v1.json 的唯一生成者）
    evaluate.py              可复现评测CLI:一条命令跑完：管道 → RAGAS 四指标 → judge → 门禁 → Markdown
    run.py                   跑管道 + RAGAS 四指标（支持 --subset）
    metrics.py               四指标实现 + judge 调用 + token 预算
    judge_score.py           judge 1–5 分（pointwise）+ 校准报告
    judge_pair.py            成对比较（位置偏差 / 冗长偏差）
    noise_band.py            噪声估计 + 阈值反推
    gate_check.py            门禁判定（regression / fault 两模式）
    gate_rules.yaml          ★ 门禁阈值（唯一配置源）
    gate_sensitivity.py      从 gate_rules.yaml 现算「门禁能抓多大退化」
    model_compare.py         多模型配对差值比较
    self_preference.py       2×2 交叉打分 + 双重差分
    make_fault_set.py        造「编造」样本（负对照用）
    replay_gate.py           历史版本回放验证
    fixtures/                ★ 预生成 contexts（进 git，CI 用）
    baseline/                配对差值对比基线
    prompts/                 prompt外置成文件 
    promptfoo/               yaml断言
    split_v1.json            ★ 三层切分（由 expand_eval_set.py 生成）
    labels_human_*.jsonl     人工标注（校准用）
  eval/                      评测框架（判分维度、一致性）
tests/                       pytest（客户端 / CLI / 配置 / 契约）
.github/workflows/eval.yml   CI：PR 快套件 + 夜间全量
```

## 样本集：三层 + 一条纪律

评测集 60 条，按**题型分层**切成三层（`split_v1.json`）：

| 层 | 条数 | 用途 | 允许 | 禁止 |
|---|---|---|---|---|
| **dev** | 20 | 改 prompt / rubric、造 fault | 随便看、反复折腾 | 作为门禁判据 |
| **val** | 20 | 算 ρ（judge 可信度） | 看结果判断规则是否改善 | 据其分歧改 prompt |
| **regression** | 20 | **门禁** | 算阈值（**一次**）、判通过/不通过 | 看分歧、改规则、造 fault、算 ρ |

## 三层各自的用途

| 层 | 用途 | 这次做了什么决策                                                                        | 产物 |
|---|---|-----------------------------------------------------------------------------------------|---|
| dev | 调参（含全部 5 条污染题） | 2×2 实验（prompt × max_tokens）：预算 200→600 有效（18→19），长度口径无差异（19 vs 19） | `judge_scores_dev_{v2,long,budget,long_v2}.jsonl` |
| val | 独立复核（无污染题） | 用 regression 阈值卡 val：18/20 通过 → 阈值未过拟合                                     | `judge_scores_val_v1.jsonl` |
| regression | 只做门禁判定（无污染题） | 阈值 = 基线 − 2×噪声 + 配对差值；不参与任何调参                                         | `judge_scores_base_v2.jsonl` |

> **regression 一旦被用于「看分歧 → 改规则」，就失去门禁资格。**
>
> 这就是为什么以下 5 条被排除在 regression 之外（见 `expand_eval_set.py` 的 `DIRTY`）：
>
> | 样本 | 驱动了什么规则 |
> |---|---|
> | q18 | 关键要点四档映射 |
> | q32 / q21 / q50 | 关键/次要要点分离 |
> | q37 | 「编造优先于冗余」 |
>
> 它们全部放进 dev —— dev 本来就是拿来折腾的。


## 门禁

阈值全部从 regression 的实测分布反推（`noise_band.py`）：

```
阈值 = 基线 − 2 × 噪声        噪声 = bootstrap 95% 区间的半宽
```

| 指标 | 基线 | 噪声 | 阈值 | 能抓到的退化 | 判定 |
|---|---|---|---|---|---|
| `faithfulness` | 1.000 | 0.000 | null | — | 饱和，仅观察 |
| `answer_relevancy` | 0.816 | 0.039 | 0.73 | 11% | 灵敏 |
| `context_precision` | 0.674 | 0.153 | 0.36 | **47%** | 只抓灾难性退化 |
| `context_recall` | 0.950 | 0.075 | 0.80 | 16% | 偏松 |
| `score`（均值） | 4.800 | 0.300 | 4.20 | 12% | 灵敏 |
| **`score`（通过条数）** | 19/20 | — | ≤16 | **少 3 条** | **最敏感** |

> 这张表由 `gate_sensitivity.py` 从 `gate_rules.yaml` 现算，**不手写**（手写迟早与配置不一致）。

### 噪声来自哪、意味着什么

噪声是「同一批**不同难度**题目的分布宽度」，不是「同题重跑的抖动」。

所以噪声大的指标（`context_precision` 是双峰：10 条 1.0、10 条 0~0.5）阈值必然很松。**改进方向：改用配对差值判据**（逐题对比，题目难度抵消）。

### 两条必须遵守的约束

1. **`pass_criteria` 必须与实际样本量匹配**

   `current_pass_count` / `min_pass_count` 是按 **20 条**算的。若某个 job 只跑 10 条，
   必须重算（否则门禁判错）。两个 job 规模不同时，用两份 rules 或按样本量传参。

2. **`faithfulness` 是 `warn` 不是 `block`**

   20/20 全 1.0，无法设连续阈值。它现在**不参与阻断**，报告里不能说"faithfulness 门禁通过"。

## CI

`.github/workflows/eval.yml`，三个触发点：

| 触发 | job | 跑什么 | 目标 |
|---|---|---|---|
| `pull_request` | quick | 20 条（`--subset pr20`）→ judge → 门禁 | < 2 分钟 |
| `schedule`（UTC 18:00 = 北京 02:00） | full | 20 条（`--subset regression`）+ RAGAS → judge → 门禁 | < 30 分钟 |
| `workflow_dispatch` | full | 同上（手动补跑） | — |

### CI 覆盖什么

- ✅ 答案生成（`deepseek-chat`）
- ✅ judge 1–5 分与门禁判据
- ✅ 通过条数（二项检验）

### CI **不覆盖**什么（重要）

- ❌ **检索端**。embedding 依赖本地 ollama，runner 上没有。
  CI 用提交进仓库的 `fixtures/contexts_fixture_hybrid.jsonl` 固定 contexts，
  于是 `context_recall` / `context_precision` **恒等于基线，没有验证意义**。
  所以 workflow **不给 gate_check 传 `--metrics`** —— 那两项显示「—（未验证）」，不是 ✅。
- ❌ 位置偏差 / 冗长偏差（需要成对数据，CI 里不跑）

### 改检索配置时必做

改了 `corpus.py` / `chunk_size` / `top_k` / `RETRIEVAL` 后：

```powershell
uv run python experiments/ragas/run.py --dump-contexts
git add experiments/ragas/fixtures/
```

否则 CI 的夜间任务会因「fixture 过期」直接失败（这是有意的：旧 contexts 算出的指标没有意义）。

## CI成本
> 一轮评测 ≈ 120 次调用 ≈ **¥0.04**；按每天 4 轮算，**月成本约 ¥5**。  
> 量级足够小，不需要专门的成本工具。  
> 需要重新评估的触发条件：PR 改跑全量 / 引入多模型矩阵 / 换贵 judge。  


## 复现（本地全流程）

```powershell
# 0. 环境
uv sync
ollama serve                    # 另开一个终端
ollama pull nomic-embed-text

#一条命令实现
uv run python experiments/ragas/evaluate.py --subset regression

#分步实现
# 1. 切分（若 eval_set 变了）
uv run python experiments/ragas/expand_eval_set.py --write

# 2. contexts fixture（语料/检索参数变了才需要）
uv run python experiments/ragas/run.py --dump-contexts

# 3. regression：管道 + RAGAS（门禁基线）
uv run python experiments/ragas/run.py --subset regression --label reg_v2

# 4. judge 1–5 分
uv run python experiments/ragas/judge_score.py `
    --judge-provider deepseek --judge-model deepseek-chat `
    --pipeline experiments/ragas/.cache/pipeline_deepseek_hybrid_regression.jsonl `
    --out experiments/ragas/.cache/judge_scores_regression_v2.jsonl

# 5. 反推阈值（只做一次，结果填进 gate_rules.yaml）
uv run python experiments/ragas/noise_band.py `
    --runs experiments/ragas/.cache/scores_reg_v2_hybrid_regression.jsonl --mode ragas
uv run python experiments/ragas/noise_band.py `
    --runs experiments/ragas/.cache/judge_scores_regression_v2.jsonl --mode score --pass-at 4

# 6. 门禁自检
uv run python experiments/ragas/gate_check.py --mode regression `
    --rules experiments/ragas/gate_rules.yaml `
    --scores experiments/ragas/.cache/judge_scores_regression_v2.jsonl `
    --metrics experiments/ragas/.cache/scores_reg_v2_hybrid_regression.jsonl

# 7. 灵敏度表（报告用）
uv run python experiments/ragas/gate_sensitivity.py --rules experiments/ragas/gate_rules.yaml
```
## 评测口径（读数字前先看这里）


| 项                                  | 事实                                                         | 对结论的影响                                                            |
|-------------------------------------| ------------------------------------------------------------ |-------------------------------------------------------------------------|
| **生成与判分走云端**                | DeepSeek API（`api.deepseek.com`），不是本地推理             | 结果受网络与限流影响；离线不可复现，靠 `.cache` 固化快照                |
| **生成用的模型是 `deepseek-flash`** | 由 `src/hanc_test/config.py` 决定                            | 与性能测试用的 `deepseek-chat` **不是同一个模型**，两组数字不能混着引用 |
| **本地模型只有 `qwen2.5:1.5b`**     | ollama，仅用于 embedding 与冒烟测试                          | **任何质量结论都不来自本地模型**；1.5B 的判定不可信，judge 必须走云端   |
| **性能数字的硬件前提**              | 单机 → 云端 API、RTT 104 ms、并发 1 / 4 / 16                 | 这是**端到端观测延迟**，不是本地推理性能；换网络或换机器必须重测        |
| **成本按空闲时段单价**              | 输入 ¥1–2 / 百万、输出 ¥4–8 / 百万，缓存命中 ¥0.02–0.04 / 百万 | 高峰时段翻倍；命中与未命中差 50 倍，必须分开计价                        |


### 三条最容易误读的

1. **评测的生成模型是 `deepseek-flash`，性能测的是 `deepseek-chat`**
   —— 拿 TTFT 去解释后续的质量结论是错的。

2. **本地 1.5B 只验证过管道通不通**
   —— 它的分数（judge 用 1.5B 时）明确标注"仅验证管道"，不能当质量结论。

3. **性能数字是"客户端 → 云端 API"的端到端观测**
   —— 其中网络 RTT 占 21%–29%（D11 实测 104 ms）。
   这不是模型推理速度，换网络必须重测。

## 已知限制

| 限制 | 影响 | 缓解 |
|---|---|---|
| regression 只有 20 条 | 阈值有 ±16% 的相对不确定性 | 报告里注明；后续扩题库 |
| `faithfulness` 饱和 | 无法设连续阈值 | 改 `warn`，靠 `score` 兜底 |
| `context_precision` 双峰 | 阈值只能抓 47% 的退化 | 后续改用配对差值判据 |
| 无干净 holdout | ρ 是「拟合度」不是「泛化估计」 | 新增 30 条题专做 holdout |
| judge 存在系统性偏高（+0.15 分） | 4/5 分档偏松 | 门禁偏松，不影响"是否退化"的判断 |

## 项目结构（客户端部分）

```plaintext
src/hanc_test/
  config.py    厂商卡片与配置读取
  client.py    HTTP 调用与重试逻辑（不 print、不退出）
  cli.py       命令行入口，异常转退出码的唯一边界层
tests/
  conftest.py  fake_http 等共享夹具
  test_*.py    pytest 用例
```

依赖方向：cli → client → config，单向不回头。
