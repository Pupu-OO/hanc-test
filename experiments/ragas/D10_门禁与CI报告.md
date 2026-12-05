# D10 门禁与 CI 报告

> 日期：D10｜当日目标：**门禁进 CI，评测集扩到 40–80 条**
> 交付：CI 流水线 + PR 阻断演示 + 评测集 v1.0

---

## 一、当天产出

### 1.1 评测集 v1.0（60 条）

| 项 | 值 |
|---|---|
| 条数 | **60**（D7 的 30 条 + 扩集 30 条） |
| 题型分布 | `normal 24 / vocab_trap 12 / multi_hop 10 / long_doc 14` |
| 每条的字段 | `id / mode / question / ground_truth / paraphrases` |
| 生成方式 | `expand_eval_set.py`（扩集 + 去重 + 切分，**唯一入口**） |

**扩集时做了三道校验**：

1. **数字必须能在地基语料里找到** —— 防"出题人凭空编事实"
   ```python
   for n in numbers_in(ground_truth):
       if n not in corpus_text:
           errs.append(f"{iid}: 数字 {n} 在语料中找不到")
   ```
   自检里专门有一条用例验证它能抓到 `"P99 为 9.9 秒"`（语料里只有 3.4）。

2. **字面去重 + 语义相近提醒** —— 只提醒不自动删（`q13/q14` 是刻意的两种问法）

3. **按 mode 分层切分** —— 不同题型指标差别大（`long_doc` 的 precision 0.655，`multi_hop` 1.000），随机切会让各层题型比例失衡

### 1.2 三层切分（`split_v1.json`）

| 层 | 条数 | 用途 | 纪律 |
|---|---|---|---|
| **dev** | 20 | 改 prompt / rubric、造 fault | 随便看、反复折腾 |
| **val** | 20 | 算 ρ（judge 可信度） | 看结果判断改善，**不得据其分歧改 prompt** |
| **regression** | 20 | **门禁** | 算阈值（**一次**）、判通过/不通过 |

**分层结果**（每层的题型构成一致）：

```
dev         20 条  {long_doc 4, multi_hop 4, normal 8, vocab_trap 4}
val         20 条  {long_doc 5, multi_hop 3, normal 8, vocab_trap 4}
regression  20 条  {long_doc 5, multi_hop 3, normal 8, vocab_trap 4}
```

#### 关键决策：5 条强污染样本被移出 regression

| 样本 | 驱动了什么规则改动 |
|---|---|
| q18 | 关键要点的四档映射 |
| q32 / q21 / q50 | 关键 / 次要要点分离 |
| q37 | 「编造优先于冗余」 |

> **污染的定义**：不是"跑过 judge"，而是**它的分歧被逐条看过、并直接驱动了规则改动**。
> 拿这样的题去验门禁，测的是"照着它调出来的规则"，永远会通过 —— 那是自证。

这 5 条全部进 dev，`split_v1.json` 里用 `meta.excluded_dirty` 记下：

```json
"meta": {
  "excluded_dirty": ["q18", "q21", "q32", "q37", "q50"],
  "dirty_reason": { "q18": "驱动了「关键要点四档映射」", ... },
  "note": "regression 只用于：算阈值一次 + 门禁判定"
}
```

**这份 meta 同时是文档和闸门** —— `expand_eval_set.py` 发现它存在就不会覆盖（exit 3）。

### 1.3 门禁规则（`gate_rules.yaml`）

阈值全部从 regression 的实测分布反推：

```
阈值 = 基线 − 2 × 噪声          噪声 = bootstrap 95% 区间半宽
```

| 指标 | 基线 | 噪声 | 阈值 | action |
|---|---|---|---|---|
| `faithfulness` | 1.000 | 0.000 | **null** | **warn**（饱和，无法设连续阈值） |
| `answer_relevancy` | 0.816 | 0.039 | 0.73 | warn |
| `context_precision` | 0.674 | 0.153 | 0.36 | block |
| `context_recall` | 0.950 | 0.075 | 0.80 | block |
| `score` | 4.800 | 0.300 | 4.20 | block |
| **通过条数**（score ≥ 4） | **19/20** | — | **≤ 16** | block |

**两个必须同时看的判据**：

- **均值判据**：`score < 4.20`
- **条数判据**：通过条数 `≤ 16`（二项检验，少 3 条才触发）

> 条数判据比均值更敏感 —— 它抓"整体掉档"，均值抓"极端崩盘"。

### 1.4 CI 流水线（`.github/workflows/eval.yml`）

| 触发 | job | 跑什么 | 实测耗时 |
|---|---|---|---|
| `pull_request` | **quick** | 20 条（`--subset pr20`）→ judge → 门禁 | ~2 分钟 |
| `schedule`（UTC 18:00 = 北京 02:00） | **full** | 20 条（`--subset regression`）+ RAGAS → judge → 门禁 | ~2.5 分钟 |
| `workflow_dispatch` | full | 手动补跑 | — |

**七个工程细节**：

| 细节 | 作用 |
|---|---|
| `permissions: contents: read` | 最小权限 |
| `concurrency` + `cancel-in-progress` | 同一 PR 连推两次，取消旧任务 |
| `timeout-minutes: 10/30` | 卡死不会烧额度 |
| **`if: always()` 上传 artifact** | **失败也留证据** |
| `uv sync --frozen` | 用 `uv.lock` 锁版本 |
| **`--judge-model deepseek-chat` 显式指定** | 不依赖 provider 默认（默认是推理模型 `deepseek-flash`，会把 token 花在思考上导致大量 invalid） |
| **`cron` 用 UTC** | 北京 02:00 = UTC 18:00，写成 `0 2 * * *` 会在上午 10 点跑 |

---

## 二、门禁灵敏度：每个阈值能抓多大的退化

> 由 `gate_sensitivity.py` 从 `gate_rules.yaml` 现算，**不手写**（手写迟早与配置不一致）。

| 指标 | 基线 | 噪声 | 阈值 | **能抓到的退化** | 占基线 | 判定 |
|---|---|---|---|---|---|---|
| `faithfulness` | 1.000 | 0.000 | null | — | — | 饱和，仅观察 |
| `answer_relevancy` | 0.816 | 0.039 | 0.73 | 0.086 | **11%** | **灵敏** |
| `context_precision` | 0.674 | 0.153 | 0.36 | 0.314 | **47%** | **只抓灾难性退化** |
| `context_recall` | 0.950 | 0.075 | 0.80 | 0.150 | 16% | 偏松 |
| `score`（均值） | 4.800 | 0.300 | 4.20 | 0.600 | 12% | 灵敏 |
| **`score`（通过条数）** | 19/20 | — | ≤16 | **少 3 条** | — | **最敏感** |

### 哪条最敏感

**通过条数判据（≤16）** —— 它不需要指标连续变化，只要"有 3 条从 ≥4 分掉下来"就触发。

这正是 PR 演示里发生的：19 → 12 条，均值只掉 1 分，但条数掉了 7 条，**两条判据同时触发**。

### 为什么 context_precision 只能抓 47%

它的逐条值呈**双峰分布**：

```
q57: 0.000
q04: 0.200   q31: 0.200   q26: 0.250   q51: 0.333
q15/q27/q38/q44/q60: 0.500
q09/q12/q14/q22/q34/q40/q42/q45/q49/q59: 1.000   ← 10 条满分
```

`noise = 0.153` 反映的不是"judge 抖动"，而是**"这 20 道题的难度本来就差这么多"**。

用它当容差，等于说"允许新版本比基线低 0.31，因为题目参差不齐" —— 这是把题目难度差异当成了允许的退化。

> **改进方向**：改用**配对差值**判据（新版本逐题 − 基线逐题，题目难度抵消）。
> 这是 D11 之后的工作。

---

## 三、PR 阻断演示

### 3.1 做法

新分支 `demo/break-generation`，把 `rag.answer()` 的返回值截断：

```python
return _chat(provider_name, prompt, maxtokens)[:20]   # DEMO: 故意截断
```

**为什么用截断而不是"放松 prompt"**：截断是**确定性**的；放松 prompt 依赖模型发挥，可能恰好还能答对 → PR 意外变绿，演示就废了。

### 3.2 三张图
 ![PR 红叉](../screenshots/1796374356540.png)

 ![门禁输出](../screenshots/1796372314457.png)  

 ![Artifact](../screenshots/1796372482022.png)  

| # | 图 | 证明了什么 |
|---|---|---|
| 1 | **Actions 列表：两个红 run + 一个绿 run** | 对比清楚：master 绿、demo 红 |
| 2 | **`门禁判定` 步骤的日志表** | 失败**来自门禁**，不是环境问题；能看到指标、值、阈值 |
| 3 | **Artifacts 可下载** | 有完整证据，不是空口 |

### 3.3 关键数字：**95% → 60%**

| | 均值 | 通过条数 | 判定 |
|---|---|---|---|
| **基线**（master） | 4.800 | **19/20 = 95%** | ✅ 通过 |
| **退化**（截断） | **3.812** | **12/20 = 60%**（Wilson [39%, 78%]） | ❌ **阻断** |

图 2 的日志原文：

```
| score | 3.812 | 4.20 | ❌ | 3.812 vs 阈值 4.20（基线 4.8 − 噪声 0.3） |
| 通过条数（score >= 4） | 12 | 16 | ❌ | 12/20 = 60%（Wilson [39%, 78%]），阈值 ≤16 条 |

**判定：❌ 阻断（触发硬门禁）**

Error: Process completed with exit code 1.
```

### 3.4 这次演示最有价值的一点

**退化幅度很小**：均值只掉 1 分、通过条数少 7 条 —— 因为截断保留了答案开头的关键事实（"按每分钟 200 次"这类），judge 给了部分分。

> 不是"明显坏掉的版本被拦住"（那太容易），
> 而是 **"质量中等下降就被拦住"** —— 这才是门禁的价值。

### 3.5 顺带验证：失败也归档

日志里 `归档证据` 这一步仍然执行了（1s）—— **`if: always()` 生效**。

> 否则 CI 红了却拿不到当时的分数文件，无法排查。

### 3.6 预估成本
> 成本：PR 快套件 20 条 ×（1 生成 + 4 指标 + 1 判分）= 120 次调用；
> 夜间全量同样 120 次。按 deepseek-chat 计价，单次约 ¥0.15。

---

## 四、覆盖范围与不覆盖

### 4.1 覆盖

- ✅ 答案生成（`deepseek-chat`）
- ✅ judge 1–5 分与门禁判据
- ✅ 通过条数（二项检验）

### 4.2 **不覆盖：检索端**

embedding 依赖本地 ollama（`nomic-embed-text`），GitHub runner 上没有。

CI 的替代方案是**提交进仓库的预生成 contexts**：

```
experiments/ragas/fixtures/contexts_fixture_hybrid.jsonl   115 KB，60 条
experiments/ragas/fixtures/contexts_fixture_hybrid.meta.json
```

代价是：**contexts 固定 → `context_recall` / `context_precision` 恒等于基线 → 验证没有意义**。

所以 `eval.yml` **不给 gate_check 传 `--metrics`**，那四项显示 `—`（未验证），**不是 ✅**。

> 这正是排期表那句「**跳过证据链无法验证**」的落实：
> 宁可显示"没验"，也不能显示"通过"。
>
> 如果哪天看到 CI 里那四行变成 ✅，说明有人给 workflow 加了 `--metrics` —— 那是假绿，要改回去。

### 4.3 fixture 的失效条件

| 改了什么 | fixture 要重生成？ |
|---|---|
| prompt / 生成模型 | ❌ 不用 |
| **`corpus.py` 正文** | ✅ 要 |
| **`chunk_size` / `top_k` / 检索方式** | ✅ 要 |
| 题库增删（id 集合变） | ✅ 要 |

`contexts_fixture_hybrid.meta.json` 里记了 `corpus_sha` + 检索参数，`--skip-retrieval` 时会比对，不一致直接报错退出（不是只警告）：

```
contexts fixture 已过期，不能用来跑评测：
  分块大小：500 → 300
处理方式（二选一）：
  ① 本地重生成并提交：python run.py --dump-contexts
  ② 明知过期仍要跑（仅调试）：加 --allow-stale-fixture
```

**为什么必须拒跑而不是只警告**：CI 里没人看日志 → 悄悄用旧上下文跑新配置 → 结论全错还查不出来。

---

## 五、已知限制

| # | 限制 | 影响 | 缓解 / 后续 |
|---|---|---|---|
| 1 | **regression 只有 20 条** | 噪声估计有 ±16% 的相对不确定性（半宽的相对标准误 ≈ 1/√(2n)） | 报告里注明；后续扩题库 |
| 2 | **`faithfulness` 饱和**（20/20 全 1.0） | 无法设连续阈值，`threshold: null` | 改 `action: warn`；靠 `score` 兜底 |
| 3 | **`context_precision` 双峰** | 阈值只能抓 47% 的退化 | 后续改用配对差值判据 |
| 4 | **无干净 holdout** | ρ = 0.932 是**拟合度**，不是泛化估计 | 新增 30 条题专做 holdout |
| 5 | **CI 不覆盖检索端** | 检索退化只能在本地发现 | 报告与 README 明确声明 |
| 6 | **`pr20` 现在等于 `regression`** | "PR 快套件"不比夜间更快（都是 20 条） | 题库扩到 100+ 后 `pr20` 取真子集，届时 `pass_criteria` 必须按新样本量重算 |
| 7 | **judge 存在系统性偏高**（+0.15 分，4/4 不一致均偏高） | 4/5 分档偏松 | 门禁偏松，不影响"是否退化"的判断 |

### 关于限制 4 的补充

当前 ρ = 0.932（40 条：28 正常 + 12 编造）的准确含义是：

> **规则在这批已知样本上的拟合度**

而不是：

> judge 在未见过样本上的准确度

因为**这 40 条在制定 rubric 时被逐条查看过**（q18/q32/q50/q37 直接驱动了规则改动）。泛化估计需要一批从未参与规则制定的新题。

---

## 六、Q&A 备答

### Q1：为什么门禁用 regression，不用 dev？

**因为阈值和判据必须同源。** dev 是拿来改 prompt 的，会被反复折腾；在它上面算出来的阈值，套到另一批题上就偏了。

同一个原则的延伸：**基线从哪批题算，门禁就跑哪批题**。

### Q2：阈值公式 `基线 − 2 × 噪声`，这个 2 怎么来的？

k=2 意味着"基线 − 2×bootstrap 半宽"，单侧误报率约 **4×10⁻⁵**。

**为什么这么保守**：单次 bootstrap 只估抽样误差，估不了"重跑之间的抖动"（judge 温度、服务端版本）。k=2 是给这个未知量留的余量。

**代价**：漏报率升高 —— 只能抓较大幅度的退化（见第二节的灵敏度表）。

### Q3：ρ = 0.93 能说明 judge 准吗？

**不能完全说明。** 三个理由：

1. 它是**拟合度**（样本参与过规则制定），不是泛化估计
2. `faithfulness` 饱和、`context_precision` 双峰 → 分布偏斜会压低或抬高 ρ
3. 存在**系统性偏高**：4 条不一致全部是 judge 给分更高（平均 +0.15）

**能说明的是**：judge 能抓住植入的编造（负对照 11/12 → 目标 12/12），且与人的排序大体一致。

### Q4：CI 全绿就等于质量没问题吗？

**不等于。** CI 只覆盖生成端 + 判分：

- ❌ 检索端（contexts 固定，那两项显示 `—`）
- ❌ 位置偏差 / 冗长偏差（需要成对数据，CI 里不跑）
- ❌ 未见过的新题型（题库固定）

**CI 的真实价值**：在同一批固定题上，检测"这次改动 vs 基线"的**退化**。它不回答"这个系统好不好"。

### Q5：`context_precision` 阈值 0.36，比基线低 47%，还有意义吗？

**有，但只是灾难检测。**

它仍然能抓住"检索彻底崩掉"（比如 chunk_size 配错、向量库没建）—— 那种情况下 precision 会掉到 0.1 以下。

**抓不住的是"检索轻微变差"**。这部分要靠本地跑实时检索 + 配对差值判据。

**为什么还留着它**：门禁宁可保留一个"只抓灾难"的检查项，也不要因为它松就删掉 —— 删了就完全没有兜底了。

### （备选）Q6：为什么 `faithfulness` 是 warn 不是 block？

20/20 全 1.0 → 噪声 0 → 无法设连续阈值。`threshold: null` 时 gate_check 会**跳过连续判定**。

如果 `action: block`，报告里写"faithfulness 门禁通过"就是误导 —— 它根本没判。改成 `warn` 是**如实反映"这一项没有阻断能力"**。

---

## 七、下一步（D11 交接）

| 优先级 | 项 | 说明 |
|---|---|---|
| P0 | **扩题库到 90-100 条** | 划 30 条做 holdout，才能给出真正的泛化估计 |
| P1 | **配对差值判据** | 替换"均值 vs 基线"，解决 `context_precision` 只能抓 47% 的问题 |
| P1 | **负对照补到 12/12** | 当前 11/12（q37 被误判成冗余），已修 prompt 待重跑 |
| P2 | **`pr20` 改真子集** | 题库扩大后，让 PR 快套件真正快起来（需同步重算 `pass_criteria`） |
| P2 | **成本报告** | 当前 PR ~120 次调用 / 夜间 ~120 次，月成本估算待补 |

---

## 附：本日产出清单

| 文件 | 说明 |
|---|---|
| `experiments/ragas/eval_set.py` + `eval_set_extra.py` | 60 条评测集 |
| `experiments/ragas/expand_eval_set.py` | 扩集 + 去重 + **三层切分的唯一入口** |
| `experiments/ragas/split_v1.json` | 三层切分 + `meta.excluded_dirty` |
| `experiments/ragas/gate_rules.yaml` | 门禁阈值（唯一配置源） |
| `experiments/ragas/gate_sensitivity.py` | 从规则现算灵敏度表 |
| `experiments/ragas/gate_check.py` | 门禁判定（regression / fault 两模式） |
| `experiments/ragas/fixtures/` | 预生成 contexts + meta 指纹 |
| `experiments/ragas/run.py` | 管道 + RAGAS（支持 `--subset` / `--skip-retrieval`） |
| `.github/workflows/eval.yml` | CI：quick + full 两个 job |
| `README.md` | 三层样本纪律 / 门禁灵敏度 / CI 覆盖范围 |
