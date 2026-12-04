# RAG 评测与 judge 校准（D7 + D8）

这个目录包含两天的产物，**共用一个 30 条评测集**：

| 部分   | 内容                                              | 交付物                            |
| ------ | ------------------------------------------------- | --------------------------------- |
| **D7** | RAGAS 四指标 + 失败分类                           | 评测报告 + 失败分类表             |
| **D8** | judge 校准（rubric / 打分 / 成对比较 / 三类偏差） | `RUBRIC.md` + 校准报告 + 偏差数据 |

D7 把 RAG 放到可量化的评测下；D8 转而校准**评测用的那把尺子**——
先证明尺子与人一致，测量结果才可信。

---

# 第一部分：D7（RAGAS 四指标）

把 D6 的 RAG demo 放到**可量化**的评测下：30 条问题 × 4 个指标，
输出「评测报告 + 失败分类表」。

## 任务拆解

排期表原文：**「RAGAS 跑通（judge 必须用云端）」**

| 序号 | 内容                                       | 工时   | 状态 |
| ---- | ------------------------------------------ | ------ | ---- |
| T1   | 评测集：30 条问题 + 标准答案，按题型打标   | 40 min | ✅    |
| T2   | 四指标实现（含 judge 封装、JSON 严格解析） | 90 min | ✅    |
| T3   | 跑管道 → 打分 → 存结果（两步可分别重跑）   | 40 min | ✅    |
| T4   | 报告 + 失败分类表                          | 40 min | ✅    |
| T5   | 失败样本按失效模式归类并给出下一步         | 30 min | ✅    |

## 四个指标分别在量什么

| 指标                | 环节       | 直觉                                   | 怎么算                                                       |
| ------------------- | ---------- | -------------------------------------- | ------------------------------------------------------------ |
| `faithfulness`      | **生成端** | 答案里的话，能否在上下文里找到依据     | 把答案拆成最小事实陈述 → 逐条判断是否被上下文支持 → 比例     |
| `answer_relevancy`  | **生成端** | 答案是否真的在回答这个问题             | 从答案**反向生成 3 个问题** → 与原问题算**向量相似度** → 均值 |
| `context_precision` | **检索端** | 召回的片段里，有用的占多少、排得前不前 | 逐片段判「是否有用」→ 算**平均精度（AP）**                   |
| `context_recall`    | **检索端** | 该有的信息，是不是都召回了             | 把标准答案拆成要点 → 逐条判断能否在上下文中找到 → 比例       |

### 两个容易抄错的地方

**① `answer_relevancy` 不是让 LLM 打分**
RAGAS 原文的做法是「反向生成问题 + 向量相似度」。原因：让 LLM 直接打「相关度 0.8」
会趋中（几乎都给 0.7–0.8），区分度极低；而向量相似度是客观量，可复现。

**② `context_precision` 必须按排序加权**
不是「相关片段数 / 总片段数」。召回 3 条里只有 1 条相关，
排第 1（AP=1.0）和排第 3（AP=0.33）的检索质量完全不同——后者说明检索器在瞎猜。

## 文件

| 文件                       | 作用                                                         |
| -------------------------- | ------------------------------------------------------------ |
| `eval_set.py`              | 30 条评测样本（normal 12 / vocab_trap 6 / multi_hop 5 / long_doc 7）+ 每条 1 条等价表述，带自检 |
| `metrics.py`               | 四指标 + judge 封装（模型覆盖/重试）+ **45 项离线自检**      |
| `run.py`                   | 管道 → 打分 → 汇总，两层缓存，写 `meta_<label>.json`         |
| `report.py`                | 报告 + 配置块 + 历史对照表 + 失败分类表                      |
| `.cache/meta_<label>.json` | 每次运行的配置快照（检索方式 / chunk_size / top_k / judge 模型） |
| `REPORT_ragas_<label>.md`  | 生成的报告                                                   |

## 用法

```powershell
cd D:\Python\hanc-test

# 0. 自检（不花钱，不需要 API key）
uv run python experiments/ragas/eval_set.py     # 30 条 + 等价表述校验
uv run python experiments/ragas/metrics.py      # 45 项自检

# 1. 正式跑（judge 必须云端；推荐非推理模型，避免思考 token 吃光预算）
uv run python experiments/ragas/run.py `
    --pipeline-provider deepseek --judge-provider deepseek `
    --judge-model deepseek-chat --label v3_hybrid

# 2. 出报告（会自动带上配置块与历史对照表）
uv run python experiments/ragas/report.py --judge deepseek --label v3_hybrid

# 只重打分（改了指标实现时，不要连管道一起重跑）
uv run python experiments/ragas/run.py --rescore --judge-provider deepseek --label v3_hybrid

# 改了评测集（含等价表述）→ 必须重跑管道，paraphrases 才会进 rows
uv run python experiments/ragas/run.py --force-pipeline --label v4_paraphrase
```

**`--label` 的作用**：决定缓存文件名（`scores_<label>.jsonl` / `meta_<label>.json`）。
每次迭代换个标签，报告里就会自动累积出对照表——这是判断「这次改动动了哪几个指标」的唯一依据。

### 成本

| 环节              | 调用次数     | 估算          |
| ----------------- | ------------ | ------------- |
| 管道（30 条问答） | 30           | ~0.04 元      |
| 四指标打分        | 30 × 4 = 120 | ~0.15 元      |
| **合计**          | **150**      | **约 0.2 元** |

（按 800 输入 token / 150 输出 token、输入 1 元/百万、输出 3 元/百万估算，
与排期表「120 次调用、几毛钱」吻合。）

## 本地实测（judge = 1.5B，**仅验证管道**）

```
faithfulness         1.000   (无效 0)
answer_relevancy     0.673   (无效 0)
context_precision    —       (无效 3)   ← 1.5B 给不出正确长度的数组
context_recall       1.000   (无效 0)
```

**这批数字不能作为结论**，理由与排期表写的「judge 必须用云端」一致：

- 1.5B 的判定噪声会盖过真实差异
- `context_precision` 全部 invalid：它要返回恰好 5 个布尔值，1.5B 稳定地只给 3 个
- 但**代码本身是对的**——45 项离线自检覆盖了 JSON 解析、AP 计算、布尔转换、空转识别与文档分组

这也正是「无效记 null 而不是 0」的意义：如果记 0，上面这行会显示
`context_precision ≈ 0.0`，看起来像「检索质量极差」，实际只是 judge 不配合。

## 失败分类判据

| 分类             | 判据                      | 归因      | 下一步                          |
| ---------------- | ------------------------- | --------- | ------------------------------- |
| F1/F4 检索未召回 | `context_recall < 0.5`    | 检索端    | 混合检索（BM25+向量）、查询改写 |
| F2 召回过载      | `context_precision < 0.5` | 检索→生成 | 压小 top-k、加一层重排          |
| F5 忠实性失效    | `faithfulness < 0.5`      | 生成端    | 改 prompt 约束、加引用校验      |
| 答非所问         | `answer_relevancy < 0.5`  | 生成端    | 检查 prompt 里的任务描述        |
| 轻度扣分         | 最低指标在 0.5–0.8        | —         | 记录，不必立刻动作              |
| 正常             | 可用指标均 ≥ 0.8          | —         | —                               |

**判据按优先级取第一个命中的**，保证一条样本只有一个归因，否则统计会重复计数。

## 与官方 `ragas` 库的差异（如实说明）

| 项                  | 本实现                              | 官方 ragas                                     |
| ------------------- | ----------------------------------- | ---------------------------------------------- |
| 依赖                | 只要 `httpx`（走项目已有的 client） | langchain + datasets + 一堆传递依赖（数百 MB） |
| `answer_relevancy`  | ✅ 反向生成 + 向量相似度             | 同                                             |
| `context_precision` | ✅ 平均精度（AP）                    | 同（另有 `context_precision_with_reference`）  |
| `faithfulness`      | ✅ claim 分解 + 逐条判定             | 同                                             |
| `context_recall`    | ✅ 要点覆盖                          | 同（实现细节是「按 ground truth 句子归因」）   |
| 数值可比性          | ❌ 与官方数值不保证一致              | 官方基准                                       |

**为什么不用官方库**：四个指标的计算逻辑是 D7 要学的东西，调用库只得到一个数字。
如果你需要「与论文/他人结果可比」，再装官方库跑一遍做对照即可——两者的
输入结构（question / answer / contexts / ground_truth）是一样的，换起来只改一个函数。

## 已修复的六个缺陷（附实测依据）

初版跑完 deepseek 后暴露出六个问题，全部已修。每条都附**当时的实测现象**——
没有现象的"优化"不可验证，也就不该写进文档。

| #    | 缺陷                                    | 当时的实测现象                                               | 修复                                                         | 依据                                                         |
| ---- | --------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 1    | **judge 的 token 预算与推理模型不匹配** | 16/30 条 `faithfulness` 无效，报错统一是 `finish_reason='length'` + `content` 为空；`max_tokens` 从 800 调到 2500，无效只从 30 降到 7 | `--judge-model` 覆盖模型 + 预算翻倍重试一次 + 可操作报错     | `deepseek-flash` 是推理模型，`reasoning_tokens` 也计入 `max_tokens`，输出预算被思考吃光 |
| 2    | **报告不可复现**                        | 三份报告标题都叫「D7 评测报告 v1」，头信息只有「样本 30 条；judge = deepseek」，无法判断是哪次迭代 | `run.py` 写 `meta_<label>.json`（检索方式/chunk_size/top_k/judge 模型/时间）；`report.py` 渲染配置块 + **历史对照表**；新增 `--label` | 报告和数据一度脱钩：14:25 的报告写着 5 个无效，14:50 的数据已是 0 个 |
| 3    | **`context_precision` 跨题型不可比**    | `long_doc` 只有 0.256–0.564，看似最差；实际是 d20 被切 3 片、一次召回 2 片，top-5 只剩 3 个位置给别的文档 | `group_by_doc()`：同一文档的多个片段合并成一段后再判、再算 AP | q24 的 5 个片段 → 4 篇文档；单位从「片段」统一为「文档」     |
| 4    | **`faithfulness` 给拒答打满分**         | q06/q17/q18：`context_recall=0.0` 但 `faithfulness=1.0`，检索全错却显示忠实性满分 | `is_no_answer()` 识别空转 → 记 `None` + 单独 `no_answer` 状态 + 报告加「空转」列 | 空转答案的 claim 天然被上下文支持（上下文确实没提），不排除就会掩盖检索失败 |
| 5    | **`answer_relevancy` 对改进不敏感**     | 三次迭代 0.853 / 0.831 / 0.860 几乎不动，同期 `context_recall` 从 0.544 涨到 0.944 | `METRIC_ROLE` 把它标为 `reference`；报告加「性质」列；「最短板」只在 `core` 里选 | 它的输入只有 question + answer，**完全不看 contexts**，测的是「答案像不像在回答问题」 |
| 6    | **判据与数据同源（循环论证）**          | `ground_truth` 几乎逐字抄自语料（「每分钟 200 次」「固定 3 次」），判据退化成字面比对，字面检索天然占优 | `PARAPHRASES`：30 条各补 1 条语义等价、措辞不同的表述；`reference_block()` 把它喂给 precision/recall 的 judge | prompt 里明确「上下文用不同措辞表达同一事实也算 covered」    |

### 修复过程中被抓到的三个 bug

这三个都是**不报错、只会让数字错**的类型：

1. **引用编号被当成「答案里有数字」的证据**
   `is_no_answer("资料未提及。[1][2][3]")` 返回 `False` —— 因为 `[1][2][3]` 里的数字
   被当作「模型给出了实质信息」。加 `CITE_RE` 剥掉引用标记后才判对。
   **若不修，整个空转检测（缺陷 4）是无效的**：deepseek 的答案几乎都带引用编号。

2. **分组兜底 id 让所有片段并成一组**
   没有 `context_ids` 时用 `f"#{i}"` 兜底，`split("#")[0]` 得到空串，
   所有片段都归到同一个空文档名下 → `group_by_doc` 永远只返回 1 组。
   改成 `chunk{i}#0` 才对。

3. **空转判据把「答对了但没数字」当成没回答**（靠写 `RUBRIC.md` 的锚点时抓到）
   旧判据是「含拒绝标记 + 无数字 → 空转」。但正确答案可以不含阿拉伯数字：

   ```
   q13: 资料未提及整体指标；检索命中用「召回@k」衡量：正确片段在前 k 条的比例  ← 答对了，k 是字母
   q19: 召回由张伟负责；张伟归谁管，资料未提及                                ← 答对一半
   ```

   实测被判为「空转」的 4 条**全是这种误判**，导致 `faithfulness` 把好样本排除、
   均值被抬到 1.000。
   新判据：含拒绝标记 **且** 无数字 **且** 一个参考要点都没沾到 → 才算空转
   （需要传入 `reference_block(item)` 一起判断）。修复后这 4 条恢复计入，空转数归 0。

## 仍然存在的限制

- **每条指标只调一次 judge**，没有多次采样取均值——所以无法区分"judge 抖动"和"真实差异"（成本×3）
- **没有实现 `context_precision_with_reference`**（需要显式的参考上下文列表）
- ~~**judge 的 rubric 散落在 4 个 prompt 里**~~ → **D8 已解决**：抽成了 `RUBRIC.md`（v1.2）
- **1.5B 无法胜任 judge**：`context_precision` 要求返回定长数组，它稳定失败；`faithfulness` 的 claim 分解也常返回空数组
- **等价表述只补了 1 条/题**：足以打断字面比对，但不足以覆盖真实用户的所有问法
- **`long_doc` 的 precision 仍偏低**（合并文档后约 0.5–0.6）：这是检索排序本身的问题，不是判据问题

---

# 第二部分：D8（judge 校准）

D7 算出的四个数字，只有在「尺子本身可信」的前提下才有意义。D8 就是校准这把尺子。

## 任务拆解

排期表原文：**「judge 校准（禁止用 1.5B）」→ 交付 judge 提示词 + 校准报告 + 偏差数据**

| #    | 内容                                                      | 产出                 |
| ---- | --------------------------------------------------------- | -------------------- |
| T1   | 抽 rubric（从 D7 的 4 个 prompt 提炼成独立文档）          | `RUBRIC.md` v1.2     |
| T2   | pointwise 打分 judge（1–5 分）+ 人工标注表生成 + Spearman | `judge_score.py`     |
| T3   | pairwise 比较 judge（正反序各跑一次）+ 位置偏差           | `judge_pair.py`      |
| T4   | 校准报告生成（CI / 逐条对照 / 三类偏差 / 门禁判定）       | `report_judge.py`    |
| T5   | 自我偏好检验（2×2 交叉打分 + 双重差分）                   | `self_preference.py` |
| T6   | 三类偏差汇总                                              | `REPORT_d8_bias.md`  |

## 文件

| 文件                 | 作用                                                         | 自检  |
| -------------------- | ------------------------------------------------------------ | ----- |
| `RUBRIC.md`          | 评分规范 v1.2：5 项硬检查 H1–H5 + 定分表 + 锚点库 + 档位使用检查 | —     |
| `judge_score.py`     | 1–5 分打分；`--make-template` 分层生成标注表；`--calibrate` 算 Spearman | 22 项 |
| `judge_pair.py`      | A/B 比较；`--degrade` 自动造劣化对照；`--report` 算翻转率    | 9 项  |
| `report_judge.py`    | 校准报告：配置块 + 逐条对照 + Spearman CI + 三类偏差 + 门禁判定 | 28 项 |
| `self_preference.py` | 自我偏好：2×2 矩阵 + DiD + bootstrap CI + 长度匹配版         | 12 项 |
| `REPORT_d8_bias.md`  | 三类偏差的完整结论（含对 D7 结论的修正）                     | —     |

## 用法

```powershell
cd D:\Python\hanc-test

# 0. 自检（不花钱）
uv run python experiments/ragas/judge_score.py --selftest     # 22 项
uv run python experiments/ragas/judge_pair.py  --selftest     # 9 项
uv run python experiments/ragas/report_judge.py --selftest    # 28 项
uv run python experiments/ragas/self_preference.py --selftest # 12 项

# 1. 生成分层标注表（按名次等距抽，保证梯度）
uv run python experiments/ragas/judge_score.py --make-template --n 30
# 2. 人工按 RUBRIC.md 填 score（盲标：不看 judge 结果、不看四指标）

# 3. judge 打分（非推理模型，避开思考 token 吃光预算）
uv run python experiments/ragas/judge_score.py `
    --judge-provider deepseek --judge-model deepseek-chat `
    --pipeline .cache/pipeline_deepseek_hybrid.jsonl

# 4. 算 Spearman + 出校准报告
uv run python experiments/ragas/judge_score.py --calibrate
uv run python experiments/ragas/report_judge.py

# 5. 位置偏差 + 冗长偏差
uv run python experiments/ragas/judge_pair.py `
    --a .cache/pipeline_kimi_dense.jsonl --b .cache/pipeline_kimi_hybrid.jsonl `
    --judge-model deepseek-chat --out .cache/pairs_kimi_dense_vs_hybrid.jsonl
uv run python experiments/ragas/judge_pair.py --report --out .cache/pairs_kimi_dense_vs_hybrid.jsonl

# 6. 自我偏好（四份交叉打分）
uv run python experiments/ragas/self_preference.py `
    --dd .cache/judge_scores_ds_judge_ds.jsonl `
    --dk .cache/judge_scores_ds_judge_kimi.jsonl `
    --kd .cache/judge_scores_km_judge_deepseek.jsonl `
    --kk .cache/judge_scores_km_judge_km.jsonl `
    --pipeline-d .cache/pipeline_deepseek_hybrid.jsonl `
    --pipeline-k .cache/pipeline_kimi_hybrid.jsonl
```

**成本**：一次完整校准约 0.3 元（30 条标注 + 4 组打分 + 30 对双向比较）。

## 核心结论（实测）

### 1. 一致性：ρ = 0.93，但分布退化

| 项             | 值                             |
| -------------- | ------------------------------ |
| Spearman ρ     | **0.9323**                     |
| 95% CI         | [0.84, 0.96]                   |
| 判定           | 强一致                         |
| **人工分布**   | {1:2, 2:2, 3:2, 4:1, **5:23**} |
| **judge 分布** | {2:5, 4:1, **5:24**}           |

**ρ 很强，但 77–80% 的样本同为 5 分** → ρ 主要由 6 条非满分样本决定。
`report_judge.py` 会把它判为「可阻断（需注明样本梯度不足）」而**不是**「可阻断发布」。

### 2. 三类偏差

| 偏差         | 数据                                                | 判定                                 |
| ------------ | --------------------------------------------------- | ------------------------------------ |
| **位置偏差** | 30 对，翻转 4 = **13.3%**                           | 需标注（10–25%）：约每 7 对判反 1 对 |
| **冗长偏差** | 有胜负 13 对中 **12 对判给更长方 = 92%**            | **严重超标**（rubric 明令禁止）      |
| **自我偏好** | DiD = **−0.03**，CI [−0.06, 0.00]；长度匹配后 0.000 | **未检出**                           |

### 3. 两个反直觉的发现

**① 长度匹配后，pairwise 的差异消失了**

```
全部 30 对：        A(dense)=3   B(hybrid)=13   平=14
一致 + 长度差≤20%：  A=0         B=1            平=11   ← 11/12 判平
```

之前用 pairwise 得出「hybrid 的答案更好」，但 hybrid 的答案长 40%。
**长度匹配后差异基本消失** → judge 分辨不出「更好」和「更长」。

**这修正了 D7 的一个结论**：

| D7 结论                                 | 是否成立                                |
| --------------------------------------- | --------------------------------------- |
| 混合检索把 `context_recall` 0.544→0.944 | ✅ 成立（recall 判材料覆盖，与长度无关） |
| 「hybrid 的**答案质量**更好」           | ❌ **不成立**（长度匹配后无差异）        |

**② pointwise 与 pairwise 的冗长偏差方向相反**

| 任务       | 冗长偏差                            |
| ---------- | ----------------------------------- |
| 1–5 分打分 | **惩罚**长答案（ρ = −0.32 ~ −0.48） |
| A/B 比较   | **偏爱**长答案（92%）               |

**同一把尺子，两个任务上偏差方向相反** → pointwise 与 pairwise 不能混用结论，
必须各写一套 prompt（`judge_score.py` / `judge_pair.py` 分开的原因）。

## 门禁判定（`report_judge.py` 的输出）

| 门禁级别                       | 条件                               | 本次       |
| ------------------------------ | ---------------------------------- | ---------- |
| （前提）judge 有区分度         | 档位 ≥3 且单档 ≤70%                | ❌ 退化     |
| 可阻断发布                     | ρ 下界 ≥0.8 · 位置 ≤10% · 有区分度 | ❌          |
| 可阻断（需注明梯度不足）       | ρ 下界 ≥0.8 · 位置 ≤10% · 但退化   | ❌          |
| 可阻断（位置偏差未测，需补齐） | ρ 下界 ≥0.8 · 未做成对比较         | — 已测     |
| **可做趋势观察**               | ρ 下界 ≥0.6 · 位置 ≤25%            | **✅ 当前** |
| 仅作参考                       | 其他                               | —          |

**判定用的是置信区间下界，不是点估计**——n=30 的区间宽约 0.12，
点估计高不代表可靠。`gate_of()` 会区分「未测」与「超标」——前者给"需补齐"档，
后者才降级。

## D8 的已知限制

- **n=30**：位置翻转率的 95% CI 约 ±12pp；DiD 的 CI 宽约 ±0.3 分
- **分布退化**：77–90% 同为 5 分 → 「未检出自我偏好」的检验力很低，只能排除 ≥0.5 分的偏好
- **DiD 的盲区**：若两家**对称地**偏袒自己，DiD 也是 0；需引入第三方标尺（1.5B）才能排除
- **单一标注者**：ρ 的分母里含人的判断，标注者自身抖动会压低 ρ 的上限
- **长度与质量共线**：只证明了"长度匹配后分不出差异"，没有证明"hybrid 的答案确实没有更好"
- **rubric 与 prompt 的一致性靠人工核对**，没有自动校验（对比：`metrics.py` 有 45 项自检）

## D8 修复过程中犯的三个错（值得留档）

1. **把「未测」当成「不合格」**：没有 pairs 文件时门禁直接判"仅作参考"，掩盖了 ρ 达标的事实。
   修法：`gate_of()` 加 `pos_measured` 三态。
2. **DiD 假设两家 judge 的长度敏感度相同**：实测不成立（ρ 从 −0.32 到 −0.48），
   未匹配版算出 −0.37 的"反向偏好"，长度匹配后归零。
   修法：`self_preference.py` 同时算匹配版，以匹配版为主判据。
3. **把「两家都认为 K 更好」误写成「各自偏袒对方」**：
   ΔD/ΔK 都是负数就被读成"互相谦让"，实际是**同一个方向**。
   修法：工具直接打印"谁评得更高"，并说明 DiD 看的是**差距差异**，不是分高者。

