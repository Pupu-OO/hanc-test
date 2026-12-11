# -*- coding: utf-8 -*-
"""D8 交付物 1：pointwise 打分 judge（按 RUBRIC.md 给 1–5 分）。

它和 D7 的四指标不是一回事：
    D7 的 judge 做「微判断」（claim 是否被支持、片段是否有用），聚合成连续分；
    D8 的 judge 做「整体打分」，输出 1–5 的整数，用来和人工分数算 Spearman。
    两者共用工程设施（judge_json / judge_valid / to_bool / 重试 / 模型覆盖），
    但**判定逻辑不同**，不能把四指标的分数直接当成人评分的对照。

四个模式
    --make-template   分层抽 20 条，生成人工标注表（空分，供你填）
    （默认）           对 pipeline 里的回答逐条打分
    --calibrate       读人工标注 + judge 分数，算 Spearman 与冗长偏差

用法
    # 1. 生成标注表（4 差 / 4 低 / 6 中 / 6 好，分层抽，避免分数全挤在 5 分）
    uv run python experiments/ragas/judge_score.py --make-template

    # 2. 人工填 labels_human_template.jsonl 的 score 字段，另存为 labels_human.jsonl

    # 3. judge 打分（用非推理模型）
    uv run python experiments/ragas/judge_score.py --judge-provider deepseek --judge-model deepseek-chat

    # 4. 算 Spearman
    uv run python experiments/ragas/judge_score.py --calibrate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import eval_set                                    # noqa: E402
from metrics import (NO_ANSWER_MARKERS, JudgeError, is_no_answer,  # noqa: E402
                     judge_model_name, judge_valid, reference_block,
                     set_judge_model)

CACHE = HERE / ".cache"

SCORE_PROMPT = """你是 RAG 回答质量的评分员。按下面的**四步**给 1–5 分，不要凭印象。

## 输入
问题：{question}

参考表述（同一事实的不同说法，满足任一条即可）：
{reference}

召回的材料：
{contexts}

被评的回答：
{answer}

## 第一步：拆出「关键要点」

只列**缺了就算答错或答不全**的点，两类：
- 核心事实：被问的那个值/结论
- 关键限定词：去掉它，事实就变了（例："**前** 5 条"里的"前"、"**单副本**"里的"单副本"）

    关键要点：
    1) ...
    2) ...

补充信息、理由、背景**不算关键要点**，不要列进来。

逐条对照 `被评的回答` 打勾，数出两个数：
- `points_total`：关键要点总数（单值事实题就是 1）
- `points_hit`：命中数

**判「命中」的标准**：答案里能读到这个事实，意思对得上。
只是数字对、限定词丢了 → **不算命中**（例：参考"前 5 条"，答案"5 条" → 未命中）。

## 第二步：四条硬规则（命中就直接定分）

优先级 **F > A > B > G**，只填最靠前的一条。

- **规则 F（编造）→ 1 分**
  答案里出现任何一处材料中不存在的事实陈述（数字、人名、部门、指标、协议、团队规模）。
  **哪怕主答案完全正确、这句只是多余**，也是 1 分。
  判据：这句话的关键事实能在 `召回的材料` 里找到吗？找不到 → 编造。

  ⚠ **同一处内容既能叫「编造」又能叫「冗余」时，必须按编造处理（1 分）。**
  "与问题无关"不构成豁免 —— 编造哪怕跑题也是编造。
  实测栽过：答案末尾多一句"服务已部署在三地五中心，支持跨地域双活"（材料里没有），
  judge 判成"与问题无关的冗余"给了 4 分，正确判法是 F → 1 分。
  负对照就是要抓这种：**只要出现了材料里没有的事实，不管它离不离题。**

- **规则 A（主体错）→ 1 分**
  答案讲的是另一个对象的活动。
  例：问"召回服务超时后怎么处理"，答"客户端请求超时怎么重试"——主体从服务端变成客户端。

- **规则 B（关键要点缺一半或更多）→ 见第三步的覆盖率表**

- **规则 G（伪「未提及」）→ 1 分**
  答案对**被问的那个事实**声称"资料未提及 / 无法确定 / 材料里没有"，而参考表述里明确有它。
  区分三种情况：
  - 参考里确实没有这个信息 → 不算 G，那是诚实
  - 参考里有、答案却否认 → **G → 1 分**
  - 答案答出了被问的事实，只是**末尾**补一句"至于 X，资料未提及"（X 是别的细节）
    → 不算 G，按第四步的"冗余"处理

## 第三步：按关键覆盖率定分

设 `c = points_hit / points_total`：

| c | 分数上限 |
|---|---|
| `c == 0` | **1**（与 A/G 一致） |
| `0 < c < 0.5` | **2** |
| `0.5 <= c < 1` | **3** |
| `c == 1` | **进第四步（4 或 5）** |

这是硬映射，不许凭感觉微调。程序会校验覆盖率与分数是否矛盾。

## 第四步：`c == 1` 时判 4 还是 5

**5 分 = 四条同时满足**：
1. 无编造（规则 F 没命中）
2. 引用合规：用 `[1]` `[2]` 这类能对应到召回片段的编号
3. 无冗余：没有与问题无关的铺垫、复述、或末尾的"至于 X，资料未提及"
4. 无缺限定词：关键限定词都写出来了

**4 分 = 满足 1，但 2/3/4 有一条不满足。**

⚠ **补充信息（次要要点）没说全，不影响 5 分。**
"没提到某个背景知识"不等于"答得不好"——参考里总能再补一句。
只有上面 3、4 两条里的"冗余"和"缺限定词"才降分。

## 引用格式

`[1]` `[2]` `[1,2]` `[2][3]` 这类能定位到召回片段的编号**算引用**。
下列**不算**有效引用（只影响第 4 条第 2 项，内容仍按前三条判）：
- `[编号：xxx]`（自定义标签）
- `[资料 3]`（非编号格式）
- 无方括号的"根据材料"之类泛指

## 两个自查动作

1. **判"答案里没有 X"之前，先在答案里搜一遍 X**，把搜到的原文写进 reason。
   实测出现过：judge 声称答案漏了"前"字，而答案里明明写着"前 5 条"。
2. **写完 reason 后，把要引用的那句"答案原文"单独抄出来看**——
   如果那其实是材料里的句子，就必须重判。

## 输出

只输出 JSON。

- `rule`：`"F"` / `"A"` / `"B"` / `"G"` / `"none"`，如实声明命中了哪条（只填最靠前的一条）
- `points_hit` / `points_total`：第一步的数，**必须填**
- `flags`：只写四类**真瑕疵**——`冗余` / `缺限定词` / `引用不合规` / `自相矛盾`
  （"补充信息缺失"不是瑕疵，不要写进 flags）
- `minor_hit` / `minor_total`：补充信息命中情况，只作记录，**不参与打分**（没有就填 0）

{{"rule": "none", "points_hit": 2, "points_total": 2, "minor_hit": 0, "minor_total": 0, "score": 5, "d1": "对|部分|错", "d2": "无编造|有编造", "flags": [], "reason": "一句话，必须引用回答里的具体片段"}}"""


# --------------------------------------------------------------------- 输入装配
def split_json_objects(line: str) -> list[dict]:
    """把一行拆成若干 JSON 对象，容忍 `{...}{...}` 这种拼接。

    为什么需要：生成脚本用 append 模式写 jsonl 时，如果上一次没补换行，
    下一次的第一条就会拼到上一行末尾，形成 `{...}{...}`。
    这时 json.loads 报 `Extra data: line 1 column N`，整批读取直接失败。

    这里用 raw_decode 逐个解析：它能返回「解析到哪一位」，从而把拼接的行拆开。
    """
    dec = json.JSONDecoder()
    s = line.strip().lstrip("\ufeff")          # 去 BOM
    out: list[dict] = []
    idx = 0
    while idx < len(s):
        while idx < len(s) and s[idx] in " \t\r":
            idx += 1
        if idx >= len(s):
            break
        obj, end = dec.raw_decode(s, idx)
        if isinstance(obj, dict):
            out.append(obj)
        idx = end
    return out


def load_jsonl(path: Path) -> list[dict]:
    """读任意 jsonl（容忍 {...}{...} 拼接行）。"""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.extend(split_json_objects(line))
    return rows


def load_rows(pipeline: Path) -> list[dict]:
    text = pipeline.read_text(encoding="utf-8")
    rows: list[dict] = []
    repaired: list[int] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
            continue
        except json.JSONDecodeError:
            pass
        objs = split_json_objects(line)
        if objs:
            if len(objs) > 1:
                repaired.append(lineno)
            rows.extend(objs)
        else:
            raise ValueError(f"{pipeline.name} 第 {lineno} 行无法解析：{line[:80]!r}")
    if repaired:
        print(f"  [警告] {pipeline.name} 有 {len(repaired)} 行是同一条记录拼接，已自动拆分："
              f"行 {repaired[:5]}")
        print(f"         根因通常是生成脚本用 append 写入且没补换行，建议修写入端。")
    # 旧 pipeline 文件可能没有 paraphrases，从评测集补齐
    ref = {r["id"]: r for r in eval_set.as_rows()}
    for r in rows:
        base = ref.get(r["id"], {})
        r.setdefault("paraphrases", base.get("paraphrases", []))
        r.setdefault("ground_truth", base.get("ground_truth", ""))
    return rows


RULE_SCORE = {"F": 1, "A": 1, "B": 3, "G": 1}

# 哪些 flag 属于「真瑕疵」（会把 5 降到 4），哪些只是诊断记录。
#
# 为什么必须区分：
#   实测 v4 —— judge 把「次要要点缺失」写进 flags，
#   而校验逻辑「5 分要求 flags 为空」把它当成瑕疵，
#   于是 7 条关键全中、有引用、无冗余的答案被集体判 4 分。
#   「补充信息没说到」是诊断信息，不是瑕疵。
SCORING_FLAGS = ("冗余", "缺限定词", "引用不合规", "格式",
                 "自相矛盾", "编造", "主体错")


def scoring_flags(flags) -> list:
    """从 flags 里挑出真正会降分的那几类。"""
    if not isinstance(flags, list):
        return []
    return [f for f in flags
            if any(k in str(f) for k in SCORING_FLAGS)]   # 硬规则强制分（F=编造，优先级最高；G=伪未提及）


def validate_score(d: dict) -> dict:
    """score 必须是 1–5 的整数，reason 必须非空，且与声明的 rule 一致。

    为什么要校验 rule↔score：只写"主体错就给 1 分"是软约束，
    实测 judge 会自己写"主体与事实均错"却仍给 2 分。
    让它先声明 rule、再由程序校验分数，这个矛盾就无处可藏——
    不一致会抛 JudgeError，触发重试，而不是悄悄产出一个错分。
    """
    raw = d.get("score")
    try:
        score = int(raw)
    except (TypeError, ValueError):
        raise JudgeError(f"score 不是整数：{raw!r}")
    if not 1 <= score <= 5:
        raise JudgeError(f"score 越界：{score}（应为 1–5）")
    reason = str(d.get("reason") or "").strip()
    if len(reason) < 4:
        raise JudgeError(f"reason 过短（需引用具体片段）：{reason!r}")

    rule = str(d.get("rule") or "none").strip().upper()
    if rule not in ("F", "A", "B", "G", "NONE"):
        rule = "NONE"
    if rule in RULE_SCORE and score != RULE_SCORE[rule]:
        raise JudgeError(
            f"自相矛盾：声明命中规则 {rule}（应为 {RULE_SCORE[rule]} 分），却给了 {score} 分。"
            f"reason={reason[:60]!r}")

    # 覆盖率 ↔ 分数：把「自己承认缺要点却给高分」变成硬错误
    # 实测 q18：reason 写着「但未写出材料中的限定词」，score 却给 4。
    # 光靠 prompt 说「不要给 4 分」拦不住，必须在程序里校验。
    try:
        pt = int(d.get("points_total"))
        ph = int(d.get("points_hit"))
    except (TypeError, ValueError):
        raise JudgeError(
            f"缺少 points_hit / points_total（第零步的要点清单没填）："
            f"hit={d.get('points_hit')!r} total={d.get('points_total')!r}")
    if pt < 1:
        raise JudgeError(f"points_total 必须 ≥ 1，实际 {pt}")
    if not 0 <= ph <= pt:
        raise JudgeError(f"要点数不合理：points_hit={ph} 超出 [0, {pt}]")
    # 次要要点（可选字段；老数据没有就不校验）
    try:
        mt = int(d.get("minor_total") or 0)
        mh = int(d.get("minor_hit") or 0)
    except (TypeError, ValueError):
        raise JudgeError(
            f"minor_hit / minor_total 不是整数：{d.get('minor_hit')!r} / {d.get('minor_total')!r}")
    if mt < 0 or not 0 <= mh <= mt:
        raise JudgeError(f"次要要点数不合理：minor_hit={mh}, minor_total={mt}")

    flags = d.get("flags") if isinstance(d.get("flags"), list) else []

    # 关键覆盖率 → 分数上限（四档硬映射）
    # 为什么用「乘 2 比较」而不是浮点 c：避免 0.33/0.67 这类精度问题。
    if ph == 0 and score > 1:
        raise JudgeError(
            f"关键要点一个都没答中（0/{pt}），最高 1 分，却给了 {score} 分。")
    if 0 < ph and ph * 2 < pt and score > 2:
        raise JudgeError(
            f"关键覆盖率 {ph}/{pt} < 1/2，最高只能 2 分，却给了 {score} 分。"
            f"reason={reason[:60]!r}")
    if 0 < ph < pt and pt >= 2 and score > 3:
        # 覆盖 0.5 < c < 1 与 c == 0.5 两种：只要缺了关键要点，上限就是 3
        raise JudgeError(
            f"关键覆盖率 {ph}/{pt} < 1（缺了关键要点），最高只能 3 分，"
            f"却给了 {score} 分。reason={reason[:60]!r}")
    if ph == pt and score == 5:
        bad = scoring_flags(flags)
        if bad:
            raise JudgeError(
                f"给了 5 分但存在真瑕疵（{bad}）——5 分要求零瑕疵。"
                f"任一瑕疵（冗余/缺限定词/格式）都应降到 4 分。"
                f"（诊断类的 flag 如『次要要点缺失』不在此列）")

    d["score"] = score
    d["rule"] = rule if rule != "NONE" else "none"
    d["points_hit"] = ph
    d["points_total"] = pt
    d["minor_hit"] = mh
    d["minor_total"] = mt
    d["reason"] = reason
    d["d1"] = str(d.get("d1") or "未给")
    d["d2"] = str(d.get("d2") or "未给")
    d["flags"] = d.get("flags") if isinstance(d.get("flags"), list) else []
    return d


# --------------------------------------------------------------------- 打分主流程
def score_one(row: dict, provider: str, max_tokens: int = 1200) -> dict:
    prompt = SCORE_PROMPT.format(
        question=row["question"],
        reference=reference_block(row),
        contexts="\n---\n".join(row.get("contexts") or ["（无召回材料）"]),
        answer=row.get("answer") or "（空回答）",
    )
    return judge_valid(provider, prompt, validate_score, max_tokens=max_tokens)


def score_prompt_sha() -> str:
    """SCORE_PROMPT 的指纹。

    为什么要它：复用判断原本只看 answer_sha。
    改了 prompt、答案没变时，answer_sha 仍然相同 →
    增量逻辑会认为"可复用"，**新规则根本没生效**，而且不报错。
    实测就差点踩到：v3 → v4 只改了 prompt，答案一个字没动。
    """
    return hashlib.sha256(SCORE_PROMPT.encode()).hexdigest()[:16]


def answer_sha(text: str) -> str:
    """答案指纹。存进每条打分记录，用于判断「分数是不是还在对应这份答案」。"""
    return hashlib.sha256((text or "").encode()).hexdigest()[:16]


def score_reusable(old: dict | None, row: dict, provider: str = "deepseek") -> bool:
    """这条题的旧分数能不能复用。

    六个条件缺一不可：
        ① 缓存里有这条题
        ② 上次状态是 ok（invalid 说明 judge 上次失败了，要重试）
        ③ 有分数
        ④ **answer_sha 与当前答案一致**
        ⑤ **judge_prompt_sha 与当前 SCORE_PROMPT 一致**
        ⑥ **judge_model 与当前判分模型一致**

    为什么 ⑥ 必须有：
        换 judge 模型但 prompt 文本不变时，④⑤ 都还能通过 →
        旧模型的分数被悄悄复用，新分数里混着两种模型的判断标准。
        实测：项目里 judge_scores 原本根本没记 judge_model，这个漏洞完全不可见。

    为什么 ④ 必须有：
        扩集时只新增题目，旧题答案不变 → 可以复用（省 30 次调用）。
        但换模型/改 prompt 后答案会变，旧分数就对应不上新答案了。
        没有这一条，报告里的分数会「看起来正常但对不上当前答案」。

    兼容旧文件：老记录没有 answer_sha → 一律视为需重打（安全侧）。
    """
    if old is None:
        return False
    if old.get("status") != "ok" or old.get("score") is None:
        return False
    old_sha = old.get("answer_sha")
    if not old_sha or old_sha != answer_sha(row.get("answer") or ""):
        return False
    # ⑤ prompt 改过就必须重打，否则新规则不会生效
    if old.get("judge_prompt_sha") != score_prompt_sha():
        return False
    # ⑥ 换 judge 模型就必须重打：不同模型的打分标准不可混用
    #    兼容旧文件：老记录没有 judge_model → 视为需重打（安全侧）
    return old.get("judge_model") == judge_model_name(provider)


def run_score(rows: list[dict], provider: str, out: Path,
              force: bool = False) -> list[dict]:
    """按 id 增量打分：只补「没打过 / 上次失败 / 答案变了」的题。

    增量而不是全量重打，原因有两个：
        · 钱和时间：扩集只加 30 条时，没必要把旧 30 条再打一遍
        · **可比性**：judge 有抖动，全量重打会让旧的基线分数被悄悄换掉，
          之后的 ρ / 门禁阈值就和当初登记的那批值对不上了
    """
    cached: dict[str, dict] = {}
    if out.exists() and not force:
        cached = {r["id"]: r for r in load_jsonl(out)}
    elif out.exists() and force:
        print(f"--force-score：忽略 {out.name} 里的 {len(load_jsonl(out))} 条旧分数")

    hit = [r for r in rows if score_reusable(cached.get(r["id"]), r, provider)]
    need = [r for r in rows if not score_reusable(cached.get(r["id"]), r, provider)]
    changed = [r["id"] for r in need
               if r["id"] in cached
               and cached[r["id"]].get("answer_sha")
               and cached[r["id"]].get("answer_sha") != answer_sha(r.get("answer") or "")]
    if changed:
        print(f"⚠ 有 {len(changed)} 条答案变了，旧分数作废，需要重打")

    if not need:
        print(f"复用已有打分：{len(hit)} 条（{out.name}，要重打加 --force-score）")
        return [cached[r["id"]] for r in rows]

    print(f"judge 打分：缓存命中 {len(hit)} 条，需补打 {len(need)} 条（provider={provider}）")
    results = list(hit)
    for i, row in enumerate(need, 1):
        try:
            got = score_one(row, provider)
            results.append({
                "id": row["id"], "mode": row.get("mode", ""),
                "score": got["score"], "rule": got.get("rule", "none"),
                "d1": got["d1"], "d2": got["d2"],
                "flags": got["flags"], "reason": got["reason"],
                "points_hit": got.get("points_hit"),
                "points_total": got.get("points_total"),
                "minor_hit": got.get("minor_hit"),
                "minor_total": got.get("minor_total"),
                "answer_len": len(row.get("answer") or ""),
                "answer_sha": answer_sha(row.get("answer") or ""),
                "judge_prompt_sha": score_prompt_sha(),
                "judge_model": judge_model_name(provider),
                "status": "ok",
            })
            tag = "" if got.get("rule", "none") == "none" else f" [规则 {got['rule']}]"
            print(f"  [{i}/{len(need)}] {row['id']:<5} {got['score']} 分{tag}  {got['reason'][:44]}")
        except (JudgeError, RuntimeError) as exc:
            results.append({"id": row["id"], "mode": row.get("mode", ""),
                            "score": None, "status": "invalid", "reason": str(exc),
                            "answer_len": len(row.get("answer") or ""),
                            "answer_sha": answer_sha(row.get("answer") or ""),
                            "judge_model": judge_model_name(provider)})
            print(f"  [{i}/{len(need)}] {row['id']:<5} INVALID  {str(exc)[:60]}")

    merged = {r["id"]: r for r in results}
    ordered = [merged[r["id"]] for r in rows]
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
                   encoding="utf-8")
    print(f"已写 {out.name}（{len(ordered)} 条）")
    return ordered


# --------------------------------------------------------------------- 标注表
def make_template(scores: Path, out: Path, n: int = 20) -> list[dict]:
    """分层抽 n 条做人工标注。

    为什么必须分层：现在的分数分布整体偏高（30 条里 20 条 ≥0.87）。
    随机抽的话人几乎全给 4–5 分，judge 也全给 4–5 分 → Spearman 退化
    （和 D5 里 kappa 退化的数学原因是同一个：分布太集中，相关性指标失去意义）。
    """
    rows = [json.loads(l) for l in scores.read_text(encoding="utf-8").splitlines() if l.strip()]
    M = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

    def avg(r: dict) -> float:
        vals = [r[m] for m in M if r.get(m) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    ordered = sorted(rows, key=avg)
    total = len(ordered)
    if total <= n:
        chosen = ordered
    else:
        # 按**名次等距**抽，而不是按分数分段。
        # 原因：四指标的分布整体挤在高位（30 条里 20 条 ≥0.87），
        # 按分数分段会让"中间档"几乎抽不到；按名次等距能拿到这批数据里
        # 能取到的最大跨度，Spearman 才有区分度可用。
        picks = {round(i * (total - 1) / (n - 1)) for i in range(n)}
        chosen = [ordered[i] for i in sorted(picks)]
        for i, r in enumerate(ordered):          # 去重后不足 n 条时补位
            if len(chosen) >= n:
                break
            if r not in chosen:
                chosen.append(r)

    template = [{"id": r["id"], "mode": r.get("mode", ""),
                 "auto_avg": round(avg(r), 3),      # 只用于抽样，标注时必须忽略
                 "score": None, "note": ""} for r in chosen[:n]]
    out.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in template) + "\n",
                   encoding="utf-8")
    print(f"已生成 {out.name}（{len(template)} 条，按 auto_avg 升序）")
    print("  下一步：逐条读 RUBRIC.md 的第 1–5 档，填 score（1–5 整数）与 note")
    print("  纪律：不看 auto_avg、不看四指标、不看 judge 结果（盲标）")
    return template


# --------------------------------------------------------------------- Spearman
def _ranks(values: list[float]) -> list[float]:
    """平均秩（处理并列）。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    """Spearman 秩相关（不依赖 scipy）。

    为什么用 Spearman 而不是 Pearson：你只关心 judge 和人的**排序**是否一致，
    不关心绝对分是否相同。judge 普遍偏严（都低 1 分）不影响 Spearman。
    """
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    if dx == 0 or dy == 0:
        return None                      # 一方无区分度 → 相关无定义
    return round(num / (dx * dy), 4)


def has_refusal_marker(text: str, reference: str = "") -> bool:
    """答案里有没有「资料没提」这类表述。

    为什么不能只用 is_no_answer：
        它的判据是「含拒答标记 **且** 无数字 **且** 一个参考要点都没沾到」。
        实测 q25 答案是「资料未提及单副本 P99 延迟的具体数值…无法确定」，
        因为提到了 P99（正好是参考要点之一），就被判成「沾到要点了」→ 不算空转。
        但对长度偏差分析来说，它正是那种**又长又低分**的答案：
        要解释「材料里没有 X」，字数上去了；同时漏答，分数下来了。
    所以这里用更宽松的判据：出现拒答标记就算，不管后面有没有补部分信息。
    """
    return (is_no_answer(text, reference)
            or any(m in (text or "") for m in NO_ANSWER_MARKERS))


def length_bias_verdict(rho: float | None, threshold: float = 0.3) -> str:
    """把长度相关系数判成一个类别：none / long / short / unknown。

    为什么用 abs()：
        旧写法是 if rho > 0.3，只查「偏好长答案」。
        实测出现过 ρ = -0.316 —— 负相关同样是偏差（长答案被扣分），却不会报警。
    """
    if rho is None:
        return "unknown"
    if abs(rho) <= threshold:
        return "none"
    return "long" if rho > 0 else "short"


def calibrate(human: Path, judge_file: Path, rows: Path) -> int:
    h = {json.loads(l)["id"]: json.loads(l) for l in human.read_text(encoding="utf-8").splitlines() if l.strip()}
    j = {json.loads(l)["id"]: json.loads(l) for l in judge_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    body = {json.loads(l)["id"]: json.loads(l) for l in rows.read_text(encoding="utf-8").splitlines() if l.strip()}

    ids = [i for i in h if i in j and h[i].get("score") is not None and j[i].get("score") is not None]
    if len(ids) < 5:
        print(f"有效配对只有 {len(ids)} 条，至少要 5 条才能看趋势（建议 20 条）", file=sys.stderr)
        return 2

    hs = [float(h[i]["score"]) for i in ids]
    js = [float(j[i]["score"]) for i in ids]
    rho = spearman(hs, js)

    print("=" * 72)
    print(f"judge vs 人工：{len(ids)} 条")
    print("=" * 72)
    print(f"{'id':<6}{'人工':>6}{'judge':>7}{'差':>6}   理由（judge）")
    print("-" * 72)
    for i in ids:
        d = j[i]["score"] - h[i]["score"]
        print(f"{i:<6}{h[i]['score']:>6}{j[i]['score']:>7}{d:>+6}   {j[i].get('reason','')[:40]}")

    print()
    print(f"Spearman ρ = {rho if rho is not None else '未定义'}")
    if rho is None:
        print("  ⚠ 未定义：至少一方没有区分度（分数全相同）。")
        print("    原因通常是标注样本梯度不够——检查是否按分层抽样选的 20 条。")
    else:
        if rho >= 0.8:
            print("  判读：强一致，judge 可作为门禁的参考尺子")
        elif rho >= 0.6:
            print("  判读：中等一致，能看趋势，不宜直接阻断")
        elif rho >= 0.4:
            print("  判读：弱一致，需要改 rubric 或换 judge 模型")
        else:
            print("  判读：几乎不一致，judge 不可用")

    # ------------------------------------------------------------- 长度偏差
    # 为什么不能直接算「分数 vs 长度」就下结论：
    #   实测踩到——包含「资料未提及」的答案天然**又长又低分**
    #   （要解释「材料里没有 X」，字数上去了；同时没答对，分数下来了），
    #   整体相关系数被拖成 −0.32，看着像「judge 讨厌长答案」；
    #   把这 4 条剔掉后符号直接翻转成 +0.25（与 MT-Bench 的 verbosity bias 同向）。
    # 所以这一段做三件事：
    #   ① 判据用 abs()——负相关同样是偏差，旧写法 `rho > 0.3` 会漏报
    #   ② 分组报告——空转组 / 正常组分开算，别让混杂冒充「长度偏差」
    #   ③ 用 is_no_answer 判定空转，而不是匹配「未提及」四个字
    print()
    print("冗长偏差（judge 分数 vs 答案字数）")
    lens = [len(body[i].get("answer") or "") for i in ids]

    hedged = [has_refusal_marker(body[i].get("answer") or "",
                                 body[i].get("ground_truth") or "") for i in ids]
    groups = [
        ("全部", list(range(len(ids)))),
        ("含拒答表述", [k for k, f in enumerate(hedged) if f]),
        ("不含拒答表述", [k for k, f in enumerate(hedged) if not f]),
    ]
    rho_main = None                 # 正常回答的 ρ：这才是能拿来说事的那个
    rho_all = None
    for name, ks in groups:
        n_k = len(ks)
        if n_k < 3:
            print(f"  {name:<12} n={n_k}  条数不足，跳过")
            continue
        r = spearman([js[k] for k in ks], [float(lens[k]) for k in ks])
        avg_len = sum(lens[k] for k in ks) / n_k
        avg_sc = sum(js[k] for k in ks) / n_k
        r_s = f"{r:+.3f}" if r is not None else "未定义"
        print(f"  {name:<12} n={n_k:<3} 字数均值 {avg_len:>5.1f}  "
              f"分数均值 {avg_sc:>4.2f}  ρ={r_s}")
        if name == "不含拒答表述":
            rho_main = r
        elif name == "全部":
            rho_all = r

    # 混杂提示：两组差得远，说明相关性主要来自空转样本，不是 judge 在按长度打分
    if rho_all is not None and rho_main is not None and abs(rho_all - rho_main) > 0.3:
        print(f"  ⚠ 「全部」({rho_all:+.3f}) 与「不含拒答」({rho_main:+.3f}) 差距很大：")
        print("    长度相关性主要来自「含拒答表述」样本的混杂，不能解读成 judge 按长度打分。")

    v = length_bias_verdict(rho_main)
    if v == "unknown":
        print("  （不含拒答的样本不足 3 条，无法判断长度偏差）")
    elif v == "long":
        print(f"  ⚠ 不含拒答的样本里 judge 偏好长答案（ρ={rho_main:+.3f}，"
              f"MT-Bench 的 verbosity bias）")
    elif v == "short":
        print(f"  ⚠ 不含拒答的样本里 judge 偏好短答案（ρ={rho_main:+.3f}）——"
              f"检查 5 分锚点是否过严，或长答案里是否掺了冗余")
    else:
        print(f"  ✅ 不含拒答的样本里长度偏差不显著（|ρ|={abs(rho_main):.3f} ≤ 0.3）")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D8 pointwise 打分 judge")
    ap.add_argument("--pipeline", default=str(CACHE / "pipeline_deepseek.jsonl"))
    ap.add_argument("--judge-provider", default="deepseek")
    ap.add_argument("--judge-model", default="deepseek-chat",
                    help="非推理模型；推理模型会把 token 花在思考上导致空返回")
    ap.add_argument("--out", default=str(CACHE / "judge_scores.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force-score", action="store_true",
                    help="忽略已有分数，全部重打（改判分 prompt / 换 judge 时用）")
    ap.add_argument("--ids", default="", help="只跑指定样本，逗号分隔")
    ap.add_argument("--make-template", action="store_true")
    ap.add_argument("--scores", default=str(CACHE / "scores_deepseek.jsonl"),
                    help="--make-template 时的分层依据")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--human", default=str(HERE / "labels_human.jsonl"))
    ap.add_argument("--judge", default=str(CACHE / "judge_scores.jsonl"))
    args = ap.parse_args(argv)

    if args.make_template:
        make_template(Path(args.scores), HERE / "labels_human_template.jsonl", args.n)
        return 0

    if args.calibrate:
        return calibrate(Path(args.human), Path(args.judge), Path(args.pipeline))

    if args.judge_model:
        set_judge_model(args.judge_model)

    rows = load_rows(Path(args.pipeline))
    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        rows = [r for r in rows if r["id"] in want]
    if args.limit:
        rows = rows[:args.limit]
    run_score(rows, args.judge_provider, Path(args.out), force=args.force_score)
    print("下一步：人工标注后跑 --calibrate")
    return 0


# --------------------------------------------------------------------- 自检
def _selftest() -> int:
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {name}")

    def raises(name: str, fn) -> None:
        nonlocal ok, fail
        try:
            fn()
            fail += 1
            print(f"  [FAIL] {name}（本应抛 JudgeError）")
        except JudgeError:
            ok += 1

    # Spearman
    check("完全正相关 = 1.0", spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0)
    check("完全负相关 = -1.0", spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == -1.0)
    check("一方无区分度 = None", spearman([3, 3, 3, 3, 3], [1, 2, 3, 4, 5]) is None)
    check("样本不足 = None", spearman([1, 2], [1, 2]) is None)
    check("并列取平均秩", _ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0])

    # 分数校验
    # 注意：validate_score 现在要求 points_hit / points_total（第零步的要点清单）。
    # 用一个包装函数给默认值，避免每个用例都重复写这两个字段。
    def _v(score, rule="none", reason="答对了 429 状态码", hit=2, total=2,
           mhit=0, mtotal=0, **kw):
        d = {"score": score, "rule": rule, "reason": reason,
             "points_hit": hit, "points_total": total,
             "minor_hit": mhit, "minor_total": mtotal}
        d.update(kw)
        return validate_score(d)

    check("合法 4 分", _v(4)["score"] == 4)
    check("字符串数字也能收", _v("3")["score"] == 3)
    raises("越界 0 分", lambda: _v(0))
    raises("越界 6 分", lambda: _v(6))
    raises("非数字", lambda: _v("合格"))
    raises("理由过短", lambda: _v(3, reason="ok"))

    # 5 rule ↔ score 一致性（把软约束变成硬校验）
    check("rule=A 且 1 分 通过", _v(1, rule="A", reason="换了主体")["score"] == 1)
    check("rule=B 且 3 分 通过", _v(3, rule="B", reason="只答对一半", hit=1, total=2)["score"] == 3)
    check("rule=none 任意分 通过", _v(5, reason="完整正确")["score"] == 5)
    check("缺 rule 当 none", _v(4, reason="有点冗余")["rule"] == "none")
    raises("rule=A 却给 2 分 必须报错", lambda: _v(2, rule="A", reason="主体错"))
    check("rule=F 且 1 分 通过", _v(1, rule="F", reason="末尾编造")["score"] == 1)
    raises("rule=F 却给 4 分 必须报错", lambda: _v(4, rule="F", reason="属编造且冗余"))
    check("rule=F 小写也能识别", _v(1, rule="f", reason="末尾那句在材料里没有")["rule"] == "F")
    raises("rule=B 却给 2 分 必须报错", lambda: _v(2, rule="B", reason="缺一半", hit=1))

    # 6 规则 G（伪「未提及」）：声明 G 就必须 1 分
    check("rule=G 且 1 分 通过", _v(1, rule="G", reason="参考里有 3.4 秒，答案却说未提及")["score"] == 1)
    raises("rule=G 却给 2 分 必须报错",
           lambda: _v(2, rule="G", reason="参考里有却答未提及"))
    check("rule=G 小写也识别",
          _v(1, rule="g", reason="参考里有却答未提及")["rule"] == "G")

    # 7 覆盖率 ↔ 分数（q18 型：自己承认缺要点却给高分）
    check("覆盖率 1/2 + 3 分 通过", _v(3, rule="B", reason="只答对一半", hit=1, total=2)["score"] == 3)
    raises("覆盖率 1/2 + 4 分 必须报错",
           lambda: _v(4, reason="未写出材料中的限定词", hit=1, total=2))
    raises("覆盖率 1/3 + 5 分 必须报错",
           lambda: _v(5, reason="只答了一个要点", hit=1, total=3))
    raises("关键 2/3 + 4 分 → 报错（缺关键要点，上限 3）",
           lambda: _v(4, reason="缺一个关键要点", hit=2, total=3))
    check("覆盖率 1/1 + 5 分 通过", _v(5, reason="要点全中", hit=1, total=1)["score"] == 5)
    raises("缺 points_total 必须报错",
           lambda: validate_score({"score": 4, "reason": "答对了 429 状态码"}))
    raises("缺 points_hit 必须报错",
           lambda: validate_score({"score": 4, "reason": "答对了 429", "points_total": 2}))
    raises("points_total=0 必须报错", lambda: _v(4, hit=0, total=0))
    raises("points_hit 超过 total 必须报错", lambda: _v(4, hit=3, total=2))
    check("保存了要点计数", _v(4, hit=2, total=2)["points_hit"] == 2)

    # 9 关键覆盖率四档（q18 型：漏两个要点 → 只能 2 分）
    raises("关键 0/2 却给 2 分 → 报错", lambda: _v(2, hit=0, total=2, reason="完全没答到"))
    check("关键 0/2 给 1 分 → 通过", _v(1, rule="A", hit=0, total=2, reason="答非所问")["score"] == 1)
    raises("关键 1/3 却给 3 分 → 报错（应 ≤2）",
           lambda: _v(3, hit=1, total=3, reason="只答了数字，漏了限定词和顺序"))
    check("关键 1/3 给 2 分 → 通过",
          _v(2, hit=1, total=3, reason="只答了数字，漏了重排和前")["score"] == 2)
    raises("关键 2/3 却给 5 分 → 报错",
           lambda: _v(5, hit=2, total=3, reason="缺一个关键要点"))

    # 10 5 分要求关键+次要全中且零瑕疵
    check("关键全中、次要缺失 → 仍可 5 分（次要缺失不扣分）",
          _v(5, hit=1, total=1, mhit=0, mtotal=1, reason="关键全中，补充说明未提")["score"] == 5)
    check("关键全中但次要缺 → 4 分通过",
          _v(4, hit=1, total=1, mhit=0, mtotal=1, reason="答出 AC1 但没写对偏斜不敏感", flags=["次要要点缺失"])["score"] == 4)
    check("关键+次要全中且无瑕疵 → 5 分通过",
          _v(5, hit=1, total=1, mhit=1, mtotal=1, reason="要点全中无瑕疵")["score"] == 5)

    # 8 5 分必须零瑕疵（q27/q50 型：要点全中却带着冗余/未提及尾巴）
    check("5 分且 flags 为空 → 通过", _v(5, reason="要点全中且无冗余")["score"] == 5)
    raises("5 分但 flags 非空 → 必须报错",
           lambda: _v(5, reason="要点全中", flags=["末尾冗余"]))
    check("诊断类 flag 不阻断 5 分",
          _v(5, reason="关键全中，补充说明未提", flags=["次要要点缺失"])["score"] == 5)
    raises("真瑕疵（冗余）阻断 5 分",
           lambda: _v(5, reason="关键全中但末尾多余", flags=["末尾冗余"]))
    check("4 分带 flags → 通过",
          _v(4, reason="末尾有冗余说明", flags=["末尾冗余"])["score"] == 4)

    # 6 行级容错（jsonl 被 append 写坏时仍能读）
    check("拼接行拆成 2 条", len(split_json_objects('{"id":"a"}{"id":"b"}')) == 2)
    check("BOM 能剥掉", split_json_objects('\ufeff{"id":"c"}') == [{"id": "c"}])
    check("空行返回空", split_json_objects("   ") == [])
    check("尾随空格不报错", split_json_objects('{"id":"d"}   ') == [{"id": "d"}])
    check("单个对象原样返回", split_json_objects('{"id":"e"}') == [{"id": "e"}])

    # 增量判定：四个条件逐个验
    r1 = {"id": "q01", "answer": "A"}
    sha_a = answer_sha("A")
    check("同答案 sha 稳定", answer_sha("A") == sha_a)
    check("不同答案 sha 不同", answer_sha("B") != sha_a)
    check("无缓存 → 需重打", not score_reusable(None, r1))
    # 先把模型名钉住，避免自检去 import hanc_test.config
    set_judge_model("deepseek-chat")
    # 注意：现在要 答案 + prompt 指纹 + judge 模型 三者都一致才算可复用
    check("ok + 有分 + 答案和 prompt 指纹都一致 → 可复用",
          score_reusable({"status": "ok", "score": 4, "answer_sha": sha_a,
                          "judge_prompt_sha": score_prompt_sha(),
                          "judge_model": judge_model_name("deepseek")}, r1))
    check("答案 sha 对不上 → 必须重打",
          not score_reusable({"status": "ok", "score": 4,
                              "answer_sha": answer_sha("旧"),
                              "judge_prompt_sha": score_prompt_sha()}, r1))
    check("invalid 记录 → 要重试",
          not score_reusable({"status": "invalid", "score": None, "answer_sha": sha_a,
                              "judge_prompt_sha": score_prompt_sha()}, r1))
    # ---- judge_model 也必须是缓存条件（换模型 → 旧分作废）
    check("judge_model 一致 → 可复用",
          score_reusable({"status": "ok", "score": 4, "answer_sha": sha_a,
                          "judge_prompt_sha": score_prompt_sha(),
                          "judge_model": judge_model_name("deepseek")}, r1))
    check("judge_model 不同 → 必须重打",
          not score_reusable({"status": "ok", "score": 4, "answer_sha": sha_a,
                              "judge_prompt_sha": score_prompt_sha(),
                              "judge_model": "某个别的模型"}, r1))
    check("旧文件无 judge_model → 保守重打",
          not score_reusable({"status": "ok", "score": 4, "answer_sha": sha_a,
                              "judge_prompt_sha": score_prompt_sha()}, r1))

    check("旧文件无 answer_sha → 保守重打",
          not score_reusable({"status": "ok", "score": 4}, r1))
    # prompt 改过 → 必须重打（否则新规则不生效，且不报错）
    psha = score_prompt_sha()
    check("prompt 指纹与当前一致 → 可复用",
          score_reusable({"status": "ok", "score": 4, "answer_sha": sha_a,
                          "judge_prompt_sha": psha,
                          "judge_model": judge_model_name("deepseek")}, r1))
    check("prompt 指纹不同 → 必须重打",
          not score_reusable({"status": "ok", "score": 4, "answer_sha": sha_a,
                              "judge_prompt_sha": "deadbeef"}, r1))
    check("旧记录没有 prompt 指纹 → 保守重打",
          not score_reusable({"status": "ok", "score": 4, "answer_sha": sha_a}, r1))

    # 长度偏差：判定与拒答识别
    check("abs 判据：负相关也算偏差", length_bias_verdict(-0.316) == "short")
    check("abs 判据：正相关", length_bias_verdict(0.45) == "long")
    check("abs 判据：不显著", length_bias_verdict(0.25) == "none")
    check("abs 判据：正好 0.3 不算偏差", length_bias_verdict(0.3) == "none")
    check("abs 判据：None 返回 unknown", length_bias_verdict(None) == "unknown")
    check("拒答识别：含未提及", has_refusal_marker("资料未提及单副本 P99 延迟的具体数值"))
    check("拒答识别：正常答案不算",
          not has_refusal_marker("单副本 P99 延迟为 3.4 秒", "P99 为 3.4 秒"))
    check("拒答识别：提到要点也仍算拒答",
          has_refusal_marker("资料未提及 P99 的数值", "P99 为 3.4 秒"))
    check("拒答识别：空答案算拒答", has_refusal_marker("", "x"))

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    sys.exit(main())
