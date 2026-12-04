# -*- coding: utf-8 -*-
"""D7 交付物：RAGAS 四指标的实现。

为什么自己实现而不是 pip install ragas：
    1. ragas 会拉 langchain + datasets + 一堆传递依赖（数百 MB），
       而本项目只需要四个指标的计算逻辑
    2. **指标怎么算出来**才是 D7 要学的东西。调用库只得到一个数字，
       自己实现才知道每个数字背后是一次 prompt、一次解析、一次聚合
    3. 解析失败必须能被识别（invalid），库的默认行为往往是静默给 0

四个指标分别衡量哪一环（这是面试必问）：

    ┌─────────────┬────────────┬──────────────────────────────┐
    │ 指标         │ 环节       │ 直觉                          │
    ├─────────────┼────────────┼──────────────────────────────┤
    │ faithfulness       │ 生成端 │ 答案的话，能否在上下文里找到依据    │
    │ answer_relevancy   │ 生成端 │ 答案是否真的在回答这个问题          │
    │ context_precision  │ 检索端 │ 召回的片段里，有用的占多少、排得前不前 │
    │ context_recall     │ 检索端 │ 该有的信息，是不是都召回了          │
    └─────────────┴────────────┴──────────────────────────────┘

两个实现要点（也是 RAGAS 论文的做法，容易抄错的地方）：
    · answer_relevancy **不是**让 LLM 打「相关度分」，
      而是让 LLM 从答案反向生成问题，再算与原问题的**向量相似度**。
      理由：让 LLM 直接打分容易趋中（都给 0.7），向量相似度是客观量。
    · context_precision 要按**排序加权**（AP 样式），
      不是简单算「相关片段/总片段」。召回 3 条里 1 条相关，
      排第 1 和排第 3 的价值完全不同。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RAG_DIR = Path(__file__).parent.parent / "rag"
sys.path.insert(0, str(RAG_DIR))

from embed import embed_one  # noqa: E402

JSON_RE = re.compile(r"\{.*\}", re.S)

# judge 的模型覆盖。推理模型会把 max_tokens 消耗在思考上，
# 导致 finish_reason='length' 且 content 为空 —— 换非推理模型是最直接的修法。
# 例：set_judge_model("deepseek-chat")
JUDGE_MODEL: str | None = None

# 「空转」标记：答案只是在说「资料里没有」，而不是在回答问题。
# 这类答案的 claim 天然被上下文支持（因为上下文确实没有那条信息），
# 会给 faithfulness 打满分，从而掩盖检索失败。
NO_ANSWER_MARKERS = ("资料未提及", "未提及", "没有提及", "资料未明确",
                     "未明确给出", "未给出", "无法确定", "无法回答",
                     "不知道", "查不到", "无相关信息")
NUM_RE_ANSWER = re.compile(r"\d+(?:\.\d+)?")
# 引用编号 [1] / [1,2] / [2][3] —— 它不是「答案里给了数字」的证据，判空前必须剥掉
CITE_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


class JudgeError(RuntimeError):
    """judge 返回不可解析时抛出，由调用方记成 invalid，不能当成 0 分。"""


def set_judge_model(model: str | None) -> None:
    """覆盖 judge 使用的模型名（不改项目的 config.py）。"""
    global JUDGE_MODEL
    JUDGE_MODEL = (model or None)


# 这些模型的 content 字段会被思考 token 吃空（finish_reason='length'），
# 不能当 judge —— 实测 dev_v1 上 faithfulness 8/20 因此失效。
REASONING_MODEL_HINTS = ("flash", "reasoner", "-r1", "thinking", "k3.1", "o1", "o3")


def judge_model_name(provider_name: str) -> str:
    """返回**实际会用到**的 judge 模型名（考虑 set_judge_model 覆盖）。"""
    if JUDGE_MODEL:
        return JUDGE_MODEL
    from hanc_test.config import get_provider
    return getattr(get_provider(provider_name), "model", "unknown")


def looks_like_reasoning(model_name: str) -> bool:
    m = (model_name or "").lower()
    return any(h in m for h in REASONING_MODEL_HINTS)


def _judge_provider(provider_name: str):
    """取 provider；若设了 JUDGE_MODEL，则替换其中的 model 字段。"""
    from hanc_test.config import get_provider
    prov = get_provider(provider_name)
    if not JUDGE_MODEL or getattr(prov, "model", None) == JUDGE_MODEL:
        return prov
    try:
        import dataclasses
        return dataclasses.replace(prov, model=JUDGE_MODEL)
    except (TypeError, ValueError):
        cls = type(prov)
        return cls(prov.name, JUDGE_MODEL, prov.api_key, prov.base_url)


def reference_block(item: dict) -> str:
    """把标准答案与等价表述拼成一段，供 precision / recall 的 judge 使用。

    给 judge 看多种说法，是为了让「措辞不同但语义相同」的回答/片段也被算对，
    避免评测退化成字面比对（那会让 BM25 天然占优，形成循环论证）。
    """
    refs = [item.get("ground_truth") or ""]
    refs.extend(item.get("paraphrases") or [])
    refs = [r.strip() for r in refs if r and r.strip()]
    if not refs:
        return "（无参考表述）"
    if len(refs) == 1:
        return refs[0]
    return "\n".join(f"- {r}" for r in refs)


def _ref_tokens(reference: str) -> set[str]:
    """从参考表述里抽关键 token（中文二元组 + 数字）。"""
    toks: set[str] = set()
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", reference or ""):
        toks.update(run[i:i + 2] for i in range(len(run) - 1))
    toks.update(re.findall(r"\d+(?:\.\d+)?", reference or ""))
    return toks


def is_no_answer(text: str, reference: str = "") -> bool:
    """判断答案是不是「空转」：只在说资料里没有，没给出任何实质信息。

    为什么必须拿参考答案一起判：
        早期版本只看「含拒绝标记 + 没有数字」，于是把
        「资料未提及整体指标；检索命中情况用『召回@k』衡量：正确片段出现在前 k 条的比例」
        判成了空转 —— 它其实**答对了**，只是答案里没有阿拉伯数字（k 是字母）。
        实测踩到的 4 条「空转」全是这种误判，导致 faithfulness 把好样本排除了。

    现在的判据：
        含拒绝标记 **且** 没有任何数字 **且** 一个参考要点都没沾到 → 才算空转。
    """
    body = (text or "").strip()
    if not body:
        return True
    if not any(m in body for m in NO_ANSWER_MARKERS):
        return False

    body_wo_cite = CITE_RE.sub("", body)
    if NUM_RE_ANSWER.search(body_wo_cite):
        return False                     # 给了数字，说明提供了实质信息

    ref_toks = _ref_tokens(reference)
    if not ref_toks:
        return True                      # 没有参考答案可比，按纯文本判断
    return not any(t in body_wo_cite for t in ref_toks)


def judge_json(provider_name: str, prompt: str, max_tokens: int = 800) -> dict:
    """让 judge 输出 JSON 并解析。解析失败就抛 JudgeError，绝不返回 {}。"""
    try:
        from hanc_test.client import chat_full
        from hanc_test.config import get_provider
    except ModuleNotFoundError:
        raise SystemExit("无法导入 hanc_test，请在项目根目录用 uv run 运行")

    prov = _judge_provider(provider_name)
    budgets = [max_tokens, max_tokens * 2]      # 第二次重试把预算翻倍
    last_finish = None
    last_completion = None
    for mt in budgets:
        model, _ = chat_full(prov, prompt, backoff=0.5, jitter=0.1,
                             temperature=0.0, max_tokens=mt)
        text = (model.text or "").strip()
        if text:
            return parse_json_block(text)
        last_finish = getattr(model.choices[0], "finish_reason", None)
        usage = getattr(model, "usage", None)
        last_completion = getattr(usage, "completion_tokens", None)
        # 只有「被长度截断」才值得重试；其他原因（内容过滤等）直接报错
        if last_finish != "length":
            break

    # 区分两种失败：token 花在思考上（推理模型）vs 真的什么都没产出。
    # 这个区别决定该「加预算」还是「换模型」——实测两种都出现过。
    if last_completion:
        raise JudgeError(
            f"judge 返回空内容，但 completion_tokens={last_completion}："
            f"token 全花在思考上了（推理模型）。\n"
            f"  已尝试预算 {budgets}（finish_reason={last_finish!r}）。\n"
            f"  修法：① 换非推理模型（deepseek-chat）；"
            f"② 或把预算提到 3000+ 并确认 reasoning_effort=low 生效")
    raise JudgeError(
        f"judge 返回空内容且 completion_tokens=0（finish_reason={last_finish!r}，"
        f"已尝试预算 {budgets}）。\n"
        f"  这不是预算问题——模型什么都没产出，检查内容过滤或 provider 配置。")


def parse_json_block(text: str) -> dict:
    """从 judge 输出里抠出 JSON 对象。

    单独抽出来是为了能离线自检：解析失败是 D7 最常见的故障，
    但它与模型能力无关，纯粹是代码问题，必须能被测试覆盖。
    """
    match = JSON_RE.search(text or "")
    if not match:
        raise JudgeError(f"输出里没有 JSON：{(text or '')[:120]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"JSON 解析失败（{exc}）：{(text or '')[:120]!r}") from exc
    if not isinstance(data, dict):
        raise JudgeError(f"JSON 顶层不是对象：{type(data).__name__}")
    return data


def average_precision(rel: list[bool]) -> float:
    """平均精度（AP）：相关片段在排序中的位置质量。

    AP = (对每个相关位置 i 求 precision@i 后的平均)
    为什么不用简单的 相关数/总数：召回 3 条里 1 条相关，
    排第 1（AP=1.0）和排第 3（AP=0.33）的检索质量完全不同。
    """
    n_rel = sum(1 for r in rel if r)
    if n_rel == 0:
        return 0.0
    hits, total = 0, 0.0
    for i, r in enumerate(rel, 1):
        if r:
            hits += 1
            total += hits / i
    return total / n_rel


_TRUE_WORDS = {"true", "yes", "y", "1", "是", "有", "支持"}
_FALSE_WORDS = {"false", "no", "n", "0", "否", "无", "不支持"}


def to_bool(value, field: str) -> bool:
    """把 judge 给的「布尔值」严格转成 bool；认不出就报错，绝不猜。

    为什么不能直接 bool(value)：
        bool("false") 是 True —— 会把「不相关」算成「相关」，precision 虚高。
    为什么不能直接 `value is True`：
        只认 Python 的 True —— judge 返回字符串 "true" 时会被算成 False，
        faithfulness / recall 虚低。
    两种写法各自错一个方向，所以三个指标必须共用这一个转换函数。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
    raise JudgeError(f"{field} 不是可识别的布尔值：{value!r}")


def judge_valid(provider_name: str, prompt: str, validate, max_tokens: int = 800,
                attempts: int = 2):
    """调 judge，并用 validate 校验结构；不合格重试一次，仍不合格抛 JudgeError。

    为什么要重试：小模型经常「少给一个元素」「返回空数组」这类低级不配合，
    一次重试能救回相当一部分。**但不做无限重试**——连两次都错，
    说明是真不会，必须记 INVALID 而不是猜一个值填进去。
    """
    last: JudgeError | None = None
    for _ in range(attempts):
        data = judge_json(provider_name, prompt, max_tokens)
        try:
            return validate(data)
        except JudgeError as exc:
            last = exc
    raise last if last else JudgeError("校验失败且无原因")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return 0.0 if not na or not nb else dot / (na * nb)


# --------------------------------------------------------------------- 1. 忠实性
FAITH_PROMPT = """把下面的回答拆成最小的、可独立判断的事实陈述，然后逐条判断它是否被给定的上下文支持。

上下文：
{contexts}

回答：
{answer}

只输出 JSON，不要解释：
{{"claims": [{{"text": "陈述原文", "supported": true}}]}}

规则：
- 每条 claim 只包含一个事实
- 数字、时间、单位必须与上下文完全一致才算 supported
- 上下文没提到的事实，supported 为 false
- **回答再短也必须拆出至少 1 条 claim**：例如回答只有「每分钟 200 次」，
  就拆成 1 条 claim「每分钟 200 次」，不要返回空数组
- 只有回答完全是客套话（如「我不知道」「无法回答」）时才允许 claims 为空"""


def faithfulness(item: dict, provider: str) -> dict:
    """答案的每条事实陈述，被上下文支持的比例。"""
    ctx = "\n---\n".join(item["contexts"])
    prompt = FAITH_PROMPT.format(contexts=ctx, answer=item["answer"])

    def _check(d: dict) -> list:
        claims = d.get("claims")
        if not isinstance(claims, list):
            raise JudgeError(f"claims 字段不是数组：{d}")
        if not claims:
            raise JudgeError("claims 为空（短回答也应拆出 1 条 claim）")
        if not all(isinstance(c, dict) for c in claims):
            raise JudgeError(f"claims 的元素不是对象：{claims[:1]!r}")
        return claims

    claims = judge_valid(provider, prompt, _check)
    ok = sum(1 for i, c in enumerate(claims, 1)
             if to_bool(c.get("supported"), f"claims[{i}].supported"))
    no_answer = is_no_answer(item.get("answer", ""), reference_block(item))
    return {
        "score": round(ok / len(claims), 4),
        "detail": (f"{ok}/{len(claims)} 条陈述被支持"
                    + ("；空转（答案未提供实质信息）" if no_answer else "")),
        "claims": claims,
        "no_answer": no_answer,
    }


# --------------------------------------------------------------- 2. 答案相关性
REVERSE_PROMPT = """根据下面这个回答，反推出 3 个它可能在回答的问题。只输出 JSON：
{{"questions": ["问题1", "问题2", "问题3"]}}

回答：
{answer}"""


def answer_relevancy(item: dict, provider: str) -> dict:
    """从答案反向生成问题，与原问题的向量相似度均值。

    关键：不用 LLM 打分，用 embedding 相似度 —— 打分容易趋中，相似度是客观量。
    """
    # 300 不够：实测 q40 的输出被截断成 '{"questions":["缺少约束段会有什么影响'
    # → 解析失败。反问题通常 30-60 字，600 足够。
    data = judge_json(provider, REVERSE_PROMPT.format(answer=item["answer"]), max_tokens=600)
    qs = [q for q in (data.get("questions") or []) if isinstance(q, str) and q.strip()]
    if not qs:
        raise JudgeError("反向生成的问题为空")

    orig = embed_one(item["question"])
    sims = [cosine(orig, embed_one(q)) for q in qs]
    return {
        "score": round(sum(sims) / len(sims), 4),
        "detail": "相似度 " + " / ".join(f"{s:.3f}" for s in sims),
        "reverse_questions": qs,
    }


# ------------------------------------------------------------ 3. 上下文精确率
PRECISION_PROMPT = """判断下面每段材料，对回答这个问题是否有用。

问题：{question}
参考表述（满足任一条即可）：
{reference}

材料列表（同一份文档的多个检索片段已合并为一段），**共 {n} 段**：
{chunks}

只输出 JSON，useful 数组长度**必须恰好等于 {n}**，顺序与材料一致：
{{"useful": [true, false, ...]}}

规则：
- 只要材料包含回答问题所需的信息就算 true，仅仅主题相关不算
- **useful 的长度必须恰好是 {n} 个**——多一个少一个都算错，程序会拒收

为什么要把 N 写死：模板里原本只在示例写了 3 个元素，
模型就照抄 3 个；而实际材料可能是 4 段 → 长度不符 → 整条判分作废。
实测 val-set 20 条里有 2 条栽在这里（q25 / q53）。"""


def group_by_doc(item: dict) -> list[tuple[str, str]]:
    """把同一文档的多个检索片段合并成一段，保持首次出现的顺序。

    为什么必须合并：
        d20 这类长文档会被切成 3 片，一次检索可能召回其中 2 片。
        若按片段逐条判「是否有用」，同一份资料的 2 片各占 1 个位置，
        top-5 里只剩 3 个位置给别的文档 —— precision 天然有上限，
        于是 long_doc 的 precision 与其他题型**不可比**。
        合并到文档层后，单位统一成「文档」，跨题型才有意义。
    """
    texts = item.get("contexts") or []
    # 没有 context_ids 时，每个片段当成独立文档（用 chunk{i} 作 doc 名）。
    # 别用 f"#{i}"——它 split("#")[0] 得到空串，会把所有片段并成一组。
    ids = item.get("context_ids") or [f"chunk{i}#0" for i in range(len(texts))]
    buckets: dict[str, list[str]] = {}
    order: list[str] = []
    for cid, text in zip(ids, texts):
        doc = str(cid).split("#")[0]
        if doc not in buckets:
            buckets[doc] = []
            order.append(doc)
        buckets[doc].append(text)
    return [(doc, "\n".join(buckets[doc])) for doc in order]


def context_precision(item: dict, provider: str) -> dict:
    """相关文档在召回列表里的排序质量（平均精度）。

    为什么按排序加权：召回 3 篇里 1 篇相关，
    排第 1 说明检索器很确信、排第 3 说明它在瞎猜，价值完全不同。
    """
    groups = group_by_doc(item)
    if not groups:
        raise JudgeError("contexts 为空（检索没返回任何片段）")
    # 必须把**完整**片段交给 judge，不能截断：
    #   · chunk_size=300 时若只给前 200 字，会丢掉约 1/3 内容，
    #     而关键句完全可能落在后半段（长文档类尤其如此）→ 假的「不相关」
    #   · faithfulness / context_recall 用的都是完整片段，
    #     这里截断会让三个指标看到的内容不一致，四指标就不可比了
    listing = "\n".join(f"[{i}] {text}" for i, (_, text) in enumerate(groups, 1))
    prompt = PRECISION_PROMPT.format(
        question=item["question"], reference=reference_block(item),
        chunks=listing, n=len(groups))

    def _check(d: dict) -> list:
        flags = d.get("useful")
        if not isinstance(flags, list) or len(flags) != len(groups):
            raise JudgeError(f"useful 长度不符：期望 {len(groups)}，得到 {flags}")
        return flags

    flags = judge_valid(provider, prompt, _check)

    rel = [to_bool(f, f"useful[{i}]") for i, f in enumerate(flags, 1)]
    n_rel = sum(1 for r in rel if r)
    ap = average_precision(rel)
    return {
        "score": round(ap, 4),
        "detail": f"{n_rel}/{len(groups)} 篇文档相关，AP={ap:.3f}",
        "useful": rel,
        "n_docs": len(groups),
    }


# ------------------------------------------------------------ 4. 上下文召回率
RECALL_PROMPT = """判断参考表述里的每个要点，能否在给定的上下文里找到依据。

上下文：
{contexts}

参考表述（同一事实的不同说法，满足任一条即可）：
{reference}

先把要点拆出来，再逐条判断。只输出 JSON：
{{"points": [{{"text": "要点", "covered": true}}]}}

规则：
- 上下文用不同措辞表达了同一事实，也算 covered
- 只要与任一参考表述吻合即可，不要求逐字一致"""


def context_recall(item: dict, provider: str) -> dict:
    """参考表述的要点，被召回的上下文覆盖的比例。"""
    ctx = "\n---\n".join(item["contexts"])
    data = judge_json(provider, RECALL_PROMPT.format(
        contexts=ctx, reference=reference_block(item)))
    pts = data.get("points")
    if not isinstance(pts, list) or not pts:
        raise JudgeError(f"points 缺失或为空：{data}")
    if not all(isinstance(x, dict) for x in pts):
        raise JudgeError(f"points 的元素不是对象：{pts[:1]!r}")
    ok = sum(1 for i, p in enumerate(pts, 1)
             if to_bool(p.get("covered"), f"points[{i}].covered"))
    return {
        "score": round(ok / len(pts), 4),
        "detail": f"{ok}/{len(pts)} 个要点被覆盖",
        "points": pts,
    }


METRICS = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "context_precision": context_precision,
    "context_recall": context_recall,
}

# 指标角色：core 参与结论；reference 只作参考，不用于「最短板」判断。
# 为什么把 answer_relevancy 降为 reference：
#   它的输入只有 question + answer，**完全不看 contexts**。
#   实测三次迭代（纯向量/大预算/混合检索）它是 0.853 / 0.831 / 0.860，几乎不动，
#   而同期 context_recall 从 0.544 涨到 0.944。
#   也就是说：检索从坏变好，它察觉不到 —— 它测的是「答案像不像在回答这个问题」，
#   不是「RAG 好不好」。留着它当参考可以，用来下结论会误导。
METRIC_ROLE = {
    "faithfulness": "core",
    "answer_relevancy": "reference",
    "context_precision": "core",
    "context_recall": "core",
}


# --------------------------------------------------------------- 离线自检
def _selftest() -> int:
    """不调 API，只验纯逻辑：JSON 解析 + AP 计算 + 余弦。

    这三样是 D7 最容易出错的地方，且与模型能力无关——
    解析错了会把 valid 的判定算成 invalid，AP 写错了会让排序失去意义。
    """
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {name}")

    def expect_raises(name: str, fn) -> None:
        nonlocal ok, fail
        try:
            fn()
            fail += 1
            print(f"  [FAIL] {name}（本应抛 JudgeError）")
        except JudgeError:
            ok += 1

    # 1 JSON 解析（judge 输出常带代码块 / 前置说明）
    check("纯 JSON", parse_json_block('{"a": 1}') == {"a": 1})
    check("代码块包裹", parse_json_block('```json\n{"a": 2}\n```') == {"a": 2})
    check("前置文字", parse_json_block('这是结果：{"a": 3}') == {"a": 3})
    check("后置文字", parse_json_block('{"a": 4} 以上') == {"a": 4})
    check("多行 JSON", parse_json_block('{\n  "a": 5,\n  "b": [1, 2]\n}') == {"a": 5, "b": [1, 2]})
    expect_raises("无 JSON", lambda: parse_json_block("没有大括号"))
    expect_raises("空字符串", lambda: parse_json_block(""))
    expect_raises("顶层是数组", lambda: parse_json_block("[1, 2, 3]"))

    # 2 平均精度
    check("全相关 = 1.0", average_precision([True, True, True]) == 1.0)
    check("全不相关 = 0.0", average_precision([False, False]) == 0.0)
    check("空列表 = 0.0", average_precision([]) == 0.0)
    check("第 1 位命中 = 1.0", average_precision([True, False, False]) == 1.0)
    check("第 2 位命中 = 0.5", average_precision([False, True, False]) == 0.5)
    check("第 3 位命中 = 1/3", abs(average_precision([False, False, True]) - 1 / 3) < 1e-9)
    check("第 1、3 位命中 = (1+2/3)/2",
          abs(average_precision([True, False, True]) - (1 + 2 / 3) / 2) < 1e-9)
    check("排序影响分数（第 1 位 > 第 3 位）",
          average_precision([True, False, False]) > average_precision([False, False, True]))

    # 3 布尔转换（三个指标共用，方向必须一致）
    check("True", to_bool(True, "x") is True)
    check("False", to_bool(False, "x") is False)
    check("1", to_bool(1, "x") is True)
    check("0", to_bool(0, "x") is False)
    check("字符串 true", to_bool("true", "x") is True)
    check("字符串 false → False（bool() 会错成 True）", to_bool("false", "x") is False)
    check("大写 FALSE", to_bool("FALSE", "x") is False)
    check("带空格 \" yes \"", to_bool(" yes ", "x") is True)
    check("中文 是/否", to_bool("是", "x") is True and to_bool("否", "x") is False)
    expect_raises("None 必须报错", lambda: to_bool(None, "x"))
    expect_raises("无法识别必须报错", lambda: to_bool("maybe", "x"))
    expect_raises("数字 2 必须报错", lambda: to_bool(2, "x"))

    # 4 空转识别（决定 faithfulness 是否掩盖检索失败）
    check("纯客套 = 空转", is_no_answer("资料未提及。[1][2][3]", "429") is True)
    check("空串 = 空转", is_no_answer("", "429") is True)
    check("正常回答不算空转", is_no_answer("每分钟 200 次", "每分钟 200 次") is False)
    check("含未提及但给了数字 = 不算空转（部分回答）",
          is_no_answer("未提及 P99；仅提到 P95 为 1.9 秒", "3.4 秒") is False)
    check("无法回答 = 空转", is_no_answer("无法回答该问题", "429") is True)
    check("引用编号不算数字证据", is_no_answer("资料未提及。[1][2][3]", "429") is True)
    check("引用后跟真数字 = 不算空转",
          is_no_answer("未提及 P99，但 P95 是 1.9 秒[2]", "3.4 秒") is False)
    # 本次修复的核心用例：答对了但答案里没有数字
    check("答对但无数字 = 不算空转",
          is_no_answer(
              "资料未提及整体指标如何算。检索命中用「召回@k」衡量：正确片段在前 k 条的比例 [3]",
              "用「召回@k」衡量：正确片段出现在前 k 条结果里的比例") is False)
    check("答对但只说了一半 = 不算空转",
          is_no_answer("召回由张伟负责[1]。张伟归谁管，资料未提及[1][4]。",
                       "张伟负责检索模块，他属于质量工程部") is False)

    # 5 按文档分组（precision 的单位必须是文档，不是片段）
    item_g = {"contexts": ["片段A", "片段B", "片段C", "片段D"],
              "context_ids": ["d20#0", "d20#1", "d14#0", "d20#2"]}
    grouped = group_by_doc(item_g)
    check("同文档合并成 1 段", len(grouped) == 2)
    check("合并后保持首次出现顺序", [d for d, _ in grouped] == ["d20", "d14"])
    check("同文档内容都保留",
          all(x in grouped[0][1] for x in ("片段A", "片段B", "片段D"))
          and "片段C" in grouped[1][1])
    check("缺 context_ids 时退化为按序分组",
          len(group_by_doc({"contexts": ["a", "b"]})) == 2)

    # 6 等价表述
    ref = reference_block({"ground_truth": "固定 3 次", "paraphrases": ["只允许 3 次"]})
    check("参考块含原文与等价表述", "固定 3 次" in ref and "只允许 3 次" in ref)
    check("无等价表述时只给一条",
          reference_block({"ground_truth": "429"}) == "429")
    check("完全没有参考时不崩", "无参考表述" in reference_block({}))

    # 7 余弦相似度
    check("同向量 = 1.0", abs(cosine([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9)
    check("正交 = 0.0", abs(cosine([1.0, 0.0], [0.0, 1.0])) < 1e-9)
    check("零向量不崩", cosine([0.0, 0.0], [1.0, 1.0]) == 0.0)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
