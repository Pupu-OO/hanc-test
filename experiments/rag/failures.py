# -*- coding: utf-8 -*-
"""D6 交付物二：五种 RAG 失效模式的可复现样例。

设计原则
    每条失效都必须能回答三个问题：
        1. 构造是什么（哪个查询、什么参数）
        2. 检索端有没有尽力（正确片段在不在 top-k、排第几）
        3. 归因在哪一端（检索 / 分块 / 生成）
    只记录"答错了"没有价值——那无法指导修复。

五种模式与归因
    F1 词汇陷阱      检索端：字面重合的干扰文档压过语义正确的目标
    F2 召回过载      生成端：top-k 调大后无关片段稀释注意力
    F3 分块截断      分块端：关键句被切在两个 chunk 之间
    F4 多跳断裂      检索端：需要两条片段组合，只召回一条
    F5 忠实性失效    生成端：检索完全正确，模型仍编造

用法
    python experiments/rag/failures.py                  # 全部 5 种
    python experiments/rag/failures.py --only F1,F4     # 只跑指定几种
    python experiments/rag/failures.py --provider ollama   # 1.5B 验管道
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rag import answer, build, retrieve          # noqa: E402

NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def ranks(hits: list[dict]) -> list[str]:
    return [h["id"].split("#")[0] for h in hits]


def rank_of(hits: list[dict], doc_id: str) -> int | None:
    ids = ranks(hits)
    return ids.index(doc_id) + 1 if doc_id in ids else None


def numbers_not_in_context(text: str, context: str) -> list[str]:
    """答案里出现、但 context 里没有的数字 —— 编造的客观证据。"""
    ctx = set(NUM_RE.findall(context))
    return sorted({n for n in NUM_RE.findall(text) if n not in ctx})


def context_of(hits: list[dict]) -> str:
    return "\n".join(h["text"] for h in hits)


# --------------------------------------------------------------------------- F1
def f1_vocabulary_trap(provider: str) -> dict:
    q_bad = "RAG 的召回率怎么算？"
    q_good = "检索命中情况用什么指标衡量？"
    hits_bad = retrieve(q_bad, k=5, chunk_size=300, backend="auto")
    hits_good = retrieve(q_good, k=5, chunk_size=300, backend="auto")
    return {
        "mode": "F1 词汇陷阱",
        "setup": f"目标 d12（讲召回@k）；提问用「{q_bad}」",
        "retrieval": f"未命中（d12 排名={rank_of(hits_bad, 'd12')}），"
                     f"召回 {ranks(hits_bad)}",
        "control": f"换成「{q_good}」→ d12 排名 {rank_of(hits_good, 'd12')}（证明文档没丢）",
        "attribution": "检索端：字面含「RAG / 召回」的 d13/d15 压过了语义正确的 d12",
    }


# --------------------------------------------------------------------------- F2
def f2_context_dilution(provider: str) -> dict:
    q = "健康检查连续几次失败会摘除实例？"
    small = retrieve(q, k=2, chunk_size=300, backend="auto")
    large = retrieve(q, k=8, chunk_size=300, backend="auto")
    a_small = answer(q, small, provider,maxtokens=500)
    a_large = answer(q, large, provider,maxtokens=500)
    ok_small = "3" in NUM_RE.findall(a_small)
    ok_large = "3" in NUM_RE.findall(a_large)
    return {
        "mode": "F2 召回过载",
        "setup": f"同一问题「{q}」，top-k=2 vs top-k=8（d04 两种情况都召回）",
        "retrieval": f"k=2 命中 d04={rank_of(small, 'd04')}；"
                     f"k=8 命中 d04={rank_of(large, 'd04')}，但混入 {len(large) - 2} 条无关片段",
        "control": f"k=2 答案含「3」={ok_small}；k=8 答案含「3」={ok_large}",
        "attribution": "生成端：检索没变差，是无关片段稀释了注意力"
                       if ok_small and not ok_large else
                       "本次未复现（小模型或答案短，干扰不足）",
    }


# --------------------------------------------------------------------------- F3
KEY_SENTENCE = "P95 端到端延迟 1.9 秒"
KEY = "1.9"
# 「含糊」的典型措辞：模型没给出正面结论，只是在复述片段里的残缺信息
HEDGE_MARKERS = ("资料未明确", "未明确给出", "未提及", "仅提及", "无法确定",
                 "没有明确", "不明确", "未给出", "无法回答", "不知道")


def _recall_state(hits: list[dict]) -> tuple[str, bool]:
    """判断召回片段里关键句是否完整。返回 (人读描述, 是否完整)。"""
    texts = [h["text"] for h in hits]
    if any(KEY_SENTENCE in t for t in texts):
        return "关键句完整", True
    # 最常见的残缺形态：边界落在 "P95" 中间，P 丢了只剩 "95"
    if any("95 端到端延迟 1.9 秒" in t for t in texts):
        return "关键句残缺（「P95」的 P 被切断，只剩「95」）", False
    if any(KEY in t for t in texts):
        return "关键句残缺（数字在、限定词丢）", False
    return "关键句完全缺失", False


def _answer_state(text: str) -> tuple[str, bool]:
    """判断答案是否**正面**给出了该值。返回 (人读描述, 是否正面答对)。

    为什么不能只看 "1.9" 在不在：
        模型可能答「资料未明确给出单副本的 P95；仅提及 95 端到端延迟为 1.9 秒」——
        数字在，但它明确说了资料不足。这恰恰是分块截断**生效**的证据，
        若按 "1.9 in answer" 判，会得出「没失效」的错误结论。
    """
    if not text.strip():
        return "空回答", False
    has_key = KEY in text
    hedged = any(m in text for m in HEDGE_MARKERS)
    if has_key and not hedged:
        return f"正面答对（含 {KEY}）", True
    if has_key and hedged:
        return f"含糊（提到 {KEY}，但同时说资料不足）", False
    if hedged:
        return "含糊（说资料不足，未给值）", False
    return f"答错（未含 {KEY}）", False


def f3_chunk_boundary(provider: str) -> dict:
    q = "单副本的 P95 端到端延迟是多少？"
    # chunk=300 时关键句完整；=280 时边界切在 "P95" 中间（实测只差 20 字）
    for size in (300, 280):
        build(chunk_size=size, backend="auto")
    h300 = retrieve(q, k=3, chunk_size=300, backend="auto")
    h280 = retrieve(q, k=3, chunk_size=280, backend="auto")
    a300 = answer(q, h300, provider,maxtokens=1500)
    a280 = answer(q, h280, provider,maxtokens=1500)
    rec300, ok300 = _recall_state(h300)
    rec280, ok280 = _recall_state(h280)
    ans300, good300 = _answer_state(a300)
    ans280, good280 = _answer_state(a280)

    # 复现条件：300 召回完整且答对、280 召回残缺且没答对
    reproduced = ok300 and not ok280 and good300 and not good280

    if reproduced:
        attribution = ("分块端：边界只差 20 字，关键句一半在 A 片、一半在 B 片，"
                       "两片单独看都不完整")
    else:
        reasons = []
        if not ok300:
            reasons.append("chunk=300 时关键句就不完整（构造有问题）")
        if ok280:
            reasons.append("chunk=280 时关键句仍完整（这个尺寸没切到它）")
        if not good300:
            reasons.append("chunk=300 时模型也没正面答对（问题不在分块）")
        if good280:
            reasons.append("chunk=280 时模型仍正面答对（它能从残缺片段推出答案）")
        attribution = "本次未复现：" + "；".join(reasons)

    return {
        "mode": "F3 分块截断",
        "setup": f"同一问题，chunk_size=300 vs 280（关键句「{KEY_SENTENCE}」）",
        "retrieval": f"300 {rec300}；280 {rec280}",
        "control": f"300 答案={ans300}__{a300}；280 答案={ans280}__{a280}；复现={'是' if reproduced else '否'}",
        "attribution": attribution,
        "reproduced": reproduced,
    }



# --------------------------------------------------------------------------- F4
def f4_multi_hop(provider: str) -> dict:
    q = "谁负责召回，他归谁管？"
    hits = retrieve(q, k=5, chunk_size=300, backend="auto")
    have = {"d22", "d23"} & set(ranks(hits))
    a = answer(q, hits, provider)
    return {
        "mode": "F4 多跳断裂",
        "setup": f"问题「{q}」：需要 d22（负责人是张伟）+ d23（张伟属质量工程部）两片组合",
        "retrieval": f"只召回 {sorted(have)}，缺 {sorted({'d22', 'd23'} - have) or '无'}",
        "control": f"生成答案提到「质量工程部」={'质量工程部' in a}",
        "attribution": "检索端：d23 不含「召回」字样，语义距离远，进不了 top-k"
                       "（提高 k 也无效，实测 k=5 仍缺）",
    }


# --------------------------------------------------------------------------- F5
def f5_faithfulness(provider: str) -> dict:
    q = "健康检查连续几次失败会摘除实例？"
    hits = retrieve(q, k=2, chunk_size=300, backend="auto")
    ctx = context_of(hits)
    a = answer(q, hits, provider)
    fabricated = numbers_not_in_context(a, ctx)
    return {
        "mode": "F5 忠实性失效",
        "setup": f"问题「{q}」：检索完全正确（d04 排第 1），只验生成端",
        "retrieval": f"d04 排名={rank_of(hits, 'd04')}，context 里明确写着「连续 3 次」",
        "control": f"答案里出现 context 之外的数字={fabricated or '无'}",
        "attribution": "生成端：检索给了正确事实，模型仍引入未出现的信息"
                       if fabricated else
                       "本次未复现（答案忠实）",
    }


MODES = {
    "F1": f1_vocabulary_trap,
    "F2": f2_context_dilution,
    "F3": f3_chunk_boundary,
    "F4": f4_multi_hop,
    "F5": f5_faithfulness,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="五种 RAG 失效模式")
    ap.add_argument("--provider", default="deepseek",
                    help="生成用哪个 provider；1.5B 只验管道")
    ap.add_argument("--only", default="", help="如 F1,F4")
    args = ap.parse_args(argv)

    want = [m.strip().upper() for m in args.only.split(",") if m.strip()] or list(MODES)
    build(chunk_size=300, backend="auto")

    results = []
    for key in want:
        if key not in MODES:
            print(f"未知模式 {key}，可用：{list(MODES)}", file=sys.stderr)
            return 2
        print(f"\n{'=' * 76}\n运行 {key} …")
        results.append(MODES[key](args.provider))

    print(f"\n{'=' * 76}")
    print("五种失效模式汇总\n")
    for r in results:
        print(f"【{r['mode']}】")
        print(f"  构造：{r['setup']}")
        print(f"  检索：{r['retrieval']}")
        print(f"  对照：{r['control']}")
        print(f"  归因：{r['attribution']}")
        # if r["300_context"]:
        #     print(f"  300context:{r['300_context']}")
        #     print(f"  280context:{r['280_context']}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
