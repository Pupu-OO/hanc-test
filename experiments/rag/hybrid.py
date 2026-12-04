# -*- coding: utf-8 -*-
"""BM25 混合检索：向量检索 + 字面检索融合。

为什么需要它
    D7 的实测数据说明问题：`context_recall` 只有 0.544，13/30 条为 0。
    而字面兜底检查显示，这些题的标准答案里含 `429` / `0.95` / `46` / `16`
    这类**字面特征极强**的 token，向量检索却召不回目标片段。

    原因：embedding 擅长「语义相近」，不擅长「精确匹配一个数字」。
    而用户问「返回什么状态码」时，答案就是一个 429 —— 这种场景 BM25 一次命中。

设计选择
    1. **中文切分用字 + 二元组**，不引入 jieba。
       中文 IR 里 bigram 是标准做法：无需词典、对未登录词（如「熔断器」）不失效。
       代价是索引更大（26 篇 × 300 字 ≈ 一万多个 token），完全可接受。
    2. **数字整词保留**（含小数）：`429`、`0.95`、`1.9` 必须原样命中。
       若按二元组切，「429」会变成「42」「29」，等于丢掉最关键的特征。
    3. **融合用 RRF（倒数排名融合）**，不用加权求和。
       理由：向量分数（余弦，0~1）和 BM25 分数（无上界）量纲不同，
       归一化会引入额外假设；RRF 只用排名，天然免疫量纲问题。

用法
    from hybrid import hybrid_search
    hits = hybrid_search("请求超出限流后会返回什么状态码？", k=5)
    hits = hybrid_search("...", method="weighted", alpha=0.5)   # 也可加权融合
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from corpus import iter_chunks
from embed import DEFAULT_MODEL, embed_one
from store import open_store

CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
WORD = re.compile(r"[a-zA-Z]+[0-9]*|\d+(?:\.\d+)?")


# --------------------------------------------------------------------- 分词
def tokenize(text: str) -> list[str]:
    """中文字/二元组 + 英文词 + 数字整词。

    示例：
        "重试上限固定为 3 次"  → ['重试','试上','上限','限固','固定','定为','为','3','次']
        "返回 429"            → ['返回','429']
        "去重阈值 0.95"        → ['去重','重阈','阈值','0.95']
    """
    low = (text or "").lower()
    tokens: list[str] = []
    for run in CJK_RUN.findall(low):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    for word in WORD.findall(low):
        tokens.append(word)
        # 小数额外产出整数部分，兼顾「1.9 秒」与「1.9」两种写法
        if "." in word:
            tokens.append(word.split(".", 1)[0])
    return tokens


# --------------------------------------------------------------------- BM25
class BM25:
    """标准 BM25（k1=1.5, b=0.75）。26 篇语料下暴力打分即可。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.n = len(docs)
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        self.k1, self.b = k1, b

        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        # BM25 的 idf：加 1 避免负值（词在全部文档出现时 log 会变负）
        self.idf = {t: math.log(1 + (self.n - d + 0.5) / (d + 0.5))
                    for t, d in df.items()}

    def scores(self, query: str) -> list[tuple[int, float]]:
        q = tokenize(query)
        out: list[tuple[int, float]] = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            dl = self.lens[i] or 1
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / denom
            out.append((i, s))
        return out

    def ranking(self, query: str, pool: int) -> list[int]:
        """返回按分数降序的文档下标，丢弃 0 分（完全字面不相关）。"""
        scored = [(i, s) for i, s in self.scores(query) if s > 0]
        scored.sort(key=lambda x: -x[1])
        return [i for i, _ in scored[:pool]]


# --------------------------------------------------------------------- 融合
def rrf_fuse(rankings: list[list[int]], k: int = 60,
             weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：只用排名，免疫量纲差异。

    score(d) = Σ w_i / (k + rank_i(d))
    k=60 是原论文的默认值，作用是压低头部排名的绝对优势。
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    fused: dict[int, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, idx in enumerate(ranking, 1):
            fused[idx] += w / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


def weighted_fuse(dense_scores: dict[int, float], sparse_scores: dict[int, float],
                  alpha: float = 0.5) -> list[tuple[int, float]]:
    """加权融合：各自 min-max 归一化后按 alpha 相加。

    比 RRF 更"可解释"（能看出谁贡献多少），但归一化会引入假设：
    两条候选的极端值会互相影响，样本少时不稳定。
    """

    def norm(d: dict[int, float]) -> dict[int, float]:
        if not d:
            return {}
        lo, hi = min(d.values()), max(d.values())
        if hi - lo < 1e-12:
            return {k: 1.0 for k in d}
        return {k: (v - lo) / (hi - lo) for k, v in d.items()}

    nd, ns = norm(dense_scores), norm(sparse_scores)
    fused = {i: alpha * nd.get(i, 0.0) + (1 - alpha) * ns.get(i, 0.0)
             for i in set(nd) | set(ns)}
    return sorted(fused.items(), key=lambda x: -x[1])


# --------------------------------------------------------------------- 索引缓存
@lru_cache(maxsize=8)
def _index(chunk_size: int) -> tuple[tuple[str, ...], tuple[str, ...], BM25]:
    """按 chunk_size 缓存 BM25 索引（切分与向量库必须完全一致）。"""
    chunks = iter_chunks(chunk_size)
    ids = tuple(c["id"] for c in chunks)
    texts = tuple(f"{c['title']}\n{c['text']}" for c in chunks)
    return ids, texts, BM25(list(texts))


# --------------------------------------------------------------------- 主入口
def hybrid_search(question: str, k: int = 5, chunk_size: int = 300,
                  method: str = "rrf", alpha: float = 0.5, pool: int = 10,
                  backend: str = "auto", model: str = DEFAULT_MODEL) -> list[dict]:
    """向量 + BM25 混合检索。返回结构与 store.query 一致，便于直接替换。

    pool：每一路先各取 pool 条候选，再融合取前 k。
          取 k 的 2 倍左右即可，太小会漏掉只在单路里靠前的候选。
    """
    from rag import collection_name

    ids, texts, bm = _index(chunk_size)
    idx_of = {cid: i for i, cid in enumerate(ids)}

    # 路 1：向量
    store = open_store(collection_name(chunk_size, model), backend)
    if not store.count():
        raise RuntimeError(f"集合为空，先跑 build（chunk_size={chunk_size}）")
    dense_hits = store.query(embed_one(question, model), pool)
    dense_rank = [idx_of[h["id"]] for h in dense_hits if h["id"] in idx_of]
    dense_score = {idx_of[h["id"]]: h["score"] for h in dense_hits if h["id"] in idx_of}

    # 路 2：字面
    sparse_rank = bm.ranking(question, pool)
    sparse_score = dict(bm.scores(question))

    if method == "rrf":
        fused = rrf_fuse([dense_rank, sparse_rank])
    elif method == "weighted":
        fused = weighted_fuse(dense_score, sparse_score, alpha)
    elif method == "dense":
        fused = [(i, s) for i, s in sorted(dense_score.items(), key=lambda x: -x[1])]
    elif method == "sparse":
        fused = [(i, s) for i, s in sorted(sparse_score.items(), key=lambda x: -x[1])]
    else:
        raise ValueError(f"未知 method：{method}")

    out = []
    for idx, score in fused[:k]:
        title = texts[idx].split("\n", 1)[0]
        out.append({"id": ids[idx], "text": texts[idx],
                    "score": round(float(score), 4), "doc_id": ids[idx].split("#")[0],
                    "title": title,
                    "dense_score": round(dense_score.get(idx, 0.0), 4),
                    "sparse_score": round(sparse_score.get(idx, 0.0), 3)})
    return out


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

    # 分词
    t = tokenize("重试上限固定为 3 次")
    check("中文 bigram", "重试" in t and "上限" in t)
    check("数字整词", "3" in t)
    t2 = tokenize("返回 429，去重阈值 0.95")
    check("三位数不被切成 bigram", "429" in t2 and "42" not in t2)
    check("小数保留", "0.95" in t2)
    check("英文词", tokenize("P95 端到端") and "p95" in tokenize("P95 端到端"))

    # BM25：命中文档应排在无关文档前
    docs = [
        "网关层对单个客户端 IP 设置了每分钟 200 次的调用上限。超出后返回 429。",
        "评测集按六类组织：事实问答、信息抽取、结构化输出。",
        "熔断器在错误率超过 50% 时打开，30 秒后进入半开。",
    ]
    bm = BM25(docs)
    top = bm.ranking("返回什么状态码", 3)
    check("BM25 命中文档排第一", top[:1] == [0])
    top2 = bm.ranking("429", 3)
    check("数字精确命中排第一", top2[:1] == [0])
    top3 = bm.ranking("熔断器", 3)
    check("专业词命中排第一", top3[:1] == [2])
    check("完全无关查询为空", bm.ranking("火星殖民计划", 3) == [])
    check("idf 非负", all(v >= 0 for v in bm.idf.values()))

    # RRF
    fused = rrf_fuse([[0, 1, 2], [2, 0, 1]])
    check("RRF 第一名是两路都靠前的", fused[0][0] in (0, 2))
    check("RRF 排序严格降序",
          all(fused[i][1] >= fused[i + 1][1] for i in range(len(fused) - 1)))
    check("RRF 合并去重", len(fused) == 3)

    # 加权融合
    # alpha 控制谁说了算：同一份数据，alpha 大→向量胜，alpha 小→字面胜
    w_hi = weighted_fuse({0: 0.9, 1: 0.1}, {0: 0.1, 1: 1.0}, alpha=0.9)
    w_lo = weighted_fuse({0: 0.9, 1: 0.1}, {0: 0.1, 1: 1.0}, alpha=0.1)
    check("alpha=0.9 时向量候选胜出", w_hi[0][0] == 0)
    check("alpha=0.1 时字面候选胜出", w_lo[0][0] == 1)
    check("加权融合输出长度", len(w_hi) == 2)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
