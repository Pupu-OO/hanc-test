# -*- coding: utf-8 -*-
"""离线对比：纯向量 vs 混合检索，谁召回得更准。**不调用任何 LLM，零成本。**

怎么判定"召回对了"
    对每条问题，先自动定位它的**目标文档**：
        取 ground_truth 与每篇语料的最长公共子串，LCS 最长的那篇（或并列）即答案出处。
        例：'429' → d01；'每分钟 200 次' → d01（d14 虽含 200 毫秒，但 LCS 更短）
    再看 top-5 召回的片段里，有没有来自目标文档的 → hit@5。
    MRR = 第一个命中目标文档的排名的倒数。

    这个判据完全基于字面，不依赖 judge，所以结论不受 judge 质量影响。
    代价：对于措辞完全改写的正确答案可能误判——所以它衡量的是
    「有没有把对的材料找出来」，不是「答案对不对」。

四种配置
    dense   只用向量（现状）
    sparse  只用 BM25（对照，看字面检索的天花板）
    rrf     两路排名融合（推荐默认）
    weighted 两路分数归一化后加权（alpha=0.5）

用法
    python experiments/rag/eval_retrieval.py
"""

from __future__ import annotations

import sys
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ragas"))

import eval_set                                     # noqa: E402
from corpus import DOCS                             # noqa: E402
from hybrid import hybrid_search                    # noqa: E402
from rag import retrieve                            # noqa: E402

K = 5
MIN_LCS = 4          # 少于 4 个字符的公共子串不足以定位文档


def target_docs(ground_truth: str) -> tuple[set[str], int]:
    """用最长公共子串自动定位答案所在的文档。"""
    sizes: dict[str, int] = {}
    for d in DOCS:
        m = SequenceMatcher(None, ground_truth, d["text"]).find_longest_match(
            0, len(ground_truth), 0, len(d["text"]))
        sizes[d["id"]] = m.size
    best = max(sizes.values())
    if best < MIN_LCS:
        return set(), best
    return {k for k, v in sizes.items() if v >= best - 1}, best


def retrieved_docs(hits: list[dict]) -> list[str]:
    seen: list[str] = []
    for h in hits:
        doc = h["id"].split("#")[0]
        if doc not in seen:
            seen.append(doc)          # 同一文档的多个分片只记一次排名
    return seen


def evaluate(method: str) -> dict:
    rows = eval_set.as_rows()
    hit = 0
    rr_sum = 0.0
    per_mode: dict[str, list[float]] = {}
    misses: list[str] = []

    for item in rows:
        targets, lcs = target_docs(item["ground_truth"])
        if not targets:
            continue
        if method == "dense":
            hits = retrieve(item["question"], k=K, chunk_size=300)
        else:
            hits = hybrid_search(item["question"], k=K, chunk_size=300, method=method)
        got = retrieved_docs(hits)
        rank = next((i + 1 for i, d in enumerate(got) if d in targets), None)
        score = 1.0 / rank if rank else 0.0
        if rank:
            hit += 1
        else:
            misses.append(f"{item['id']}(需{sorted(targets)})")
        rr_sum += score
        per_mode.setdefault(item["mode"], []).append(score)

    n = sum(len(v) for v in per_mode.values())
    return {
        "n": n,
        "hit": hit,
        "hit_rate": hit / n if n else 0,
        "mrr": rr_sum / n if n else 0,
        "per_mode": {m: round(sum(v) / len(v), 3) for m, v in per_mode.items()},
        "misses": misses,
    }


def main() -> int:
    methods = ["dense", "sparse", "rrf", "weighted"]
    results = {}
    for m in methods:
        try:
            results[m] = evaluate(m)
        except Exception as exc:                    # noqa: BLE001
            print(f"{m} 失败：{type(exc).__name__}: {exc}")

    print("=" * 84)
    print(f"离线召回对比（hit@{K} / MRR），{results['dense']['n']} 条问题")
    print("=" * 84)
    print(f"{'配置':<10}{'hit@5':>10}{'命中数':>8}{'MRR':>8}")
    print("-" * 84)
    for m in methods:
        r = results.get(m)
        if not r:
            continue
        print(f"{m:<10}{r['hit_rate'] * 100:>9.1f}%{r['hit']:>8}{r['mrr']:>8.3f}")

    print()
    print(f"{'题型':<14}" + "".join(f"{m:>12}" for m in methods))
    print("-" * 84)
    modes = ["normal", "vocab_trap", "multi_hop", "long_doc"]
    for mode in modes:
        cells = "".join(f"{results[m]['per_mode'].get(mode, 0):>12.3f}" for m in methods if m in results)
        print(f"{mode:<14}{cells}")

    base = results["dense"]
    for m in ("rrf", "weighted", "sparse"):
        if m in results:
            d = (results[m]["hit_rate"] - base["hit_rate"]) * 100
            print(f"\n{m} 相对 dense：hit@5 {d:+.1f} 个百分点，"
                  f"MRR {results[m]['mrr'] - base['mrr']:+.3f}")

    if base["misses"]:
        print(f"\ndense 漏掉的 {len(base['misses'])} 条：")
        for x in base["misses"]:
            print(f"  {x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
