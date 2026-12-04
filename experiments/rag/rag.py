# -*- coding: utf-8 -*-
"""D6 最小 RAG：建库 → 检索 → 生成。

设计要点（每条都对应一个实测或踩坑结论）：

1. **建库必须批量**
   实测 nomic-embed-text 每次 HTTP 调用固定开销约 2 秒，与批量大小无关。
   30 条语料逐条嵌入要 63 秒，一次批量只要 3 秒。

2. **chunk_size 是变量，不是常量**
   它决定了「分块边界」这条失效模式会不会发生。所以要能随时切换，
   并且不同 chunk_size 的索引要分开存（集合名带尺寸）。

3. **检索结果必须带 id 和 score**
   否则失效分析只能看"答错了"，无法判断是「没召回」还是「召回了但模型答错」。
   这是 RAG 排障的分水岭。

4. **生成端只吃检索结果，不看原始语料**
   这样"生成端失效"才是可证的：同样的 context，模型仍答错。

用法：
    python experiments/rag/rag.py build                 # 建库（默认 chunk 300）
    python experiments/rag/rag.py build --chunk 800 --force
    python experiments/rag/rag.py query "召回率怎么算"    # 只看检索
    python experiments/rag/rag.py ask "召回率怎么算"      # 检索 + 生成
    python experiments/rag/rag.py ask "..." --provider ollama --top-k 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from corpus import iter_chunks                          # noqa: E402
from embed import DEFAULT_MODEL, embed_one, embed_texts  # noqa: E402
from store import open_store                            # noqa: E402

RAG_PROMPT = """你只能依据下面提供的资料回答，不得使用资料以外的知识。

资料：
{context}

问题：{question}

要求：
1. 只依据资料作答；资料里没有的信息，直接回答「资料未提及」
2. 每个结论后面用 [编号] 标注来自哪一条资料
3. 不要补充资料以外的事实，不要推测数字
4. 回答控制在 200 字以内"""


def collection_name(chunk_size: int, model: str) -> str:
    slug = "".join(c if c.isalnum() or c in "_-" else "_" for c in model)
    return f"rag_{slug}_{chunk_size}"


# --------------------------------------------------------------------------- 建库
def build(chunk_size: int = 300, model: str = DEFAULT_MODEL,
          backend: str = "auto", force: bool = False) -> dict:
    name = collection_name(chunk_size, model)
    store = open_store(name, backend)#创建了一个持久客户端和一个向量库

    if store.count() and not force:
        print(f"集合 {name} 已有 {store.count()} 条，跳过（要重建加 --force）")
        return {"name": name, "count": store.count(), "built": False}

    if force and store.count():
        store.reset()
        print(f"已清空集合 {name}")

    chunks = iter_chunks(chunk_size)
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    print(f"语料 {len(chunks)} 个检索单元，开始批量向量化…")

    vectors, stats = embed_texts(texts, model)
    print(f"  向量化完成：新算 {stats['called']} 条 / 缓存命中 {stats['cache_hits']} 条，"
          f"耗时 {stats['elapsed_ms']}ms（{stats['ms_per_new']}ms/条）")

    store.add(
        ids=[c["id"] for c in chunks],
        texts=texts,
        vectors=vectors,
        metadatas=[{"doc_id": c["doc_id"], "title": c["title"]} for c in chunks],
    )
    print(f"入库完成，集合 {name} 共 {store.count()} 条")
    return {"name": name, "count": store.count(), "built": True, "stats": stats}


# --------------------------------------------------------------------------- 检索
def retrieve(question: str, k: int = 5, chunk_size: int = 300,
             model: str = DEFAULT_MODEL, backend: str = "auto") -> list[dict]:
    store = open_store(collection_name(chunk_size, model), backend)
    if not store.count():
        raise SystemExit(f"集合为空，先跑 build（chunk_size={chunk_size}）")
    qvec = embed_one(question, model)
    return store.query(qvec, k) #根据向量查询，返回最相关的5条答案


# --------------------------------------------------------------------------- 生成
def _chat(provider_name: str, prompt: str,max_tokens:int) -> str:
    """调用生成模型。1.5B 只用于验证管道，结论请用云端模型。"""
    try:
        from hanc_test.client import chat_full
        from hanc_test.config import get_provider
    except ModuleNotFoundError:
        raise SystemExit(
            "无法导入 hanc_test。请在项目根目录用 `uv run python ...` 运行，"
            "或只做检索：`rag.py query \"...\"`")
    model, _attempts = chat_full(get_provider(provider_name), prompt,
                           backoff=0.5, jitter=0.1, temperature=0.0,
                           max_tokens=max_tokens)     # 限长：能答完即可，避免小模型啰嗦
    text = model.text or ""
    if not text.strip():
        raise RuntimeError(
            f"模型返回空内容（finish_reason={model.choices[0].finish_reason!r}，usage={model.usage.total_tokens}）。\n"
            f"  最常见原因：max_tokens={model.usage.total_tokens} 被推理过程或截断吃光。\n"
            # f"  排查：python experiments/rag/diagnose_empty.py --provider {provider_name}"
        )
    return text


def answer(question: str, hits: list[dict], provider_name: str,maxtokens=1000) -> str:
    # 入库时 text 的首行就是标题，所以后端不返回 title 也能拼出可读的引用
    def _title(h: dict) -> str:
        return h.get("title") or h["text"].split("\n", 1)[0]

    context = "\n\n".join(
        f"[{i}] {_title(h)}（{h['id']}，相似度 {h['score']}）\n{h['text']}"
        for i, h in enumerate(hits, 1))
    prompt = RAG_PROMPT.format(context=context, question=question)
    return _chat(provider_name, prompt,maxtokens)[:20]   # DEMO: 故意截断，模拟生成退化
# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D6 最小 RAG")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="建库")
    b.add_argument("--chunk", type=int, default=300)
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.add_argument("--backend", default="auto", choices=["auto", "chroma", "numpy"])
    b.add_argument("--force", action="store_true")

    q = sub.add_parser("query", help="只检索")
    q.add_argument("question")
    q.add_argument("--top-k", type=int, default=5)
    q.add_argument("--chunk", type=int, default=300)
    q.add_argument("--model", default=DEFAULT_MODEL)
    q.add_argument("--backend", default="auto")

    a = sub.add_parser("ask", help="检索 + 生成")
    a.add_argument("question")
    a.add_argument("--top-k", type=int, default=5)
    a.add_argument("--chunk", type=int, default=300)
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--backend", default="auto")
    a.add_argument("--provider", default="deepseek")

    args = ap.parse_args(argv)

    if args.cmd == "build":
        build(args.chunk, args.model, args.backend, args.force)
        return 0

    hits = retrieve(args.question, args.top_k, args.chunk, args.model, args.backend)
    print(f"\n问题：{args.question}")
    print(f"检索 top-{len(hits)}：")
    for i, h in enumerate(hits, 1):
        preview = h["text"].replace("\n", " ")[:70]
        print(f"  [{i}] {h['id']:<8} score={h['score']:<7} {preview}")

    if args.cmd == "ask":
        print(f"\n生成（provider={args.provider}）：")
        print(answer(args.question, hits, args.provider))
    return 0


if __name__ == "__main__":
    sys.exit(main())
