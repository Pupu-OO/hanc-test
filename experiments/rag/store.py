# -*- coding: utf-8 -*-
"""向量库：同一套接口，两个后端。

为什么做成可替换的：
    D6 的交付物之一是「选型说明」。要能说清「为什么用 Chroma」，前提是
    同一个接口下能换另一种实现来对照——否则你无法区分
    「是向量库的问题」还是「是我的检索逻辑的问题」。

    · ChromaBackend：项目里装的就是它（chromadb>=1.5.9），持久化、带索引
    · NumpyBackend ：纯 numpy 暴力余弦，24 个片段下与 Chroma 结果几乎一致，
                     没有 chromadb 的环境（CI、别的机器）也能跑

上层 rag.py 只认 `Store` 的三个方法，不关心后端。
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).parent / ".store"


class Store:
    """向量库接口：add / query / count。"""

    def add(self, ids: list[str], texts: list[str], vectors: list[list[float]],
            metadatas: list[dict]) -> None:
        raise NotImplementedError

    def query(self, vector: list[float], k: int = 5) -> list[dict]:
        """返回 [{"id","text","score","doc_id"}]，按相似度降序。"""
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def reset(self) -> None:
        """清空这个集合（--force 重建时用）。"""
        raise NotImplementedError


class ChromaBackend(Store):
    def __init__(self, name: str):
        import chromadb                                    # 延迟导入：没有它也能用 numpy 后端
        self._client = chromadb.PersistentClient(path=str(DATA_DIR / "chroma"))
        # hnsw:space=cosine 必须显式指定，默认是 l2（欧氏距离），
        # 对归一化向量两者排序等价，但 score 的含义不同，容易误读
        self._col = self._client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"})

    #etadatas 是给每一条记录附加的结构化标签。向量库靠它做过滤检索，光靠向量本身做不到。
    def add(self, ids, texts, vectors, metadatas):
        self._col.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)

    def query(self, vector, k=5):
        n = max(1, min(k, self.count()))
        res = self._col.query(query_embeddings=[vector], n_results=n)
        out = []
        for cid, doc, dist, meta in zip(
                res["ids"][0], res["documents"][0],
                res["distances"][0], res["metadatas"][0]):
            out.append({"id": cid, "text": doc,
                        "score": round(1 - dist, 4),          # cosine 距离 → 相似度
                        "doc_id": (meta or {}).get("doc_id", "")})
        #返回相似度最高的5条答案或者有几条输出几条（答案少于5条）
        return out
    #库里有多少个 chunk
    def count(self) -> int:
        return self._col.count()

    def reset(self) -> None:
        name = self._col.name
        self._client.delete_collection(name)
        self._col = self._client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"})


class NumpyBackend(Store):
    def __init__(self, name: str):
        import numpy as np
        self._np = np
        self._path = DATA_DIR / f"{name}.npz"
        self._meta_path = DATA_DIR / f"{name}.json"
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._docs: list[str] = []
        self._mat = np.zeros((0, 1), dtype="float32")
        self._load()

    def _load(self):
        if self._path.exists() and self._meta_path.exists():
            self._mat = self._np.load(self._path)["v"].astype("float32",copy=False)
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._ids = meta["ids"]
            self._texts = meta["texts"]
            self._docs = meta["docs"]

    def add(self, ids, texts, vectors, metadatas):
        np = self._np
        new = np.asarray(vectors, dtype="float32")
        # L2 归一化后，点积 = 余弦相似度
        new = new / (np.linalg.norm(new, axis=1, keepdims=True) + 1e-12)
        if self._mat.size and self._mat.shape[0]:
            self._mat = np.vstack([self._mat, new])
        else:
            self._mat = new
        self._ids += list(ids)
        self._texts += list(texts)
        self._docs += [m.get("doc_id", "") for m in metadatas]
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._path, v=self._mat)
        self._meta_path.write_text(json.dumps(
            {"ids": self._ids, "texts": self._texts, "docs": self._docs},
            ensure_ascii=False), encoding="utf-8")

    def query(self, vector, k=5):
        np = self._np
        if not self.count():
            return []
        q = np.asarray(vector, dtype="float32")
        q = q / (np.linalg.norm(q) + 1e-12)
        sims = self._mat @ q
        order = np.argsort(-sims)[:k]
        return [{"id": self._ids[i], "text": self._texts[i],
                 "score": round(float(sims[i]), 4), "doc_id": self._docs[i]}
                for i in order]

    def count(self) -> int:
        return len(self._ids)

    def reset(self) -> None:
        self._ids, self._texts, self._docs = [], [], []
        self._mat = self._np.zeros((0, 1), dtype="float32")
        for f in (self._path, self._meta_path):
            if f.exists():
                f.unlink()


def open_store(name: str, backend: str = "auto") -> Store:
    """自动选后端：优先 Chroma；没装 chromadb 时退回 numpy。"""
    if backend in ("auto", "chroma"):
        try:
            return ChromaBackend(name)
        except Exception as exc:                   # noqa: BLE001
            if backend == "chroma":
                raise
            print(f"  [提示] Chroma 不可用（{type(exc).__name__}），改用 numpy 后端")
    return NumpyBackend(name)
