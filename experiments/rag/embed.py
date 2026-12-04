# -*- coding: utf-8 -*-
"""embedding 层：走 ollama 的 nomic-embed-text，批量 + 本地缓存。

两个实测结论决定了这里的写法（见 SELECTION.md）：
    1. 每次 HTTP 调用有约 2 秒固定开销，与批量大小几乎无关
       （1 条 2096ms / 10 条 2354ms / 30 条 3041ms / 120 条 6102ms）
       → 必须把整批语料一次发过去，逐条调用会把 30 条语料从 3 秒拖到 63 秒
    2. 边际成本约 33ms/条，所以语料规模在几百条以内时，单次批量完全够用

缓存的意义：
    同一个文本不会重复向量化。调试检索、反复跑失效实验时，
    只有第一次建库要等，之后都是读本地 JSON。
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

CACHE_DIR = Path(__file__).parent / ".cache"
CACHE_FILE = CACHE_DIR / "embed_cache.json"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
DEFAULT_MODEL = "nomic-embed-text"


def _key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode("utf-8")).hexdigest()[:24]


def _load_cache() -> dict[str, list[float]]:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_cache(cache: dict[str, list[float]]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def _call_ollama(texts: list[str], model: str) -> list[list[float]]:
    """一次 HTTP 调用拿回整批向量。失败时抛出带上下文的异常，不静默降级。"""
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_EMBED_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:                       # noqa: BLE001
        raise RuntimeError(
            f"embedding 调用失败（{type(exc).__name__}: {exc}）。\n"
            f"  检查：1) ollama 是否在跑  2) 模型是否已拉取：ollama pull {model}"
        ) from exc

    embs = data.get("embeddings") or []
    if len(embs) != len(texts):
        raise RuntimeError(f"返回条数不符：请求 {len(texts)}，返回 {len(embs)}")
    return embs


def embed_texts(texts: list[str], model: str = DEFAULT_MODEL,
                use_cache: bool = True) -> tuple[list[list[float]], dict]:
    """批量向量化，返回 (向量列表, 统计信息)。

    统计信息里带 hits/misses 和耗时，方便判断"这次花了多少钱"。
    """
    cache = _load_cache() if use_cache else {}
    keys = [_key(model, t) for t in texts]

    vectors: list[list[float] | None] = [cache.get(k) for k in keys]
    miss_idx = [i for i, v in enumerate(vectors) if v is None]

    t0 = time.perf_counter()
    if miss_idx:
        fresh = _call_ollama([texts[i] for i in miss_idx], model)
        for slot, vec in zip(miss_idx, fresh):
            vectors[slot] = vec
            if use_cache:
                cache[keys[slot]] = vec
        if use_cache:
            _save_cache(cache)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    stats = {
        "total": len(texts),
        "cache_hits": len(texts) - len(miss_idx),
        "called": len(miss_idx),
        "elapsed_ms": round(elapsed_ms),
        # 命中缓存时 elapsed 只包含读 JSON，可据此看出批量的价值
        "ms_per_new": round(elapsed_ms / len(miss_idx)) if miss_idx else 0,
    }
    return [v for v in vectors if v is not None], stats


def embed_one(text: str, model: str = DEFAULT_MODEL) -> list[float]:
    return embed_texts([text], model)[0][0]


if __name__ == "__main__":
    vecs, st = embed_texts(["测试文本一", "测试文本二"])
    print(f"维度 {len(vecs[0])}  统计 {st}")
    vecs2, st2 = embed_texts(["测试文本一", "测试文本二"])
    print(f"第二次（应全命缓存） 统计 {st2}")
