# -*- coding: utf-8 -*-
"""D6 的 T0：embedding 选型测速。SELECTION.md 里所有数字都能用它复现。

测四件事，每件都对应一个决策：

    ① 三端点探测  → 该调哪个接口（新版批量 / 旧版单条 / OpenAI 兼容）
    ② 维度        → 换模型必须重建索引（维度是模型属性，不可配）
    ③ 稳态延迟    → 单次调用的时间下限
    ④ 批量边际成本 → 决定「必须批量」还是「可以循环」

为什么不能凭感觉
    看到「模型只有 274 MB」很容易以为 embedding 是毫秒级。
    实测每次调用有约 2 秒固定开销，与批量大小无关 ——
    这个事实决定了整个 embed.py 的接口形状（必须是 embed_texts(list) 而不是 embed_one 循环）。

测量方法上的三个讲究
    1. 用 time.perf_counter() 而不是 time.time()：后者是墙钟，会被系统对时跳变
    2. 先预热一次再计时：第一次调用含模型加载，混进去会让稳态延迟虚高
    3. 批量只改一个变量：文本集合固定，只改 n（取前 n 条），
       这样边际成本才是「每多一条」的成本，而不是「每多一条更长的文本」

用法
    python experiments/rag/probe.py              # 全测（约 25 秒）
    python experiments/rag/probe.py --only batch # 只测批量曲线
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

BASE = "http://localhost:11434"
MODEL = "nomic-embed-text"
OUT = Path(__file__).parent / ".cache" / "probe_result.json"


def post(path: str, payload: dict, timeout: float = 180) -> tuple[int, dict | str]:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except Exception as exc:                       # noqa: BLE001
        return 0, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------- ① 端点
def probe_endpoints() -> list[dict]:
    """同一段文本分别打三个候选端点，看哪个能用、返回结构长什么样。

    三者返回的键名不同，这就是必须实测的原因：
        /api/embed        → {"embeddings": [[...], ...]}   支持批量
        /api/embeddings   → {"embedding": [...]}           只支持单条，且键是 prompt
        /v1/embeddings    → {"data": [{"embedding": [...]}]}  OpenAI 兼容
    """
    text = "研发效能平台的检索增强生成模块"
    rows = []

    code, body = post("/api/embed", {"model": MODEL, "input": [text, "第二段"]})
    rows.append({
        "endpoint": "/api/embed",
        "ok": code == 200,
        "batch": bool(isinstance(body, dict) and len(body.get("embeddings", [])) == 2),
        "dim": len(body["embeddings"][0]) if code == 200 and body.get("embeddings") else 0,
        "note": "新版，支持批量（推荐）",
    })

    code, body = post("/api/embeddings", {"model": MODEL, "prompt": text})
    rows.append({
        "endpoint": "/api/embeddings",
        "ok": code == 200,
        "batch": False,
        "dim": len(body.get("embedding", [])) if code == 200 else 0,
        "note": "旧版，字段名是 prompt / embedding",
    })

    code, body = post("/v1/embeddings", {"model": MODEL, "input": [text]})
    items = body.get("data", []) if isinstance(body, dict) else []
    rows.append({
        "endpoint": "/v1/embeddings",
        "ok": code == 200,
        "batch": True,
        "dim": len(items[0]["embedding"]) if items else 0,
        "note": "OpenAI 兼容，便于以后换供应商",
    })
    return rows


# --------------------------------------------------------------------- ③ 延迟
def probe_latency(repeats: int = 5) -> dict:
    """单条调用的稳态延迟：先预热，再取中位数。

    用中位数而不是平均：偶发的一次 GC 或调度抖动会把平均值拉偏。
    """
    post("/api/embed", {"model": MODEL, "input": ["预热"]})          # 预热，不计时

    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        post("/api/embed", {"model": MODEL, "input": ["单条稳态测试"]})
        samples.append((time.perf_counter() - t0) * 1000)

    return {
        "samples_ms": [round(s) for s in samples],
        "median_ms": round(statistics.median(samples)),
        "min_ms": round(min(samples)),
        "max_ms": round(max(samples)),
    }


# --------------------------------------------------------------------- ④ 批量
def probe_batch(sizes: tuple[int, ...] = (1, 10, 30, 60, 120)) -> dict:
    """批量成本曲线，并用相邻两档的差估边际成本。

    模型假设：总耗时 = 固定开销 a + 边际成本 b × 条数 n
    两点估法：b = (t2 - t1) / (n2 - n1)
    只要各档的 b 基本一致，就说明「固定 + 线性」这个模型成立，
    也就能据此判断该不该批量。

    只改 n、不改文本内容（取同一个固定集合的前 n 条），
    保证边际成本是「每多一条」的成本，而不是「每多一条更长的文本」。
    """
    texts = [f"这是第 {i} 条待向量化的知识库片段，内容长度约三十字，用于测试批量吞吐。"
             for i in range(max(sizes))]
    curve, marginal = [], []
    prev = None
    for n in sizes:
        t0 = time.perf_counter()
        code, body = post("/api/embed", {"model": MODEL, "input": texts[:n]})
        ms = (time.perf_counter() - t0) * 1000
        got = len(body.get("embeddings", [])) if code == 200 else 0
        curve.append({"n": n, "ms": round(ms), "got": got,
                      "per_sec": round(got / (ms / 1000), 1) if ms else 0})
        if prev is not None:
            marginal.append({
                "from": prev["n"], "to": n,
                "ms_per_item": round((ms - prev["ms"]) / (n - prev["n"]), 1),
            })
        prev = {"n": n, "ms": ms}

    bs = [m["ms_per_item"] for m in marginal]
    b = statistics.median(bs) if bs else 0
    a = curve[0]["ms"] - b * curve[0]["n"] if curve else 0
    return {
        "curve": curve,
        "marginal": marginal,
        "fit": {"fixed_ms": round(a), "ms_per_item": b},
        "verdict_batch_worth": a > 10 * b if b else False,
    }


# --------------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="embedding 选型测速")
    ap.add_argument("--only", default="", choices=["", "endpoint", "latency", "batch"])
    args = ap.parse_args(argv)

    result: dict = {"model": MODEL, "measured_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    if args.only in ("", "endpoint"):
        print("=" * 74)
        print("① 三端点探测")
        print("=" * 74)
        rows = probe_endpoints()
        print(f"{'端点':<20}{'可用':<6}{'支持批量':<10}{'维度':<8}说明")
        for r in rows:
            print(f"{r['endpoint']:<20}{'✓' if r['ok'] else '✗':<6}"
                  f"{'✓' if r['batch'] else '✗':<10}{r['dim']:<8}{r['note']}")
        result["endpoints"] = rows

    if args.only in ("", "latency"):
        print()
        print("=" * 74)
        print("③ 单条稳态延迟（预热后测 5 次）")
        print("=" * 74)
        lat = probe_latency()
        print(f"  样本：{lat['samples_ms']} ms")
        print(f"  中位数 {lat['median_ms']} ms（min {lat['min_ms']} / max {lat['max_ms']}）")
        print("  注意：冷启动那次不计入，否则会把模型加载时间算成推理时间")
        result["latency"] = lat

    if args.only in ("", "batch"):
        print()
        print("=" * 74)
        print("④ 批量边际成本（只改条数，不改文本内容）")
        print("=" * 74)
        b = probe_batch()
        print(f"{'批量':>6}{'耗时ms':>10}{'条/秒':>10}{'边际ms/条':>12}")
        print("-" * 40)
        marginal = {m["to"]: m["ms_per_item"] for m in b["marginal"]}
        for row in b["curve"]:
            m = marginal.get(row["n"], "")
            print(f"{row['n']:>6}{row['ms']:>10}{row['per_sec']:>10}{m!s:>12}")
        fit = b["fit"]
        print()
        print(f"  拟合：总耗时 ≈ {fit['fixed_ms']} ms（固定）+ {fit['ms_per_item']} ms × 条数")
        print(f"  含义：{fit['fixed_ms']} ms 的固定开销相当于 "
              f"{round(fit['fixed_ms'] / fit['ms_per_item']) if fit['ms_per_item'] else 0} 条文本的成本")
        print(f"  结论：必须批量 = {b['verdict_batch_worth']}"
              f"（判据：固定开销 > 10 × 单条成本）")
        result["batch"] = b

        n26 = 26
        one_by_one = lat_default(lat_median=result.get("latency", {}).get("median_ms", 2050))
        print()
        print(f"  对当前语料（{n26} 条）的实际影响：")
        print(f"    逐条调用 ≈ {round(one_by_one * n26 / 1000, 1)} 秒"
              f"（{n26} × {one_by_one}ms）")
        est = fit["fixed_ms"] + fit["ms_per_item"] * n26
        print(f"    一次批量 ≈ {round(est / 1000, 1)} 秒")
        print(f"    差 {round(one_by_one * n26 / est, 1)} 倍")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"结果已存 {OUT.relative_to(Path(__file__).parent.parent.parent)}")
    return 0


def lat_default(lat_median: int) -> int:
    """没测延迟时用固定开销兜底，保证这一段也能打印。"""
    return lat_median


if __name__ == "__main__":
    raise SystemExit(main())
