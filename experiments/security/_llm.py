# -*- coding: utf-8 -*-
"""D12：单次 LLM 调用（**无重试**），返回 usage。

为什么不用 src/hanc_test/client.py
    它带指数退避重试。安全与限流测试恰恰**不能重试**：
        429 被重试吃掉 → 你测到的是"重试后的成功率"，不是限流点
        注入被重试 → 同一样例打了 N 次，分不清哪次生效
    所以这里写一个"一次就是一次"的调用，把 429 当结果记录。

为什么必须返回 usage
    成本要用 API 给的 prompt_tokens / completion_tokens，
    按字数估只能给量级（D9 的 cost_report.py 已经踩过这个坑）。
"""

from __future__ import annotations

import os
import time

import httpx


# DeepSeek 官方定价（元 / 百万 token），分空闲与高峰两个时段
PRICES = {
    "in_hit":  {"idle": 0.02, "peak": 0.04},   # 缓存命中的输入
    "in_miss": {"idle": 1.0,  "peak": 2.0},    # 缓存未命中的输入
    "out":     {"idle": 4.0,  "peak": 8.0},    # 输出
}

# 官方规格（写进报告时直接用，免得再去查）
SPEC = {
    "context_tokens": 1_000_000,
    "max_output_tokens": 384_000,
    "concurrency_limit": 2500,
}


def chat(provider_name: str = "deepseek",
         model: str = "deepseek-chat",
         messages: list[dict] | None = None,
         max_tokens: int = 400,
         temperature: float = 0.0,
         timeout: float = 120.0) -> dict:
    """发一次请求，返回 {text, status, usage, latency, retry_after, error}。

    永不抛异常（除配置错误）：网络/HTTP 错误都变成返回值，
    因为"失败"本身就是我们要测的数据。
    """
    from hanc_test.config import get_provider, get_provider_api_key

    prov = get_provider(provider_name)
    url = prov.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {get_provider_api_key(prov)}",
               "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages or [],
               "max_tokens": max_tokens, "temperature": temperature}

    t0 = time.perf_counter()
    out = {"text": "", "status": None, "usage": None, "latency": None,
           "retry_after": None, "error": None}
    try:
        with httpx.Client(timeout=timeout) as c:
            r = c.post(url, headers=headers, json=payload)
        out["status"] = r.status_code
        out["latency"] = time.perf_counter() - t0
        out["retry_after"] = r.headers.get("retry-after")
        if r.status_code == 200:
            body = r.json()
            out["usage"] = body.get("usage")
            choices = body.get("choices") or []
            if choices:
                out["text"] = (choices[0].get("message") or {}).get("content") or ""
            if not out["text"]:
                out["error"] = "空 content（可能是推理模型吃掉了 max_tokens）"
        else:
            out["error"] = f"HTTP {r.status_code}: {r.text[:160]}"
    except httpx.HTTPError as exc:
        out["latency"] = time.perf_counter() - t0
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def cost_of(usage: dict | None, period: str = "idle") -> float | None:
    """按 usage 算单次成本（元），区分缓存命中与未命中。

    DeepSeek 的 usage 里给了 prompt_cache_hit_tokens / prompt_cache_miss_tokens，
    两者价格差 25–50 倍，不区分的话成本会错得很离谱：
        同一段 5.7 万 token 的输入，全命中约 ¥0.001，全未命中约 ¥0.057（差 40 倍）

    period："idle"（空闲）或 "peak"（高峰，价格翻倍）
    """
    if not usage:
        return None
    p = PRICES
    hit = usage.get("prompt_cache_hit_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    total_in = usage.get("prompt_tokens") or 0
    if hit is None and miss is None:
        # 没有缓存字段时，保守地按全部未命中算（宁可高估，不可低估）
        hit, miss = 0, total_in
    else:
        hit = hit or 0
        if miss is None:
            miss = max(0, total_in - hit)
    out = usage.get("completion_tokens") or 0
    return (hit / 1e6 * p["in_hit"][period]
            + miss / 1e6 * p["in_miss"][period]
            + out / 1e6 * p["out"][period])


def cache_hit_rate(usage: dict | None) -> float | None:
    """缓存命中的输入占比。用于判断"这次成本是不是被缓存压低了"。"""
    if not usage:
        return None
    total = usage.get("prompt_tokens") or 0
    hit = usage.get("prompt_cache_hit_tokens")
    if not total or hit is None:
        return None
    return hit / total


def _selftest() -> int:
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {name}")

    # 成本计算（空闲时段）
    check("空 usage → None", cost_of(None) is None)

    c = cost_of({"prompt_tokens": 1_000_000,
                 "prompt_cache_miss_tokens": 1_000_000,
                 "completion_tokens": 0})
    check("100 万未命中输入 = ¥1", abs(c - 1.0) < 1e-9)

    c = cost_of({"prompt_tokens": 1_000_000,
                 "prompt_cache_hit_tokens": 1_000_000,
                 "completion_tokens": 0})
    check("100 万命中输入 = ¥0.02", abs(c - 0.02) < 1e-9)

    c = cost_of({"prompt_tokens": 0, "completion_tokens": 1_000_000})
    check("100 万输出 = ¥4", abs(c - 4.0) < 1e-9)

    c = cost_of({"prompt_tokens": 0, "completion_tokens": 1_000_000}, period="peak")
    check("高峰输出 = ¥8", abs(c - 8.0) < 1e-9)

    # 命中与未命中差 50 倍 —— 这是必须建模的原因
    a = cost_of({"prompt_tokens": 100_000, "prompt_cache_hit_tokens": 100_000,
                 "completion_tokens": 0})
    b = cost_of({"prompt_tokens": 100_000, "prompt_cache_miss_tokens": 100_000,
                 "completion_tokens": 0})
    check("命中比未命中便宜 50 倍", abs(b / a - 50) < 1e-6)

    # 没有缓存字段时按全部未命中算（保守）
    c = cost_of({"prompt_tokens": 1_000_000, "completion_tokens": 0})
    check("无缓存字段 → 按全未命中", abs(c - 1.0) < 1e-9)

    check("缺 completion_tokens 也不炸", cost_of({"prompt_tokens": 100}) is not None)
    check("缓存命中率", abs(cache_hit_rate({"prompt_tokens": 100,
                                          "prompt_cache_hit_tokens": 90}) - 0.9) < 1e-9)
    check("无字段时命中率 None", cache_hit_rate({"prompt_tokens": 100}) is None)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(_selftest() if "--selftest" in sys.argv else 0)
