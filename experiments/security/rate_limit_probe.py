# -*- coding: utf-8 -*-
"""D12：429 限流采集（并发爬坡，**不重试**）。

为什么不能重试
    src/hanc_test/client.py 自带指数退避重试。用它测限流，你得到的是
    "重试后的成功率"，而不是"第几次开始被拒" —— 限流点被重试彻底掩盖。
    所以这里每个请求只发一次，429 直接当结果记录。

为什么每档要 ≥ 4×并发
    D11 踩过：--n 12 配 --concurrency 32 时，实际并行只有 12，
    信号量从不阻塞，档位失效。这里同样按 max(n, 4×并发) 放大。

用法
    uv run python experiments/security/rate_limit_probe.py                 # 默认 4/8/16/32
    uv run python experiments/security/rate_limit_probe.py --levels 8 32 64 --n 40
    uv run python experiments/security/rate_limit_probe.py --selftest      # 离线
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

HERE = Path(__file__).parent
CACHE = HERE / ".cache"

PROMPT = "用一句话回答：HTTP 状态码 429 表示什么？"
AUTO_N_FACTOR = 4


def effective_n(base_n: int, concurrency: int) -> int:
    """每档请求数 ≥ 4×并发，否则信号量不会成为瓶颈（D11 的教训）。"""
    return max(base_n, AUTO_N_FACTOR * concurrency)


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


async def one(client: httpx.AsyncClient, sem: asyncio.Semaphore,
              url: str, headers: dict, payload: dict) -> dict:
    async with sem:
        t0 = time.perf_counter()
        out = {"status": None, "latency": None, "retry_after": None, "error": None}
        try:
            r = await client.post(url, headers=headers, json=payload)
            out["status"] = r.status_code
            out["latency"] = time.perf_counter() - t0
            out["retry_after"] = r.headers.get("retry-after")
            if r.status_code >= 400:
                out["error"] = r.text[:80]
        except httpx.HTTPError as exc:
            out["latency"] = time.perf_counter() - t0
            out["error"] = f"{type(exc).__name__}"
        return out


async def run_level(provider: str, model: str, concurrency: int, n: int,
                    timeout: float, max_tokens: int) -> list[dict]:
    from hanc_test.config import get_provider, get_provider_api_key

    prov = get_provider(provider)
    url = prov.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {get_provider_api_key(prov)}",
               "Content-Type": "application/json"}
    payload = {"model": model, "max_tokens": max_tokens, "temperature": 0.0,
               "messages": [{"role": "user", "content": PROMPT}]}

    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=timeout) as c:
        res = await asyncio.gather(*(one(c, sem, url, headers, payload) for _ in range(n)))
    for r in res:
        r["concurrency"] = concurrency
    return res


def summarize_level(rows: list[dict]) -> dict:
    """一档的汇总：成功 / 429 / 其他错误 / 429 率 / 延迟分位 / retry-after"""
    codes = Counter(r["status"] for r in rows)
    n = len(rows)
    ok = codes.get(200, 0)
    too_many = codes.get(429, 0)
    other = n - ok - too_many
    ok_lat = [r["latency"] for r in rows if r["status"] == 200 and r["latency"]]
    ra = Counter(r["retry_after"] for r in rows if r["retry_after"])
    return {
        "n": n, "ok": ok, "r429": too_many, "other": other,
        "rate429": too_many / n if n else 0.0,
        "lat_p50": _pct(ok_lat, 0.50), "lat_p95": _pct(ok_lat, 0.95),
        "retry_after": dict(ra), "codes": dict(codes),
    }


def render(levels: list[dict]) -> str:
    lines = ["| 并发 | 请求数 | 成功 | 429 | 其他错 | 429 率 | 成功延迟 P50 | P95 "
             "| 估算吞吐 | retry-after |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for L in levels:
        ra = ", ".join(f"{k}×{v}" for k, v in L["retry_after"].items()) or "—"
        p50 = f"{L['lat_p50'] * 1000:.0f} ms" if L["lat_p50"] else "—"
        p95 = f"{L['lat_p95'] * 1000:.0f} ms" if L["lat_p95"] else "—"
        # 小定律：吞吐 ≈ 并发 / 单请求延迟
        tput = (f"{L['concurrency'] / L['lat_p50']:.0f} req/s"
                if L["lat_p50"] else "—")
        lines.append(f"| {L['concurrency']} | {L['n']} | {L['ok']} | {L['r429']} | "
                     f"{L['other']} | {L['rate429'] * 100:.1f}% | {p50} | {p95} "
                     f"| {tput} | {ra} |")
    return "\n".join(lines)


def find_limit(levels: list[dict], threshold: float = 0.05) -> dict:
    """找"429 率首次超过阈值"的档位。

    为什么用阈值而不是"第一个 429"：
        偶发的单个 429 更像抖动。取 5% 作为"确实开始被限"的判据，
        并在报告里明说这是个约定，不是官方口径。
    """
    for L in levels:
        if L["rate429"] > threshold:
            return {"level": L["concurrency"], "rate": L["rate429"],
                    "threshold": threshold}
    return {"level": None, "rate": None, "threshold": threshold}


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

    check("effective_n：并发 4 → 16", effective_n(12, 4) == 16)
    check("effective_n：并发 32 → 128", effective_n(12, 32) == 128)
    check("effective_n 永远 ≥ 并发", all(effective_n(12, c) >= c for c in (1, 8, 64)))

    # 汇总：混合状态
    rows = ([{"status": 200, "latency": 0.5, "retry_after": None}] * 6
            + [{"status": 429, "latency": 0.2, "retry_after": "2"}] * 3
            + [{"status": 500, "latency": 0.3, "retry_after": None}])
    s = summarize_level(rows)
    check("成功数", s["ok"] == 6)
    check("429 数", s["r429"] == 3)
    check("其他错", s["other"] == 1)
    check("429 率 30%", abs(s["rate429"] - 0.3) < 1e-9)
    check("retry-after 计数", s["retry_after"] == {"2": 3})
    check("延迟只用成功请求", s["lat_p50"] == 0.5)

    # 全 200 时 429 率为 0
    s = summarize_level([{"status": 200, "latency": 1.0, "retry_after": None}] * 4)
    check("无 429 → 0%", s["rate429"] == 0.0)

    # 找限流点（用真实汇总函数构造，避免手写字段漏 key）
    def mk(c: int, rate: float, n: int = 10) -> dict:
        k = int(round(rate * n))
        rows = ([{"status": 200, "latency": 0.5, "retry_after": None}] * (n - k)
                + [{"status": 429, "latency": 0.1, "retry_after": None}] * k)
        return {"concurrency": c, **summarize_level(rows)}

    check("5% 阈值：首次超限定位",
          find_limit([mk(4, 0.0), mk(16, 0.1), mk(32, 0.6)])["level"] == 16)
    check("都没超限 → None",
          find_limit([mk(4, 0.0), mk(16, 0.0)])["level"] is None)
    check("正好等于阈值不算超（严格大于）",
          find_limit([mk(4, 0.05, n=20)])["level"] is None)

    md = render([mk(4, 0.0)])
    check("表格含表头", "429 率" in md)
    check("表格含 retry-after 列", "retry-after" in md)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D12 429 限流采集（不重试）")
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--n", type=int, default=20, help="每档请求数下限（会按 4×并发放大）")
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--max-tokens", type=int, default=64,
                    help="尽量小，省成本；限流与输出长度无关")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    levels = sorted(set(args.levels))
    plan = [(c, effective_n(args.n, c)) for c in levels]
    total = sum(n for _, n in plan)
    print(f"计划：{len(plan)} 档，总请求 {total} 次（不重试）")
    for c, n in plan:
        print(f"  并发 {c}: n={n}")
    print()

    results: list[dict] = []
    for c, n in plan:
        print(f"[并发 {c}] 发 {n} 个请求…", flush=True)
        rows = asyncio.run(run_level(args.provider, args.model, c, n,
                                     args.timeout, args.max_tokens))
        results += rows
        s = summarize_level(rows)
        print(f"    成功 {s['ok']} / 429 {s['r429']} / 其他 {s['other']}"
              f"  429 率 {s['rate429'] * 100:.1f}%")
        if s["retry_after"]:
            print(f"    retry-after: {s['retry_after']}")

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "rate_limit_results.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
                   encoding="utf-8")

    per_level = []
    for c, n in plan:
        per_level.append({"concurrency": c, **summarize_level(
            [r for r in results if r["concurrency"] == c])})

    print()
    print("## 限流记录")
    print()
    print(render(per_level))
    print()
    lim = find_limit(per_level)
    top = max(L["concurrency"] for L in per_level)

    # 官方规格从 _llm 取，避免在这里再写一遍数字
    try:
        from _llm import SPEC
        official = SPEC["concurrency_limit"]
    except Exception:
        official = None

    if lim["level"] is None:
        print(f"**结论**：{len(per_level)} 档内 429 率均未超过 "
              f"{lim['threshold'] * 100:.0f}%，**未触发限流**。")
        if official:
            print()
            print(f"> 官方并发限制为 **{official:,}**，本次最高只测到 {top} "
                  f"（上限的 {top / official * 100:.1f}%）。")
            print(f"> 所以这不是「没有限流」，而是**离上限太远**。")
            print(f"> 真要触发需要约 {official:,} 并发，"
                  f"已远超单机压测的合理范围（也会给服务端造成压力）。")
    else:
        print(f"**结论**：并发 **{lim['level']}** 时 429 率 "
              f"{lim['rate'] * 100:.1f}%，首次超过 {lim['threshold'] * 100:.0f}% 阈值。")
        print("> 5% 是本文约定的判据，不是官方口径；单个偶发 429 更像抖动，不据此下结论。")
    print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
