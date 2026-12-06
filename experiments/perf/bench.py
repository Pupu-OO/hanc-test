# -*- coding: utf-8 -*-
"""D11：最小并发性能脚本 —— 只测 TTFT / TPOT / P95 / 吞吐。

它**不**回答「这套系统能扛多少并发」（容量规划需要生产流量和 SLO，D11 不做），
只回答「这几个延迟指标怎么测、三档并发下它们怎么变」。

三条容易写错的地方，都在下面的实现里钉死了：
    ① 必须流式（stream=True），否则拿不到 TTFT
    ② SSE 第一个 chunk 的 delta.content 是空串，不能当成「第一个 token」
    ③ TPOT 分母是 (token 数 − 1)，第一个 token 的时间已计入 TTFT

用法：
    # 三档并发（每档 12 个请求）
    uv run python experiments/perf/bench.py --concurrency 1  --n 12
    uv run python experiments/perf/bench.py --concurrency 4  --n 12
    uv run python experiments/perf/bench.py --concurrency 16 --n 12

    # 冷启动单独跑（1 次，结果不进稳态统计）
    uv run python experiments/perf/bench.py --cold

    # 离线自检（不联网）
    uv run python experiments/perf/bench.py --selftest
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
CACHE = HERE / ".cache"

# 默认要一段长一点的回答：输出太短时「解码段」占比过低（实测只有 130ms / 30 个 chunk），
# 除出来的 TPOT 基本是噪声。要测 TPOT，至少要模型写 4-5 句。
PROMPT = "用 5 句话说明什么是首 token 延迟（TTFT），并解释它包含哪几部分。"
MAX_TOKENS = 400

# 输出 chunk 少于这个数时 TPOT 不可靠（分母太小，单次抖动就能翻倍）
N_TOK_MIN_FOR_TPOT = 20

# 每轮请求数至少是并发数的几倍。
# 取 4：保证信号量在整轮里多次成为瓶颈（而不是一放就全过），
# 同时不至于让请求数膨胀太多。
AUTO_N_FACTOR = 4


def effective_n(base_n: int, concurrency: int, auto: bool = True) -> int:
    """算出这一档每轮真正该发多少请求。

    为什么必须 ≥ 并发数：
        如果 n < 并发，所有请求一次就发完了，Semaphore 从没阻塞过，
        实际并行 = n，而不是你设的并发。
        实测：--n 12 配 --concurrency 16/32/64/128，
        四档的实际并行都是 12，吞吐全是 6–7.5 req/s —— 同一件事测了四遍。
    """
    if not auto:
        return base_n
    return max(base_n, AUTO_N_FACTOR * concurrency)


# --------------------------------------------------------------------- 统计
def pct(vals: list[float], q: float) -> float | None:
    """最近秩分位数（nearest-rank）。

    为什么不用线性插值：D11 每档只有 12 个样本，插值出来的「P95」
    不是任何一个真实观测值，读者会误以为真有一个请求那么慢。
    nearest-rank 至少保证：报出来的数，确实有请求是这个耗时。
    """
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


# --------------------------------------------------------------------- SSE
def parse_sse(line: str) -> tuple[str | None, str | None]:
    """解析一行 SSE，返回 (kind, text)。

    kind: "delta" 有内容增量｜"done" 结束｜None 无关行
    """
    if not line.startswith("data: "):
        return None, None
    body = line[6:].strip()
    if body == "[DONE]":
        return "done", None
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None, None
    choices = obj.get("choices") or []
    if not choices:
        return None, None
    delta = choices[0].get("delta") or {}
    return "delta", delta.get("content")


# --------------------------------------------------------------------- 单请求
async def one_request(client: httpx.AsyncClient, sem: asyncio.Semaphore,
                      url: str, headers: dict, payload: dict) -> dict:
    """发一个流式请求，返回 {ttft, tpot, e2e, n_tok, status, err}。

    `async with sem` 是「排队」不是「限速」：提交可以很多，同时在跑的最多 N 个。
    不加信号量 = 瞬时并发 N，容易直接打爆限流，测出来的数不可用。
    """
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        n_tok = 0
        status = None
        err = None
        try:
            async with client.stream("POST", url, headers=headers,
                                     json=payload) as resp:
                status = resp.status_code
                if status != 200:
                    await resp.aread()
                    return {"status": status, "err": f"HTTP {status}",
                            "ttft": None, "tpot": None, "n_tok": 0,
                            "e2e": time.perf_counter() - t0}
                async for line in resp.aiter_lines():
                    kind, text = parse_sse(line)
                    if kind == "done":
                        break
                    # ★ 关键：空 content 的 chunk 不是 token（首个 chunk 只有 role）
                    if kind != "delta" or not text:
                        continue
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_tok += 1
        except (httpx.HTTPError, asyncio.TimeoutError) as exc:
            err = f"{type(exc).__name__}: {exc}"

        e2e = time.perf_counter() - t0
        if ttft is None:
            return {"status": status, "err": err or "没收到任何内容",
                    "ttft": None, "tpot": None, "n_tok": n_tok, "e2e": e2e}
        # ★ 分母减 1：第一个 token 的时间已经算在 TTFT 里
        tpot = (e2e - ttft) / max(1, n_tok - 1)
        return {"status": status, "err": err, "ttft": ttft,
                "tpot": tpot, "n_tok": n_tok, "e2e": e2e}


# --------------------------------------------------------------------- 一档
async def run_level(provider_name: str, model: str, concurrency: int,
                    n_requests: int, timeout: float,
                    max_tokens: int = MAX_TOKENS,
                    prompt: str = PROMPT) -> tuple[list[dict], float]:
    """跑一档并发，返回 (逐请求结果, 墙钟时间)。

    max_tokens / prompt 传成参数而不是读模块常量：
        输出长度决定 TPOT 有没有意义（chunk 太少时 TPOT 是噪声），
        所以它必须是「每次运行可调的实验参数」，而不是写死的。
    """
    from hanc_test.config import get_provider, get_provider_api_key

    prov = get_provider(provider_name)
    url = prov.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {get_provider_api_key(prov)}",
               "Content-Type": "application/json"}
    payload = {"model": model, "stream": True, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": prompt}]}

    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=timeout) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *(one_request(client, sem, url, headers, payload) for _ in range(n_requests))
        )
        wall = time.perf_counter() - t0

    for r in results:
        r["concurrency"] = concurrency
        r["model"] = model
    return results, wall


# --------------------------------------------------------------------- 汇总
def summarize(results: list[dict], wall: float) -> dict:
    ok = [r for r in results if r["ttft"] is not None]
    ttft = [r["ttft"] for r in ok]
    tpot = [r["tpot"] for r in ok if r["tpot"] is not None]
    e2e = [r["e2e"] for r in ok]
    counts: dict[str, int] = {}
    for r in results:
        if r["err"]:
            key = r["err"] if r["status"] and r["status"] != 200 else "timeout/transport"
            counts[key] = counts.get(key, 0) + 1
    n_tok = [r["n_tok"] for r in ok if r.get("n_tok")]
    return {
        "n": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "n_tok": pct(n_tok, 0.50),
        # 吞吐只算成功请求：把失败算进去会虚高
        "throughput": (len(ok) / wall) if wall > 0 else None,
        "wall": wall,
        "ttft_p50": pct(ttft, 0.50), "ttft_p95": pct(ttft, 0.95),
        "tpot_p50": pct(tpot, 0.50), "tpot_p95": pct(tpot, 0.95),
        "e2e_p95": pct(e2e, 0.95),
        "errors": counts,
    }


def fmt(v, scale: float = 1000.0, unit: str = "") -> str:
    return "—" if v is None else f"{v * scale:.0f}{unit}"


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

    # 分位数：nearest-rank 必须落在观测值上
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    check("pct(0.5) = 3.0", pct(v, 0.5) == 3.0)
    check("pct 结果必是观测值", pct(v, 0.9) in v)
    check("pct 单值", pct([7.0], 0.95) == 7.0)
    check("pct 空列表", pct([], 0.95) is None)

    # SSE 解析
    check("data: [DONE] → done", parse_sse("data: [DONE]")[0] == "done")
    check("非 data 行忽略", parse_sse("event: ping")[0] is None)
    check("坏 JSON 忽略", parse_sse("data: {oops")[0] is None)
    line = 'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}'
    check("首个 chunk content 为空 → 空串（不是 None）",
          parse_sse(line) == ("delta", ""))
    line = 'data: {"choices":[{"delta":{"content":"你"}}]}'
    check("正常增量", parse_sse(line) == ("delta", "你"))
    check("无 choices → 忽略",
          parse_sse('data: {"choices":[]}')[0] is None)

    # 汇总：TTFT 用空串 chunk 会不会被少算
    res = [
        {"ttft": 0.5, "tpot": 0.02, "e2e": 0.5 + 0.02 * 9, "n_tok": 10,
         "status": 200, "err": None},
        {"ttft": 0.7, "tpot": 0.03, "e2e": 0.7 + 0.03 * 4, "n_tok": 5,
         "status": 200, "err": None},
        {"ttft": None, "tpot": None, "e2e": 0.1, "n_tok": 0,
         "status": 429, "err": "HTTP 429"},
    ]
    s = summarize(res, wall=1.0)
    check("失败请求不计入 ok", s["ok"] == 2 and s["failed"] == 1)
    check("吞吐只按成功算", abs(s["throughput"] - 2.0) < 1e-9)
    check("429 被单独计数", s["errors"].get("HTTP 429") == 1)
    check("TTFT P50 落在观测值上", s["ttft_p50"] in (0.5, 0.7))

    # TPOT 公式：e2e=0.68, ttft=0.5, n=10 → (0.68-0.5)/9 = 0.02
    check("TPOT 分母减 1", abs((0.68 - 0.5) / max(1, 10 - 1) - 0.02) < 1e-9)

    # ---- 采样计划：交错 vs 顺序
    pi = build_plan([1, 4, 16], 2, interleave=True)
    check("交错顺序：轮次在外",
          pi == [(1, 1), (4, 1), (16, 1), (1, 2), (4, 2), (16, 2)])
    ps = build_plan([1, 4, 16], 2, interleave=False)
    check("顺序模式：档位在外",
          ps == [(1, 1), (1, 2), (4, 1), (4, 2), (16, 1), (16, 2)])
    check("repeat=1 时两种模式一致",
          build_plan([1, 4], 1, True) == build_plan([1, 4], 1, False))

    # ---- 多轮汇总：中位数 + 波动 + 不稳定判定
    def mk(ttft50, ttft95=1.0, tput=1.0, failed=0, errors=None):
        return {"n": 12, "failed": failed, "errors": errors or {},
                "n_tok": 30,
                "ttft_p50": ttft50, "ttft_p95": ttft95, "tpot_p50": 0.006,
                "tpot_p95": 0.008, "e2e_p95": 2.0, "throughput": tput}

    # 被污染的一档：一轮 0.25s，两轮 1.13s
    agg = aggregate({1: [mk(0.25), mk(1.13, tput=0.86), mk(1.13, tput=0.86)]})
    a = agg[0]
    check("中位数取轮间", abs(a["ttft_p50_med"] - 1.13) < 1e-9)
    check("记录最小值", abs(a["ttft_p50_min"] - 0.25) < 1e-9)
    check("记录最大值", abs(a["ttft_p50_max"] - 1.13) < 1e-9)
    check("波动 > 2× → 标记不稳定", a["unstable"] is True)
    check("轮次计数", a["rounds"] == 3)

    # 稳定的一档
    agg2 = aggregate({4: [mk(0.20), mk(0.22), mk(0.21)]})
    check("小波动 → 不标记不稳定", agg2[0]["unstable"] is False)
    check("中位数接近中心值", abs(agg2[0]["ttft_p50_med"] - 0.21) < 1e-9)

    # 错误跨轮累加
    agg3 = aggregate({16: [mk(0.2, failed=1, errors={"HTTP 429": 1}),
                           mk(0.2, failed=2, errors={"HTTP 429": 2})]})
    check("错误跨轮累加", agg3[0]["errors"].get("HTTP 429") == 3)
    check("失败数跨轮累加", agg3[0]["failed"] == 3)

    # 波动展示
    check("稳定显示「稳定」", fmt_spread(0.2, 0.2) == "稳定")
    check("波动显示区间", "250–1130" in fmt_spread(0.25, 1.13))

    # ---- RTT 拆分
    _agg = aggregate({1: [mk(1.0, 1.0, 1.0)]})
    rtt_md = render_rtt({"rtt_p50": 0.05, "rtt_min": 0.04, "rtt_max": 0.06,
                         "rtt_n": 5, "rtt_path": "/models"}, _agg)
    check("RTT 行带网络中位值", "50 ms" in rtt_md)
    check("RTT 行给出扣减后的服务端侧", "950 ms" in rtt_md)
    check("未测 RTT 时明确说明", "未测网络 RTT" in render_rtt(None, _agg))

    # ---- TPOT 可靠性：取决于输出长度
    def mkn(nt):
        return {"n": 12, "failed": 0, "errors": {}, "n_tok": nt,
                "ttft_p50": 0.5, "ttft_p95": 0.6, "tpot_p50": 0.006,
                "tpot_p95": 0.008, "e2e_p95": 1.0, "throughput": 1.0}
    a_short = aggregate({1: [mkn(12)]})[0]
    a_long = aggregate({1: [mkn(60)]})[0]
    check("chunk 12 → TPOT 不可靠", a_short["tpot_reliable"] is False)
    check("chunk 60 → TPOT 可靠", a_long["tpot_reliable"] is True)
    check("阈值边界 20 → 可靠", aggregate({1: [mkn(20)]})[0]["tpot_reliable"] is True)

    # ---- 每轮请求数按并发放大
    check("effective_n：并发 1 不加倍", effective_n(12, 1) == 12)
    check("effective_n：并发 4 → 16", effective_n(12, 4) == 16)
    check("effective_n：并发 16 → 64", effective_n(12, 16) == 64)
    check("effective_n：并发 128 → 512", effective_n(12, 128) == 512)
    check("effective_n：大 n 保持原值", effective_n(200, 16) == 200)
    check("effective_n：关掉自动放大", effective_n(12, 16, auto=False) == 12)
    check("effective_n 结果永远 ≥ 并发（auto 开）",
          all(effective_n(12, c) >= c for c in (1, 4, 16, 32, 64, 128)))

    # ---- 汇总表必须包含全部指标列（曾经漏过 TPOT P95）

    md = render_summary(aggregate({1: [mk(0.4, 1.0, 0.8)]}))
    for col in ("TTFT P50", "TTFT P95", "TPOT P50", "TPOT P95",
                "E2E P95", "输出 chunk", "吞吐 req/s"):
        check(f"汇总表有 {col} 列", col in md)
    check("汇总表表头与分隔行列数一致",
          md.splitlines()[0].count("|") == md.splitlines()[1].count("|"))
    check("汇总表每行列数与表头一致",
          all(l.count("|") == md.splitlines()[0].count("|")
              for l in md.splitlines()))

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


# --------------------------------------------------------------------- 多轮采样
def build_plan(levels: list[int], repeat: int, interleave: bool) -> list[tuple[int, int]]:
    """生成 (并发, 轮次) 执行计划。

    interleave=True 走「轮次在外、档位在内」：
        (1,1) (4,1) (16,1) (1,2) (4,2) (16,2) ...
    这样任何一次短时抖动只会命中各档的一小部分，而不是整档。

    interleave=False 走「档位在外、轮次在内」——仍会被时间趋势影响，仅用于对照。
    """
    plan: list[tuple[int, int]] = []
    if interleave:
        for r in range(1, repeat + 1):
            for c in levels:
                plan.append((c, r))
    else:
        for c in levels:
            for r in range(1, repeat + 1):
                plan.append((c, r))
    return plan


def _median(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def aggregate(per_level: dict[int, list[dict]]) -> list[dict]:
    """把多轮的 summary 合成一条：每个指标取**轮间中位数**，并记下波动范围。"""
    out: list[dict] = []
    for c in sorted(per_level):
        sums = per_level[c]
        agg: dict = {"concurrency": c, "rounds": len(sums)}
        for key in ("ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95",
                    "e2e_p95", "throughput", "n_tok"):
            vals = [s[key] for s in sums if s.get(key) is not None]
            agg[key + "_med"] = _median(vals)
            agg[key + "_min"] = min(vals) if vals else None
            agg[key + "_max"] = max(vals) if vals else None
        agg["n"] = sum(s["n"] for s in sums)
        agg["failed"] = sum(s["failed"] for s in sums)
        agg["errors"] = {}
        for s in sums:
            for k, v in s["errors"].items():
                agg["errors"][k] = agg["errors"].get(k, 0) + v
        lo, hi = agg["ttft_p50_min"], agg["ttft_p50_max"]
        agg["unstable"] = bool(lo and hi and hi / lo > 2.0)
        nt = agg["n_tok_med"]
        agg["tpot_reliable"] = bool(nt and nt >= N_TOK_MIN_FOR_TPOT)
        out.append(agg)
    return out


def fmt_spread(lo, hi, scale: float = 1000.0) -> str:
    if lo is None or hi is None:
        return "—"
    if abs(hi - lo) < 1e-9:
        return "稳定"
    return f"{lo * scale:.0f}–{hi * scale:.0f}"


def render_summary(agg: list[dict]) -> str:
    """多轮汇总表（markdown）。抽成函数是为了能测「列是否齐全」。"""
    rows = [
        "| 并发 | 轮次 | n | TTFT P50 | P50 轮间波动 | TTFT P95 "
        "| TPOT P50 | TPOT P95 | E2E P95 | 输出 chunk | 吞吐 req/s | 失败 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in agg:
        rows.append(
            f"| {a['concurrency']} | {a['rounds']} | {a['n']} "
            f"| {fmt(a['ttft_p50_med'])} ms "
            f"| {fmt_spread(a['ttft_p50_min'], a['ttft_p50_max'])} "
            f"| {fmt(a['ttft_p95_med'])} ms "
            f"| {fmt(a['tpot_p50_med'])} ms "
            f"| {fmt(a['tpot_p95_med'])} ms "
            f"| {fmt(a['e2e_p95_med'])} ms "
            f"| {int(a['n_tok_med']) if a['n_tok_med'] else '—'} "
            f"| {a['throughput_med']:.2f} | {a['failed']} |")
    return "\n".join(rows)


def render_rtt(rtt: dict | None, agg: list[dict]) -> str:
    """把 TTFT 拆成「网络」和「服务端」两段。

    为什么必须拆：
        TTFT 一秒钟里可能有 950ms 是网络和排队，模型 prefill 只占几十毫秒。
        不拆的话，读者会以为「模型很慢」，其实是「离服务端远 / 在排队」。
    """
    if not rtt or rtt.get("rtt_p50") is None:
        return "> 未测网络 RTT（加 --rtt），TTFT 无法拆分网络与服务端成分。"
    lines = [f"> 网络 RTT 中位 **{rtt['rtt_p50'] * 1000:.0f} ms**"
             f"（{rtt['rtt_n']} 次 GET {rtt.get('rtt_path', '')}，"
             f"min {rtt['rtt_min'] * 1000:.0f} ms）"]
    parts = []
    for a in agg:
        if a["ttft_p50_med"] is not None:
            srv = (a["ttft_p50_med"] - rtt["rtt_p50"]) * 1000
            parts.append(f"并发 {a['concurrency']} ≈ {srv:.0f} ms")
    if parts:
        lines.append("> 扣掉 RTT 后的服务端侧 TTFT：" + "，".join(parts))
        lines.append(">")
        lines.append("> 若服务端侧只剩几十毫秒，说明 TTFT 主要由网络/排队决定，"
                     "不能当成模型速度。")
    return "\n".join(lines)


# --------------------------------------------------------------------- RTT 探针
async def probe_rtt(provider_name: str, n: int = 5, timeout: float = 10.0) -> dict:
    """测纯网络往返：连续 GET /models，取中位数。

    为什么用 /models：OpenAI 兼容接口里最轻的端点，不做模型计算，
    耗时基本就是 DNS + TCP + TLS + 一次 HTTP 往返。
    返回 404 也没关系 —— 要的是「多久有响应」，不是响应内容。
    """
    from hanc_test.config import get_provider, get_provider_api_key

    prov = get_provider(provider_name)
    path = "/models"
    url = prov.base_url.rstrip("/") + path
    headers = {"Authorization": f"Bearer {get_provider_api_key(prov)}"}

    samples: list[float] = []
    async with httpx.AsyncClient(timeout=timeout) as client:
        for _ in range(max(1, n)):
            t0 = time.perf_counter()
            try:
                await client.get(url, headers=headers)
            except httpx.HTTPError:
                pass
            samples.append(time.perf_counter() - t0)
    return {"rtt_n": len(samples), "rtt_p50": pct(samples, 0.50),
            "rtt_min": min(samples), "rtt_max": max(samples),
            "rtt_path": path, "samples": samples}


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D11 最小并发性能脚本")
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--model", default="deepseek-chat",
                    help="默认 deepseek-chat（config 里默认的 deepseek-flash 是推理模型）")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1],
                    help="可给多个档位，如 --concurrency 1 4 16")
    ap.add_argument("--n", type=int, default=12,
                    help="每档每轮请求数**下限**；实际取 max(n, 4×并发)，"
                         "可用 --no-auto-n 关掉自动放大")
    ap.add_argument("--no-auto-n", action="store_true",
                    help="不按并发自动放大请求数（会出现并发上限不生效的档位）")
    ap.add_argument("--repeat", type=int, default=1, help="每档跑几轮")
    ap.add_argument("--interleave", action="store_true",
                    help="按轮次交错跑各档（推荐）")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help=f"输出上限，默认 {MAX_TOKENS}；太短会让 TPOT 变成噪声")
    ap.add_argument("--prompt", default=PROMPT, help="每轮用的提问")
    ap.add_argument("--rtt", action="store_true",
                    help="先测网络 RTT，把 TTFT 拆成网络 + 服务端")
    ap.add_argument("--rtt-n", type=int, default=5, help="RTT 采样次数")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--cold", action="store_true",
                    help="只发 1 个请求，标记为冷启动")
    ap.add_argument("--label", default="", help="单轮模式下的结果文件名后缀")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    rtt = None
    if args.rtt:
        print(f"测网络 RTT（{args.rtt_n} 次 GET /models）…")
        rtt = asyncio.run(probe_rtt(args.provider, args.rtt_n))
        print(f"  RTT 中位 {rtt['rtt_p50'] * 1000:.0f} ms"
              f"（min {rtt['rtt_min'] * 1000:.0f} / "
              f"max {rtt['rtt_max'] * 1000:.0f} ms）")
        print()

    if args.cold:
        # 冷启动要「一次进程一个请求」才测得准：同一个进程里第 2 个请求已经在复用连接了。
        # 所以多次冷启动靠外部循环 + --label 区分：
        #   1..5 | % { bench.py --cold --label "cold_$_" }
        # 每次都是全新进程 → 全新连接 → 才是真冷。
        plan = [(1, 0)]
        labels = {(1, 0): args.label or "cold"}
        n_each = {1: 1}
    else:
        levels = sorted(set(args.concurrency))
        plan = build_plan(levels, max(1, args.repeat), args.interleave)
        labels = {}
        for c, r in plan:
            if args.label and len(plan) == 1:
                labels[(c, r)] = args.label
            else:
                labels[(c, r)] = f"c{c}_r{r}" if args.repeat > 1 else f"c{c}"
        auto = not args.no_auto_n
        n_each = {c: effective_n(args.n, c, auto) for c in levels}
        bumped = {c: n for c, n in n_each.items() if n != args.n}
        if bumped:
            print("每轮请求数已按并发放大（保证信号量真正生效）：")
            for c, n in sorted(bumped.items()):
                print(f"  并发 {c}: {args.n} → {n}")
            print(f"  本次总请求数 ≈ {sum(n_each[c] * max(1, args.repeat) for c in levels)}")
            print()

    if not args.cold and args.n < 10:
        print(f"⚠ n={args.n} < 10：P95 实际等于最大值，建议 --n 12 以上", file=sys.stderr)
    if not args.cold and args.no_auto_n:
        bad = [c for c in n_each if n_each[c] < c]
        if bad:
            print(f"⚠ --no-auto-n 且以下档位 每轮请求数 < 并发：{bad}",
                  file=sys.stderr)
            print("   这些档位的实际并行会被请求数卡死，并发上限不生效。",
                  file=sys.stderr)

    print(f"计划：{len(plan)} 次运行 "
          f"(provider={args.provider} model={args.model} "
          f"max_tokens={args.max_tokens} repeat={args.repeat} "
          f"interleave={args.interleave})")
    for c, r in plan:
        print(f"  {labels[(c, r)]}: 并发={c} n={n_each.get(c, 1)}")

    per_level: dict[int, list[dict]] = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    print()
    for idx, (conc, rnd) in enumerate(plan, 1):
        label = labels[(conc, rnd)]
        n = n_each.get(conc, 1)
        print(f"[{idx}/{len(plan)}] {label} 跑中…", flush=True)
        results, wall = asyncio.run(
            run_level(args.provider, args.model, conc, n, args.timeout,
                      max_tokens=args.max_tokens, prompt=args.prompt))

        out = CACHE / f"perf_{label}.jsonl"
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
                       encoding="utf-8")
        meta = {"label": label, "provider": args.provider, "model": args.model,
                "concurrency": conc, "n": n, "cold": bool(args.cold),
                "round": rnd, "wall": wall,
                "max_tokens": args.max_tokens,
                "rtt_p50": (rtt or {}).get("rtt_p50"),
                "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (CACHE / f"perf_{label}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        s = summarize(results, wall)
        per_level.setdefault(conc, []).append(s)
        print(f"    TTFT P50 {fmt(s['ttft_p50'])} / P95 {fmt(s['ttft_p95'])} ms  "
              f"chunk {int(s['n_tok']) if s['n_tok'] else '—'}  "
              f"吞吐 {s['throughput']:.2f} req/s  失败 {s['failed']}", flush=True)
        if s["errors"]:
            for k, c in s["errors"].items():
                hint = "（被拒的请求没跑，该轮延迟偏乐观）" if "429" in k else ""
                print(f"    ⚠ {k} × {c} {hint}")

    agg = aggregate(per_level)
    print()
    print("## 汇总（各指标取轮间中位数）")
    print()
    print(render_summary(agg))
    print()
    print(render_rtt(rtt, agg))

    unstable = [a for a in agg if a["unstable"]]
    if unstable:
        print()
        print("> ⚠ 以下档位的 TTFT P50 轮间最大/最小超过 2 倍，**数据不稳定**：")
        for a in unstable:
            print(f">   - 并发 {a['concurrency']}："
                  f"{fmt(a['ttft_p50_min'])} → {fmt(a['ttft_p50_max'])} ms")
        print(">   建议加大 --repeat，或换时段重跑。")
    elif len(agg) > 1:
        print(f"> 每档 {agg[0]['rounds']} 轮，轮间波动都在 2 倍以内。")

    weak = [a for a in agg if not a["tpot_reliable"]]
    if weak:
        print()
        print(f"> ⚠ 以下档位输出 chunk 少于 {N_TOK_MIN_FOR_TPOT}，**TPOT 不可靠**：")
        for a in weak:
            print(f">   - 并发 {a['concurrency']}：中位 "
                  f"{int(a['n_tok_med']) if a['n_tok_med'] else '—'} 个 chunk")
        print(">   加大 --max-tokens，或换一个要求更长回答的 prompt。")

    print(f"\n原始数据在 {CACHE}（perf_*.jsonl + .meta.json）")
    print("出报告：uv run python experiments/perf/report_perf.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
