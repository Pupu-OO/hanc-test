# -*- coding: utf-8 -*-
"""D11：把 bench.py 跑出的逐请求数据汇总成一张表 + 拐点判断。

为什么和 bench.py 分开：
    跑一次要花钱和时间；渲染表格不该依赖重跑。
    原始数据落盘一次（.cache/perf_*.jsonl），报告可以反复生成。

用法：
    uv run python experiments/perf/report_perf.py
    uv run python experiments/perf/report_perf.py --write   # 写成 PERFORMANCE_REPORT.md
    uv run python experiments/perf/report_perf.py --selftest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
CACHE = HERE / ".cache"

# SLO 门槛：来自 MLPerf Inference 的 conversational 场景（TTFT 2000ms / TPOT 200ms）。
# 注意：这是二手转述，写正式报告前应核对 MLCommons 规则原文。
SLO_TTFT_MS = 2000.0
SLO_TPOT_MS = 200.0

# 判「冷启动」需要的最小样本量。
# 1 个样本的 P50 就是它自己，与另一档 36 个样本的 P50 不可比 ——
# 实测踩过：cold n=1 时报了「冷启动明显 1.29×」，而该值其实落在稳态轮间波动区间内。
MIN_COLD_SAMPLES = 5

# 判「拐点」的启发式阈值（明确写出来，免得读者以为是标准定义）
#
# 为什么用「效率比」而不是两个绝对阈值：
#   吞吐涨 1.86× 但延迟涨 3.6× 时，用绝对阈值（吞吐<1.5 且 延迟>2.0）会漏判，
#   可它明明是笔亏本买卖 —— 多接 86% 的请求，代价是每 20 个用户多等 3 倍。
#   所以改用 gain / ratio：
#       效率 ≥ 1  吞吐涨得比延迟快 → 划算
#       效率 < 1  延迟涨得比吞吐快 → 拐点
EFFICIENCY_MIN = 1.0    # 吞吐增长倍数 / 延迟恶化倍数，低于此即拐点
TTFT_SPIKE_MIN = 2.0    # 兜底：延迟单独恶化超过此倍数也要提示


# --------------------------------------------------------------------- 统计
def pct(vals: list[float], q: float) -> float | None:
    """最近秩分位数。与 bench.py 同一口径（单一定义，不重复实现）。"""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def summarize(rows: list[dict], wall: float | None) -> dict:
    ok = [r for r in rows if r.get("ttft") is not None]
    ttft = [r["ttft"] for r in ok]
    tpot = [r["tpot"] for r in ok if r.get("tpot") is not None]
    e2e = [r["e2e"] for r in ok]
    errs: dict[str, int] = {}
    for r in rows:
        if r.get("err"):
            errs[r["err"]] = errs.get(r["err"], 0) + 1

    # 没有 meta 里的 wall 时，用「最后一个请求的结束时刻」兜底。
    # 这是下界（并发时墙钟 < 各请求之和），会让吞吐略偏高 —— 所以标记 caveat。
    derived = False
    if not wall:
        wall = max((r.get("e2e") or 0) + 0 for r in rows) or None
        derived = True

    n_tok = [r["n_tok"] for r in rows if r.get("n_tok")]
    return {
        "n": len(rows), "ok": len(ok), "failed": len(rows) - len(ok),
        "n_tok": pct(n_tok, 0.50),
        "ttft_p50": pct(ttft, 0.50), "ttft_p95": pct(ttft, 0.95),
        "tpot_p50": pct(tpot, 0.50), "tpot_p95": pct(tpot, 0.95),
        "e2e_p95": pct(e2e, 0.95),
        "throughput": (len(ok) / wall) if wall else None,
        "wall": wall, "wall_derived": derived,
        "errors": errs,
    }


# --------------------------------------------------------------------- 读盘
def group_label(cold: bool, conc: int, labels: list[str]) -> str:
    """给「一组多轮」起标签。

    必须带 cold 标志：冷启动和稳态的并发都是 1，只用 c1 会撞名，
    实测就出现了表格里两行都叫 c1 的情况。
    """
    if cold:
        return "cold"
    if len(labels) == 1:
        return labels[0]
    return f"c{conc}"


def _median(vals: list[float]) -> float | None:
    import statistics
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def load_levels(cache: Path) -> list[dict]:
    """读 .cache/perf_*.jsonl，**按并发分组**，多轮取轮间中位数。

    为什么分组而不是一个文件一行：
        加了 --repeat 3 之后，同一并发会有 c1_r1/c1_r2/c1_r3 三个文件。
        直接把三行并排展示，读者会以为测了三个不同的配置。
        正确做法是合成一行（中位数），另外把波动范围单列出来 ——
        波动大恰恰是要暴露的信息，不能被平均掉。
    """
    groups: dict[tuple[bool, int], list[dict]] = {}
    for f in sorted(cache.glob("perf_*.jsonl")):
        label = f.stem[len("perf_"):]
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            continue
        meta_p = f.with_suffix(".meta.json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        conc = meta.get("concurrency", rows[0].get("concurrency")) or 1
        cold = bool(meta.get("cold")) or label == "cold"
        groups.setdefault((cold, int(conc)), []).append({
            "label": label,
            "model": meta.get("model", rows[0].get("model", "")),
            "meta": meta,
            "summary": summarize(rows, meta.get("wall")),
        })

    levels: list[dict] = []
    for (cold, conc), items in groups.items():
        sums = [x["summary"] for x in items]
        metas = [x["meta"] for x in items if x.get("meta")]
        med: dict = {}
        for key in ("ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95",
                    "e2e_p95", "throughput", "n_tok"):
            vals = [s[key] for s in sums if s.get(key) is not None]
            med[key] = _median(vals)
        med["n"] = sum(s["n"] for s in sums)
        med["ok"] = sum(s["ok"] for s in sums)
        med["failed"] = sum(s["failed"] for s in sums)
        med["errors"] = {}
        for s in sums:
            for k, v in s["errors"].items():
                med["errors"][k] = med["errors"].get(k, 0) + v
        med["wall"] = None
        med["wall_derived"] = any(s["wall_derived"] for s in sums)

        lo = min([s["ttft_p50"] for s in sums if s.get("ttft_p50") is not None],
                 default=None)
        hi = max([s["ttft_p50"] for s in sums if s.get("ttft_p50") is not None],
                 default=None)
        rtt_vals = [m.get("rtt_p50") for m in metas if m.get("rtt_p50")]
        levels.append({
            "rtt": _median(rtt_vals) if rtt_vals else None,
            "label": group_label(cold, conc, [x["label"] for x in items]),
            "labels": [x["label"] for x in items],
            "concurrency": conc, "cold": cold,
            "model": items[0]["model"], "rounds": len(items),
            "summary": med,
            "spread": (lo, hi),
            "unstable": bool(lo and hi and hi / lo > 2.0),
        })
    # cold 排第一（时间顺序上先冷启后稳态），其余按并发递增
    levels.sort(key=lambda x: (0 if x["cold"] else 1, x["concurrency"] or 0))
    return levels


# --------------------------------------------------------------------- 拐点
def find_knee(levels: list[dict]) -> dict:
    """找「吞吐增长收益递减、同时 TTFT P95 明显恶化」的那一档。

    返回 {"level": 档位名或None, "steps": [...], "why": 说明}

    明确这是**启发式**，不是标准定义：
        收益递减：吞吐增长倍数 < GAIN_MIN
        TTFT 恶化：TTFT P95 增长倍数 > TTFT_SPIKE_MIN
    两个条件同时成立才算拐点 —— 只看吞吐会漏掉「吞吐还在涨但延迟已经崩」的情况。
    """
    steady = [x for x in levels if not x["cold"]]
    steps = []
    for prev, cur in zip(steady, steady[1:]):
        a, b = prev["summary"], cur["summary"]
        if not a["throughput"] or not b["throughput"]:
            continue
        gain = b["throughput"] / a["throughput"]
        ratio = ((b["ttft_p95"] or 0) / a["ttft_p95"]) if a["ttft_p95"] else None
        eff = (gain / ratio) if ratio else None
        steps.append({"label": cur["label"], "gain": gain,
                      "ttft_ratio": ratio, "efficiency": eff})

    knee = None
    for s in steps:
        if s["efficiency"] is not None and s["efficiency"] < EFFICIENCY_MIN:
            knee = s
            break

    if knee:
        why = (f"`{knee['label']}`：吞吐涨 {knee['gain']:.2f}×，"
               f"但 TTFT P95 涨 {knee['ttft_ratio']:.1f}× —— "
               f"效率比 {knee['efficiency']:.2f} < 1，"
               f"多接的请求换不回多等的延迟 → 服务端开始排队")
    elif steps and max((s["ttft_ratio"] or 0) for s in steps) > TTFT_SPIKE_MIN:
        worst = max(steps, key=lambda s: s["ttft_ratio"] or 0)
        why = (f"没有效率比 <1 的档位，但 `{worst['label']}` 的 TTFT P95 "
               f"已涨 {worst['ttft_ratio']:.1f}× —— 延迟在恶化，建议再加一档确认拐点位置")
    elif steps:
        why = (f"三档内未见拐点（判据：效率比 = 吞吐增长 / TTFT 增长 < {EFFICIENCY_MIN}）。"
               f"可能并发档位不够大，或服务端还远未饱和。")
    else:
        why = "只有一档有效数据，无法判断拐点。"
    return {"level": knee["label"] if knee else None, "steps": steps, "why": why}


# --------------------------------------------------------------------- 渲染
def fmt_ms(v) -> str:
    return "—" if v is None else f"{v * 1000:.0f}"


def render(levels: list[dict]) -> str:
    L: list[str] = []
    add = L.append

    n_steady = len([x for x in levels if not x["cold"]])
    add(f"## 实测（{n_steady} 档并发"
        + (" + 冷启动" if any(x["cold"] for x in levels) else "") + "）")
    add("")
    multi = any(x.get("rounds", 1) > 1 for x in levels)
    add("| 档位 | 并发 | 轮次 | n | TTFT P50 | P50 轮间波动 | TTFT P95 "
        "| TPOT P50 | TPOT P95 | E2E P95 | 输出 chunk | 吞吐 req/s | 失败 |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in levels:
        s = x["summary"]
        lo, hi = x.get("spread", (None, None))
        if lo is None or hi is None:
            spread = "—"
        elif abs(hi - lo) < 1e-9:
            spread = "稳定"
        else:
            spread = f"{lo * 1000:.0f}–{hi * 1000:.0f}"
            if x.get("unstable"):
                spread = f"**{spread}**"
        add(f"| {x['label']} | {x['concurrency'] if x['concurrency'] is not None else '—'} "
            f"| {x.get('rounds', 1)} | {s['n']} "
            f"| {fmt_ms(s['ttft_p50'])} ms | {spread} "
            f"| {fmt_ms(s['ttft_p95'])} ms "
            f"| {fmt_ms(s['tpot_p50'])} ms | {fmt_ms(s['tpot_p95'])} ms "
            f"| {fmt_ms(s['e2e_p95'])} ms "
            f"| {int(s['n_tok']) if s.get('n_tok') else '—'} "
            f"| {s['throughput']:.2f} | {s['failed']} |")
    # 紧跟表格说明「轮间波动」这一列的口径 —— 它解释的是本表，不是后面任何一节
    singles = [x for x in levels
               if x.get("rounds", 1) > 1 and x["summary"]["n"] == x["rounds"]]
    if singles:
        names = "、".join(f"`{x['label']}`" for x in singles)
        add("")
        add(f"> 注：{names} 每轮只发 1 个请求（共 {singles[0]['rounds']} 次），"
            f"所以「P50 轮间波动」是这 {singles[0]['rounds']} 个取值的 "
            f"**最小值–最大值**，"
            f"不是置信区间，也不是 P5–P95。")

    # 错误与口径提示
    notes: list[str] = []
    for x in levels:
        s = x["summary"]
        for k, c in s["errors"].items():
            if "429" in k:
                notes.append(f"- `{x['label']}` 有 {c} 个 429：**该档延迟偏乐观**"
                             f"（被拒的请求没跑，剩下都是恰好通过的）")
            else:
                notes.append(f"- `{x['label']}` 错误 {k} × {c}")
        if s["wall_derived"]:
            notes.append(f"- `{x['label']}` 缺 meta 文件的墙钟时间，吞吐按最大 e2e 兜底估算（偏乐观）")
    for x in levels:
        if x.get("unstable"):
            lo, hi = x["spread"]
            notes.append(f"`{x['label']}` 的 TTFT P50 轮间从 {lo * 1000:.0f} ms 到 "
                         f"{hi * 1000:.0f} ms（**超过 2 倍**）→ "
                         f"数据不稳定，不要据此下结论；建议加大 --repeat 或换时段重跑")
    if notes:
        add("")
        for n in notes:
            add(f"> ⚠ {n}")

    # ---- 网络 vs 服务端
    rtt = next((x["rtt"] for x in levels if x.get("rtt")), None)
    if rtt:
        add("")
        add("## 网络 vs 服务端")
        add("")
        add(f"网络 RTT 中位 **{rtt * 1000:.0f} ms**（`--rtt` 探针，GET /models）。")
        add("")
        add("| 档位 | TTFT P50 | 扣掉 RTT 后的服务端侧 | 网络占比 |")
        add("|---|---|---|---|")
        for x in levels:
            v = x["summary"]["ttft_p50"]
            if v is None:
                continue
            srv = (v - rtt) * 1000
            share = rtt / v * 100 if v else None
            add(f"| {x['label']} | {v * 1000:.0f} ms | {srv:.0f} ms "
                f"| {share:.0f}% |")
        add("")
        add("> 网络占比越高，TTFT 越不能当「模型速度」看。")

    # 拐点
    knee = find_knee(levels)
    add("")
    add("## 拐点判断")
    add("")
    if knee["steps"]:
        add("| 相邻档位 | 吞吐增长 | TTFT P95 增长 | 效率比 | 读法 |")
        add("|---|---|---|---|---|")
        for s in knee["steps"]:
            r = "—" if s["ttft_ratio"] is None else f"{s['ttft_ratio']:.1f}×"
            e = "—" if s["efficiency"] is None else f"{s['efficiency']:.2f}"
            if s["efficiency"] is None:
                verdict = "—"
            elif s["efficiency"] < EFFICIENCY_MIN:
                verdict = "**不划算（拐点）**"
            else:
                verdict = "划算（吞吐涨得比延迟快）"
            mark = ""
            unstable_labels = {x["label"] for x in levels if x.get("unstable")}
            if s["label"] in unstable_labels:
                mark = "（数据不稳定，仅参考）"
            add(f"| → {s['label']} | {s['gain']:.2f}× | {r} | {e} | {verdict}{mark} |")
        add("")
    # TTFT 主要被网络吃掉时，拐点判断没有意义
    net_dominated = False
    if rtt:
        steady_vals = [x["summary"]["ttft_p50"] for x in levels
                       if not x["cold"] and x["summary"]["ttft_p50"]]
        if steady_vals and all(v > 0 and rtt / v > 0.5 for v in steady_vals):
            net_dominated = True

    unstable = [x for x in levels if x.get("unstable") and not x["cold"]]
    if net_dominated:
        add("**结论：暂不下结论** —— 所有档位的 TTFT 里网络 RTT 占一半以上，"
            "剩下的服务端侧只有几十毫秒，三档之间的差异落在测量噪声里。")
        add("")
        add("> 要测拐点，需要先把网络成分压下去（就近部署 / 同区域 runner），"
            "或者改用「服务端侧耗时」作指标。")
    elif unstable:
        names = "、".join(f"`{x['label']}`（{x['spread'][0] * 1000:.0f}–"
                          f"{x['spread'][1] * 1000:.0f} ms）" for x in unstable)
        add(f"**结论：暂不下结论** —— {names} 的轮间波动超过 2 倍，"
            f"拿它算出的效率比没有意义（被污染的档会把效率比虚高到几十倍，"
            f"看起来「特别划算」，实际是分母失真）。")
        add("")
        add("> 先重跑不稳定档（`--repeat 3 --interleave`），让轮间波动收敛到 2 倍以内，"
            "再判拐点。")
    else:
        add(f"**结论**：{knee['why']}")
    add("")
    add(f"> 判据是启发式：效率比 = 吞吐增长倍数 / TTFT P95 增长倍数，"
        f"低于 {EFFICIENCY_MIN} 即判拐点。不是标准定义，只是「换得不划算」的量化。")

    # 对照 SLO 门槛
    steady = [x for x in levels if not x["cold"]]
    if steady:
        worst = max(steady, key=lambda x: (x["summary"]["ttft_p95"] or 0))
        s = worst["summary"]
        cold = next((x for x in levels if x["cold"]), None)

        add("")
        add("## 对照 SLO 门槛")
        add("")
        add(f"门槛取 MLPerf conversational 档：TTFT ≤ {SLO_TTFT_MS:.0f} ms、"
            f"TPOT ≤ {SLO_TPOT_MS:.0f} ms。")
        add("")
        ttft_ms = (s["ttft_p95"] or 0) * 1000
        tpot_ms = (s["tpot_p95"] or 0) * 1000
        warn = "（该档数据不稳定）" if worst.get("unstable") else ""
        add(f"1. 最慢的一档（`{worst['label']}`）{warn}TTFT P95 = **{ttft_ms:.0f} ms**，"
            f"对 {SLO_TTFT_MS:.0f} ms → "
            f"{'**过线**' if ttft_ms <= SLO_TTFT_MS else '**未过线**'}")
        add(f"2. 同一档 TPOT P95 = **{tpot_ms:.0f} ms/token**，"
            f"对 {SLO_TPOT_MS:.0f} ms → "
            f"{'**过线**' if tpot_ms <= SLO_TPOT_MS else '**未过线**'}")
        # 冷启动要和「并发 1 的稳态」比，不是和最差档比
        base1 = next((x for x in steady if x["concurrency"] == 1), steady[0])
        if cold and cold["summary"]["ttft_p50"] and base1["summary"]["ttft_p50"]:
            c_ms = cold["summary"]["ttft_p50"] * 1000
            n_cold = cold["summary"]["n"]
            b_ms = base1["summary"]["ttft_p50"] * 1000
            ratio = cold["summary"]["ttft_p50"] / base1["summary"]["ttft_p50"]
            lo, hi = base1.get("spread", (None, None))
            in_range = (lo is not None and hi is not None
                        and lo <= cold["summary"]["ttft_p50"] <= hi)

            if n_cold < MIN_COLD_SAMPLES:
                # 样本量不够，直接不下结论
                tail = (f"但**只有 {n_cold} 个样本**，不足以判定冷启动："
                        f"单样本没有分位数可言，无法与稳态 P50（{b_ms:.0f} ms，"
                        f"基于 {base1['summary']['n']} 个样本）比较。")
                if in_range:
                    tail += (f" 且该值落在稳态轮间波动 {lo * 1000:.0f}–"
                             f"{hi * 1000:.0f} ms 之内，两者不可区分。")
                tail += f" 要下结论需 `--cold` 至少跑 {MIN_COLD_SAMPLES} 次取中位数。"
                add(f"3. 冷启动 TTFT = **{c_ms:.0f} ms**，{tail}")
            elif in_range:
                add(f"3. 冷启动 TTFT = **{c_ms:.0f} ms**（{n_cold} 次中位），"
                    f"落在稳态轮间波动 {lo * 1000:.0f}–{hi * 1000:.0f} ms 之内 → "
                    f"**与稳态不可区分**，该服务端没有可测量的冷启动。")
            elif ratio >= 1.2:
                add(f"3. 冷启动 TTFT = **{c_ms:.0f} ms**（{n_cold} 次中位），"
                    f"是并发 1 稳态 P50 的 **{ratio:.2f}×**，且超出稳态波动区间 → "
                    f"冷启动明显（多出来的部分主要是连接建立）")
            else:
                add(f"3. 冷启动 TTFT = **{c_ms:.0f} ms**（{n_cold} 次中位），"
                    f"与稳态接近（{ratio:.2f}×）—— 连接复用已生效，"
                    f"或该服务端没有明显冷启动")
        else:
            add("3. 冷启动未单独跑（加 `--cold` 补一次）")
        add("")
        add("> 门槛是**外部规则**，不是你系统的 SLO。真正的 SLO 要业务定。")
    return "\n".join(L)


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

    def lvl(label, conc, ttft_p95, tpft_p95, tput, cold=False, err=None):
        rows = [{"ttft": ttft_p95, "tpot": tpft_p95, "e2e": ttft_p95 * 2,
                 "n_tok": 10, "err": err}]
        return {"label": label, "concurrency": conc, "cold": cold, "model": "m",
                "summary": summarize(rows, wall=1.0 / tput if tput else None)}

    # 1. 典型拐点：c1→c4 线性涨，c4→c16 吞吐只涨 1.2× 而 TTFT 涨 3×
    levels = [
        lvl("cold", 1, 1.2, 0.05, 0.5, cold=True),
        lvl("c1", 1, 0.6, 0.045, 0.8),
        lvl("c4", 4, 0.9, 0.046, 1.6),
        lvl("c16", 16, 2.7, 0.047, 1.9),
    ]
    k = find_knee(levels)
    check("拐点落在 c16", k["level"] == "c16")
    check("结论里有排队说明", "排队" in k["why"])
    check("两个 step 都算出来", len(k["steps"]) == 2)

    # 2. 没有拐点（吞吐一直线性涨，TTFT 涨幅小）
    levels2 = [
        lvl("c1", 1, 0.6, 0.04, 0.8),
        lvl("c4", 4, 0.8, 0.04, 3.2),
        lvl("c16", 16, 1.0, 0.04, 12.8),
    ]
    k2 = find_knee(levels2)
    check("无拐点时 level 为 None", k2["level"] is None)
    check("无拐点提示加大档位", "加" in k2["why"] or "饱和" in k2["why"])

    # 3. 只有吞吐涨、TTFT 也涨很多 → 也算拐点（避免只看吞吐）
    levels3 = [lvl("c1", 1, 0.5, 0.04, 1.0), lvl("c4", 4, 2.0, 0.04, 1.2)]
    check("吞吐小涨但 TTFT 崩 → 仍判拐点", find_knee(levels3)["level"] == "c4")

    # 4. 单档不崩
    check("单档不崩", find_knee([lvl("c1", 1, 0.5, 0.04, 1.0)])["level"] is None)

    # 5. 429 会计入错误并出现在渲染里
    levels4 = [lvl("c16", 16, 0.5, 0.04, 1.0, err="HTTP 429")]
    md = render(levels4)
    check("渲染里有 429 提示", "429" in md and "偏乐观" in md)

    # 6. 缺 wall 时标记 wall_derived
    s = summarize([{"ttft": 0.5, "tpot": 0.04, "e2e": 1.0, "n_tok": 10, "err": None}], None)
    check("缺 wall → 标记 derived", s["wall_derived"] is True)

    # 7. 分位数与 bench 一致（最近秩）
    check("pct 最近秩", pct([1.0, 2.0, 3.0], 0.95) in (2.0, 3.0))

    # 8. 分组标签：冷启动与稳态同并发时不能撞名
    check("单轮非 cold 标签保持原样",
          group_label(False, 1, ["c1_r1"]) == "c1_r1")
    check("多轮非 cold → c1", group_label(False, 1, ["c1_r1", "c1_r2"]) == "c1")
    check("多轮 cold → cold（不是 c1）",
          group_label(True, 1, ["cold_1", "cold_2"]) == "cold")
    check("单轮 cold → cold",
          group_label(True, 1, ["cold"]) == "cold")
    check("cold 与稳态同并发但标签不同",
          group_label(True, 1, ["cold_1", "cold_2"])
          != group_label(False, 1, ["c1_r1", "c1_r2"]))

    # 9. 冷启动：n 太少不许说「明显」
    def with_cold(n_cold, cold_ms, base_ms=0.40, lo=0.39, hi=0.47):
        c = lvl("cold", 1, cold_ms, 0.006, 0.7, cold=True)
        c["summary"]["n"] = n_cold
        b = lvl("c1", 1, base_ms, 0.006, 1.0)
        b["summary"]["n"] = 36
        b["spread"] = (lo, hi)
        return render([c, b])

    # n=1 且超出稳态区间（= 用户真实情况：cold 513ms，稳态 389–465ms）
    md_n1_out = with_cold(1, 0.513)
    check("cold n=1 → 不下结论", "不足以判定" in md_n1_out)
    check("cold n=1 → 不出现「冷启动明显」", "冷启动明显" not in md_n1_out)

    # n=1 且落在稳态区间内 → 额外说明两者不可区分
    md_n1_in = with_cold(1, 0.45)
    check("cold n=1 且落在区间内 → 明说不可区分", "不可区分" in md_n1_in)
    check("cold n=1 且落在区间内 → 仍不下结论", "不足以判定" in md_n1_in)

    md_n6 = with_cold(6, 0.80, base_ms=0.40, lo=0.39, hi=0.47)
    check("cold n=6 且明显超出 → 可以说明显", "冷启动明显" in md_n6)

    md_overlap = with_cold(6, 0.45, base_ms=0.40, lo=0.39, hi=0.47)
    check("cold n=6 但落在区间内 → 不可区分", "不可区分" in md_overlap)

    # 10. 每轮 1 个样本时要说明波动是极差
    c1_ = lvl("cold", 1, 0.455, 0.006, 0.7, cold=True)
    c1_["summary"]["n"] = 6
    c1_["rounds"] = 6
    c1_["spread"] = (0.344, 0.601)
    md_ext = render([c1_])
    check("每轮单样本 → 说明是 min–max", "最小值–最大值" in md_ext)
    check("每轮单样本 → 明确不是置信区间", "不是置信区间" in md_ext)

    # 11. 报表必须含全部指标列（曾经漏过 TPOT P95）
    md5 = render([lvl("c1", 1, 0.4, 0.006, 1.0)])
    for col in ("TTFT P50", "TTFT P95", "TPOT P50", "TPOT P95",
                "E2E P95", "输出 chunk", "吞吐 req/s"):
        check(f"报表有 {col} 列", col in md5)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D11 性能结果汇总")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--write", action="store_true",
                    help="写 PERFORMANCE_REPORT.md（默认只打印）")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    cache = Path(args.cache)
    levels = load_levels(cache)
    if not levels:
        print(f"{cache} 里没有 perf_*.jsonl，先跑 bench.py", file=sys.stderr)
        return 2

    md = render(levels)
    print(md)
    if args.write:
        out = HERE / "PERFORMANCE_REPORT.md"
        out.write_text("# D11 性能实测\n\n" + md + "\n", encoding="utf-8")
        print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
