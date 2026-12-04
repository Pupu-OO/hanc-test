# -*- coding: utf-8 -*-
"""D9：算「平均答案长度」和「单次评测成本」。

两个数各有各的坑
    长度：均值会被长尾拉偏；含不含引用标记也会差 6%
    成本：**必须从 API 的 usage 拿 token**，按字数估只能给量级

当前状态（2026-11-30 查证）
    项目里没有任何地方记录 `usage` / `prompt_tokens` / `completion_tokens`。
    所以本脚本默认走「按字符估算」，并在输出里**明确标记为估算**。
    要得到精确值，需要一个能记录 usage 的客户端（见文末说明）。

用法
    # 只算长度
    python cost_report.py --pipeline .cache/pipeline_kimi_hybrid.jsonl

    # 长度 + 成本估算（价格按你账单填，单位：元/百万 token）
    python cost_report.py --pipeline .cache/pipeline_kimi_hybrid.jsonl \
        --price-in 1.0 --price-out 2.0

    # 有真实 usage 时（每行一次调用）
    python cost_report.py --pipeline ... --usage .cache/usage.jsonl

usage.jsonl 格式（每行一次调用）
    {"call": "pipeline"|"ragas"|"score", "prompt_tokens": 812, "completion_tokens": 46}
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

# 一次完整评测的调用次数（30 条样本）
CALLS = {
    "pipeline": 30,        # 生成答案
    "ragas": 120,          # 4 指标 × 30
    "score": 30,           # 1–5 分打分
}
# RAGAS 各指标的 prompt 里额外带的固定文字（估算用，量级参考 metrics.py）
RAGAS_TEMPLATE_CHARS = 700
# SCORE_PROMPT 的实际长度（judge_score.py 里 3202 字符，会随 rubric 变）
DEFAULT_SCORE_PROMPT_CHARS = 3200


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def length_stats(rows: list[dict]) -> dict:
    """答案长度分布。

    为什么报中位数：一条 500 字的长答案就能把均值拉高 15 字，
    而中位数不受影响。跨模型比较时两个都要看。
    """
    lens = [len(r.get("answer") or "") for r in rows]
    if not lens:
        return {}
    return {
        "n": len(lens),
        "mean": round(sum(lens) / len(lens), 1),
        "median": st.median(lens),
        "min": min(lens),
        "max": max(lens),
        "total": sum(lens),
    }


def strip_citations(text: str) -> str:
    """去掉 [1] [2] 这类引用标记，用来算「净字数」。"""
    import re
    return re.sub(r"\[\d+\]", "", text or "")


def estimate_tokens(chars: float, chars_per_token: float = 1.5) -> int:
    """按字符数估 token。

    中文在主流 tokenizer 上约 1 token ≈ 1.3–1.6 个汉字，取 1.5 居中。
    **这是估算**，误差可达 ±20%；要精确必须读 API 的 usage。
    """
    return int(round(chars / chars_per_token))


def estimate_cost(rows: list[dict], price_in: float, price_out: float,
                  chars_per_token: float, score_prompt_chars: int) -> dict:
    """按「一次完整评测」估成本（单位：元）。

    成本 = Σ(输入 token) × 输入单价 + Σ(输出 token) × 输出单价
    单价单位：元 / 百万 token。
    """
    n = len(rows)
    if n == 0:
        return {}

    # ---- 生成端：输入 = 问题 + 召回片段；输出 = 答案
    in_gen = sum(len(r.get("question") or "") +
                 sum(len(c) for c in (r.get("contexts") or []))
                 for r in rows)
    out_gen = sum(len(r.get("answer") or "") for r in rows)

    # ---- RAGAS judge：输入 ≈ 问题 + 片段 + 答案 + 模板；输出 ≈ 短 JSON
    in_ragas = (in_gen + out_gen) * 4 + RAGAS_TEMPLATE_CHARS * 4 * n
    out_ragas = 120 * (len(rows) and 200)          # 每个判定约 200 token

    # ---- 1–5 分 judge：输入 = 长 prompt + 问题 + 片段 + 答案；输出 = 短 JSON
    in_score = (score_prompt_chars + in_gen / n + out_gen / n) * n
    out_score = 150 * n

    parts = {
        "生成": (n, in_gen, out_gen),
        "RAGAS judge": (4 * n, in_ragas, out_ragas),
        "打分 judge": (n, in_score, out_score),
    }
    total_in = sum(p[1] for p in parts.values())
    total_out = sum(p[2] for p in parts.values())
    cost = (total_in * price_in + total_out * price_out) / 1_000_000

    return {
        "parts": parts,
        "total_in_tokens": estimate_tokens(total_in, chars_per_token),
        "total_out_tokens": estimate_tokens(total_out, chars_per_token),
        "cost_yuan": round(cost, 4),
        "calls": sum(p[0] for p in parts.values()),
    }


def load_usage(path: Path) -> dict:
    """读真实 usage（每行一次调用），汇总成与 estimate_cost 同构的结构。"""
    agg: dict[str, list[int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = r.get("call", "other")
        agg.setdefault(key, [0, 0, 0])
        agg[key][0] += 1
        agg[key][1] += int(r.get("prompt_tokens") or 0)
        agg[key][2] += int(r.get("completion_tokens") or 0)
    return agg


def render_length(stats: dict, rows: list[dict]) -> str:
    L = [f"## 答案长度（n={stats['n']}）", ""]
    L.append("| 指标 | 字符数 |")
    L.append("|---|---|")
    L.append(f"| **均值** | **{stats['mean']}** |")
    L.append(f"| 中位数 | {stats['median']} |")
    L.append(f"| 最短 / 最长 | {stats['min']} / {stats['max']} |")
    clean = sum(len(strip_citations(r.get("answer") or "")) for r in rows)
    L.append(f"| 剥掉引用标记后 | {clean}（引用占 "
             f"{(stats['total'] - clean) / max(1, stats['total']) * 100:.1f}%） |")
    L.append("")
    L.append("> 均值与中位数差得越多，说明长尾越明显；只报均值会掩盖它。")
    L.append("")
    return "\n".join(L)


def render_cost(cost: dict, price_in: float, price_out: float,
                estimated: bool) -> str:
    L = [f"## 单次评测成本（{'估算' if estimated else '按 usage 实测'}）", ""]
    L.append(f"> 单价：输入 {price_in} 元/百万 token，输出 {price_out} 元/百万 token")
    if estimated:
        L.append("> ⚠ **这是估算**：按字符数 ÷ 1.5 折算 token，误差可能 ±20%。")
        L.append("> 要精确必须读 API 响应的 `usage.prompt_tokens` / `completion_tokens`。")
    L.append("")
    L.append("| 环节 | 调用次数 | 输入字符 | 输出字符 |")
    L.append("|---|---|---|---|")
    for name, (calls, cin, cout) in cost["parts"].items():
        L.append(f"| {name} | {calls} | {cin:,} | {cout:,} |")
    L.append(f"| **合计** | **{cost['calls']}** | "
             f"**{sum(p[1] for p in cost['parts'].values()):,}** | "
             f"**{sum(p[2] for p in cost['parts'].values()):,}** |")
    L.append("")
    L.append(f"- 估算输入 token：**{cost['total_in_tokens']:,}**")
    L.append(f"- 估算输出 token：**{cost['total_out_tokens']:,}**")
    L.append(f"- **单次评测成本 ≈ ¥{cost['cost_yuan']}**")
    L.append("")
    biggest = max(cost["parts"].items(), key=lambda kv: kv[1][1] * price_in + kv[1][2] * price_out)
    L.append(f"> **成本大头是「{biggest[0]}」**——judge 的 prompt 本身很长"
             f"（打分场景约 3200 字符），每次调用都带着它。")
    L.append("> 所以「省成本」的重点往往不是少跑样本，而是**缩短 judge prompt**。")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="算答案长度与单次评测成本")
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--usage", default="")
    ap.add_argument("--price-in", type=float, default=1.0, help="元/百万 token")
    ap.add_argument("--price-out", type=float, default=2.0)
    ap.add_argument("--chars-per-token", type=float, default=1.5)
    ap.add_argument("--score-prompt-chars", type=int, default=DEFAULT_SCORE_PROMPT_CHARS)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    p = Path(args.pipeline)
    if not p.is_file():
        print(f"找不到：{p}", file=sys.stderr)
        return 2
    rows = load_rows(p)
    stats = length_stats(rows)
    if not stats:
        print("管道文件里没有 answer 字段", file=sys.stderr)
        return 2

    md = [f"# 成本与长度报告：`{p.name}`", "", render_length(stats, rows)]

    if args.usage and Path(args.usage).is_file():
        agg = load_usage(Path(args.usage))
        tot_in = sum(v[1] for v in agg.values())
        tot_out = sum(v[2] for v in agg.values())
        calls = sum(v[0] for v in agg.values())
        cost = (tot_in * args.price_in + tot_out * args.price_out) / 1_000_000
        md.append(f"## 单次评测成本（按 usage 实测）")
        md.append("")
        md.append("| 环节 | 调用次数 | 输入 token | 输出 token |")
        md.append("|---|---|---|---|")
        for name, (c, i, o) in agg.items():
            md.append(f"| {name} | {c} | {i:,} | {o:,} |")
        md.append(f"| **合计** | **{calls}** | **{tot_in:,}** | **{tot_out:,}** |")
        md.append("")
        md.append(f"- **单次评测成本 = ¥{cost:.4f}**")
        md.append("")
    else:
        cost = estimate_cost(rows, args.price_in, args.price_out,
                             args.chars_per_token, args.score_prompt_chars)
        md.append(render_cost(cost, args.price_in, args.price_out, estimated=True))

    text = "\n".join(md)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\n已写入 {args.out}")
    return 0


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

    rows = [{"id": f"q{i:02d}", "question": "问" * 20,
             "contexts": ["材" * 100] * 5,
             "answer": "答" * (10 * i)} for i in range(1, 31)]

    s = length_stats(rows)
    check("n 正确", s["n"] == 30)
    check("均值 = (10+20+...+300)/30 = 155", abs(s["mean"] - 155.0) < 0.01)
    check("中位数 = 155", abs(s["median"] - 155) < 0.1)
    check("最短 10 / 最长 300", s["min"] == 10 and s["max"] == 300)

    # 长尾：一条 5000 字会把均值拉高，但中位数不动
    long_tail = rows[:-1] + [dict(rows[-1], answer="答" * 5000)]
    s2 = length_stats(long_tail)
    check("长尾把均值拉高", s2["mean"] > s["mean"] + 100)
    check("中位数几乎不变", abs(s2["median"] - s["median"]) < 20)

    # 引用剥离
    check("剥引用", strip_citations("答案[1][12]") == "答案")
    check("无引用时不变", strip_citations("答案") == "答案")

    # token 折算
    check("1500 字 / 1.5 = 1000 token", estimate_tokens(1500, 1.5) == 1000)
    check("chars_per_token 调大 → token 变少",
          estimate_tokens(1500, 3.0) < estimate_tokens(1500, 1.5))

    # 成本
    c = estimate_cost(rows, price_in=1.0, price_out=2.0,
                      chars_per_token=1.5, score_prompt_chars=3200)
    check("总调用次数 = 180", c["calls"] == 180)
    check("生成 30 次", c["parts"]["生成"][0] == 30)
    check("RAGAS 120 次", c["parts"]["RAGAS judge"][0] == 120)
    check("成本为正", c["cost_yuan"] > 0)
    # 价格翻倍 → 成本翻倍
    c2 = estimate_cost(rows, price_in=2.0, price_out=4.0,
                       chars_per_token=1.5, score_prompt_chars=3200)
    # 价格翻倍 → 成本翻倍（cost_yuan 保留 4 位，容差放宽到 1e-3）
    check("价格翻倍成本翻倍", abs(c2["cost_yuan"] - c["cost_yuan"] * 2) < 1e-3)
    # 空输入
    check("空 rows 返回 {}", estimate_cost([], 1.0, 2.0, 1.5, 3200) == {})

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
