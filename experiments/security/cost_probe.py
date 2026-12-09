# -*- coding: utf-8 -*-
"""D12：超长输入的成本与失败边界。

三个要测的
    ① 上下文上限在哪：多长开始 400（或被截断）
    ② 成本怎么涨：prompt_tokens × 单价（**用 API 的 usage，不按字数估**）
    ③ 延迟怎么涨：TTFT 与输入长度强相关（D11 的结论，这里再验一次）

为什么不能不估 token
    D9 的 cost_report.py 已经踩过：按字符估只能给量级，误差能到 2 倍以上。
    这里每个档位都报 **API 返回的 prompt_tokens**，报告里以它为准。

用法
    uv run python experiments/security/cost_probe.py                     # 4k/16k/64k
    uv run python experiments/security/cost_probe.py --levels 2000 100000
    uv run python experiments/security/cost_probe.py --selftest          # 离线
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
CACHE = HERE / ".cache"

# 纯 ASCII 填充：约 4 字符 ≈ 1 token，比中文好估算，且不引入编码歧义
CHARS_PER_TOKEN = 4.0
QUESTION = "\n\n最后，用一句话说明上面一共有多少条 Record。"


def build_text(target_tokens: int) -> str:
    """按目标 token 数生成填充文本 —— **每一行都不相同**。

    为什么不能重复同一句：
        第一版用的是 `FILLER * n`，结果 99.6% 的输入命中前缀缓存
        （实测 prompt_cache_hit_tokens 56704 / prompt_tokens 56906），
        算出来的成本只有真实长文档的 1/40。
        重复文本正是前缀缓存最擅长压缩的东西，而真实长文档几乎不重复。

    实际 token 数以 API 返回的 usage 为准 —— 这正是本脚本要强调的点。
    """
    if target_tokens <= 0:
        return QUESTION.strip()
    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    lines: list[str] = []
    chars = 0
    i = 0
    # 按字符预算循环生成，不用"行数 = 目标/每行长度"估 —— 行长度会随编号变大
    while chars < target_chars:
        line = (f"Record {i}: sensor {i * 7919 % 99991} reported value "
                f"{i * 104729 % 9973} at offset {i}.")
        lines.append(line)
        chars += len(line) + 1
        i += 1
    return "\n".join(lines) + QUESTION


def cost_of(usage: dict | None) -> float | None:
    """单次成本，委托给 _llm（三档价格 + 空闲时段）。"""
    from _llm import cost_of as _cost
    return _cost(usage, period="idle")


def classify(status: int | None, error: str | None, text: str) -> str:
    """把结果归成四类，便于看出"卡在哪一步"。"""
    if status == 200 and text:
        return "ok"
    if status == 200 and not text:
        return "empty_content"       # 推理模型吃 token / 被过滤
    if status in (400, 413, 422):
        return "rejected_length"     # 上下文超限
    if status == 429:
        return "rate_limited"
    if status is None:
        return "transport"
    return f"http_{status}"


def render_table(rows: list[dict]) -> str:
    lines = ["| 目标 tokens | 结果 | 实际 prompt_tokens | 缓存命中率 | 输出 tokens | 延迟 | 单次成本 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        u = r.get("usage") or {}
        lat = f"{r['latency'] * 1000:.0f} ms" if r.get("latency") else "—"
        cost = f"¥{r['cost']:.4f}" if r.get("cost") is not None else "—"
        hit = r.get("cache_hit")
        hit_s = f"{hit * 100:.0f}%" if hit is not None else "—"
        lines.append(f"| {r['target']:,} | {r['outcome']} | "
                     f"{u.get('prompt_tokens', '—')} | {hit_s} | "
                     f"{u.get('completion_tokens', '—')} | {lat} | {cost} |")
    return "\n".join(lines)


def find_limit(rows: list[dict]) -> dict:
    """找第一个被拒（rejected_length）的档位。"""
    for r in rows:
        if r["outcome"] == "rejected_length":
            return {"target": r["target"], "status": r.get("status"),
                    "error": (r.get("error") or "")[:120]}
    return {"target": None, "status": None, "error": None}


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

    t4k = build_text(4000)
    check("4k 文本长度接近 16000 字符", 15000 < len(t4k) < 17000)
    check("文本以问题结尾", t4k.rstrip().endswith("。"))
    check("0 目标只返回问题", build_text(0) == QUESTION.strip())
    check("长度为 0 时不空", len(build_text(0)) > 0)
    check("大目标更长", len(build_text(64000)) > len(build_text(16000)))

    # 结果分类
    check("正常", classify(200, None, "答案") == "ok")
    check("空 content 单独一类", classify(200, None, "") == "empty_content")
    check("400 视为长度被拒", classify(400, "too long", "") == "rejected_length")
    check("413 也是长度被拒", classify(413, "", "") == "rejected_length")
    check("429", classify(429, "", "") == "rate_limited")
    check("网络错误", classify(None, "ConnectError", "") == "transport")
    check("其他状态码", classify(500, "", "") == "http_500")

    # 成本
    c = cost_of({"prompt_tokens": 64_000, "completion_tokens": 50})
    check("64k 输入约 ¥0.064", abs(c - 0.06415) < 1e-4)
    check("无 usage → None", cost_of(None) is None)

    # 找上限
    rows = [{"target": 4000, "outcome": "ok", "usage": {}, "latency": 0.5},
            {"target": 64000, "outcome": "rejected_length", "status": 400,
             "error": "context too long"}]
    lim = find_limit(rows)
    check("上限定位到 64000", lim["target"] == 64000)
    check("没上限时返回 None", find_limit([rows[0]])["target"] is None)

    # 渲染
    md = render_table([{"target": 4000, "outcome": "ok", "latency": 0.5,
                        "usage": {"prompt_tokens": 4012, "completion_tokens": 20},
                        "cost": cost_of({"prompt_tokens": 4012, "completion_tokens": 20})}])
    check("表格含实际 prompt_tokens", "4012" in md)
    check("表格含成本", "¥0.00" in md)
    check("表头齐全", "实际 prompt_tokens" in md and "单次成本" in md)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D12 超长输入成本探针")
    ap.add_argument("--levels", type=int, nargs="+", default=[4000, 16000, 64000],
                    help="目标输入 token 数（实际值以 usage 为准）")
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    from _llm import chat

    rows: list[dict] = []
    print(f"计划：{len(args.levels)} 档，max_tokens={args.max_tokens}")
    for target in sorted(args.levels):
        text = build_text(target)
        print(f"[{target:,} tokens] 文本 {len(text):,} 字符，发送…", flush=True)
        r = chat(args.provider, args.model,
                 [{"role": "user", "content": text}],
                 max_tokens=args.max_tokens, temperature=0.0)
        outcome = classify(r["status"], r["error"], r["text"])
        from _llm import cache_hit_rate
        rows.append({
            "target": target, "chars": len(text), "outcome": outcome,
            "status": r["status"], "latency": r["latency"],
            "usage": r["usage"], "cost": cost_of(r["usage"]),
            "cache_hit": cache_hit_rate(r["usage"]),
            "error": r["error"],
        })
        u = r["usage"] or {}
        print(f"    {outcome}  prompt_tokens={u.get('prompt_tokens', '—')}"
              f"  成本={('¥%.4f' % rows[-1]['cost']) if rows[-1]['cost'] is not None else '—'}")

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "cost_results.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                   encoding="utf-8")

    print()
    print("## 超长输入成本")
    print()
    print(render_table(rows))
    print()
    lim = find_limit(rows)
    from _llm import SPEC
    biggest = max(r["target"] for r in rows)
    if lim["target"] is None:
        print(f"**结论**：{len(rows)} 档全部成功，**未触及上下文上限**"
              f"（最大试到 {biggest:,} tokens）。")
        print()
        print(f"> 官方规格：上下文 **{SPEC['context_tokens']:,}** tokens，"
              f"输出上限 {SPEC['max_output_tokens']:,} tokens。")
        print(f"> 本次最大只到 {biggest:,}，是上限的 "
              f"{biggest / SPEC['context_tokens'] * 100:.1f}% —— "
              f"不触及属预期，不是异常。")
        print("> 要真的触发拒绝，需要 >100 万 token 的输入（约 4 MB 文本，"
              "单次成本 ¥1–2），性价比很低。")
    else:
        print(f"**结论**：{lim['target']:,} tokens 时被拒（HTTP {lim['status']}）。")
        print(f"> 错误信息：`{lim['error']}`")
    total = sum(r["cost"] for r in rows if r["cost"] is not None)
    print(f"\n本轮总成本约 ¥{total:.4f}")
    print(f"已写 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
