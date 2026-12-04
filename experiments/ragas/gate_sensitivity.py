# -*- coding: utf-8 -*-
"""从 gate_rules.yaml 生成「门禁灵敏度表」：每个阈值实际能抓到多大的退化。

为什么需要这个脚本
    阈值本身（0.36、0.80）看不出灵敏度。要换算成「需要掉多少分才触发」，
    才能判断这条门禁是「能抓 5% 的退化」还是「只能抓灾难」。

    手写这张表迟早会和 yaml 不一致 —— 改了一个阈值忘了改报告。
    所以让它从 yaml 现算。

用法
    uv run python gate_sensitivity.py                      # 打印 markdown 表
    uv run python gate_sensitivity.py --rules gate_rules.yaml --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def load_rules(path: Path) -> dict:
    """读 yaml；没有 pyyaml 时退回 json（两者结构相同）。"""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)
    except ModuleNotFoundError:
        return json.loads(text)


def sensitivity_rows(rules: dict) -> list[dict]:
    """每个指标算出：基线、噪声、阈值、需掉多少、占基线百分比、判定。"""
    rows = []
    for m in rules.get("metrics") or []:
        name = m.get("name", "?")
        base = m.get("baseline")
        noise = m.get("noise")
        th = m.get("threshold")

        if th is None:
            rows.append({"name": name, "baseline": base, "noise": noise,
                         "threshold": None, "drop": None, "pct": None,
                         "verdict": "饱和/无阈值：无法判定"})
            continue
        if base in (None, 0):
            rows.append({"name": name, "baseline": base, "noise": noise,
                         "threshold": th, "drop": None, "pct": None,
                         "verdict": "基线缺失"})
            continue

        drop = float(base) - float(th)
        pct = drop / float(base) * 100
        # 经验分档：≤15% 算灵敏，≤30% 偏松，>30% 只能抓灾难
        if pct <= 15:
            verdict = "灵敏"
        elif pct <= 30:
            verdict = "偏松"
        else:
            verdict = "**只抓灾难性退化**"
        rows.append({"name": name, "baseline": float(base), "noise": noise,
                     "threshold": float(th), "drop": drop, "pct": pct,
                     "verdict": verdict})
    return rows


def render(rows: list[dict], rules: dict) -> str:
    out = []
    out.append("| 指标 | 基线 | 噪声 | 阈值 | 需掉多少 | 占基线 | 判定 |")
    out.append("|---|---|---|---|---|---|---|")
    for r in rows:
        if r["threshold"] is None:
            out.append(f"| `{r['name']}` | {r['baseline']} | {r['noise']} | "
                       f"null | — | — | {r['verdict']} |")
        else:
            out.append(f"| `{r['name']}` | {r['baseline']:.3f} | {r['noise']:.3f} | "
                       f"{r['threshold']:.2f} | {r['drop']:.3f} | "
                       f"{r['pct']:.0f}% | {r['verdict']} |")

    pc = rules.get("pass_criteria") or {}
    if pc.get("min_pass_count") is not None:
        cur = pc.get("current_pass_count")
        mn = pc.get("min_pass_count")
        gap = (cur - mn) if isinstance(cur, int) and isinstance(mn, int) else None
        out.append(f"| `score` 通过条数 | {cur} | — | ≤{mn} | "
                   + (f"{gap} 条" if gap is not None else "—")
                   + " | — | **最敏感** |")

    out.append("")
    out.append("> 噪声来自「同一批**不同难度**题目的分布」，不是「同题重跑的抖动」。")
    out.append("> 因此噪声大的指标（如双峰分布的 context_precision）阈值只能抓灾难性退化。")
    out.append("> 后续改进方向：改用**配对差值**判据（逐题对比，题目难度抵消）。")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成门禁灵敏度表")
    ap.add_argument("--rules", default=str(HERE / "gate_rules.yaml"))
    ap.add_argument("--write", action="store_true", help="写入 REPORT_gate_sensitivity.md")
    args = ap.parse_args(argv)

    p = Path(args.rules)
    if not p.is_file():
        print(f"找不到 {p}", file=sys.stderr)
        return 2
    rules = load_rules(p)
    rows = sensitivity_rows(rules)
    md = render(rows, rules)
    print(md)

    if args.write:
        out = HERE / "REPORT_gate_sensitivity.md"
        out.write_text("# 门禁灵敏度\n\n" + md + "\n", encoding="utf-8")
        print(f"\n已写 {out.name}")
    return 0


def _selftest() -> int:
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {name}")

    rules = {"metrics": [
        {"name": "a", "baseline": 0.816, "noise": 0.039, "threshold": 0.73},
        {"name": "b", "baseline": 0.674, "noise": 0.153, "threshold": 0.36},
        {"name": "c", "baseline": 1.000, "noise": 0.000, "threshold": None},
        {"name": "d", "baseline": 0.950, "noise": 0.075, "threshold": 0.80},
    ], "pass_criteria": {"current_pass_count": 19, "min_pass_count": 16}}

    rows = sensitivity_rows(rules)
    by = {r["name"]: r for r in rows}
    check("灵敏：11% → 灵敏", by["a"]["verdict"] == "灵敏")
    check("太松：47% → 只抓灾难", "灾难" in by["b"]["verdict"])
    check("阈值 null → 无法判定", by["c"]["drop"] is None)
    check("需掉多少算对", abs(by["a"]["drop"] - 0.086) < 1e-6)
    check("百分比算对", abs(by["b"]["pct"] - 47.0) < 0.5)
    check("偏松：16% → 偏松", by["d"]["verdict"] == "偏松")

    md = render(rows, rules)
    check("表里有通过条数行", "通过条数" in md)
    check("表里有配对差值提示", "配对差值" in md)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
