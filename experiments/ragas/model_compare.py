# -*- coding: utf-8 -*-
"""D9：多模型对比——均值区间 + **配对差值**区间。

为什么不能只看"两个均值区间是否重叠"
    两个模型回答的是**同一批 30 道题**，这叫配对数据。
    配对差的方差远小于各自方差（题目难度这一项被消掉了），
    所以：
        · 区间重叠 ≠ 无差异（配对后可能显著）
        · 只报各自区间 → 会漏掉真实差异，或误判不显著

正确做法（两层）
    ① 单模型均值 + bootstrap 区间        ← 回答「这个分有多准」
    ② 与基线的配对差值 + bootstrap 区间   ← 回答「和它比有没有差异」

    差值的 95% 区间不含 0 ⇔ 该指标上两模型有显著差异。

一个副产品：检索指标会自动证明「相同」不是 bug
    context_recall / context_precision 只看 contexts + reference，不看 answer。
    两个模型共用一套检索，所以逐条值完全相同 → 配对差值恒为 0 → 区间 [0, 0]。
    这比在报告里写一句"因为它们共用检索"要硬得多。

用法
    python model_compare.py \
        --base deepseek=.cache/scores_ds_score_metrics_hybrid.jsonl \
        --vs kimi=.cache/scores_km_score_metrics_hybrid.jsonl \
        --vs ollama=.cache/scores_ollama_score_metrics_hybrid.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_scores(path: Path) -> dict[str, dict[str, float]]:
    """{id: {metric: value}}，None 值丢弃（judge 无效不参与统计）。"""
    out: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rec = {m: float(r[m]) for m in METRICS
               if r.get(m) is not None}
        if rec:
            out[r["id"]] = rec
    return out


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def boot_ci(xs: list[float], rounds: int = 2000, seed: int = 13,
            alpha: float = 0.05) -> tuple[float, float] | None:
    if len(xs) < 3:
        return None
    rng = random.Random(seed)
    n = len(xs)
    vals = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n
                  for _ in range(rounds))
    return (vals[int(alpha / 2 * len(vals))], vals[int((1 - alpha / 2) * len(vals)) - 1])


def paired_diff(a: dict, b: dict) -> tuple[list[str], list[float]]:
    """同一题上 a 减 b。只保留两边都有该指标值的题。"""
    ids = sorted(set(a) & set(b))
    out_ids, diffs = [], []
    for i in ids:
        for m in METRICS:
            pass
    return ids, diffs


def diff_for(metric: str, a: dict, b: dict) -> tuple[list[str], list[float]]:
    ids = [i for i in sorted(set(a) & set(b)) if metric in a[i] and metric in b[i]]
    return ids, [a[i][metric] - b[i][metric] for i in ids]


def verdict(ci: tuple[float, float] | None, point: float | None) -> str:
    if ci is None or point is None:
        return "样本不足"
    if abs(ci[1] - ci[0]) < 1e-12:
        if abs(point) < 1e-12:
            return "**完全相同**（逐条无差）"
        return f"恒定差值 {point:+.3f}（无波动，方向明确）"
    if ci[0] > 0:
        return f"基线更高（差 {point:+.3f}，区间不含 0）"
    if ci[1] < 0:
        return f"候选更高（差 {point:+.3f}，区间不含 0）"
    return f"无显著差异（差 {point:+.3f}，区间含 0）"


def render(data: dict[str, dict], base_name: str, rounds: int) -> str:
    L: list[str] = []
    add = L.append

    add("## 一、各模型指标（均值 + 95% bootstrap 区间）")
    add("")
    add("| 模型 | " + " | ".join(f"`{m}`" for m in METRICS) + " |")
    add("|---" * (len(METRICS) + 1) + "|")
    for name, d in data.items():
        cells = []
        for m in METRICS:
            vals = [d[i][m] for i in d if m in d[i]]
            mu = mean(vals)
            ci = boot_ci(vals, rounds)
            cells.append(f"{mu:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""))
        add(f"| **{name}** | " + " | ".join(cells) + " |")
    add("")
    add("> 区间是**单模型均值**的区间，只回答「这个分有多准」。")
    add("> **不能**用「两个区间是否重叠」判断模型优劣——那是配对数据。")
    add("")

    add(f"## 二、与基线（{base_name}）的**配对差值**")
    add("")
    add("| 指标 | " + " | ".join(n for n in data if n != base_name) + " |")
    add("|---" * len(data) + "|")
    for m in METRICS:
        row = []
        for name, d in data.items():
            if name == base_name:
                continue
            _, diffs = diff_for(m, d, data[base_name])
            pt = mean(diffs)
            ci = boot_ci(diffs, rounds) if diffs else None
            if pt is None:
                row.append("—")
            elif ci and abs(ci[1] - ci[0]) < 1e-12 and abs(pt) < 1e-12:
                row.append("**0.000**（逐条无差）")
            else:
                ci_s = f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
                row.append(f"{pt:+.3f}{ci_s}")
        add(f"| `{m}` | " + " | ".join(row) + " |")
    add("")
    add("> **差值的 95% 区间不含 0 → 该指标上两模型有显著差异。**")
    add("")

    add("## 三、判读")
    add("")
    for name, d in data.items():
        if name == base_name:
            continue
        add(f"### {name} vs {base_name}")
        add("")
        add("| 指标 | 配对差值 | 判读 |")
        add("|---|---|---|")
        for m in METRICS:
            _, diffs = diff_for(m, d, data[base_name])
            pt = mean(diffs)
            ci = boot_ci(diffs, rounds) if diffs else None
            ci_s = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "—"
            add(f"| `{m}` | {pt:+.3f} {ci_s} | {verdict(ci, pt)} |")
        add("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="多模型对比（均值区间 + 配对差值区间）")
    ap.add_argument("--base", required=True, help="基线模型，格式 name=path")
    ap.add_argument("--vs", action="append", default=[], help="候选模型，格式 name=path")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    def parse(spec: str) -> tuple[str, Path]:
        if "=" not in spec:
            raise SystemExit(f"格式应为 name=path：{spec}")
        n, p = spec.split("=", 1)
        return n, Path(p)

    data: dict[str, dict] = {}
    base_name, base_path = parse(args.base)
    if not base_path.is_file():
        print(f"找不到：{base_path}", file=sys.stderr)
        return 2
    data[base_name] = load_scores(base_path)
    for spec in args.vs:
        n, p = parse(spec)
        if not p.is_file():
            print(f"找不到：{p}", file=sys.stderr)
            return 2
        data[n] = load_scores(p)

    md = render(data, base_name, args.rounds)
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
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

    def mk(metric_vals: dict[str, list[float]]) -> dict:
        n = len(next(iter(metric_vals.values())))
        return {f"q{i:02d}": {m: v[i] for m, v in metric_vals.items()} for i in range(n)}

    # 逐条完全相同 → 差值恒 0
    a = mk({"context_recall": [0.9] * 10})
    ids, d = diff_for("context_recall", a, a)
    ci = boot_ci(d)
    check("逐条相同 → 差值点估计 0", abs(mean(d)) < 1e-12)
    check("逐条相同 → 区间宽度 0", abs(ci[1] - ci[0]) < 1e-12)
    check("判读为完全相同", "完全相同" in verdict(ci, 0.0))

    # a 恒比 b 高 0.1 → 差值区间不含 0
    b = mk({"context_recall": [0.8] * 10})
    _, d2 = diff_for("context_recall", a, b)
    ci2 = boot_ci(d2)
    check("恒差 0.1 → 点估计 0.1", abs(mean(d2) - 0.1) < 1e-9)
    check("恒差 → 判读为恒定差值", "恒定差值" in verdict(ci2, 0.1))
    check("恒定差值含方向", "+0.100" in verdict(ci2, 0.1))

    # 差值有正有负、区间含 0
    c1 = mk({"answer_relevancy": [0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.9, 0.1]})
    c2 = mk({"answer_relevancy": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.9]})
    _, d3 = diff_for("answer_relevancy", c1, c2)
    ci3 = boot_ci(d3)
    check("有正有负 → 区间含 0", ci3[0] <= 0 <= ci3[1])
    check("判读为无显著差异", "无显著差异" in verdict(ci3, mean(d3)))

    # 只保留两边都有的题
    a2 = {f"q{i:02d}": {"context_recall": 0.9} for i in range(10)}
    b2 = {f"q{i:02d}": {"context_recall": 0.8} for i in range(5)}
    ids2, d4 = diff_for("context_recall", a2, b2)
    check("配对只取交集 id", len(ids2) == 5 and len(d4) == 5)

    # 指标缺失 → 不参与
    a3 = {"q01": {"context_recall": 0.9}, "q02": {"context_recall": 0.9}}
    b3 = {"q01": {"context_recall": 0.8}, "q02": {}}
    ids3, d5 = diff_for("context_recall", a3, b3)
    check("缺指标的题被排除", ids3 == ["q01"])

    check("样本 <3 → 区间 None", boot_ci([0.1, 0.2]) is None)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
