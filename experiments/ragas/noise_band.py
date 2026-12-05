 # -*- coding: utf-8 -*-
"""D9：从历史 scores 估「噪声区间」，并给出可用的门禁阈值。

为什么需要它
    排期表说「阈值别拍脑袋，先用历史基线跑 3 次取波动区间」。
    但 D8 的实测已经说明噪声有多大：

        ρ 的 95% CI 宽度 0.12（n=30）
        改 3 条标注（10% 样本）→ ρ 从 1.000 掉到 0.923，动了 0.077
        位置翻转 13.3% → 单次 pairwise 有 1/8 概率判反

    所以「ρ 掉 0.05 就拦」这种门禁必然天天误报。
    本工具把噪声量化成两条判据：

        ① 连续指标：阈值 = 基线 − k×噪声   （k 默认 2）
        ② 通过条数：用二项下尾算「至少要掉到几条才算真变差」

两种数据形态
    --runs a.jsonl b.jsonl c.jsonl   同一版本重复跑 3 次 → 噪声 = 三次间的极差
    --runs one.jsonl                 只有一次 → 用 bootstrap 估区间（会标注"单次估计"）

指标口径
    --mode ragas   RAGAS 四指标（faithfulness / answer_relevancy /
                   context_precision / context_recall），值域 0–1
    --mode score   D8 的 1–5 分打分，值在 score 字段

用法
    # 单次结果（最常用）
    python noise_band.py --runs .cache/scores_kimi_hybrid.jsonl --mode ragas

    # 三次重复
    python noise_band.py --runs run1.jsonl run2.jsonl run3.jsonl --mode ragas

    # 1–5 分打分，且定义「通过 = ≥4 分」
    python noise_band.py --runs .cache/judge_scores_final.jsonl --mode score --pass-at 4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

RAGAS_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


# --------------------------------------------------------------------- 基础统计
def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(xs: list[float], rounds: int = 2000, seed: int = 13,
                 alpha: float = 0.05) -> tuple[float, float] | None:
    """均值的 bootstrap 区间。"""
    if len(xs) < 3:
        return None
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(rounds):
        means.append(sum(xs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(alpha / 2 * len(means))]
    hi = means[int((1 - alpha / 2) * len(means)) - 1]
    return (lo, hi)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 区间（小样本比正态近似稳）。"""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def binom_tail(k: int, n: int, p0: float) -> float:
    """P(X ≤ k | n, p0)。"""
    return sum(math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(0, k + 1))


def trigger_count(k: int, n: int, alpha: float = 0.05) -> int | None:
    """给定基线通过数 k/n，返回「掉到几条才该触发」的那个条数。

    做法：找最大的 m，使得「真实通过率仍是 k/n 时，观察到 ≤m 条」的概率 < alpha。
    也就是说：只有掉到 m 条或更少，才不能再用「只是噪声」解释。
    """
    if n == 0 or k == 0:
        return None
    p0 = k / n
    best = None
    for m in range(0, k):
        if binom_tail(m, n, p0) < alpha:
            best = m
        else:
            break          # 尾部概率随 m 增大而增大，一旦不满足就没必要继续
    return best


def suggest_threshold(baseline: float, noise: float, k: float = 2.0,
                      floor: float = 0.0) -> float | None:
    """阈值 = 基线 − k×噪声，**向下取整**到 0.01，且不低于 floor。

    两个必须遵守的约束：
    1. **向下取整，不能四舍五入**。实测 `round(0.757, 2) = 0.76`，
       比基线 0.757 还大 —— 门禁会把自己的基线判成不通过。
       阈值必须 ≤ 基线，这是定义决定的（它是"低于基线多少才报警"）。
    2. **噪声为 0 时返回 None**，不给阈值。噪声 0 意味着「这批数据里没有可观测的波动」
       （全同值，或多次运行的均值完全一样），此时任何阈值都无从谈起。
       该改用通过条数判据，或者换数据源重估噪声。
    """
    if noise <= 1e-9:
        return None
    raw = baseline - k * noise
    return max(floor, math.floor(raw * 100) / 100)


# --------------------------------------------------------------------- 读取
def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                from judge_score import split_json_objects
                rows.extend(split_json_objects(line))
    return rows


def metric_values(rows: list[dict], metric: str) -> list[float]:
    """取某指标的有效值（None 表示 judge 输出无效，不参与统计）。"""
    out = []
    for r in rows:
        v = r.get(metric)
        if v is None:
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


# --------------------------------------------------------------------- 主流程
def analyse(runs: list[Path], mode: str, pass_at: float | None, k: float) -> dict:
    loaded = [load_rows(p) for p in runs]
    multi = len(loaded) > 1
    metrics = RAGAS_METRICS if mode == "ragas" else ["score"]

    result: dict = {"runs": [str(p) for p in runs], "mode": mode,
                    "multi_run": multi, "metrics": {}}

    for m in metrics:
        per_run = [metric_values(rows, m) for rows in loaded]
        per_run = [v for v in per_run if v]        # 丢掉全空的 run
        if not per_run:
            continue
        pooled = [x for v in per_run for x in v]
        run_means = [mean(v) for v in per_run]
        base = mean(pooled)
        ci = bootstrap_ci(pooled)

        if multi and len(run_means) > 1:
            noise = max(run_means) - min(run_means)      # 三次之间的极差
            noise_src = f"多次运行的极差（{len(run_means)} 次）"
        else:
            noise = (ci[1] - ci[0]) / 2 if ci else 0.0    # 单次：用区间半宽
            noise_src = "单次结果的 bootstrap 区间半宽"

        entry = {
            "mean": round(base, 4),
            "n": len(pooled),
            "invalid": sum(1 for rows in loaded for r in rows if r.get(m) is None),
            "ci": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
            "noise": round(noise, 4),
            "noise_source": noise_src,
            "threshold": suggest_threshold(base, noise, k, floor=0.0),
            "run_means": [round(x, 4) for x in run_means],
        }

        if mode == "score" and pass_at is not None:
            k_pass = sum(1 for x in pooled if x >= pass_at)
            n = len(pooled)
            trg = trigger_count(k_pass, n)
            entry["pass_score"] = pass_at
            entry["pass_count"] = f"{k_pass}/{n}"
            entry["pass_rate"] = round(k_pass / n, 4)
            entry["wilson"] = [round(x, 4) for x in wilson_ci(k_pass, n)]
            entry["min_pass_count"] = trg
            entry["must_drop_by"] = (k_pass - trg) if trg is not None else None

        result["metrics"][m] = entry

    return result


def render(result: dict, k: float) -> str:
    L: list[str] = []
    add = L.append
    add("# 噪声区间与建议门禁阈值")
    add("")
    add(f"> 数据：{', '.join(Path(p).name for p in result['runs'])}")
    add(f"> 形态：{'多次重复运行' if result['multi_run'] else '单次结果（bootstrap 估计）'}"
        f"　|　阈值公式：基线 − {k:g}×噪声")
    add("")
    add("| 指标 | 均值 | n | 无效 | 95% 区间 | 噪声 | 噪声来源 | **建议阈值** |")
    add("|---|---|---|---|---|---|---|---|")
    saturated: list[str] = []
    for m, e in result["metrics"].items():
        ci = f"[{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]" if e["ci"] else "—"
        add(f"| `{m}` | {e['mean']:.3f} | {e['n']} | {e['invalid']} | {ci} | "
            f"{e['noise']:.3f} | {e['noise_source']} | "
            f"**{e['threshold']:.2f}**" if e['threshold'] is not None else "—（噪声为 0）")
        add("|")
        if e["noise"] == 0 or (e["ci"] and abs(e["ci"][1] - e["ci"][0]) < 1e-9):
            saturated.append(m)
    add("")

    if saturated:
        add("> ⚠ **饱和指标**：" + "、".join(f"`{m}`" for m in saturated) + " 的噪声为 0"
            "（样本上完全没有波动，通常是全满分）。")
        add("> 这时「基线 − k×噪声」会退化成「等于基线」——**任何一条不达标就触发**，")
        add("> 等于没有门禁。这类指标必须改用**通过条数**判据：")
        add(f"> 基线 30/30 时，「掉到 ≤{trigger_count(30, 30) if trigger_count(30, 30) is not None else '?'} 条」才算真信号")
        add("> （30/30 的基线没有统计分辨率，需要更多样本才能定出触发点）。")
        add("")

    for m, e in result["metrics"].items():
        if "min_pass_count" not in e:
            continue
        add(f"## `{m}` 的通过条数门禁")
        add("")
        add(f"基线通过数 **{e['pass_count']}**（{e['pass_rate'] * 100:.0f}%，"
            f"定义：得分 ≥ {e['pass_score']:g}）")
        add("")
        add(f"- Wilson 95% 区间：{e['wilson'][0] * 100:.0f}% – {e['wilson'][1] * 100:.0f}%")
        if e["min_pass_count"] is not None:
            add(f"- **掉到 ≤{e['min_pass_count']} 条才触发**"
                f"（即至少要少 {e['must_drop_by']} 条，才算不是噪声）")
        else:
            add("- 基线通过数太少，二项检验无法给出触发点")
        add("")

    add("## 怎么用")
    add("")
    add("```yaml")
    add("metrics:")
    for m, e in result["metrics"].items():
        add(f"  - name: {m}")
        add(f"    baseline: {e['mean']:.3f}")
        add(f"    noise: {e['noise']:.3f}")
        add(f"    threshold: {e['threshold']:.2f}" if e['threshold'] is not None
            else "    threshold: null   # 噪声为 0，不设连续阈值")
        add(f"    action: {'warn' if m in ('answer_relevancy','faithfulness',) else 'block'}")
    add("```")
    add("")
    add("> **必须写进报告的一句话**：这个阈值是在 "
        f"n={next(iter(result['metrics'].values()))['n']} 的样本上估出来的，"
        "样本扩到 40–80 后要重算——样本量变了，最小可检测差异也变。")
    add("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="估噪声区间与建议门禁阈值")
    ap.add_argument("--runs", nargs="+", required=True, help="一份或多份 scores jsonl")
    ap.add_argument("--mode", choices=["ragas", "score"], default="ragas")
    ap.add_argument("--pass-at", type=float, default=None,
                    help="mode=score 时定义「通过」的分数线（如 4）")
    ap.add_argument("--k", type=float, default=2.0, help="阈值 = 基线 − k×噪声，默认 2")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    runs = [Path(p) for p in args.runs]
    missing = [p for p in runs if not p.is_file()]
    if missing:
        print(f"找不到：{missing}", file=sys.stderr)
        return 2

    result = analyse(runs, args.mode, args.pass_at, args.k)
    md = render(result, args.k)
    out = Path(args.out) if args.out else Path("NOISE_BAND.md")
    out.write_text(md, encoding="utf-8")

    print(md)
    print(f"已写入 {out}")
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

    # Wilson
    lo, hi = wilson_ci(27, 30)
    check("Wilson(27/30) 下界约 0.74", abs(lo - 0.744) < 0.01)
    check("Wilson(27/30) 上界约 0.97", abs(hi - 0.965) < 0.02)
    check("Wilson(30/30) 上界 = 1", wilson_ci(30, 30)[1] == 1.0)
    check("Wilson(0/30) 下界 = 0", wilson_ci(0, 30)[0] == 0.0)

    # 二项下尾 + 触发点
    check("P(X<=23 | 0.9) 约 2.6%", abs(binom_tail(23, 30, 0.9) - 0.0258) < 0.005)
    check("P(X<=24 | 0.9) 约 7.3%", abs(binom_tail(24, 30, 0.9) - 0.0732) < 0.005)
    check("基线 27/30 → 触发点 23", trigger_count(27, 30) == 23)
    check("基线 27/30 要掉 4 条", 27 - trigger_count(27, 30) == 4)
    check("通过数太少时返回 None", trigger_count(0, 30) is None)
    check("触发点总小于基线", trigger_count(20, 30) < 20)

    # 阈值公式
    check("基线 0.97 噪声 0.02 → 0.93（0.97-2*0.02）",
          abs(suggest_threshold(0.97, 0.02, 2.0) - 0.93) < 1e-9)
    # 阈值永远不能高于基线（round 会进位，必须 floor）
    for b in (0.757, 0.748, 0.978, 0.755, 0.999):
        th = suggest_threshold(b, 0.02, 2.0)
        check(f"阈值 {th} ≤ 基线 {b}", th is not None and th <= b)
    check("0.757 噪声 0.02 → 0.71（不是 0.72）",
          suggest_threshold(0.757, 0.02, 2.0) == 0.71)
    check("噪声为 0 → 返回 None", suggest_threshold(0.757, 0.0) is None)
    check("阈值不低于 floor", suggest_threshold(0.05, 0.5, 2.0, floor=0.0) == 0.0)
    check("k=1 时阈值更宽松", suggest_threshold(0.97, 0.02, 1.0) > suggest_threshold(0.97, 0.02, 2.0))
    check("阈值不会为负", suggest_threshold(0.02, 0.5, 2.0) >= 0.0)

    # bootstrap
    flat = [0.5] * 40
    ci = bootstrap_ci(flat)
    check("常量序列的区间宽度为 0", ci is not None and abs(ci[1] - ci[0]) < 1e-9)
    check("样本 <3 返回 None", bootstrap_ci([0.5, 0.6]) is None)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
