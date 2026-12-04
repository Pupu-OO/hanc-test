# -*- coding: utf-8 -*-
"""D5：Cohen's kappa —— 衡量「两把尺子」判断的一致程度。

为什么 D5 要算这个：
    你已经有了 3 把自动尺子（loose / strict / schema）。
    但"哪把尺子能进 CI 门禁"不能靠感觉，要靠它和人工判断的一致性。
    kappa 就是那个数字。

kappa 与"一致率"的区别（关键）：
    一致率 90% 看起来很唬人，但如果 90% 的样本本来就都判"对"，
    那么闭着眼全判"对"也能拿到 90%。kappa 扣除了这种"碰巧一致"。

    kappa = (po - pe) / (1 - pe)
        po = 观察到的一致率
        pe = 期望的偶然一致率（由两个标注者的边缘分布算出）

    经验分档（Landis & Koch）：
        < 0     比随机还差
        0–0.20  极弱      0.21–0.40 弱
        0.41–0.60 中等    0.61–0.80 强
        0.81–1.00 几乎完全一致
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Sequence


def cohen_kappa(a: Sequence, b: Sequence) -> dict:
    """两个标注者对同一批样本的类别标签，计算 Cohen's kappa。"""
    if len(a) != len(b):
        raise ValueError(f"两组标签长度不一致：{len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        raise ValueError("没有样本")

    po = sum(1 for x, y in zip(a, b) if x == y) / n

    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)

    kappa = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "po": po, "pe": pe, "kappa": kappa}


def grade(k: float) -> str:
    if k < 0:
        return "比随机还差"
    if k <= 0.20:
        return "极弱"
    if k <= 0.40:
        return "弱"
    if k <= 0.60:
        return "中等"
    if k <= 0.80:
        return "强"
    return "几乎完全一致"


def gwet_ac1(a: Sequence, b: Sequence) -> dict:
    """Gwet's AC1 —— 专治 kappa 的「退化」与「患病率悖论」。

    为什么需要它（这正是你遇到的情况）：
        当模型几乎全对、人工标注也几乎全给满分时，
        kappa 的 pe 会被"几乎都是同一类"推到接近 po，于是 kappa → 0。
        这不是"尺子不好"，而是 kappa 这个指标在这种分布下**失效**了。

        kappa 的 pe 用的是两个标注者的**边缘分布**（会随样本难度剧烈变化）；
        AC1 的 pe 只取决于**类别数**和各类别的平均占比，
        在"全对"这种极端分布下仍然有定义、仍然能给出有意义的数值。

    公式
        AC1 = (po - pe) / (1 - pe)
        pe  = [ Σ_k π_k (1 - π_k) ] / (q - 1)
              π_k = 第 k 类的平均占比 = (a 中占比 + b 中占比) / 2
              q   = 类别数（三档判分时 q = 3）

    分档沿用 Landis & Koch（两者可对比着看）。
    """
    if len(a) != len(b):
        raise ValueError(f"两组标签长度不一致：{len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        raise ValueError("没有样本")

    po = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = sorted(set(a) | set(b), key=str)
    q = len(cats)
    if q < 2:
        # 只有一类：完全一致，但 kappa 公式会 0/0；AC1 定义为 1.0
        return {"n": n, "po": 1.0, "pe": 0.0, "alpha": 1.0, "q": q}

    ca, cb = Counter(a), Counter(b)
    pi = [((ca.get(k, 0) + cb.get(k, 0)) / (2 * n)) for k in cats]
    pe = sum(p * (1 - p) for p in pi) / (q - 1)
    alpha = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "po": po, "pe": pe, "alpha": alpha, "q": q}


def interpret(k: float) -> str:
    """给一个可直接写进报告的判断。"""
    if k >= 0.61:
        return "可以进 CI 门禁：与人工判断一致性达到「强」以上"
    if k >= 0.41:
        return "谨慎使用：只能做趋势观察，不能做阻断门禁"
    return "不可用：尺子与人的判断差距太大，需要先改判分规则"


# --------------------------------------------------------------------------
# 综合判定（全项目唯一入口）

# --------------------------------------------------------------------------
_PE_TOL = 1e-3          # po 与 pe 相差小于千分之一，视为退化


def is_degenerate(k: dict) -> bool:
    """po 与 pe 几乎相等 → kappa 的分子分母同时趋零，指标失去分辨力。

    典型场景：模型几乎全对、人工标注也几乎全给满分。
    此时不能说「尺子不可用」，只能说「kappa 在这种分布下不可用」。
    """
    return abs(k["po"] - k["pe"]) < _PE_TOL


def verdict(k: dict, ac: dict) -> str:
    """综合结论：kappa 退化时以 AC1 为准。"""
    if is_degenerate(k):
        head = (f"kappa 已退化（po={k['po']:.3f} ≈ pe={k['pe']:.3f}），"
                f"以 AC1={ac['alpha']:.3f}（{grade(ac['alpha'])}）为准")
        return f"{head}。{interpret(ac['alpha'])}"
    return (f"kappa={k['kappa']:.3f}（{grade(k['kappa'])}），"
            f"AC1={ac['alpha']:.3f}（{grade(ac['alpha'])}）。{interpret(k['kappa'])}")


def fmt_dist(values: Sequence) -> str:
    """标签分布，形如 {1.0: 29, 0.0: 1}。用来解释「为什么会退化」。"""
    c = Counter(values)
    return "{" + ", ".join(f"{k}: {c[k]}" for k in sorted(c)) + "}"


# --------------------------------------------------------------------------
# 自检：用教科书上的经典例子确认实现正确
#   两个评审 50 个样本：
#                 B=通过   B=不通过
#     A=通过         20        5
#     A=不通过       10       15
#   po = 35/50 = 0.7
#   pe = (25/50)(30/50) + (25/50)(20/50) = 0.3 + 0.2 = 0.5
#   kappa = (0.7-0.5)/(1-0.5) = 0.4
# --------------------------------------------------------------------------
def _selftest() -> int:
    ok = bad = 0

    def check(name, cond, detail=""):
        nonlocal ok, bad
        if cond:
            ok += 1
            print(f"  [OK]   {name} {detail}")
        else:
            bad += 1
            print(f"  [FAIL] {name} {detail}")

    a = ["Y"] * 25 + ["N"] * 25
    b = ["Y"] * 20 + ["N"] * 5 + ["Y"] * 10 + ["N"] * 15
    r = cohen_kappa(a, b)
    check("经典例子 kappa≈0.4", abs(r["kappa"] - 0.4) < 1e-9, f"kappa={r['kappa']:.4f}")
    check("po=0.7", abs(r["po"] - 0.7) < 1e-9)
    check("pe=0.5", abs(r["pe"] - 0.5) < 1e-9)

    perfect = cohen_kappa(["a", "b", "c"], ["a", "b", "c"])
    check("完全一致 kappa=1", perfect["kappa"] == 1.0)


    # ---- 退化场景：这正是"模型全对"时的情况 ----
    all_one = [1.0] * 20
    g = gwet_ac1(all_one, all_one)
    check("全对时 AC1 = 1.0（kappa 会是 0/退化为 1）", abs(g["alpha"] - 1.0) < 1e-9,
          f"AC1={g['alpha']:.4f}")

    # 人工全 1.0，规则 17 个 1.0 / 2 个 0.5 / 1 个 0.0
    human = [1.0] * 20
    rule = [1.0] * 17 + [0.5] * 2 + [0.0]
    k = cohen_kappa(human, rule)
    g = gwet_ac1(human, rule)
    check("偏斜分布下 kappa 退化为 0", abs(k["kappa"]) < 1e-9, f"kappa={k['kappa']:.4f}")
    check("同一数据 AC1 仍给出有意义的值（≈0.84）", abs(g["alpha"] - 0.839) < 0.01,
          f"AC1={g['alpha']:.4f}")

    print()
    print("  ↑ 上面两条就是「模型全对」时的关键区别：")
    print("    kappa 说「尺子不可用」，AC1 说「一致率 0.85，扣掉偶然后仍有 0.84」")
    print()

    # 系统性反向：两人都用同一组标签、但正好判反 → kappa = -1
    r2 = cohen_kappa(["a", "a", "b", "b"], ["b", "b", "a", "a"])
    check("系统性反向 kappa=-1", abs(r2["kappa"] + 1.0) < 1e-9, f"kappa={r2['kappa']:.4f}")

    # 陷阱：两人标签集合完全不相交时 pe=0，kappa 会算成 0 而不是负数
    r2b = cohen_kappa(["a", "a"], ["b", "b"])
    check("标签不相交时 kappa=0（不是 -1）", abs(r2b["kappa"]) < 1e-9, f"kappa={r2b['kappa']:.4f}")

    # 一边全判同一类的极端情况：pe 高，kappa 会被压到 0
    r3 = cohen_kappa(["a"] * 10, ["a"] * 5 + ["b"] * 5)
    check("单边恒定 kappa=0", abs(r3["kappa"]) < 1e-9, f"kappa={r3['kappa']:.4f}")

    try:
        cohen_kappa(["a"], ["a", "b"])
        check("长度不一致应报错", False)
    except ValueError:
        check("长度不一致应报错", True)

    # ---- verdict(): 退化时必须自动切到 AC1 ----
    h = [1.0] * 30
    r_ = [1.0] * 29 + [0.0]          # 复现「29 条一致、1 条不一致」的真实场景
    kk = cohen_kappa(h, r_)
    aa = gwet_ac1(h, r_)
    check("n=30 / 29 条一致 → 识别为退化", is_degenerate(kk),
          f"po={kk['po']:.3f} pe={kk['pe']:.3f} kappa={kk['kappa']:.3f}")
    v = verdict(kk, aa)
    check("退化时结论以 AC1 为准（不再输出「不可用」）",
          "已退化" in v and "AC1" in v and "不可用" not in v, v)
    check("同数据 AC1≈0.966（kappa 为 0 但实际高度一致）",
          abs(aa["alpha"] - 0.966) < 0.01, f"AC1={aa['alpha']:.4f}")

    k2 = cohen_kappa(["a"] * 6 + ["b"] * 4, ["a"] * 5 + ["b"] * 5)
    a2 = gwet_ac1(["a"] * 6 + ["b"] * 4, ["a"] * 5 + ["b"] * 5)
    check("未退化时结论引用 kappa", not is_degenerate(k2) and "kappa=" in verdict(k2, a2))

    print(f"\n自检：通过 {ok}，失败 {bad}")
    return 0 if bad == 0 else 1


# --------------------------------------------------------------------------
# 实际使用：读人工标注 + 规则判定，同时给出 kappa 与 AC1
# --------------------------------------------------------------------------
def compare(human_path: Path, rule_path: Path, verbose: bool = True) -> dict:
    """human_path / rule_path 都是 JSONL，每行至少含 id 与 label。

    返回 {"kappa": ..., "ac1": ..., "verdict": ...}，方便被其他脚本复用。
    """
    def load(p: Path) -> dict[str, float]:
        out = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = row["label"]
        return out

    human, rule = load(human_path), load(rule_path)
    shared = sorted(set(human) & set(rule))
    if not shared:
        raise SystemExit("两份标注没有共同的 id，检查文件")

    hv = [human[i] for i in shared]
    rv = [rule[i] for i in shared]
    k = cohen_kappa(hv, rv)
    ac = gwet_ac1(hv, rv)
    text = verdict(k, ac)

    if verbose:
        print(f"共同样本数: {len(shared)}")
        print(f"{'id':<8}{'人工':>6}{'规则':>6}   一致")
        for sid in shared:
            same = "✓" if human[sid] == rule[sid] else "✗"
            print(f"{sid:<8}{human[sid]:>6}{rule[sid]:>6}   {same}")

        print()
        print(f"  人工标注分布：{fmt_dist(hv)}")
        print(f"  规则判定分布：{fmt_dist(rv)}")
        print()
        print(f"n={k['n']}  po={k['po']:.3f}  pe={k['pe']:.3f}")
        print(f"  Cohen's kappa = {k['kappa']:.3f}  ({grade(k['kappa'])})")
        print(f"  Gwet's AC1    = {ac['alpha']:.3f}  ({grade(ac['alpha'])})  "
              f"[类别数 q={ac['q']}]")

        if is_degenerate(k):
            print()
            print("  ⚠ kappa 退化说明：")
            print("    po 与 pe 几乎相等 → 分母 (1-pe) 趋近 0，kappa 失去分辨力。")
            print(f"    直接原因：约 {k['po'] * 100:.1f}% 的样本落在同一档，"
                  "「闭眼全判满分」也能拿到这个一致率。")
            print("    这不是「尺子不可用」，而是「kappa 在这种分布下不可用」——")
            print("    请看 AC1 列，它扣除了偶然后仍然有意义。")
            print("    要真正提高分辨力，必须让评测集出现更多错误样本（更难/更有针对性）。")

        print()
        print("结论：", text)

    return {"kappa": k, "ac1": ac, "verdict": text}


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        compare(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        raise SystemExit(_selftest())
