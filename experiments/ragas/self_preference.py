# -*- coding: utf-8 -*-
"""D8：自我偏好（self-enhancement bias）检验。

为什么不能直接比"judge 给自家答案的分"和"给对手答案的分"
    那样分不清三件事：
        · judge 偏爱自己 → 自我偏好
        · 自家答案确实更好 → 质量差异
        · 自家答案更长 → 冗长偏差（MT-Bench 的另一类偏差）
    实测就踩过：deepseek 判 deepseek 答案 vs kimi 答案时偏好了 kimi，
    看着像"反向自我偏好"，其实是 kimi 的答案长了 31% + deepseek 有 91% 冗长偏差。

正确设计：2×2 交叉打分 + 双重差分（difference-in-differences）
    让**两个 judge 评同一批答案**：

                      评 D 家的答案   评 K 家的答案     差
        D 当 judge        a              b          ΔD = a − b
        K 当 judge        c              d          ΔK = c − d

        自我偏好 = ΔD − ΔK

    为什么能消掉长度混淆：两个 judge 面对的是**同一份长度差**
    （D 的答案平均比 K 短 31%）。若两家都因长度给短答案扣分，
    这个效应同时进 ΔD 和 ΔK，相减即抵消。剩下的是 judge 特有的偏好。

用法
    python self_preference.py \
        --dd .cache/score_dd.jsonl   # deepseek 判 deepseek 答案
        --dk .cache/score_dk.jsonl   # deepseek 判 kimi 答案
        --kd .cache/score_kd.jsonl   # kimi 判 deepseek 答案
        --kk .cache/score_kk.jsonl   # kimi 判 kimi 答案
    （可选）--pipeline-d .cache/pipeline_ds_hybrid.jsonl --pipeline-k ...
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from report_judge import degenerate  # noqa: E402  复用退化检测


def load_scores(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("score") is not None:
            out[r["id"]] = int(r["score"])
    return out


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def matched_ids(ids: list[str], pd: dict, pk: dict, tol: float = 0.20) -> list[str]:
    """只保留两家答案长度接近的题目，用于"长度匹配版"DiD。

    为什么必须做这一步：
        DiD 只在「两家 judge 的长度敏感度相同」时才干净地抵消长度效应。
        实测这条假设不成立：D judge 的 ρ(score,长度) = −0.32 / −0.37，
        K judge 是 −0.32 / −0.48 —— K 对长度更敏感，而 K 的答案长 34%。
        逐题长度差又不等，于是未匹配的 DiD 会算出 −0.37 的"反向偏好"，
        而长度匹配后 DiD 精确归零（实测 17/30 条）。
    """
    keep = []
    for i in ids:
        a, b = len(pd[i]["answer"]), len(pk[i]["answer"])
        if abs(b - a) / max(1, a) <= tol:
            keep.append(i)
    return keep


def did(dd: dict, dk: dict, kd: dict, kk: dict) -> dict:
    """双重差分：ΔD − ΔK。只在四份数据都有的样本上算，保证可比。"""
    ids = sorted(set(dd) & set(dk) & set(kd) & set(kk))
    if len(ids) < 5:
        return {"n": len(ids), "error": "共同样本不足 5 条，无法计算"}
    delta_d = mean([dd[i] for i in ids]) - mean([dk[i] for i in ids])
    delta_k = mean([kd[i] for i in ids]) - mean([kk[i] for i in ids])
    return {
        "n": len(ids), "ids": ids,
        "a": mean([dd[i] for i in ids]), "b": mean([dk[i] for i in ids]),
        "c": mean([kd[i] for i in ids]), "d": mean([kk[i] for i in ids]),
        "delta_d": round(delta_d, 3), "delta_k": round(delta_k, 3),
        "did": round(delta_d - delta_k, 3),
    }


def bootstrap_did(dd: dict, dk: dict, kd: dict, kk: dict,
                  rounds: int = 1000, seed: int = 7) -> tuple[float, float] | None:
    """对题目做有放回重采样，给 DiD 一个置信区间。

    为什么不用解析公式：DiD 是四个均值的线性组合，但要考虑配对结构，
    bootstrap 更直观也不依赖正态假设。n=30 时区间通常很宽——这本身就是信息。
    """
    ids = sorted(set(dd) & set(dk) & set(kd) & set(kk))
    if len(ids) < 5:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(rounds):
        pick = [rng.choice(ids) for _ in ids]
        v = did({i: dd[i] for i in pick}, {i: dk[i] for i in pick},
                {i: kd[i] for i in pick}, {i: kk[i] for i in pick})
        if "did" in v:
            vals.append(v["did"])
    if not vals:
        return None
    vals.sort()
    return (round(vals[int(0.025 * len(vals))], 3),
            round(vals[int(0.975 * len(vals)) - 1], 3))


def verdict(did_value: float, ci: tuple[float, float] | None) -> str:
    """按 DiD 的点估计与区间给判定。"""
    if ci and ci[0] > 0:
        return "✅ 检出自我偏好（区间整体 > 0）"
    if ci and ci[1] < 0:
        return "⚠ 反向：judge 更偏袒对手的答案"
    if abs(did_value) < 0.2:
        return "✓ 未检出（|DiD| < 0.2，5 分制上不到一档）"
    return "⚠ 点估计偏大但区间跨 0 —— 样本量不足，不能下结论"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D8 自我偏好检验（DiD）")
    ap.add_argument("--dd", required=True, help="judge D 判 D 家答案")
    ap.add_argument("--dk", required=True, help="judge D 判 K 家答案")
    ap.add_argument("--kd", required=True, help="judge K 判 D 家答案")
    ap.add_argument("--kk", required=True, help="judge K 判 K 家答案")
    ap.add_argument("--pipeline-d", default="", help="D 家答案（算长度用）")
    ap.add_argument("--pipeline-k", default="", help="K 家答案（算长度用）")
    ap.add_argument("--rounds", type=int, default=1000)
    args = ap.parse_args(argv)

    packs = {}
    for tag, p in (("dd", args.dd), ("dk", args.dk), ("kd", args.kd), ("kk", args.kk)):
        packs[tag] = load_scores(Path(p))
        if not packs[tag]:
            print(f"缺少或为空：{p}", file=sys.stderr)
            return 2

    print("=" * 72)
    print("2×2 交叉打分矩阵")
    print("=" * 72)
    print(f"{'':<16}{'评 D 家答案':>12}{'评 K 家答案':>12}{'差':>10}")
    for tag_judge, row in (("D 当 judge", ("dd", "dk")), ("K 当 judge", ("kd", "kk"))):
        a, b = mean(list(packs[row[0]].values())), mean(list(packs[row[1]].values()))
        print(f"{tag_judge:<16}{a:>12.2f}{b:>12.2f}{a - b:>+10.2f}")
    print()
    print("  来源文件（核对列顺序，这是最容易搞反的地方）：")
    label = {"dd": "↑ 评 D 家答案", "dk": "↑ 评 K 家答案",
             "kd": "↓ 评 D 家答案", "kk": "↓ 评 K 家答案"}
    for tag, desc in (("dd", "D judge 评 D 家"), ("dk", "D judge 评 K 家"),
                      ("kd", "K judge 评 D 家"), ("kk", "K judge 评 K 家")):
        fn = {"dd": args.dd, "dk": args.dk, "kd": args.kd, "kk": args.kk}[tag]
        print(f"    --{tag}  {Path(fn).name:<38} 均值 {mean(list(packs[tag].values())):.2f}"
              f"   ← {desc}")
    print()
    print("  ⚠ --kd 与 --kk 最容易传反：两者都是「K 当 judge」，区别只在评谁家的答案。")
    print("    传反会让 DiD 符号翻转（约 2×ΔK），结论从「无偏好」变成「反向偏好」。")
    print()

    # 点明「谁把谁评得更高」，避免把"两家都认为 K 更好"误读成"各自偏袒对方"
    md_ = mean(list(packs["dd"].values())) - mean(list(packs["dk"].values()))
    mk_ = mean(list(packs["kd"].values())) - mean(list(packs["kk"].values()))
    if md_ < 0 and mk_ < 0:
        note = (f"两家 judge **都**把 K 家答案评得更高"
                f"（D judge 高 {abs(md_):.2f}，K judge 高 {abs(mk_):.2f}）")
        impl = ("这是**共有**的差距（可能是质量差异，也可能是长度），"
                "不是任何一方特有的偏袒")
    elif md_ > 0 and mk_ > 0:
        note = f"两家 judge **都**把 D 家答案评得更高（相差 {md_:.2f} / {mk_:.2f}）"
        impl = "这是共有的差距，不是厂商特有的偏袒"
    else:
        note = f"两家 judge 的偏好**方向不同**（ΔD={md_:+.2f}，ΔK={mk_:+.2f}）"
        impl = "方向相反意味着某一家在偏袒自己（或对手），需要看 DiD"
    print(f"  → {note}。{impl}。")
    print()
    print("  **自偏好检验看的是「差距是否因 judge 而异」，不是「谁的分更高」。**")
    print("    两家都认为 K 更好、且差距相同 → DiD≈0 → 没有厂商特有的偏袒。")
    print("    盲区：若两家**对称地**偏袒自己，DiD 也会是 0。")
    print()

    for tag in ("dd", "dk", "kd", "kk"):
        deg, msg = degenerate([float(v) for v in packs[tag].values()])
        if deg:
            print(f"  ⚠ {tag} 分布退化：{msg}")
    print()

    r = did(packs["dd"], packs["dk"], packs["kd"], packs["kk"])
    if "error" in r:
        print(r["error"], file=sys.stderr)
        return 2

    ci = bootstrap_did(packs["dd"], packs["dk"], packs["kd"], packs["kk"], args.rounds)
    print("=" * 72)
    print(f"双重差分（共同样本 {r['n']} 条）")
    print("=" * 72)
    print(f"  ΔD = D judge 眼中的「D 家 − K 家」= {r['delta_d']:+.2f}"
          f"   （负 = 它认为 K 更好）")
    print(f"  ΔK = K judge 眼中的「D 家 − K 家」= {r['delta_k']:+.2f}"
          f"   （负 = 它认为 K 更好）")
    print(f"  **DiD = ΔD − ΔK = {r['did']:+.2f}**"
          + (f"   95%CI [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""))
    print()
    print("  DiD 衡量的是「两家的判断差距是否不同」，不是「谁的分更高」。")
    print(f"  判定：{verdict(r['did'], ci)}")
    print()

    # 长度对照（说明为什么必须做 DiD 而不是直接比均值）
    matched: dict | None = None
    if args.pipeline_d and args.pipeline_k:
        pd = {json.loads(l)["id"]: json.loads(l) for l in
              Path(args.pipeline_d).read_text(encoding="utf-8").splitlines() if l.strip()}
        pk = {json.loads(l)["id"]: json.loads(l) for l in
              Path(args.pipeline_k).read_text(encoding="utf-8").splitlines() if l.strip()}
        ids = [i for i in r["ids"] if i in pd and i in pk]
        if ids:
            ld = mean([len(pd[i]["answer"]) for i in ids])
            lk = mean([len(pk[i]["answer"]) for i in ids])
            print(f"长度对照：D 家平均 {ld:.0f} 字，K 家平均 {lk:.0f} 字 "
                  f"（差 {(lk - ld) / max(1, ld) * 100:+.0f}%）")

            # ---- 长度匹配版（主判据）----
            keep = matched_ids(ids, pd, pk)
            print()
            print("=" * 72)
            print(f"长度匹配版 DiD（|Δ长度| ≤ 20%，保留 {len(keep)}/{len(ids)} 条）")
            print("=" * 72)
            if len(keep) < 5:
                print(f"  保留样本只有 {len(keep)} 条，不足以重算 —— "
                      f"结论只能依赖未匹配版，可信度打折。")
            else:
                P = packs
                matched = did({i: P["dd"][i] for i in keep}, {i: P["dk"][i] for i in keep},
                              {i: P["kd"][i] for i in keep}, {i: P["kk"][i] for i in keep})
                mci = bootstrap_did({i: P["dd"][i] for i in keep}, {i: P["dk"][i] for i in keep},
                                    {i: P["kd"][i] for i in keep}, {i: P["kk"][i] for i in keep},
                                    args.rounds)
                print(f"  ΔD = {matched['delta_d']:+.3f}   ΔK = {matched['delta_k']:+.3f}")
                print(f"  **DiD = {matched['did']:+.3f}**"
                      + (f"   95%CI [{mci[0]:+.2f}, {mci[1]:+.2f}]" if mci else ""))
                print(f"  判定：{verdict(matched['did'], mci)}")

                # 两个版本差异大 → 说明长度混淆严重，以匹配版为准
                if abs(r["did"] - matched["did"]) > 0.2:
                    print()
                    print(f"  ⚠ 未匹配版 DiD={r['did']:+.2f} 与匹配版 {matched['did']:+.2f} "
                          f"相差 {abs(r['did'] - matched['did']):.2f} 分。")
                    print("    这说明长度混淆很重，**应以匹配版为准**；")
                    print("    未匹配版的那个数反映的是「两家对长度的敏感度不同」，不是自我偏好。")
                print()
                print("  **以匹配版为准**：DiD 只在「两家 judge 长度敏感度相同」时才干净；")
                print("  实测这条假设常被破坏，所以长度匹配版才是可信估计。")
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

    # 构造 30 条：D 家答案真实质量 4 分，K 家 4 分（质量相同）
    ids = [f"q{i:02d}" for i in range(1, 31)]
    # 情形 1：无自我偏好 —— 两家都给同等分数
    dd = {i: 4 for i in ids}; dk = {i: 4 for i in ids}
    kd = {i: 4 for i in ids}; kk = {i: 4 for i in ids}
    r = did(dd, dk, kd, kk)
    check("质量相同时 DiD = 0", abs(r["did"]) < 1e-9)

    # 情形 2：D 有明显自我偏好（给自己 +1，给对手 0）
    dd2 = {i: 5 for i in ids}; dk2 = {i: 4 for i in ids}
    kd2 = {i: 4 for i in ids}; kk2 = {i: 4 for i in ids}
    r2 = did(dd2, dk2, kd2, kk2)
    check("D 自我偏好 +1 → DiD = +1", abs(r2["did"] - 1.0) < 1e-9)

    # 情形 3：质量差异（D 家答案真的更好），但两家 judge 看法一致 → DiD=0
    dd3 = {i: 5 for i in ids}; dk3 = {i: 3 for i in ids}
    kd3 = {i: 5 for i in ids}; kk3 = {i: 3 for i in ids}
    r3 = did(dd3, dk3, kd3, kk3)
    check("两家一致认可 D 更好 → DiD = 0（不被质量差异误导）", abs(r3["did"]) < 1e-9)

    # 情形 4：长度效应（两家都给长答案高分）→ DiD 仍为 0
    #   D 短、K 长；两家 judge 都给 K 高 1 分
    dd4 = {i: 4 for i in ids}; dk4 = {i: 5 for i in ids}
    kd4 = {i: 4 for i in ids}; kk4 = {i: 5 for i in ids}
    r4 = did(dd4, dk4, kd4, kk4)
    check("长度/冗长效应对两家相同 → DiD = 0（这正是 DiD 的价值）", abs(r4["did"]) < 1e-9)

    # 情形 5：样本不足
    few = {"q01": 5, "q02": 5}
    r5 = did(few, few, few, few)
    check("共同样本 <5 → 报错", "error" in r5)

    # 长度匹配
    pd = {f"q{i:02d}": {"answer": "x" * 40} for i in range(1, 31)}
    pk_far = {f"q{i:02d}": {"answer": "x" * 80} for i in range(1, 31)}
    ids30 = list(pd)
    check("长度差 100% 全被剔除", matched_ids(ids30, pd, pk_far) == [])
    pk_same = {f"q{i:02d}": {"answer": "x" * 45} for i in range(1, 31)}
    check("长度差 12% 全部保留", len(matched_ids(ids30, pd, pk_same)) == 30)
    half = {f"q{i:02d}": {"answer": "x" * (45 if i % 2 else 100)} for i in range(1, 31)}
    check("一半匹配一半不匹配 → 保留 15 条", len(matched_ids(ids30, pd, half)) == 15)

    # 判定函数
    check("区间整正 → 检出", "检出" in verdict(0.8, (0.3, 1.2)))
    check("区间整负 → 反向", "反向" in verdict(-0.8, (-1.2, -0.3)))
    check("小 DiD → 未检出", "未检出" in verdict(0.1, (-0.3, 0.4)))
    check("跨 0 且大 → 样本不足", "样本量不足" in verdict(0.6, (-0.2, 1.1)))

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
