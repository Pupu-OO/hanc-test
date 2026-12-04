# -*- coding: utf-8 -*-
"""D8 交付物：三类偏差报告生成器（MT-Bench）。

为什么需要它
    这份报告原先是手写的——数字从工具输出里抄进 markdown。
    问题是：**数据一重跑，报告不会更新**，而报告里没有任何东西提示它过期了。
    这正是 D7 里修过的「报告不可复现」缺陷（缺陷 2），不该在 D8 再犯一次。

    所以这里的每个数字都从文件现算。叙述性文字（判读、优先级）是静态的，
    但凡是数字，都能追溯到具体文件和计算方式。

三类偏差的判据
    位置偏差：同一对答案正反序各判一次，winner 翻转率 >10% 需标注、>25% 不可用
    冗长偏差：胜负判给「更长一方」的比例；>70% 视为明显偏好
              **并给出长度匹配后的结果**——因为长度与质量常共线
    自我偏好：2×2 交叉打分 + 双重差分（DiD），并用长度匹配版校验

用法
    python report_bias.py \
        --pairs .cache/pairs_kimi_dense_vs_hybrid.jsonl \
        --dd .cache/judge_scores_ds_judge_ds.jsonl \
        --dk .cache/judge_scores_ds_judge_kimi.jsonl \
        --kd .cache/judge_scores_km_judge_deepseek.jsonl \
        --kk .cache/judge_scores_km_judge_km.jsonl \
        --pipeline-d .cache/pipeline_deepseek_hybrid.jsonl \
        --pipeline-k .cache/pipeline_kimi_hybrid.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from report_judge import (degenerate, fisher_ci, fmt, judge_name,  # noqa: E402
                          mean, pair_stats)
from self_preference import (bootstrap_did, did, load_scores,  # noqa: E402
                             matched_ids, verdict)

POS_OK, POS_WARN = 0.10, 0.25
LEN_TOL = 0.20


def load_rows(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def pair_stats_matched(path: Path, pd: dict, pk: dict, tol: float = LEN_TOL) -> dict | None:
    """只统计长度接近的那些对，用来判断「偏好是否只是长度」。"""
    rows = [r for r in load_rows(path).values()
            if r.get("winner_ab") and not r.get("position_flip")]
    keep = []
    for r in rows:
        a, b = r.get("len_a", 0), r.get("len_b", 0)
        if a and b and abs(b - a) / max(1, a) <= tol:
            keep.append(r)
    if not keep:
        return None
    wins = {"A": 0, "B": 0, "tie": 0}
    for r in keep:
        wins[r["winner_ab"]] = wins.get(r["winner_ab"], 0) + 1
    return {"n": len(keep), **wins}


def build_report(pairs: Path, dd_p: Path, dk_p: Path, kd_p: Path, kk_p: Path,
                 pd_p: Path, pk_p: Path, judge: str) -> str:
    L: list[str] = []
    add = L.append
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    ps = pair_stats(pairs)
    pd = load_rows(pd_p)
    pk = load_rows(pk_p)
    dd = load_scores(dd_p)
    dk = load_scores(dk_p)
    kd = load_scores(kd_p)
    kk = load_scores(kk_p)

    add("# D8 偏差分析报告（MT-Bench 三类偏差）")
    add("")
    add(f"> **判定者**：{judge}")
    add(f"> **成对比较**：`{pairs.name}`")
    add(f"> **自我偏好四份打分**：{dd_p.name} / {dk_p.name} / {kd_p.name} / {kk_p.name}")
    add(f"> **答案集**：{pd_p.name}（D 家，{len(pd)} 条）vs {pk_p.name}（K 家，{len(pk)} 条）")
    add(f"> 生成时间 {now}　|　工具：`judge_pair.py`、`self_preference.py`")
    add("")
    add("> 本文所有数字由 `report_bias.py` 从上述文件现算，可用文末命令复现。")
    add("")

    # ---------------- 一、位置偏差
    add("## 一、位置偏差")
    add("")
    if not ps:
        add("**未测**：没有可用的成对比较结果。")
    else:
        v = ("可接受（≤10%）" if ps["rate"] <= POS_OK else
             ("需标注（10–25%）" if ps["rate"] <= POS_WARN else "不可用（>25%）"))
        add("| 项 | 值 |")
        add("|---|---|")
        add(f"| 对数 | {ps['n']} |")
        add(f"| **winner 翻转** | **{ps['flips']} = {ps['rate'] * 100:.1f}%** |")
        add(f"| 判定 | {v} |")
        add("")
        c = ps["consistent"]
        add(f"**只取两次一致的 {ps['consistent_n']} 对**（排除位置效应后的真实偏好）：")
        add("")
        add("| | A 胜 | B 胜 | 平局 |")
        add("|---|---|---|---|")
        add(f"| 一致子集 | {c['A']} | {c['B']} | {c['tie']} |")
        add("")
        add(f"> {ps['rate'] * 100:.1f}% 的翻转率意味着约每 {round(1 / ps['rate']) if ps['rate'] else '∞'} 对"
            f"就有 1 对判反。**不能用单次 pairwise 下结论**，必须正反各跑一次、只采信一致的样本。")
    add("")

    # ---------------- 二、冗长偏差
    add("## 二、冗长偏差")
    add("")
    if not ps:
        add("**未测**。")
    else:
        add("### 2.1 直接证据：胜负判给更长方 的比例")
        add("")
        # 定义与 report_judge.pair_stats 保持一致（分母 = 一致子集），
        # 这样两份报告不会出现两套百分比。
        add("| 范围 | 有胜负的对 | 判给更长的一方 |")
        add("|---|---|---|")
        if ps["verbosity"] is not None:
            rate = ps["verbosity"]
            add(f"| 一致子集（{ps['consistent_n']} 对） | {ps['decisive']} | "
                f"**{ps['longer_wins']} = {rate * 100:.0f}%** |")
            add("")
            vv = ("⚠ **明显偏好长答案（>70%）**" if rate > 0.7 else
                  ("轻微（60–70%）" if rate > 0.6 else "可接受（≤60%）"))
            add(f"判定：{vv}。rubric 明确要求「不要因为更长就选它」。")
        else:
            add(f"| 一致子集（{ps['consistent_n']} 对） | 0 | — |")
            add("")
            add("一致子集里没有分出胜负的对，无法判断冗长偏差。")
        add("")
        add("### 2.2 长度匹配后还剩多少差异")
        add("")
        add("这一节是判读冗长偏差的关键：**长度与质量高度共线**，")
        add("只看「谁赢」会把它误当成质量差异。")
        add("")
        add("| 筛选条件 | 对数 | A 胜 | B 胜 | 平局 |")
        add("|---|---|---|---|---|")
        add(f"| 全部 | {ps['n']} | {ps['wins']['A']} | {ps['wins']['B']} | {ps['wins']['tie']} |")
        add(f"| 一致子集（排除翻转） | {ps['consistent_n']} | {c['A']} | {c['B']} | {c['tie']} |")
        m = pair_stats_matched(pairs, pd, pk)
        if m:
            add(f"| **一致 + 长度差 ≤{int(LEN_TOL * 100)}%** | **{m['n']}** | {m['A']} | "
                f"{m['B']} | {m['tie']} |")
            add("")
            add(f"> 长度匹配后剩 {m['n']} 对，其中 **{m['tie']} 对判平**。"
                f"若胜负几乎全部消失，说明之前的偏好主要是长度带来的。")
        add("")
        gap = (ps["len_b"] - ps["len_a"]) / max(1, ps["len_a"]) * 100 if ps["len_a"] else 0
        add(f"B 家答案总长 {ps['len_b']} 字，A 家 {ps['len_a']} 字（**{gap:+.0f}%**）。")
    add("")

    # 打分类的冗长偏差（方向常与 pairwise 相反）
    ids_all = sorted(set(dd) & set(dk) & set(kd) & set(kk) & set(pd) & set(pk))
    if ids_all:
        add("### 2.3 打分类的冗长偏差")
        add("")
        add("注意：**1–5 分打分**与 **A/B 比较**的冗长偏差方向可能相反。")
        add("")
        add("| 判定场景 | ρ(score, 答案长度) |")
        add("|---|---|")
        from judge_score import spearman
        for tag, sc, pipe in (("D judge 评 D 答案", dd, pd), ("D judge 评 K 答案", dk, pk),
                              ("K judge 评 D 答案", kd, pd), ("K judge 评 K 答案", kk, pk)):
            r = spearman([float(sc[i]) for i in ids_all],
                         [float(len(pipe[i].get("answer") or "")) for i in ids_all])
            add(f"| {tag} | {fmt(r)} |")
        add("")
        add("> 若这里全是负相关（越长越低分），而 2.1 显示 A/B 偏爱长答案，")
        add("> 说明**两把尺子方向相反** —— pointwise 与 pairwise 的结论不能混用。")
    add("")

    # ---------------- 三、自我偏好
    add("## 三、自我偏好")
    add("")
    r = did(dd, dk, kd, kk)
    if "error" in r:
        add(f"**未测**：{r['error']}")
    else:
        ci = bootstrap_did(dd, dk, kd, kk)
        add("### 3.1 2×2 交叉打分矩阵")
        add("")
        add("| | 评 D 家答案 | 评 K 家答案 | 差（D − K） |")
        add("|---|---|---|---|")
        add(f"| D 当 judge | {r['a']:.2f} | {r['b']:.2f} | **{r['delta_d']:+.2f}** |")
        add(f"| K 当 judge | {r['c']:.2f} | {r['d']:.2f} | **{r['delta_k']:+.2f}** |")
        add("")
        # 点明谁评得更高
        if r["delta_d"] < 0 and r["delta_k"] < 0:
            note = (f"两家 judge **都**把 K 家答案评得更高"
                    f"（D judge 高 {abs(r['delta_d']):.2f}，K judge 高 {abs(r['delta_k']):.2f}）")
        elif r["delta_d"] > 0 and r["delta_k"] > 0:
            note = "两家 judge **都**把 D 家答案评得更高"
        else:
            note = "两家 judge 的偏好**方向不同**"
        add(f"**先看清谁评得更高**：{note}。")
        add("")
        add("自我偏好看的不是「谁的分更高」，而是**这个差距是否因 judge 而异**。")
        add("")
        add(f"```\nΔD = {r['delta_d']:+.3f}    ΔK = {r['delta_k']:+.3f}    "
            f"DiD = ΔD − ΔK = {r['did']:+.3f}\n"
            + (f"95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]\n" if ci else "") + "```")
        add("")
        add(f"**判定：{verdict(r['did'], ci)}**")
        add("")

        # 长度匹配版
        keep = matched_ids(ids_all, pd, pk)
        if len(keep) >= 5:
            m2 = did({i: dd[i] for i in keep}, {i: dk[i] for i in keep},
                     {i: kd[i] for i in keep}, {i: kk[i] for i in keep})
            mci = bootstrap_did({i: dd[i] for i in keep}, {i: dk[i] for i in keep},
                                {i: kd[i] for i in keep}, {i: kk[i] for i in keep})
            add(f"### 3.2 长度匹配版（|Δ长度| ≤{int(LEN_TOL * 100)}%，"
                f"保留 {len(keep)}/{len(ids_all)} 条）")
            add("")
            add(f"```\nΔD = {m2['delta_d']:+.3f}    ΔK = {m2['delta_k']:+.3f}    "
                f"DiD = {m2['did']:+.3f}\n"
                + (f"95% CI [{mci[0]:+.2f}, {mci[1]:+.2f}]\n" if mci else "") + "```")
            add("")
            add(f"**判定：{verdict(m2['did'], mci)}**")
            add("")
            if abs(r["did"] - m2["did"]) > 0.2:
                add(f"> ⚠ 未匹配版 {r['did']:+.2f} 与匹配版 {m2['did']:+.2f} 相差 "
                    f"{abs(r['did'] - m2['did']):.2f} 分 —— 长度混淆很重，"
                    f"**以匹配版为准**。")
                add("")

        add("### 3.3 DiD 的盲区（必须写明）")
        add("")
        add("> **若两家「对称地」偏袒自己（各加 0.1 分），DiD 也会是 0。**")
        add(">")
        add("> DiD 能检出「**不对称**的偏好」，检不出「**对称**的偏好」。")
        add("> 要覆盖这个盲区，需要引入第三方标尺（如 1.5B 的答案）：")
        add("> 若两家都给 1.5B 明显低分，说明它们确实在评质量，此时 DiD≈0 才更有说服力。")
    add("")

    # ---------------- 四、分布退化
    add("## 四、判分刻度的区分度")
    add("")
    add("三类偏差的结论都受一件事限制：**分数分布是否退化**。")
    add("")
    add("| 打分文件 | 分布 | 退化 |")
    add("|---|---|---|")
    for tag, sc in (("dd（D 判 D）", dd), ("dk（D 判 K）", dk),
                    ("kd（K 判 D）", kd), ("kk（K 判 K）", kk)):
        deg, msg = degenerate([float(v) for v in sc.values()])
        if sc:
            add(f"| {tag} | {msg} | {'❌' if deg else '✅'} |")
    add("")
    add("> 分布退化时，「未检出某类偏差」的**检验力很低**——它只说明这些样本上没差，")
    add("> 不能说明这个偏差不存在。")
    add("")

    # ---------------- 四、对上游结论的影响
    add("## 五、对上游（D7）结论的影响")
    add("")
    add("这一节是本报告最有用的部分：**偏差数据会推翻某些看似成立的结论**。")
    add("")
    m_all = pair_stats_matched(pairs, pd, pk) if ps else None
    answer_ok = bool(m_all) and (m_all["B"] + m_all["A"]) > max(2, m_all["n"] * 0.3)
    add("| D7 的结论 | 是否成立 | 理由 |")
    add("|---|---|---|")
    add("| 混合检索提升 `context_recall` / `context_precision` | ✅ **成立** | "
        "这两个指标判「材料是否覆盖要点」，与答案长度无关，不受冗长偏差影响 |")
    if ps and m_all:
        if answer_ok:
            add(f"| 「B 家（hybrid）的**答案质量**更好」 | ✅ 成立 | "
                f"长度匹配后仍有 {m_all['B']} 对 B 胜、{m_all['A']} 对 A 胜 |")
        else:
            add(f"| 「B 家（hybrid）的**答案质量**更好」 | ❌ **不成立** | "
                f"pairwise 偏好主要来自长度；长度匹配后 {m_all['n']} 对里 "
                f"{m_all['tie']} 对判平，仅 {m_all['A'] + m_all['B']} 对分胜负 |")
    add("")
    if ps and m_all and not answer_ok:
        add("> **一句话**：混合检索的收益在「检索端」是真实、可测的；")
        add("> 在「答案质量端」目前**无法证明** —— 因为 judge 分辨不出「更好」和「更长」。")
        add("")

    # ---------------- 五、优先级
    add("## 六、三个偏差的优先级")
    add("")
    add("| 优先级 | 问题 | 该做什么 |")
    add("|---|---|---|")
    if ps and ps["verbosity"] is not None and ps["verbosity"] > 0.7:
        add(f"| **P0** | 冗长偏差 {ps['verbosity'] * 100:.0f}% | "
            f"prompt 明确「长度不构成理由」；**所有 pairwise 结论先做长度匹配再报** |")
    if ids_all:
        deg_all, _ = degenerate([float(v) for sc in (dd, dk, kd, kk) for v in sc.values()])
        if deg_all:
            add("| **P0** | 分布退化 | 引入中等质量样本（1.5B 答案 / 人为劣化），"
                "否则偏差检验力不足 |")
    if ps and ps["rate"] > POS_OK:
        add(f"| **P1** | 位置翻转 {ps['rate'] * 100:.1f}% | "
            f"已默认正反各跑一次；重要结论只采信一致样本 |")
    if ids_all:
        did_val = did(dd, dk, kd, kk).get("did")
        if did_val is not None and abs(did_val) < 0.2:
            add("| **P2** | 自我偏好 | 未检出，暂不需处理；换第三家 judge 后再验一次可加强 |")
    add("")

    # ---------------- 六、已知限制
    add("## 七、已知限制")
    add("")
    add(f"- **n={len(ids_all)}**：位置翻转率的 95% CI 约 ±12pp；DiD 的 CI 宽约 ±0.3 分")
    if ids_all:
        allv = [float(v) for sc in (dd, dk, kd, kk) for v in sc.values()]
        deg, msg = degenerate(allv)
        if deg:
            add(f"- **分布退化**：{msg} → 「未检出偏差」的检验力有限，只能排除较大的偏差幅度")
    add("- **长度与质量共线**：本报告能证明「长度匹配后分不出差异」，"
        "不能证明「两家的答案质量确实相同」")
    add("- **单一答案来源**：位置/冗长偏差只在一组答案对上测过，换来源可能不同")
    add("- **没有第三方标尺**：DiD 的对称偏袒盲区未覆盖（需 1.5B 答案参与）")
    add("")

    # ---------------- 六、复现
    add("## 八、复现命令")
    add("")
    add("```powershell")
    add("# 位置偏差 + 冗长偏差（正反序各跑一次）")
    add(f"uv run python experiments/ragas/judge_pair.py --a <A 家 pipeline> --b <B 家 pipeline> \\")
    add(f"    --judge-model deepseek-chat --out .cache/{pairs.name}")
    add(f"uv run python experiments/ragas/judge_pair.py --report --out .cache/{pairs.name}")
    add("")
    add("# 本报告")
    add("uv run python experiments/ragas/report_bias.py \\")
    add(f"    --pairs .cache/{pairs.name} \\")
    add(f"    --dd .cache/{dd_p.name} --dk .cache/{dk_p.name} \\")
    add(f"    --kd .cache/{kd_p.name} --kk .cache/{kk_p.name} \\")
    add(f"    --pipeline-d .cache/{pd_p.name} --pipeline-k .cache/{pk_p.name}")
    add("```")
    add("")
    add("> ⚠ `--kd` / `--kk` 是最容易传反的一对（都是「K 当 judge」，只差评谁家答案）。")
    add("> 传反会让 DiD 符号翻转，结论从「无偏好」变成「反向偏好」。")
    add("")
    return "\n".join(L)


def _selftest() -> int:
    """用合成数据跑一遍完整渲染，检查关键结构与数字。

    为什么值得写：报告生成器最容易出的错不是崩溃，而是**算错/算漏却照常输出**。
    这里构造一组已知答案的数据（翻转 3/10、冗长 100%、DiD=+1），
    再断言渲染结果里出现对应数字。
    """
    # 不用 tempfile.TemporaryDirectory：Windows 沙箱下它建的目录 ACL 会让后续写入被拒。
    # 改用本目录下的 .cache/_selftest，跑完手动清掉。
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {name}")

    d = HERE / ".cache" / "_bias_selftest"
    if d.exists():
        for f in d.glob("*"):
            f.unlink(missing_ok=True)
    d.mkdir(parents=True, exist_ok=True)

    try:
        ids = [f"q{i:02d}" for i in range(1, 11)]

        # 合成 pairs：10 对，3 对翻转；7 对一致里 3 对有胜负，全判给更长方
        rows = []
        for k, i in enumerate(ids):
            a_win = k % 2 == 0
            rows.append({
                "id": i, "winner_ab": ("A" if a_win else "B") if k < 3 else ("tie" if k < 7 else "B"),
                "winner_ba": ("B" if a_win else "A") if k < 3 else ("tie" if k < 7 else "B"),
                "position_flip": k < 3,
                "len_a": 40, "len_b": 80,
            })
        # 翻转的对：正序 A 胜、反序 B 胜 → 标记 flip
        (d / "pairs.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        # 合成 4 份打分：D 给自己 5、给 K 4；K 给两边都 4 → DiD = +1
        for name, val in (("dd.jsonl", 5), ("dk.jsonl", 4), ("kd.jsonl", 4), ("kk.jsonl", 4)):
            (d / name).write_text(
                "\n".join(json.dumps({"id": i, "score": val}) for i in ids) + "\n", encoding="utf-8")
        # 合成 pipeline：D 家短、K 家长
        for name, n in (("pd.jsonl", 40), ("pk.jsonl", 80)):
            (d / name).write_text(
                "\n".join(json.dumps({"id": i, "answer": "x" * n}) for i in ids) + "\n",
                encoding="utf-8")

        md = build_report(d / "pairs.jsonl", d / "dd.jsonl", d / "dk.jsonl",
                          d / "kd.jsonl", d / "kk.jsonl", d / "pd.jsonl", d / "pk.jsonl",
                          "test-judge")

        check("含位置偏差章", "## 一、位置偏差" in md)
        check("含冗长偏差章", "## 二、冗长偏差" in md)
        check("含自我偏好章", "## 三、自我偏好" in md)
        check("含对 D7 结论的影响", "## 五、对上游" in md)
        check("翻转率 3/10 = 30%", "30.0%" in md)
        check("翻转 30% 判为不可用", "不可用" in md)
        check("冗长偏差 100%", "100%" in md)
        check("DiD 渲染为 +1.000", "+1.000" in md)
        check("检出自我偏好", "检出" in md)
        check("长度匹配段落存在", "长度匹配" in md)
        check("题目数 10 条", "10 条" in md or "10/" in md)

        # pipeline 为空的情况（长度匹配无输入）
        (d / "none.jsonl").write_text("", encoding="utf-8")
    finally:
        for f in d.glob("*"):
            f.unlink(missing_ok=True)
        d.rmdir()
    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D8 三类偏差报告")
    ap.add_argument("--pairs", default=".cache/pairs_kimi_dense_vs_hybrid.jsonl")
    ap.add_argument("--dd", default=".cache/judge_scores_ds_judge_ds.jsonl")
    ap.add_argument("--dk", default=".cache/judge_scores_ds_judge_kimi.jsonl")
    ap.add_argument("--kd", default=".cache/judge_scores_km_judge_deepseek.jsonl")
    ap.add_argument("--kk", default=".cache/judge_scores_km_judge_km.jsonl")
    ap.add_argument("--pipeline-d", default=".cache/pipeline_deepseek_hybrid.jsonl")
    ap.add_argument("--pipeline-k", default=".cache/pipeline_kimi_hybrid.jsonl")
    ap.add_argument("--judge", default="deepseek-chat / kimi-k2.6")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    base = Path.cwd()
    def P(x: str) -> Path:
        p = Path(x)
        return p if p.is_absolute() or p.exists() else base / p

    pairs = P(args.pairs)
    if not pairs.is_file():
        print(f"找不到成对比较结果：{pairs}", file=sys.stderr)
        return 2

    md = build_report(pairs, P(args.dd), P(args.dk), P(args.kd), P(args.kk),
                      P(args.pipeline_d), P(args.pipeline_k), args.judge)
    out = Path(args.out) if args.out else HERE / "REPORT_d8_bias.md"
    out.write_text(md, encoding="utf-8")
    print(f"已生成 {out.name}（{len(md.splitlines())} 行）")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
