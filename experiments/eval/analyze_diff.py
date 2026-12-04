# -*- coding: utf-8 -*-
"""分析「人工 vs 规则」的分歧明细 —— kappa 低的下一步就是跑这个。

只看 kappa 数字是没法改的。这个脚本回答三个问题：
    1. 分歧集中在哪个题型？
    2. 每条分歧里，是「人更宽」还是「规则更严」？
    3. 人判对、规则判错的那几条，规则到底卡在哪一句？

用法
    python experiments/eval/analyze_diff.py                    # 用 loose（内容维度）比
    python experiments/eval/analyze_diff.py --rule strict       # 换成 strict 比
    python experiments/eval/analyze_diff.py --out diff.md       # 存成文件
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

EVAL = Path(__file__).parent
EXP = EVAL.parent
sys.path.insert(0, str(EVAL))

from kappa import cohen_kappa, grade  # noqa: E402
from scorers import score  # noqa: E402


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def pick_responses() -> dict[str, str]:
    got: dict[str, str] = {}
    for f in sorted((EXP / "results").glob("*.jsonl")):
        for r in load_jsonl(f):
            if r.get("kind") == "meta":
                continue
            sid = str(r.get("sample_id") or r.get("id") or "")
            ver = r.get("prompt_ver") or r.get("version")
            text = r.get("output") or r.get("response") or ""
            if not sid or not text:
                continue
            if sid not in got or ver == "P1_base":
                got[sid] = text
    return got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="人工 vs 规则的分歧分析")
    ap.add_argument("--rule", default="loose", choices=["loose", "strict"])
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args(argv)

    human_path = EVAL / "labels_human_20.jsonl"
    if not human_path.exists():
        raise SystemExit("缺少 labels_human_20.jsonl，先跑 annotate.py 人工盲标")

    human = {r["id"]: r["label"] for r in load_jsonl(human_path)}
    rule = {r["id"]: r["label"] for r in load_jsonl(EVAL / f"labels_rule_{args.rule}.jsonl")}
    evalset = {s["id"]: s for s in load_jsonl(EVAL / "evalset_v1.jsonl")}
    responses = pick_responses()

    shared = sorted(set(human) & set(rule))
    if not shared:
        raise SystemExit("人工与规则标签没有共同 id，检查文件")

    res = cohen_kappa([human[i] for i in shared], [rule[i] for i in shared])
    diffs = [i for i in shared if human[i] != rule[i]]

    lines = [
        "# 分歧分析（人工 vs 规则）\n",
        f"- 尺子：`{args.rule}`　样本：{len(shared)}　"
        f"kappa：{res['kappa']:.3f}（{grade(res['kappa'])}）　"
        f"一致率：{res['po']:.3f}",
        f"- 分歧：**{len(diffs)} / {len(shared)}** 条\n",
    ]

    # ① 按题型看分歧密度
    by_type = defaultdict(lambda: [0, 0])
    for i in shared:
        t = evalset.get(i, {}).get("type", "?")
        by_type[t][1] += 1
        if human[i] != rule[i]:
            by_type[t][0] += 1
    lines += ["## 分歧集中在哪个题型\n",
              "| 题型 | 分歧/总数 | 分歧率 |", "|---|---|---|"]
    for t in sorted(by_type, key=lambda x: -by_type[x][0] / max(by_type[x][1], 1)):
        d, n = by_type[t]
        lines.append(f"| {t} | {d}/{n} | {d / n * 100:.0f}% |")
    lines.append("")

    # ② 分歧方向：谁更宽
    human_wider = [i for i in diffs if human[i] > rule[i]]
    rule_wider = [i for i in diffs if human[i] < rule[i]]
    lines += ["## 谁更宽\n",
              f"- **人判得更宽**（规则扣分，人给分）：{len(human_wider)} 条 —— "
              f"说明规则太严，该放宽的是规则",
              f"- **规则判得更宽**（人扣分，规则给分）：{len(rule_wider)} 条 —— "
              f"说明规则漏判了错误，该收紧的是规则",
              ""]

    # ③ 逐条明细
    def table(ids: list[int], title: str) -> list[str]:
        if not ids:
            return [f"### {title}\n", "_无_\n"]
        out = [f"### {title}（{len(ids)} 条）\n",
               "| 样本 | 类型 | 人 | 规则 | 规则判分依据 | 回答摘要 |",
               "|---|---|---|---|---|---|"]
        for i in ids[: args.limit]:
            s = evalset.get(i, {})
            sc = score(s, responses.get(i, "")) if s else {}
            out.append(f"| {i} | {s.get('type', '?')} | {human[i]} | {rule[i]} | "
                       f"{str(sc.get('detail', '')).replace('|', '/')[:55]} | "
                       f"{responses.get(i, '')[:60].replace(chr(10), ' ').replace('|', '/')} |")
        out.append("")
        return out

    lines += ["## 明细：人更宽（规则可能过严）\n"] + table(human_wider, "人更宽")
    lines += ["## 明细：规则更宽（规则可能漏判）\n"] + table(rule_wider, "规则更宽")

    # ④ 结论
    lines += ["## 结论与动作\n"]
    top_type = max(by_type, key=lambda x: by_type[x][0]) if by_type else "—"
    d, n = by_type.get(top_type, (0, 0))
    lines += [
        f"- 分歧最多的是 **{top_type}**（{d}/{n}）——先看这个题型的规范写清楚了没有",
        f"- 若「人更宽」占多数：说明规则把「格式不合但内容对」也扣分了，"
        f"应改用 `loose`（纯内容）进门禁，格式单独做一个指标",
        f"- 若「规则更宽」占多数：说明有人把错的判成了对的，"
        f"要复读《标注规范》第 2 节第 4 条（编造一律 0）",
        "",
    ]

    md = "\n".join(lines)
    print(md)
    if args.out:
        (EVAL / args.out).write_text(md, encoding="utf-8")
        print(f"\n已保存 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
