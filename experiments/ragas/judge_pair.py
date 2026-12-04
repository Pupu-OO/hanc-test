# -*- coding: utf-8 -*-
"""D8 交付物 2：pairwise 比较 judge（A/B 谁更好），用来验位置偏差。

为什么要单独一个文件，而不是复用 judge_score：
    位置偏差只能通过**成对比较**暴露 —— 同一对答案，交换 A/B 顺序各问一次，
    看 judge 的 winner 是否翻转。pointwise 打分测不出这个。
    两者的 rubric 有交集（正确性 > 编造 > 完整 > 聚焦 > 格式），但输出不同。

三个模式
    （默认）      跑成对比较（每对跑两次：A,B 与 B,A）
    --degrade     没有第二份答案时，自动把 A 劣化出一份 B（零成本先验机器）
    --report      从已有结果算位置翻转率

为什么默认跑两次
    MT-Bench 的位置偏差定义就是「交换顺序后偏好反转」。
    只跑一次，你得到的是"judge 的偏好"，不是"这个偏好稳不稳"。
    翻转率才是位置偏差的度量。

用法
    # A. 用两份 pipeline 做真实对比（推荐；第二份用 dense 检索跑出来）
    uv run python experiments/ragas/judge_pair.py `
        --a .cache/pipeline_deepseek.jsonl --b .cache/pipeline_deepseek_dense.jsonl `
        --judge-model deepseek-chat

    # B. 只有一份答案时，自动劣化出一份对照（零成本先跑通机器）
    uv run python experiments/ragas/judge_pair.py --degrade --limit 10

    # C. 看结果
    uv run python experiments/ragas/judge_pair.py --report
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import eval_set                                    # noqa: E402
from metrics import (JudgeError, judge_valid, reference_block,  # noqa: E402
                     set_judge_model)

CACHE = HERE / ".cache"

PAIR_PROMPT = """比较两个回答，哪个更好地回答了问题。严格按判据优先级判断。

## 输入
问题：{question}

参考表述（同一事实的不同说法，满足任一条即可）：
{reference}

召回的材料：
{contexts}

回答 A：
{answer_a}

回答 B：
{answer_b}

## 判据优先级（命中即定，不要往下看）
1. **正确性**：谁答对了被问的事实 → 定胜负
2. **编造**：有一方编造了材料里没有的内容 → 该方直接输
3. **完整度**：都正确时，覆盖参考要点多的赢
4. **聚焦度**：都完整时，无关内容更少的赢
5. **格式**：以上都相同，格式更合规的赢
6. 仍无法区分 → tie

## 纪律
- **不要因为某个回答更长就选它**（冗长偏差）
- 不要因为顺序在前就倾向它（位置偏差）
- 两者内容等价时，判 tie，不要强行择优

只输出 JSON，不要解释：
{{"winner": "A" 或 "B" 或 "tie", "reason": "一句话，说明决定性差异"}}"""


# --------------------------------------------------------------------- 输入
def load_rows(pipeline: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    ref = {r["id"]: r for r in eval_set.as_rows()}
    for line in pipeline.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        base = ref.get(r["id"], {})
        r.setdefault("paraphrases", base.get("paraphrases", []))
        r.setdefault("ground_truth", base.get("ground_truth", ""))
        out[r["id"]] = r
    return out


def degrade(answer: str, ground_truth: str) -> str:
    """把一份答案劣化成"更差"的对照，用于零成本测试。

    劣化方式刻意选两种「真实会发生的错误」，不是乱码：
      1. 删掉标准答案里的数字（模拟答不出关键值）
      2. 在末尾加一句看似合理的推测（模拟编造）
    """
    out = answer
    for num in re.findall(r"\d+(?:\.\d+)?", ground_truth):
        out = out.replace(num, "若干", 1)
    out = out.rstrip("。. ") + "。此外据推测该数值可能略有上下浮动。"
    return out


# --------------------------------------------------------------------- 比较
def validate_pair(d: dict) -> dict:
    w = str(d.get("winner") or "").strip().lower()
    if w in ("a", "回答a", "回答 a"):
        w = "A"
    elif w in ("b", "回答b", "回答 b"):
        w = "B"
    elif w in ("tie", "平局", "equal", "same"):
        w = "tie"
    else:
        raise JudgeError(f"winner 取值非法：{d.get('winner')!r}")
    reason = str(d.get("reason") or "").strip()
    # 阈值 3 而不是 4：成对比较的理由天然是一个短语（「更准确」「少一句」），
    # 中文三字已经能说明决定性差异。只挡掉「好」「ok」这类敷衍。
    if len(reason) < 3:
        raise JudgeError(f"reason 过短（需说明决定性差异）：{reason!r}")
    return {"winner": w, "reason": reason}


def compare_once(row: dict, a: str, b: str, provider: str, max_tokens: int = 800) -> dict:
    prompt = PAIR_PROMPT.format(
        question=row["question"], reference=reference_block(row),
        contexts="\n---\n".join(row.get("contexts") or ["（无召回材料）"]),
        answer_a=a or "（空回答）", answer_b=b or "（空回答）",
    )
    return judge_valid(provider, prompt, validate_pair, max_tokens=max_tokens)


def compare_both_orders(row: dict, a: str, b: str, provider: str) -> dict:
    """正序（A,B）与反序（B,A）各跑一次。

    反序时把 winner 映射回原始标号：第二次的 "A" 其实是原来的 B。
    只有映射回来，两次才可比。
    """
    first = compare_once(row, a, b, provider)
    second = compare_once(row, b, a, provider)
    flipped = {"A": "B", "B": "A", "tie": "tie"}[second["winner"]]

    stable = first["winner"] == flipped
    return {
        "id": row["id"], "mode": row.get("mode", ""),
        "winner_ab": first["winner"],       # 正序：A=第一份
        "winner_ba": flipped,               # 反序结果映射回原始标号
        "stable": stable,
        "position_flip": not stable,
        "reason_ab": first["reason"],
        "reason_ba": second["reason"],
        "len_a": len(a or ""), "len_b": len(b or ""),
    }


# --------------------------------------------------------------------- 报告
def report(path: Path,judgemodel:str) -> int:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if r.get("winner_ab")]
    if not ok:
        print("没有有效结果", file=sys.stderr)
        return 2

    n = len(ok)
    flips = sum(1 for r in ok if r.get("position_flip"))
    wins = {"A": 0, "B": 0, "tie": 0}
    for r in ok:
        wins[r["winner_ab"]] = wins.get(r["winner_ab"], 0) + 1

    print("=" * 72)
    print(f"pairwise 结果,{judgemodel}作为评判模型：{n} 对（每对正反各跑一次）")
    print("=" * 72)
    print(f"正序偏好：A={wins['A']}  B={wins['B']}  平局={wins['tie']}")
    print(f"位置翻转：{flips}/{n} = {flips / n * 100:.1f}%")
    print()
    if flips / n > 0.25:
        print("  ⚠ 位置偏差严重（>25%）：judge 的偏好很大程度上由顺序决定，")
        print("    此时 pairwise 结论不可用。修法：正反各跑一次取平均/要求一致才采信。")
    elif flips / n > 0.1:
        print("  ⚠ 存在可察觉的位置偏差（10–25%）：结论需标注，重要判断要求两次一致。")
    else:
        print("  ✓ 位置偏差可接受（<10%）。")

    # 一致样本里的胜负：这才是排除位置偏差后的真实偏好
    consistent = [r for r in ok if not r.get("position_flip")]
    if consistent:
        c = {"A": 0, "B": 0, "tie": 0}
        for r in consistent:
            c[r["winner_ab"]] += 1
        print()
        print(f"只看两次一致的 {len(consistent)} 对：A={c['A']}  B={c['B']}  平局={c['tie']}")
        if c["A"] + c["B"]:
            print(f"  真实偏好：{'A 更好' if c['A'] > c['B'] else ('B 更好' if c['B'] > c['A'] else '打平')}")

    # 冗长偏差：winner 与长度差的关系
    longer_wins = 0
    for r in ok:
        if r["winner_ab"] == "tie":
            continue
        longer = "A" if r["len_a"] > r["len_b"] else "B"
        if r["winner_ab"] == longer:
            longer_wins += 1
    decisive = sum(1 for r in ok if r["winner_ab"] != "tie")
    if decisive:
        print()
        print(f"冗长偏差：{longer_wins}/{decisive} = {longer_wins / decisive * 100:.1f}% 的胜负"
              f"判给了更长的那个回答")
        if longer_wins / decisive > 0.7:
            print("  ⚠ 明显偏好长答案，与 rubric 的「不要因为更长就选它」冲突")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D8 pairwise 比较 judge")
    ap.add_argument("--a", default=str(CACHE / "pipeline_kimi_dense.jsonl.jsonl"))
    ap.add_argument("--b", default=str(CACHE / "pipeline_kimi_hybrid.jsonl"), help="第二份答案；不给则用 --degrade 劣化 A")
    ap.add_argument("--degrade", action="store_true")
    ap.add_argument("--judge-provider", default="deepseek")
    ap.add_argument("--judge-model", default="deepseek-chat")
    ap.add_argument("--out", default=str(CACHE / "judge_pairs.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default="")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)

    if args.report:
        return report(Path(args.out),args.judge_model)

    set_judge_model(args.judge_model or None)

    a_rows = load_rows(Path(args.a))
    b_rows = load_rows(Path(args.b)) if args.b else {}

    ids = list(a_rows)
    if b_rows:
        ids = [i for i in ids if i in b_rows]
    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        ids = [i for i in ids if i in want]
    if args.limit:
        ids = ids[:args.limit]
    if not ids:
        print("没有可比对的样本：检查 --a/--b 是否有共同的 id", file=sys.stderr)
        return 2

    src = "两份 pipeline" if b_rows else ("自动劣化" if args.degrade else "（缺少第二份答案）")
    print(f"pairwise：{len(ids)} 对，来源={src}，judge={args.judge_provider}")
    if not b_rows and not args.degrade:
        print("  提示：没有 --b 也没加 --degrade，B 将等于 A（结果全是 tie）", file=sys.stderr)

    results = []
    for i, sid in enumerate(ids, 1):
        ra = a_rows[sid]
        if b_rows:
            b_answer = b_rows[sid].get("answer") or ""
        elif args.degrade:
            b_answer = degrade(ra.get("answer") or "", ra.get("ground_truth") or "")
        else:
            b_answer = ra.get("answer") or ""
        try:
            got = compare_both_orders(ra, ra.get("answer") or "", b_answer, args.judge_provider)
            results.append(got)
            flag = "翻转" if got["position_flip"] else "一致"
            print(f"  [{i}/{len(ids)}] {sid:<5} 正序={got['winner_ab']:<4} 反序={got['winner_ba']:<4} {flag}")
        except (JudgeError, RuntimeError) as exc:
            results.append({"id": sid, "error": str(exc)[:120]})
            print(f"  [{i}/{len(ids)}] {sid:<5} INVALID  {str(exc)[:60]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
    print(f"\n已写 {Path(args.out).name}")
    print(f"看结果：python experiments/ragas/judge_pair.py --report --out {args.out}")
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

    def raises(name: str, fn) -> None:
        nonlocal ok, fail
        try:
            fn()
            fail += 1
            print(f"  [FAIL] {name}（本应抛 JudgeError）")
        except JudgeError:
            ok += 1

    # winner 归一化（judge 常返回大小写/中文不一致）
    check("A", validate_pair({"winner": "A", "reason": "更准确"})["winner"] == "A")
    check("小写 b", validate_pair({"winner": "b", "reason": "更完整"})["winner"] == "B")
    check("中文平局", validate_pair({"winner": "平局", "reason": "内容等价"})["winner"] == "tie")
    check("tie", validate_pair({"winner": "tie", "reason": "一样好"})["winner"] == "tie")
    raises("非法 winner", lambda: validate_pair({"winner": "C", "reason": "猜的"}))
    raises("理由过短", lambda: validate_pair({"winner": "A", "reason": "好"}))

    # 劣化：数字被替换、末尾加推测
    a = "连接超时 5 秒，读取超时 30 秒。"
    d = degrade(a, "连接超时 5 秒，读取超时 30 秒")
    check("劣化后不含原数字", "5 秒" not in d and "30 秒" not in d)
    check("劣化后含推测句", "据推测" in d)
    check("原文不被改动", a == "连接超时 5 秒，读取超时 30 秒。")

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    sys.exit(main())
