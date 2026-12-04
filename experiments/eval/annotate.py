# -*- coding: utf-8 -*-
"""标注工具 —— 把「模型回答 / 期望 / 样本」并排显示，人工打三档分。

设计要点（都是为了让标注结果可信）：
    1. 盲标：默认隐藏规则打分结果，加 --show-rule 才显示（标完再看）
    2. 可续标：每标一条立刻落盘，中断不会丢
    3. 可复核：重跑时已经标过的会列出来，可以改
    4. 支持管道输入：非交互环境仍可跑（便于自动化测试）

用法：
    python experiments/eval/annotate.py                    # 交互标注
    python experiments/eval/annotate.py --limit 5          # 只标 5 条
    python experiments/eval/annotate.py --show-rule        # 显示规则判定（标完复核用）
    python experiments/eval/annotate.py --review           # 只看已标的，可修改
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL = Path(__file__).parent
EXP = EVAL.parent
OUT = EVAL / "labels_human_20.jsonl"

VALID = {"1": 1.0, "0.5": 0.5, "0": 0.0}

#生成样本列表
def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

#人工标注文件每条结果的id
def load_labels() -> dict[str, dict]:
    return {r["id"]: r for r in load_jsonl(OUT)}


def save_labels(labels: dict[str, dict]) -> None:
    OUT.write_text(
        "\n".join(json.dumps(labels[k], ensure_ascii=False) for k in sorted(labels)) + "\n",
        encoding="utf-8",
    )
    """ 
    body = "\n".join(
        json.dumps(labels[k], ensure_ascii=False) for k in sorted(labels)
    ) + "\n"
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, OUT)     # 原子替换，要么旧文件，要么新文件，没有中间态
    """


def pick_responses() -> dict[str, str]:
    """从 results/结果里取每个样本的模型回答（优先取 P1 基线）。"""
    got: dict[str, str] = {}
    results_dir = EXP / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(results_dir.glob("*.jsonl")):#多个文件只取一次，按照排序后的文件取值，存在的sid且ver不是“P1_base"不再保留
        for r in load_jsonl(f):
            if r.get("kind") == "meta":
                continue
            sid = str(r.get("sample_id") or r.get("id") or "")
            ver = r.get("prompt_ver") or r.get("version")
            text = r.get("output") or r.get("response") or ""
            if not sid or not text:
                continue
            # P1 优先，其余只在没有的时候补
            if sid not in got or ver == "P1_base":
                got[sid] = text
    return got


def show(sample: dict, response: str, no: int, total: int) -> None:
    bar = "=" * 72
    print(f"\n{bar}\n[{no}/{total}]  {sample['id']}  |  {sample['type']}  |  "
          f"难度 {sample.get('difficulty')}  |  规则 {sample.get('scoring')}\n{bar}")
    print("【问题】")
    print(sample["input"])
    if sample.get("input_file"):
        print(f"（本题素材在 {sample['input_file']}，共 "
              f"{len((EXP / 'data' / sample['input_file']).read_text(encoding='utf-8'))} 字，"
              f"标注时只需对照问题与回答）")
    print("\n【期望】")
    print(json.dumps(sample.get("expect") or sample.get("expect_values")
                     or {"answer": sample.get("answer")}, ensure_ascii=False))
    print("\n【模型回答】")
    print(response[:600] + ("...(截断)" if len(response) > 600 else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show-rule", action="store_true", help="显示规则判定（标完复核用）")
    ap.add_argument("--review", action="store_true", help="只看已标注的，可修改")
    args = ap.parse_args(argv)

    samples = {s["id"]: s for s in load_jsonl(EVAL / "evalset_v1.jsonl")}#基于evalset_v1.jsonl生成的样本数据字典
    if not samples:
        raise SystemExit("缺少 evalset_v1.jsonl，先跑 build_evalset.py")

    responses = pick_responses()#基于run运行器的结果jsonl文件获取大模型的回答
    labels = load_labels() #获取人工标注数据字典

    if args.review:
        todo = [s for s in samples if s in labels]
    else:
        todo = [s for s in samples if s not in labels]#第一次运行不加--review，默认有30条数据待todo
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        print(f"没有待标样本。已标 {len(labels)} 条，落盘于 {OUT.name}")
        return 0

    print(f"待标注 {len(todo)} 条｜已标 {len(labels)} 条｜输入 1 / 0.5 / 0，s 跳过，q 退出")

    for no, sid in enumerate(todo, 1):
        sample = samples[sid]
        response = responses.get(sid, "")
        show(sample, response or "(没有找到模型回答，先跑 runner)", no, len(todo))#加载样本的期望回答和模型回答
        if not response:
            continue

        while True:#获取人工标书的评分
            ans = input("\n判定 [1=完全正确 / 0.5=部分 / 0=错误 / s=跳过 / q=退出]: ").strip().lower()
            if ans in VALID or ans in {"s", "q"}:
                break
            print("  请输入 1 / 0.5 / 0 / s / q")

        if ans == "q":
            break
        if ans == "s":
            continue

        labels[sid] = {
            "id": sid,
            "label": VALID[ans],
            "response_len": len(response),
            "note": sample.get("note", ""),
        }
        save_labels(labels)          # 每条立刻落盘
        print(f"  已记录 {sid} = {VALID[ans]}（累计 {len(labels)}）")

    save_labels(labels)
    print(f"\n完成。已标 {len(labels)} 条 → {OUT}")
    print("下一步：python experiments/eval/rule_labels.py   # 生成规则判定")
    print("        python experiments/eval/kappa.py       # 算一致性")
    return 0


if __name__ == "__main__":
    sys.exit(main())
