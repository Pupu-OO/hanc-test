# -*- coding: utf-8 -*-
"""D5：用「两把尺子」对模型回答打分，导出成可与人工标注对比的标签文件。

依赖：同目录的 scorers.py（自包含，不依赖任何外部评分器）
输入：experiments/eval/evalset_v1.jsonl  +  experiments/results/*.jsonl
输出：labels_rule_loose.jsonl / labels_rule_strict.jsonl / scores_detail.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

EVAL = Path(__file__).parent
EXP = EVAL.parent
sys.path.insert(0, str(EVAL))

from scorers import score  # noqa: E402

# 写进明细文件时保留这几列
KEEP = ("id", "type", "loose", "strict", "detail", "json_ok", "code_fence")


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def pick_responses() -> dict[str, str]:
    """每个样本挑一条模型回答：P1 基线优先，其余只补缺。"""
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


def main() -> int:
    samples = load_jsonl(EVAL / "evalset_v1.jsonl")
    if not samples:
        raise SystemExit("缺少 evalset_v1.jsonl，先运行 build_evalset.py")

    responses = pick_responses()
    if not responses:
        raise SystemExit("没有找到模型回答，先运行 experiments/run.py")

    scored, skipped = [], []
    for s in samples:
        resp = responses.get(s["id"])
        if not resp:
            skipped.append(s["id"])
            continue
        scored.append(score(s, resp))

    def dump(name: str, key: str) -> None:
        rows = [{"id": r["id"], "label": r[key], "detail": r["detail"]} for r in scored]
        (EVAL / name).write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
            encoding="utf-8",
        )

    dump("labels_rule_loose.jsonl", "loose")
    dump("labels_rule_strict.jsonl", "strict")

    # 顺带存一份完整明细，出报告要用
    (EVAL / "scores_detail.jsonl").write_text(
        "\n".join(json.dumps({k: r.get(k) for k in KEEP}, ensure_ascii=False) for r in scored) + "\n",
        encoding="utf-8",
    )

    print(f"已打分 {len(scored)} 条，跳过 {len(skipped)} 条（无模型回答）")
    if skipped:
        print("  跳过：", skipped)
    print("  loose  分布:", dict(Counter(r["loose"] for r in scored)))
    print("  strict 分布:", dict(Counter(r["strict"] for r in scored)))
    print()
    print("下一步：")
    print("  python experiments/eval/annotate.py          # 人工盲标")
    print("  python experiments/eval/kappa.py experiments/eval/labels_human_20.jsonl \\")
    print("          experiments/eval/labels_rule_strict.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
