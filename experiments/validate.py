"""校验脚本：样本合法 + 5 版 prompt 都能渲染。

用法：
    python experiments/validate.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from prompts import HYPOTHESES, PROMPTS, build_prompt, load_context  # noqa: E402

ROOT = Path(__file__).parent
EXPECTED = {"fact": 5, "extract": 5, "structured": 4, "reasoning": 3, "longctx": 3}


def main() -> int:
    ok = 0
    bad = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok, bad
        if cond:
            ok += 1
            print(f"  [OK]   {name} {detail}")
        else:
            bad += 1
            print(f"  [FAIL] {name} {detail}")

    print("=== 1 加载与结构校验 ===")
    raw = (ROOT / "samples.jsonl").read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    samples = []
    for i, line in enumerate(lines, 1):
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError as exc:
            check(f"第 {i} 行 JSON 合法", False, str(exc))
    check("每行都是合法 JSON", len(samples) == len(lines), f"{len(samples)}/{len(lines)}")
    check("总条数 = 20", len(samples) == 20, f"实际 {len(samples)}")

    ids = [s["id"] for s in samples]
    check("id 唯一", len(set(ids)) == len(ids))

    dist = Counter(s["type"] for s in samples)
    check("类型分布符合设计", dict(dist) == EXPECTED, str(dict(dist)))

    print("\n=== 2 分类型字段校验 ===")
    for s in samples:
        sid, stype = s["id"], s["type"]
        check(f"{sid} 有 input", bool(s.get("input")))
        if stype == "structured":
            check(f"{sid} 有 expect_schema", bool(s.get("expect_schema")))
        elif stype == "reasoning":
            check(f"{sid} 有 answer + key_steps",
                  bool(s.get("answer")) and len(s.get("key_steps", [])) >= 2)
        elif stype == "longctx":
            f = s.get("input_file")
            exists = f and (ROOT / "data" / f).exists()
            check(f"{sid} 的 input_file 存在", bool(exists), f or "(缺失)")
        else:
            check(f"{sid} 有 expect", s.get("expect") is not None)

    print("\n=== 3 长上下文素材长度 ===")
    for s in samples:
        if s["type"] != "longctx":
            continue
        text = (ROOT / "data" / s["input_file"]).read_text(encoding="utf-8")
        check(f"{s['id']} 素材足够长（>400 字）", len(text) > 400, f"{len(text)} 字")

    print("\n=== 4 五版 prompt 渲染校验 ===")
    for version in PROMPTS:
        rendered = [build_prompt(version, s) for s in samples]
        check(f"{version} 全部可渲染", len(rendered) == len(samples))
        check(f"{version} 无未替换占位符", all("{input}" not in r for r in rendered))
        # 关键：替换值里的 JSON 花括号不能被 format 二次解析
        for s, r in zip(samples, rendered):
            if s["id"] in {"e04", "st03"}:
                check(f"{version} 保留 {s['id']} 的花括号原文",
                      load_context(s) in r)

    print("\n=== 5 各版本假设（写报告用）===")
    for version, hyp in HYPOTHESES.items():
        print(f"  {version:<12} {hyp}")

    print(f"\n合计：通过 {ok}，失败 {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())