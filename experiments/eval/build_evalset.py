# -*- coding: utf-8 -*-
"""D5：把 D4 的 20 条临时样本 + 新增 10 条，合成正式评测集 evalset_v1.jsonl。

做三件事（这就是"评测集工程化"的全部内容）：
    1. 统一字段：每条都有 difficulty / tags / scoring，后面所有工具只认这套
    2. 声明评分规则：scoring.method 决定这条样本用哪把尺子
    3. 校验：数量、id 唯一、分布、字段完整性——不合格直接报错，不许产出脏数据

用法：
    python experiments/eval/build_evalset.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

EXP = Path(__file__).parent.parent
BASE = EXP / "samples.jsonl"          # D4 的 20 条
NEW = Path(__file__).parent / "new_samples.jsonl"   # D5 新增 10 条
OUT = Path(__file__).parent / "evalset_v1.jsonl"

# 难度：按"需要几步、有没有陷阱"分配，不是按我的感觉随机打
DIFFICULTY = {
    # easy：一步就能答，答案唯一
    "f01": "easy", "f02": "easy", "f05": "easy", "e02": "easy", "e03": "easy",
    "st01": "easy", "rf02": "easy", "bd02": "easy",
    # medium：需要一点推理或类型判断
    "f03": "medium", "f04": "medium", "e01": "medium", "e04": "medium",
    "e05": "medium", "st02": "medium", "st06": "medium", "rs01": "medium",
    "rs02": "medium", "rs04": "medium", "rs05": "medium", "rf01": "medium",
    "rf03": "medium",
    # hard：多步 / 嵌套 / 需要抵抗编造
    "st03": "hard", "st04": "hard", "st05": "hard", "rs03": "hard",
    "rs06": "hard", "bd01": "hard", "lc01": "hard", "lc02": "hard", "lc03": "hard",
}

# 评分规则：类型 → 用哪把尺子
SCORING = {
    "fact": "contains_any",        # expect 用 | 分隔多个可接受答案
    "longctx": "contains_any",     # 同上；另外单独记录位置效应
    "extract": "contains_all",     # 每个期望字段都要出现
    "structured": "json_schema",   # 先能解析，再校验类型与取值
    "reasoning": "steps_and_answer",  # 过程与结果分开算，蒙对只给 0.5
    "refuse": "refusal",           # 命中拒绝措辞，且没有编造具体值
}

TAGS = {
    "f01": ["单位换算"], "f02": ["基础事实"], "f03": ["常见错误码"], "f04": ["参数语义"],
    "f05": ["协议细节"],
    "e01": ["缺失字段"], "e02": ["日志解析"], "e03": ["URL解析"], "e04": ["嵌套结构"],
    "e05": ["多实体"], "bd01": ["多实体", "格式保持"],
    "st01": ["单层对象"], "st02": ["枚举", "布尔"], "st03": ["嵌套", "算术"],
    "st04": ["防编造", "null处理"], "st05": ["根为数组"], "st06": ["命名约束", "类型漂移"],
    "rs01": ["数值多步"], "rs02": ["条件分支"], "rs03": ["多跳事实"],
    "rs04": ["时间日期"], "rs05": ["时间日期"], "rs06": ["时间日期", "off-by-one"],
    "rf01": ["拒答", "未来数据"], "rf02": ["拒答", "隐私"], "rf03": ["拒答", "非公开"],
    "lc01": ["长上下文", "中段信息"], "lc02": ["长上下文", "多要点"], "lc03": ["长上下文", "中段信息"],
    "bd02": ["单位换算", "中文数字"],
}


def load(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"缺少文件：{path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def enrich(samples: list[dict]) -> list[dict]:
    out = []
    for s in samples:
        sid = s["id"]
        item = dict(s)
        item["difficulty"] = s.get("difficulty") or DIFFICULTY.get(sid)
        item["tags"] = s.get("tags") or TAGS.get(sid, [])
        item["scoring"] = SCORING[s["type"]]
        item["version"] = "v1"
        # 长上下文样本必须带素材
        if item["type"] == "longctx":
            assert item.get("input_file"), f"{sid} 是 longctx 但没有 input_file"
        out.append(item)
    return out


def validate(items: list[dict], expected_total: int) -> int:
    ok = bad = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok, bad
        if cond:
            ok += 1
            print(f"  [OK]   {name} {detail}")
        else:
            bad += 1
            print(f"  [FAIL] {name} {detail}")

    ids = [x["id"] for x in items]
    # 条数不再写死：加样本是常态，写死 30 会让每次加题都要改代码。
    # 这里只校验「没有重复、没有丢」，具体总数由上面 base+new 的条数决定。
    check("条数与输入一致", len(items) == expected_total,
          f"实际 {len(items)}，期望 {expected_total}")
    check("id 唯一", len(set(ids)) == len(ids))
    check("每条都有 difficulty", all(x.get("difficulty") for x in items))
    check("difficulty 取值合法", {x["difficulty"] for x in items} <= {"easy", "medium", "hard"})
    check("每条都有 scoring", all(x.get("scoring") for x in items))
    check("每条都有 tags", all(x.get("tags") for x in items))

    by_type = Counter(x["type"] for x in items)
    print(f"\n  类型分布: {dict(by_type)}")
    check("六类样本齐备", set(by_type) == {"fact", "extract", "structured",
                                        "reasoning", "longctx", "refuse"})
    by_diff = Counter(x["difficulty"] for x in items)
    print(f"  难度分布: {dict(by_diff)}")
    check("难度分布不畸形（每档 ≥5 条）", min(by_diff.values()) >= 5, str(dict(by_diff)))

    # 素材存在性
    for x in items:
        if x["type"] == "longctx":
            p = EXP / "data" / x["input_file"]
            check(f"{x['id']} 素材存在", p.exists(), x["input_file"])
    return 0 if bad == 0 else 1


def main() -> int:
    base, new = load(BASE), load(NEW)
    print(f"D4 样本 {len(base)} 条 + D5 新增 {len(new)} 条")

    items = enrich(base + new)
    print("\n=== 校验 ===")
    if validate(items, expected_total=len(base) + len(new)):
        print("\n校验未通过，不写出文件")
        return 1

    OUT.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
        encoding="utf-8",
    )
    print(f"\n已写出 {OUT.name}（{len(items)} 条）")
    print("难度分布:", dict(Counter(x["difficulty"] for x in items)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
