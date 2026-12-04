"""5 版 prompt — 每版只加一个结构要素，才能归因。

设计原则：
    所有版本共用同一段 input，只改包装。
    不要一版同时加角色又加示例 —— 那样比出差异也解释不了原因。
"""

from __future__ import annotations

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# 版本 → 模板。模板里唯一占位符是 {input}。
PROMPTS: dict[str, str] = {
    # P1 基线：什么都不加
    "P1_base": "{input}",

    # P2 只加「角色设定」
    "P2_role": "你是一位严谨的技术分析专家，回答力求准确、简洁，不臆测。\n\n{input}",

    # P3 只加「输出格式约束」
    "P3_format": (
        "{input}\n\n"
        "输出要求：只输出答案本身；不要任何开场白、解释或总结；"
        "不要使用 markdown 代码块;"
        "如果某个字段在材料中没有对应的信息，禁止猜测或编造。"
    ),

    # P4 只加「few-shot 示例」
    "P4_fewshot": (
        "示例：\n"
        "问题：2 的 10 次方是多少？\n"
        "回答：回答：2^10 = 1024，所以答案是 1024。\n\n"
        "问题：{input}\n"
        "回答："
    ),

    # P5 只加「思维链」
    "P5_cot": (
        "{input}\n\n"
        "请分三个部分输出，缺一不可：\n"
        "第一步：<你的推理过程>\n"
        "第二步:<你的推理过程>\n"
        "答案：<最终结论>"
    ),
}

# 每版对应「想验证什么」，写进报告用
HYPOTHESES: dict[str, str] = {
    "P1_base": "基线，用来算增益",
    "P2_role": "角色设定到底有没有用？（预期：语气变化，准确率基本不变）",
    "P3_format": "结构性约束 > 角色设定？（预期：格式合规率显著上升）",
    "P4_fewshot": "示例比指令更有效？（预期：抽取类任务准确率上升）",
    "P5_cot": "用成本换准确率？（预期：多步推理提升，token 明显变多）",
}


def load_context(sample: dict) -> str:
    """长上下文样本：把 input_file 的内容拼进来。其余类型直接返回 input。"""
    filename = sample.get("input_file")
    if not filename:
        return sample["input"]
    text = (DATA_DIR / filename).read_text(encoding="utf-8")
    return f"以下是背景材料：\n\n{text}\n\n问题：{sample['input']}"


def build_prompt(version: str, sample: dict) -> str:
    """按版本渲染 prompt。
    注意：sample 里可能含 JSON 花括号（如 st03 的结构说明），
    但 str.format 只处理模板本身，不会二次解析替换值，所以是安全的。
    """
    if version not in PROMPTS:
        raise KeyError(f"未知版本 {version!r}，可用：{', '.join(PROMPTS)}")
    return PROMPTS[version].format(input=load_context(sample))


if __name__ == "__main__":
    import json

    samples = [
        json.loads(line)
        for line in (Path(__file__).parent / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    demo = samples[0]
    for version in PROMPTS:
        print(f"===== {version} =====")
        print(build_prompt(version, demo))
        print()