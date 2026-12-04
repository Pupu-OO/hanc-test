# -*- coding: utf-8 -*-
"""D10：把评测集从 30 条扩到 60 条（+30），并切分 dev / regression。

三件事，每件都有"不做会怎样"的理由
    ① 按 mode 比例补 —— 题型比例变了，指标均值就不可比。
       现有 normal 12 / vocab_trap 6 / multi_hop 5 / long_doc 7 = 30，
       扩到 60 时各自翻倍：24 / 12 / 10 / 14。
    ② 去重 —— 两道题问同一件事，等于给那道题加权，均值会偏。
       除了字面去重，还输出"最相近的已有题"，供人判断语义重复。
    ③ 固定 seed 切分 —— 每次跑切分结果必须一样，否则门禁基线会漂。
       切分结果落成 `split_v1.json` 进 git。

一条硬校验：**新题里出现的每个数字，必须能在语料里找到**
    这是防"出题人凭空编事实"的自动闸门。
    评测集的 ground_truth 只要有一条是编的，整批指标的语义就崩了
    （judge 会被迫给"答对了但和参考不一致"的答案扣分）。

用法
    python expand_eval_set.py                  # 只检查 + 预览，不写文件
    python expand_eval_set.py --write          # 写入 eval_set_extra.py + split_v1.json
    python expand_eval_set.py --write --patch   # 再把 eval_set.py 接上新模块（自动改 3 行）
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rag"))

MODE_TARGET = {"normal": 24, "vocab_trap": 12, "multi_hop": 10, "long_doc": 14}
SPLIT_SEED = 20261201

# ---------------------------------------------------------------- 切分配置
# 强污染：这些题的分歧被**逐条看过**、并直接驱动了 SCORE_PROMPT 的规则改动。
# 它们不能再进 regression —— 否则门禁测的是"照着它调出来的规则"。
# 注意区分"强污染"与"跑过 judge"：跑过不算污染，针对性改规则才算。
DIRTY: dict[str, str] = {
    "q18": "驱动了「关键要点四档映射」",
    "q21": "驱动了「关键/次要要点分离」（与 q32 同轮）",
    "q32": "驱动了「关键/次要要点分离」",
    "q37": "驱动了「编造优先于冗余」规则",
    "q50": "驱动了「关键/次要要点分离」（与 q32 同轮）",
}

# 各层目标条数（不含 DIRTY；DIRTY 会全部塞进 dev）
SPLIT_TARGET = {"dev": 15, "val": 20, "regression": 20}
SPLIT_LAYERS = ("dev", "val", "regression")

# --------------------------------------------------------------------- 新增 30 条
# 每一条都对照 corpus.py 的原文写过，不引入任何语料外的事实。
NEW_ITEMS: list[tuple[str, str, str, str]] = [
    # ---------------- 普通事实题（+12，24 条）----------------
    ("q31", "normal", "人工之间的一致性用什么指标衡量？", "Cohen's kappa"),
    ("q32", "normal", "标注分布高度偏斜、kappa 退化时改用哪个指标？",
     "Gwet's AC1，它对患病率偏斜不敏感"),
    ("q33", "normal", "RAG 系统分为哪三层，各负责什么？",
     "接入层负责鉴权与限流，检索层负责向量召回，生成层负责调用模型"),
    ("q34", "normal", "本项目数据量小，向量库选哪种方案？", "嵌入式库，适合单机服务"),
    ("q35", "normal", "主流模型的上下文窗口大约在什么范围？", "32K 到 200K token"),
    ("q36", "normal", "内容超过上下文窗口会怎样？", "被静默截断，不会报错"),
    ("q37", "normal", "输入和输出分别按什么价格计价？",
     "输入每百万 token 1 元，输出每百万 token 3 元"),
    ("q38", "normal", "检索增强会把输入规模放大多少倍？", "3 到 5 倍"),
    ("q39", "normal", "提示词按哪四段组织？", "角色、任务、约束、示例"),
    ("q40", "normal", "提示词缺了哪一段会导致输出格式漂移？", "约束段"),
    ("q41", "normal", "压测从几并发开始，每隔几分钟翻倍？", "从 8 并发开始，每 5 分钟翻倍"),
    ("q42", "normal", "每轮压测前预热多久，压测后等待多久？", "预热 3 分钟，压测后等待 2 分钟"),

    # ---------------- 词汇陷阱（+6，12 条）----------------
    # 陷阱类型：和已有题共享关键词，但问的是另一个量
    ("q43", "vocab_trap", "限流计数按什么方式实现，窗口多长？", "滑动窗口，窗口长度 60 秒"),
    ("q44", "vocab_trap", "流式响应的空闲超时是多少？", "90 秒"),
    ("q45", "vocab_trap", "召回片段去重用的相似度阈值是多少？", "0.95"),
    ("q46", "vocab_trap", "熔断器半开时放行几个探测请求？", "3 个"),
    ("q47", "vocab_trap", "人工一致性指标要多少才允许设门禁？", "0.61 以上"),
    ("q48", "vocab_trap", "实例恢复后要连续几次心跳才重新加入？", "连续 2 次"),

    # ---------------- 多跳（+5，10 条）----------------
    ("q49", "multi_hop", "张伟负责的模块属于 RAG 的哪一层？",
     "检索层（检索模块含向量化、索引、召回，检索层负责向量召回）"),
    ("q50", "multi_hop", "门禁要求的一致性指标，如果标注分布偏斜该怎么处理？",
     "改用 Gwet's AC1（kappa 在分布偏斜时会退化）"),
    ("q51", "multi_hop", "关闭前缀缓存会让哪个延迟指标变差，幅度多少？",
     "P95 会上浮约 30%"),
    ("q52", "multi_hop", "把检索片段从 8 条压到 5 条，输入成本和答案质量各有什么变化？",
     "输入成本下降约 18%，答案质量没有可观测的下降"),
    ("q53", "multi_hop", "P99 为 3.4 秒是在什么条件下测得的？",
     "标准配置、8 并发、输入长度 1K token"),

    # ---------------- 长文档（+7，14 条）----------------
    ("q54", "long_doc", "平台拆分后服务数量从几个变成几个？", "从 3 个增加到 11 个"),
    ("q55", "long_doc", "并发提升到 32 时，吞吐和 P95 分别是多少？",
     "吞吐增长到 118 请求每秒，P95 上升到 4.6 秒"),
    ("q56", "long_doc", "压测采样只取哪个区间的数据？", "只取稳态区间，剔除预热和排空阶段"),
    ("q57", "long_doc", "压测期间输入侧和输出侧的成本各占多少？", "输入侧约七成，输出侧约三成"),
    ("q58", "long_doc", "端到端延迟为什么变得更难归因？", "服务拆分后链路变长"),
    ("q59", "long_doc", "慢查询的判定阈值是多少，存在什么问题？",
     "固定 2 秒，没有按接口区分，导致部分长耗时接口被误判"),
    ("q60", "long_doc", "压测的绝对数值为什么不宜直接作为线上容量依据？",
     "压测机与业务机共用同一台物理机，存在资源争抢"),
]

NEW_PARAPHRASES: dict[str, list[str]] = {
    "q31": ["用 Cohen's kappa 算人工一致性"],
    "q32": ["换成 Gwet's AC1，它不怕患病率偏斜"],
    "q33": ["接入层鉴权限流、检索层向量召回、生成层调模型"],
    "q34": ["用嵌入式（单机）方案就够"],
    "q35": ["大致 32K 到 200K token"],
    "q36": ["超出部分被悄悄截断，不报错"],
    "q37": ["输入 1 元、输出 3 元，都按每百万 token"],
    "q38": ["输入会涨到 3–5 倍"],
    "q39": ["角色、任务、约束、示例四段"],
    "q40": ["少了约束段，格式就会漂"],
    "q41": ["8 并发起步，每 5 分钟翻一倍"],
    "q42": ["先预热 3 分钟，跑完等 2 分钟"],
    "q43": ["按滑动窗口计数，窗口 60 秒"],
    "q44": ["流式的空闲超时是 90 秒"],
    "q45": ["去重相似度阈值取 0.95"],
    "q46": ["半开时放 3 个探测请求"],
    "q47": ["一致性要到 0.61 以上"],
    "q48": ["要连上 2 次心跳才算恢复"],
    "q49": ["检索层——张伟管的就是向量召回那一层"],
    "q50": ["偏斜时 kappa 会退化，因此改用 AC1"],
    "q51": ["关掉前缀缓存后 95 分位涨约 30%"],
    "q52": ["片段 8 条减到 5 条，输入省 18%，质量没掉"],
    "q53": ["在标准配置、8 并发、1K token 输入下测的"],
    "q54": ["服务从 3 个变成 11 个"],
    "q55": ["32 并发时 118 请求每秒，但 P95 升到 4.6 秒"],
    "q56": ["只统计稳态，预热和排空都剔掉"],
    "q57": ["输入约七成、输出约三成"],
    "q58": ["拆分让调用链变长，所以更难归因"],
    "q59": ["阈值固定 2 秒且没区分接口，长耗时接口会被误判"],
    "q60": ["压测机和业务机同机，有资源争抢"],
}


# --------------------------------------------------------------------- 校验
def norm(text: str) -> str:
    """归一化：全角转半角、转小写、去掉空白与标点。用于去重比较。"""
    t = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[\s\W_]+", "", t)


def numbers_in(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text or "")


def token_set(text: str) -> set[str]:
    """粗粒度切词：连续中文按 2-gram，数字和英文按整词。用于找最相近的题。"""
    t = unicodedata.normalize("NFKC", text or "")
    cn = re.findall(r"[\u4e00-\u9fff]+", t)
    grams = set()
    for seg in cn:
        if len(seg) == 1:
            grams.add(seg)
        for i in range(len(seg) - 1):
            grams.add(seg[i:i + 2])
    grams |= set(re.findall(r"[A-Za-z@']+|\d+(?:\.\d+)?", t))
    return grams


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def check_grounding(items: list[tuple], corpus_text: str) -> list[str]:
    """硬校验：ground_truth 里出现的每个数字，必须能在语料里找到。

    为什么只查数字：数字是"编造"最常见的载体，也是判分里最关键的部分
    （P95 1.9 vs 3.4 差一位，答案就完全错了）。
    文字表述可以改写，数字不能凭空出现。
    """
    errs: list[str] = []
    for iid, mode, q, gt in items:
        for n in numbers_in(gt):
            if n not in corpus_text:
                errs.append(f"{iid}: ground_truth 里的数字 {n} 在语料中找不到")
        for n in numbers_in(q):
            if n not in corpus_text:
                errs.append(f"{iid}: 问题里的数字 {n} 在语料中找不到")
    return errs


def check_structure(items: list[tuple], paras: dict, base_ids: set[str]) -> list[str]:
    errs: list[str] = []
    ids = [x[0] for x in items]
    if len(ids) != len(set(ids)):
        errs.append(f"新题 id 重复：{[i for i in ids if ids.count(i) > 1]}")
    overlap = set(ids) & base_ids
    if overlap:
        errs.append(f"新题 id 与原 30 条冲突：{sorted(overlap)}")
    for iid, mode, q, gt in items:
        if mode not in MODE_TARGET:
            errs.append(f"{iid}: mode 非法 {mode}")
        if not q.strip() or not gt.strip():
            errs.append(f"{iid}: 问题或参考答案为空")
        if not paras.get(iid):
            errs.append(f"{iid}: 缺等价表述")
    missing = [i for i in ids if i not in paras]
    if missing:
        errs.append(f"缺等价表述：{missing}")
    return errs


def check_duplicates(items: list[tuple], base_items: list[tuple]
                     ) -> list[tuple[str, str, float]]:
    """返回 (新题, 最相近的已有题, 相似度)，**全部返回、不筛选**。

    为什么不在函数里按阈值筛：
        调用方需要两种视图——
            · 过阈值的（要提醒人）
            · 全量的最大值（要报告最高相似度是多少）
        函数内部筛掉就拿不到后者了。所以阈值判断留在调用方。

    为什么不自动删：
        两个问法相似但考察点不同是合理的（如 q13/q14 都在问召回@k，
        但一个问怎么算、一个问用什么指标）。
        机器只负责把最像的那一条挑出来，让人一眼看完。
    """
    if not base_items:
        return []
    existing = [(i, q, token_set(q)) for i, _m, q, _g in base_items]
    out: list[tuple[str, str, float]] = []
    for iid, _m, q, _g in items:
        ts = token_set(q)
        # 一次遍历同时拿到「最优项」和「它的分数」，不重复计算 jaccard
        best_e, best_j = existing[0], -1.0
        for e in existing:
            j = jaccard(ts, e[2])
            if j > best_j:
                best_j, best_e = j, e
        out.append((iid, best_e[0], round(best_j, 3)))
    return sorted(out, key=lambda x: -x[2])


# --------------------------------------------------------------------- 切分
def build_split(by_mode: dict[str, str], seed: int = SPLIT_SEED) -> dict:
    """把 60 条切成 dev / val / regression，并且排除强污染样本。

    为什么要排除：
        regression 是门禁的判据来源。如果拿"照着调规则调出来的题"去验门禁，
        永远会通过 —— 那是自证，不是验证。
        实测踩过：本文件原来不排除，一跑 --write 就把 q18/q21/q32/q37/q50
        放回了 regression，门禁直接失效且不报错。

    为什么 DIRTY 全部塞进 dev：
        dev 本来就是拿来改 prompt 的，脏样本放这里最合适。

    为什么按「分层 + 均衡」切：
        · 分层（按 mode 分组）：不同题型指标差别大（long_doc 的 precision 0.655，
          multi_hop 1.000），整体随机切会让各层题型比例失衡，指标不可比。
        · 均衡（余数给当前最少的层）：直接按比例取整会有余数，
          用贪心补齐能拿到 15/20/20，各层规模可控。

    返回值里带 meta，既是文档也是"已被本函数接管"的标记。
    """
    import random
    rng = random.Random(seed)

    clean = {i: m for i, m in by_mode.items() if i not in DIRTY}
    buckets: dict[str, list[str]] = {k: [] for k in SPLIT_LAYERS}
    total_clean = len(clean)
    total_target = sum(SPLIT_TARGET.values())

    for mode in sorted(set(clean.values())):
        ids = sorted(i for i, m in clean.items() if m == mode)
        rng.shuffle(ids)
        # 按各层目标规模的比例分配，余数给 regression（门禁最需要样本）
        alloc: dict[str, int] = {}
        left = len(ids)
        for k in SPLIT_LAYERS:
            share = round(len(ids) * SPLIT_TARGET[k] / total_target)
            alloc[k] = min(share, left)
            left -= alloc[k]
        if left:
            alloc["regression"] += left
        pos = 0
        for k in SPLIT_LAYERS:
            buckets[k].extend(ids[pos:pos + alloc[k]])
            pos += alloc[k]

    # 强污染样本全部进 dev
    buckets["dev"].extend(DIRTY.keys())
    for k in SPLIT_LAYERS:
        buckets[k].sort()

    out: dict = {"seed": seed, **{k: buckets[k] for k in SPLIT_LAYERS},
                 "meta": {
                     "excluded_dirty": sorted(DIRTY),
                     "dirty_reason": DIRTY,
                     "n_clean": total_clean,
                     "note": "regression 只用于：算阈值一次 + 门禁判定；"
                             "不改规则、不看分歧、不造 fault、不参与算 ρ",
                 }}
    return out


def mode_counts(ids: list[str], by_id: dict[str, str]) -> dict[str, int]:
    from collections import Counter
    return dict(sorted(Counter(by_id[i] for i in ids).items()))


# --------------------------------------------------------------------- 写文件

def write_extra(path: Path, items: list[tuple], paras: dict[str, list[str]]) -> None:
    body = [EXTRA_HEADER]
    body.append("NEW_ITEMS: list[tuple[str, str, str, str]] = [")
    last_mode = None
    for iid, mode, q, gt in items:
        if mode != last_mode:
            body.append(f"    # ---------------- {mode} ----------------")
            last_mode = mode
        body.append(f"    ({iid!r}, {mode!r},\n     {q!r},\n     {gt!r}),")
    body.append("]")
    body.append("")
    body.append("NEW_PARAPHRASES: dict[str, list[str]] = {")
    for iid, _m, _q, _g in items:
        body.append(f"    {iid!r}: {paras[iid]!r},")
    body.append("}")
    body.append("")
    path.write_text("\n".join(body), encoding="utf-8")


def patch_eval_set(path: Path) -> bool:
    """在 eval_set.py 里接上扩集（幂等：已经接过就跳过）。"""
    src = path.read_text(encoding="utf-8")
    if "eval_set_extra" in src:
        print("  eval_set.py 已接过扩集，跳过")
        return True
    anchor = "def references(item: dict) -> list[str]:"
    if anchor not in src:
        print("  找不到插入位置（references 函数），请手动加三行", file=sys.stderr)
        return False
    insert = (
        "\n# ---------------- D10 扩集：30 → 60 条 ----------------\n"
        "from eval_set_extra import NEW_ITEMS, NEW_PARAPHRASES  # noqa: E402\n"
        "ITEMS = ITEMS + NEW_ITEMS\n"
        "PARAPHRASES.update(NEW_PARAPHRASES)\n\n\n"
    )
    path.write_text(src.replace(anchor, insert + anchor), encoding="utf-8")
    print("  已在 eval_set.py 插入三行（导入扩集）")
    return True


# --------------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="评测集 30 → 60 扩集与切分")
    ap.add_argument("--write", action="store_true", help="写 eval_set_extra.py 与 split_v1.json")
    ap.add_argument("--patch", action="store_true", help="同时把 eval_set.py 接上扩集")
    ap.add_argument("--dup-threshold", type=float, default=0.6,
                    help="相似度超过它的会被列出来提醒（不自动删）")
    args = ap.parse_args(argv)

    # ---- 读现有 30 条与语料
    try:
        import eval_set
        base_items = list(eval_set.ITEMS)
        base_ids = {i for i, _m, _q, _g in base_items}
    except Exception as e:
        print(f"读 eval_set 失败：{e}", file=sys.stderr)
        return 2
    try:
        import corpus
        corpus_text = "".join(d["text"] for d in corpus.DOCS)
    except Exception as e:
        print(f"读 corpus 失败：{e}", file=sys.stderr)
        return 2

    print(f"现有 {len(base_items)} 条；语料 {len(corpus_text)} 字")
    print()

    # ---- 幂等：已经扩过集就不再重复加，只重算切分
    new_ids = {i for i, _m, _q, _g in NEW_ITEMS}
    already = new_ids <= base_ids
    if already:
        print(f"检测到已扩集（现有 {len(base_items)} 条含全部 {len(new_ids)} 条新题）")
        print("  → 跳过扩集校验，只重算切分。要改题请先删掉 eval_set_extra.py 的导入。")
        print()
        all_items = list(base_items)
        by_id = {i: m for i, m, _q, _g in all_items}
        split = build_split(by_id)
        print("=== dev / val / regression 三层切分（已排除强污染样本）===")
        print(f"  seed={split['seed']}")
        for layer in ("dev", "val", "regression"):
            print(f"  {layer:<11} {len(split[layer]):>3} 条   {mode_counts(split[layer], by_id)}")
        print()
        if args.write:
            (HERE / "split_v1.json").write_text(
                json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"已重写 {HERE / 'split_v1.json'}")
        return 0

    # ---- 校验
    errs = check_structure(NEW_ITEMS, NEW_PARAPHRASES, base_ids)
    errs += check_grounding(NEW_ITEMS, corpus_text)
    # 字面完全重复
    seen = {norm(q): i for i, _m, q, _g in base_items}
    literal_dup = [(i, seen[norm(q)]) for i, _m, q, _g in NEW_ITEMS if norm(q) in seen]
    # 新题内部重复
    inner = {}
    for i, _m, q, _g in NEW_ITEMS:
        k = norm(q)
        if k in inner:
            literal_dup.append((i, inner[k]))
        inner[k] = i

    print("=== 结构 + 语料校验 ===")
    if errs:
        for e in errs:
            print("  ❌ " + e)
        return 1
    print("  ✅ 全部通过（id 唯一 / mode 合法 / 等价表述齐全 / 数字都能在语料里找到）")
    print()

    print("=== 字面去重 ===")
    print("  ✅ 无完全重复的题面" if not literal_dup
          else "  ❌ 重复：" + ", ".join(f"{a}≈{b}" for a, b in literal_dup))
    if literal_dup:
        return 1
    print()

    print(f"=== 语义相近提醒（相似度 ≥ {args.dup_threshold} 的列出）===")
    dups = check_duplicates(NEW_ITEMS, base_items)
    flagged = [d for d in dups if d[2] >= args.dup_threshold]
    if not flagged:
        print("  ✅ 没有过于相近的题")
    else:
        for iid, oid, j in flagged:
            print(f"  ⚠ {iid} 最像 {oid}（jaccard {j}）—— 人工确认考察点是否不同")
    print(f"  （最高相似度 {dups[0][2]}：{dups[0][0]} vs {dups[0][1]}）")
    print()

    # ---- 比例核对
    all_items = base_items + NEW_ITEMS
    by_id = {i: m for i, m, _q, _g in all_items}
    from collections import Counter
    got = Counter(by_id.values())
    print("=== mode 比例 ===")
    print(f"  {'mode':<12}{'现 30':>7}{'新 30':>7}{'合计':>7}{'目标':>7}")
    ok_ratio = True
    for mode, target in MODE_TARGET.items():
        before = sum(1 for _i, m, _q, _g in base_items if m == mode)
        new = sum(1 for _i, m, _q, _g in NEW_ITEMS if m == mode)
        mark = "✅" if got[mode] == target else "❌"
        if got[mode] != target:
            ok_ratio = False
        print(f"  {mode:<12}{before:>7}{new:>7}{got[mode]:>7}{target:>7} {mark}")
    print(f"  合计 {len(all_items)} 条")
    print()

    # ---- 切分
    split = build_split(by_id)
    print("=== dev / val / regression 三层切分（已排除强污染样本）===")
    print(f"  seed={split['seed']}")
    for layer in ("dev", "val", "regression"):
        print(f"  {layer:<11} {len(split[layer]):>3} 条   {mode_counts(split[layer], by_id)}")
    print()

    if not (ok_ratio and not errs):
        print("比例或校验未通过，不写文件", file=sys.stderr)
        return 1

    if not args.write:
        print("（未写文件。加 --write 生成 eval_set_extra.py 与 split_v1.json）")
        return 0

    write_extra(HERE / "eval_set_extra.py", NEW_ITEMS, NEW_PARAPHRASES)
    (HERE / "split_v1.json").write_text(
        json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写 {HERE / 'eval_set_extra.py'}")
    print(f"已写 {HERE / 'split_v1.json'}")

    if args.patch:
        patch_eval_set(HERE / "eval_set.py")
        print("\n验证：python eval_set.py 应显示 60 条")
    else:
        print("\n还要在 eval_set.py 的 `references` 函数前加三行：")
        print("  from eval_set_extra import NEW_ITEMS, NEW_PARAPHRASES")
        print("  ITEMS = ITEMS + NEW_ITEMS")
        print("  PARAPHRASES.update(NEW_PARAPHRASES)")
        print("（或加 --patch 让脚本自动加）")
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

    check("归一化去空白标点", norm("网关 对单个 IP！") == norm("网关对单个IP"))
    check("归一化后仍区分内容", norm("每分钟 200 次") != norm("每分钟 100 次"))
    check("数字提取", numbers_in("P95 1.9 秒，P99 为 3.4 秒") == ["95", "1.9", "99", "3.4"])
    check("无数字返回空", numbers_in("没有数字") == [])

    # 切分可复现
    ids = [f"q{i:02d}" for i in range(1, 61)]
    # 构造 4 种 mode，各 15 条，便于验证分层
    modes = {i: ["normal", "vocab_trap", "multi_hop", "long_doc"][k % 4]
             for k, i in enumerate(ids)}
    # 切分：三层 + 排除强污染
    modes = {i: ["normal", "vocab_trap", "multi_hop", "long_doc"][k % 4]
             for k, i in enumerate(ids)}
    s1 = build_split(modes)
    s2 = build_split(modes)
    check("同 seed 切分一致", s1 == s2)
    allp = s1["dev"] + s1["val"] + s1["regression"]
    check("三层不重不漏", sorted(allp) == sorted(ids))
    check("三层总和 60", len(allp) == 60)
    check("dev 含全部强污染样本", set(DIRTY) <= set(s1["dev"]))
    check("regression 无强污染样本", not (set(s1["regression"]) & set(DIRTY)))
    check("val 无强污染样本", not (set(s1["val"]) & set(DIRTY)))
    check("meta 记录了排除清单", s1["meta"]["excluded_dirty"] == sorted(DIRTY))
    from collections import Counter
    dc = Counter(modes[i] for i in s1["dev"])
    vc = Counter(modes[i] for i in s1["val"])
    rc = Counter(modes[i] for i in s1["regression"])
    check("三层题型集合相同", set(dc) == set(vc) == set(rc))
    check("不同 seed 切分不同", build_split(modes, seed=1) != s1)

    # 语料校验能抓到编造的数字
    fake = [("qz1", "normal", "延迟是多少？", "P99 为 9.9 秒")]
    errs = check_grounding(fake, "P99 为 3.4 秒")
    check("编造的数字被抓到", len(errs) == 1 and "9.9" in errs[0])

    # 结构校验
    base_ids = {"q01"}
    bad = [("q01", "normal", "x", "y")]
    check("id 冲突被抓到", any("冲突" in e for e in check_structure(bad, {}, base_ids)))
    check("缺等价表述被抓到",
          any("等价表述" in e for e in check_structure([("q99", "normal", "x", "y")], {}, set())))

    # 相似度
    a = token_set("召回服务超时设置多少")
    b = token_set("召回服务部署了几个副本")
    check("相近问题 jaccard > 0", jaccard(a, b) > 0)
    # check_duplicates 现在不接受 threshold（过滤在调用方）
    import inspect
    sig = inspect.signature(check_duplicates)
    check("check_duplicates 已无 threshold 参数", "threshold" not in sig.parameters)
    # 空 base 不崩
    check("空 base_items 返回空", check_duplicates([("qx", "normal", "问", "答")], []) == [])
    # 返回全量且按相似度降序
    base3 = [("q01", "normal", "召回服务超时设置多少", "x"),
             ("q02", "normal", "完全无关的问题在这里", "y")]
    new3 = [("q91", "normal", "召回服务超时设置多少", "z")]
    r = check_duplicates(new3, base3)
    check("返回条数 = 新题条数", len(r) == 1)
    check("最相近的是 q01", r[0][1] == "q01")
    check("完全相同题面相似度为 1", abs(r[0][2] - 1.0) < 1e-9)
    check("无关问题 jaccard 低", jaccard(token_set("压测采样区间"), token_set("提示词四段")) < 0.2)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
