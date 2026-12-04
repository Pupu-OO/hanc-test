# -*- coding: utf-8 -*-
"""D7 的评测报告 v1 + 失败分类表。

为什么报告要单独一个文件：
    「四指标均值」本身不是结论。0.72 分无法指导下一步动作。
    报告要回答的是：**哪一类问题在掉分、掉在哪一环、下一步改什么。**

失败分类的判据（按优先级，避免一个样本被归到多个类）：
    context_recall 低        → 检索没召回该有的信息   （D6 的 F1 / F4）
    context_precision 低     → 召回了但排序差/噪声多   （D6 的 F2）
    faithfulness 低          → 上下文里有，答案却不忠实（D6 的 F5）
    answer_relevancy 低      → 答非所问
    全高                     → 正常

用法
    python experiments/ragas/report.py
    python experiments/ragas/report.py --judge ollama
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from run import (CACHE, METRIC_NAMES, _read_jsonl, meta_path,  # noqa: E402
                 scores_path, summarize,RETRIEVAL)

LOW = 0.5          # 低于此值视为该环节有问题
GOOD = 0.8         # 高于此值视为该环节健康


def classify(r: dict) -> tuple[str, str]:
    """把一条样本归到唯一一类失败原因。返回 (类别, 依据)。

    只按**可用的**指标判断：某一个指标 invalid 不该让整条样本失去分析价值。
    缺失的指标写进依据里，提醒读者这条结论的置信度略低。
    """
    for name in METRIC_NAMES:
        if r.get(f"{name}_status") == "no_answer":
            return "空转（检索失败→答案无信息）", f"{name} 被排除（答案只说资料里没有）"

    vals = {n: r.get(n) for n in METRIC_NAMES}
    available = {n: v for n, v in vals.items() if v is not None}
    missing = [n for n, v in vals.items() if v is None]
    if not available:
        return "数据不足", f"全部指标无效：{missing}"

    suffix = f"（缺 {','.join(missing)}）" if missing else ""
    cr = available.get("context_recall")
    cp = available.get("context_precision")
    f = available.get("faithfulness")
    ar = available.get("answer_relevancy")

    if cr is not None and cr < LOW:
        return "F1/F4 检索未召回", f"context_recall={cr:.2f}{suffix}"
    if cp is not None and cp < LOW:
        return "F2 召回过载", f"context_precision={cp:.2f}{suffix}"
    if f is not None and f < LOW:
        return "F5 忠实性失效", f"faithfulness={f:.2f}{suffix}"
    if ar is not None and ar < LOW:
        return "答非所问", f"answer_relevancy={ar:.2f}{suffix}"
    lowest = min(available.values())
    if lowest < GOOD:
        return "轻度扣分", f"可用指标最低 {lowest:.2f}{suffix}"
    return "正常", f"可用指标均 ≥0.8{suffix}"


def fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def load_runs() -> list[dict]:
    """扫描所有 meta_*.json，汇成一张可对照的历史表。"""
    runs = []
    for m in sorted(CACHE.glob("meta_*.json")):
        label = m.stem[len("meta_"):]
        rows = _read_jsonl(scores_path(label))
        if not rows:
            continue
        try:
            import json as _json
            meta = _json.loads(m.read_text(encoding="utf-8"))
        except Exception:                       # noqa: BLE001
            meta = {"label": label}
        runs.append({"meta": meta, "summary": summarize(rows)})
    return runs


def status_col(v: dict) -> str:
    return str(v.get("no_answer", 0))


def build_report(scored: list[dict], judge: str, label: str = "",subset: str="all") -> str:
    summary = summarize(scored)
    lines: list[str] = []
    add = lines.append

    add("# D7 评测报告：RAGAS 四指标")
    add("")

    # 配置块：没有这一段，报告三个月后就没法复现，也无法判断它属于哪次迭代
    meta: dict = {}
    if label:
        try:
            import json as _json
            meta = _json.loads(meta_path(label,subset).read_text(encoding="utf-8"))
        except Exception:                       # noqa: BLE001
            meta = {}

    if meta:
        add(f"> **配置**：retrieval={meta.get('retrieval', '?')} · "
            f"chunk_size={meta.get('chunk_size', '?')} · "
            f"top_k={meta.get('top_k', '?')} · "
            f"judge={meta.get('judge_provider', judge)}"
            f"（model: {meta.get('judge_model', '?')}） · "
            f"pipeline={meta.get('pipeline_provider', '?')}")
        add(f"> 标签 {label} · 生成时间 {meta.get('generated_at', '?')} · "
            f"样本 {summary['n']} 条")
    else:
        add(f"> 样本 {summary['n']} 条；judge = {judge}（**无 meta 记录，配置未知**）")
    add("> 指标含义见 `experiments/ragas/metrics.py` 顶部说明。")
    add("")

    # 历史对照：一眼看出每次改动动了哪几个指标
    runs = load_runs()
    if len(runs) >= 2:
        add("## 零、历史对照（所有已记录的运行）")
        add("")
        add("| 标签 | 检索 | chunk | top_k | judge 模型 | 样本 "
            "| faith | relev | prec | recall | 无效 | 空转 |")
        add("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in runs:
            m, s = r["meta"], r["summary"]
            o = s["overall"]

            def cell(name: str) -> str:
                v = o.get(name, {})
                mm = v.get("mean")
                return "—" if mm is None else f"{mm:.3f}"

            inv = sum(v.get("invalid", 0) for v in o.values())
            na = sum(v.get("no_answer", 0) for v in o.values())
            add(f"| {m.get('label', '?')} | {m.get('retrieval', '?')} | "
                f"{m.get('chunk_size', '?')} | {m.get('top_k', '?')} | "
                f"{m.get('judge_model', '?')} | {s['n']} | "
                f"{cell('faithfulness')} | {cell('answer_relevancy')} | "
                f"{cell('context_precision')} | {cell('context_recall')} | "
                f"{inv} | {na} |")
        add("")
        add("> 读法：改 judge 的 max_tokens/模型只会动生成端两列；改检索只会动检索端两列。")
        add("> 如果某次只改了一端、另一端却明显变动，那次运行就不可信。")
        add("")

    # ---------------- 1 总览
    add("## 一、四指标总览")
    add("")
    add("| 指标 | 衡量环节 | 性质 | 均值 | 有效样本 | 无效 | 空转 |")
    add("|---|---|---|---|---|---|---|")
    from metrics import METRIC_ROLE
    env = {"faithfulness": "生成端", "answer_relevancy": "生成端",
           "context_precision": "检索端", "context_recall": "检索端"}
    role_cn = {"core": "**核心**", "reference": "参考*"}
    for name, v in summary["overall"].items():
        add(f"| `{name}` | {env[name]} | {role_cn.get(METRIC_ROLE.get(name, 'core'), '核心')} | "
            f"**{fmt(v['mean'])}** | {v['valid']} | "
            f"{v['invalid']} | {v.get('no_answer', 0)} |")
    add("")
    add("> 带 * 的指标是**参考指标**：它只看 question + answer，不看 contexts，"
        "实测对检索改善不敏感，不参与「最短板」判断。")
    invalid_total = sum(v["invalid"] for v in summary["overall"].values())
    na_total = sum(v.get("no_answer", 0) for v in summary["overall"].values())
    if invalid_total:
        add(f"> ⚠ 共 {invalid_total} 个指标值无效（judge 输出为空/不可解析）。"
            f"它们**未计入均值**——把无效当 0 分会把基础设施问题算成质量问题。")
    if na_total:
        add(f"> ⚠ 共 {na_total} 个指标值来自**空转**样本（答案只说「资料里没有」）。"
            f"也不计入均值：这类答案的每条 claim 都被上下文「支持」（因为上下文确实没提），"
            f"若计入会给 faithfulness 打满分，从而掩盖检索失败。")
    if invalid_total or na_total:
        add("")

    # ---------------- 2 分组
    add("## 二、按题型分组（这张表才是行动依据）")
    add("")
    add("| 题型 | n | faithfulness | answer_relevancy | context_precision | context_recall |")
    add("|---|---|---|---|---|---|")
    for mode, v in summary["by_mode"].items():
        cells = " | ".join(fmt(v[n]) for n in METRIC_NAMES)
        add(f"| `{mode}` | {v['n']} | {cells} |")
    add("")
    add("**读法**：四指标是两对正交指标——")
    add("")
    add("- `context_recall` 低而 `faithfulness` 高：**检索漏了**，但模型没编（老实说不知道）")
    add("- `context_recall` 高而 `faithfulness` 低：**检索对了**，模型却编了 —— 最危险")
    add("- `context_precision` 低而 `recall` 高：召回的都在，但混了大量噪声、排序差")
    add("- `answer_relevancy` 低：答案跑了题，与前三个指标可能都不低（它在自说自话）")
    add("")

    # ---------------- 3 失败分类
    classes = [(r["id"], *classify(r), r) for r in scored]
    counter = Counter(c[1] for c in classes)
    add("## 三、失败分类表")
    add("")
    add("> 这一节的分类**不是预标的**，而是从四指标结果里观测出来的：")
    add("> `mode`（vocab_trap / long_doc / multi_hop）是题目属性，可以事先打标；")
    add("> 而 F2（召回过载）取决于 top-k、F5（忠实性）取决于模型行为，**无法预标**，")
    add("> 只能靠指标事后归因。所以它们出现在这张表，而不在第二节的 mode 里。")
    add("")
    add("| 分类 | 条数 | 归因 |")
    add("|---|---|---|")
    attr = {
        "F1/F4 检索未召回": "检索端：正确片段没进 top-k（D6 的 F1 / F4）",
        "F2 召回过载": "检索→生成：召回了但无关片段稀释注意力（D6 的 F2）",
        "F5 忠实性失效": "生成端：上下文有依据，答案仍不忠实（D6 的 F5）",
        "答非所问": "生成端：答案与问题无关",
        "轻度扣分": "各环节都不算坏，但没到健康线",
        "正常": "—",
        "数据不足": "指标无效，无法归类（先修解析）",
        "空转（检索失败→答案无信息）": "检索端：没召回该有的信息，模型老实说不知道",
    }
    for name, n in counter.most_common():
        add(f"| {name} | {n} | {attr.get(name, '—')} |")
    add("")

    # ---------------- 3.1 分类 × 题型（补上 F2/F5 与题型的关联）
    modes = list(summary["by_mode"].keys())
    grid: dict[str, Counter] = {name: Counter() for name, _ in counter.items()}
    for _, cat, _, r in classes:
        grid[cat][r["mode"]] += 1
    add("### 3.1 分类 × 题型（哪类题在哪个环节掉）")
    add("")
    add("第二节只看得到四指标，看不到「为什么掉」；这张表把它们接起来：")
    add("")
    add("| 分类 | " + " | ".join(modes) + " | 合计 |")
    add("|---|" + "---|" * (len(modes) + 1))
    for cat in [n for n, _ in counter.most_common()]:
        cells = " | ".join(str(grid[cat][m] or "·") for m in modes)
        add(f"| {cat} | {cells} | {counter[cat]} |")
    add("")
    add("**读法**：如果 `F2 召回过载` 集中在 `vocab_trap`，说明措辞不一致不仅导致漏召回，")
    add("还会把语义相近的错误片段一起拉进来——这两件事的修法不同（前者查询改写，后者压 k 或重排）。")
    add("")

    # ---------------- 4 逐条明细
    add("## 四、逐条明细")
    add("")
    add("| id | 题型 | faith | relev | prec | recall | 分类 | 依据 |")
    add("|---|---|---|---|---|---|---|---|")
    for sid, cat, why, r in classes:
        add(f"| {sid} | {r['mode']} | {fmt(r.get('faithfulness'))} | "
            f"{fmt(r.get('answer_relevancy'))} | {fmt(r.get('context_precision'))} | "
            f"{fmt(r.get('context_recall'))} | {cat} | {why} |")
    add("")

    # ---------------- 5 典型案例
    bad = [c for c in classes if c[1] not in ("正常", "轻度扣分")]
    if bad:
        add("## 五、典型案例（各取一条）")
        add("")
        seen = set()
        for sid, cat, why, r in bad:
            if cat in seen:
                continue
            seen.add(cat)
            add(f"### {cat} — `{sid}`")
            add("")
            add(f"- 问题：{r['question']}")
            add(f"- 标准答案：{r['ground_truth']}")
            add(f"- 模型回答：{(r['answer'] or '（空）')[:200]}")
            add(f"- 召回片段：{', '.join(r.get('context_ids') or [])}")
            add(f"- 判据：{why}")
            for name in METRIC_NAMES:
                if r.get(name) is not None and r[name] < 0.8:
                    add(f"- `{name}` 细节：{r.get(f'{name}_detail', '')}")
            add("")

    # ---------------- 6 结论
    add("## 六、结论与下一步")
    add("")
    from metrics import METRIC_ROLE as _ROLE
    core = [n for n in METRIC_NAMES if _ROLE.get(n) == "core"]
    worst = min(((n, v["mean"]) for n, v in summary["overall"].items()
                 if n in core and v["mean"] is not None),
                key=lambda x: x[1], default=None)
    if worst:
        add(f"1. **最短板是 `{worst[0]}`（{worst[1]:.3f}）**，它决定整体上限。")
        add(f"   （只在核心指标里选：{', '.join(core)}；`answer_relevancy` 是参考指标。）")
    if "F1/F4 检索未召回" in counter:
        n_recall = counter["F1/F4 检索未召回"]
        if meta.get("retrieval", "").startswith("hybrid"):
            # 已经是混合检索了，建议换方向，别再建议"试混合检索"
            add(f"2. 检索未召回 {n_recall} 条 → 已用混合检索，下一步考虑："
                f"查询改写（把口语问法改写成含目标术语的问法）、"
                f"或换更强的中文 embedding（bge-m3），见 SELECTION.md 的短板一节。")
        else:
            add(f"2. 检索未召回 {n_recall} 条 → "
                f"下一步试混合检索（BM25 + 向量）或查询改写，见 D6 的 SELECTION.md。")
    if "F2 召回过载" in counter:
        add(f"3. 召回过载 {counter['F2 召回过载']} 条 → "
            f"试把 top-k 从 {meta.get('top_k', 5)} 压小，或加一层重排。")
    if "F5 忠实性失效" in counter:
        add(f"4. 忠实性失效 {counter['F5 忠实性失效']} 条 → "
            f"这类最危险（检索对了还编），改 prompt 约束或加引用校验。")
    add("")
    add("> 注意：以上结论只在 judge 为云端模型时可信。1.5B 的判定噪声会盖过真实差异。")
    add("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成 D7 报告")
    ap.add_argument("--judge", default="deepseek")
    ap.add_argument("--label", default="",
                    help="要报告哪一次运行（对应 .cache/scores_<label>.jsonl）")
    ap.add_argument(
        "--subset",
        default="all",
        choices=["all", "dev", "val", "regression", "pr20"],
        help="跑哪个子集：all=60 条；dev/val/regression 来自 split_v1.json；"
        "pr20=从 regression 分层抽 20 条（CI 快套件）",
    )
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    label = args.label or args.judge
    scored = _read_jsonl(scores_path(label,args.subset))
    if not scored:
        print(f"没有打分结果（{scores_path(label).name}），先跑 run.py --label {label} --subset {args.subset}",
              file=sys.stderr)
        return 2

    md = build_report(scored, args.judge, label,args.subset)
    out = Path(args.out) if args.out else HERE / f"REPORT_ragas_{label}_{RETRIEVAL}.md"
    out.write_text(md, encoding="utf-8")
    print(f"已生成 {out.name}（{len(md.splitlines())} 行）")

    summary = summarize(scored)
    print()
    for name, v in summary["overall"].items():
        print(f"  {name:<20} {fmt(v['mean'])}   (无效 {v['invalid']} / 空转 {v.get('no_answer', 0)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
