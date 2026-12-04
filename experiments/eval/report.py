# -*- coding: utf-8 -*-
"""D4/D5 报告生成器（自包含，兼容新旧两种结果格式）。

为什么要兼容：
    旧 runner 写的字段是 id / response / version / latency_ms
    新 run.py 写的字段是 sample_id / output / prompt_ver / elapsed_s
    两种都得能读，否则你之前跑的数据就白费了。

输入
    experiments/results/<run>.jsonl        一次实验的全部记录（含 meta 行）
    experiments/eval/evalset_v1.jsonl      评测集定义
    experiments/eval/labels_human_20.jsonl    （可选）人工标注
    experiments/eval/labels_rule_*.jsonl   （可选）规则标注

输出
    experiments/eval/REPORT_<run>.md

用法
    python experiments/eval/report.py                  # 自动取记录最多的那次 run
    python experiments/eval/report.py --run-id exp02-t0
    python experiments/eval/report.py --top 30
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

EVAL = Path(__file__).parent
EXP = EVAL.parent
RESULTS = EXP / "results"
sys.path.insert(0, str(EVAL))

from kappa import (cohen_kappa, grade, gwet_ac1, interpret,  # noqa: E402
                   is_degenerate, verdict)
from scorers import score  # noqa: E402


# ------------------------------------------------------------------ 加载与归一化
def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def normalize(r: dict) -> dict:
    """把新旧两种记录格式统一成一套字段。"""
    raw_latency = r.get("elapsed_s")
    if raw_latency is None and r.get("latency_ms") is not None:
        try:
            raw_latency = float(r["latency_ms"]) / 1000.0
        except (TypeError, ValueError):
            raw_latency = None

    tokens = r.get("total_tokens")
    if tokens is None:
        p_tok, c_tok = r.get("prompt_tokens"), r.get("completion_tokens")
        if p_tok is not None or c_tok is not None:
            try:
                tokens = int(p_tok or 0) + int(c_tok or 0)
            except (TypeError, ValueError):
                tokens = None

    return {
        "id": str(r.get("sample_id") or r.get("id") or ""),
        "version": r.get("prompt_ver") or r.get("version") or "?",
        "output": r.get("output") or r.get("response") or "",
        "error": r.get("error"),
        "tokens": tokens,
        "elapsed_s": raw_latency,
        "prompt_chars": r.get("prompt_chars"),
        # 模型名只写在每条记录的 params 里（meta 中没有），
        # 归一化时必须带出来，否则概览永远显示「—」
        "model": (r.get("params") or {}).get("model"),
    }


def pick_run(run_id: str) -> Path:
    if run_id:
        p = RESULTS / f"{run_id}.jsonl"
        if not p.exists():
            raise SystemExit(f"找不到 {p}")
        return p
    files = [f for f in sorted(RESULTS.glob("*.jsonl")) if "smoke" not in f.stem]
    if not files:
        raise SystemExit("results/ 里还没有实验记录，先跑 experiments/run.py")
    return max(files, key=lambda f: len(load_jsonl(f)))


# ------------------------------------------------------------------ 统计
def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    vs = sorted(values)
    idx = min(len(vs) - 1, max(0, int(round(q * (len(vs) - 1)))))
    return vs[idx]


def score_all(rows: list[dict], samples: dict[str, dict]) -> list[dict]:
    """每条记录重新用新评分器打分（不用旧文件里的 score 字段）。"""
    out = []
    for r in rows:
        if r.get("kind") == "meta":
            continue
        n = normalize(r)
        s = samples.get(n["id"])
        if not s or not n["output"].strip():
            continue
        n["score"] = score(s, n["output"])
        out.append(n)
    return out


def version_table(records: list[dict], versions: list[str]) -> list[dict]:
    table = []
    for v in versions:
        rs = [r for r in records if r["version"] == v]
        if not rs:
            continue
        loose = [r["score"]["loose"] for r in rs]
        strict = [r["score"]["strict"] for r in rs]
        toks = [r["tokens"] for r in rs if r["tokens"]]
        dur = [r["elapsed_s"] for r in rs if r["elapsed_s"] is not None]
        fence = sum(1 for r in rs if r["score"].get("code_fence"))
        fmt_ok = sum(1 for r in rs if r["score"].get("format_ok"))
        table.append({
            "version": v, "n": len(rs),
            "loose_full": pct(sum(1 for x in loose if x == 1.0) / len(loose)),
            "loose_avg": f"{sum(loose) / len(loose):.2f}",
            "strict_full": pct(sum(1 for x in strict if x == 1.0) / len(strict)),
            "strict_avg": f"{sum(strict) / len(strict):.2f}",
            # 格式合规率：只看格式维度，与内容无关。用来分离"内容差"和"格式差"
            "fmt_rate": pct(fmt_ok / len(rs)),
            "token": f"{sum(toks) / len(toks):.0f}" if toks else "—",
            "p50": f"{quantile(dur, 0.5):.2f}s" if dur else "—",
            "p95": f"{quantile(dur, 0.95):.2f}s" if dur else "—",
            "fence": f"{fence}/{len(rs)}",
        })
    return table


def type_matrix(records: list[dict]) -> tuple[list[str], dict]:
    types = sorted({r["score"]["type"] for r in records})
    cell: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        cell[(r["version"], r["score"]["type"])].append(r["score"]["strict"])
    return types, cell


def structural_conflicts(records: list[dict], versions: list[str]) -> list[dict]:
    """找出「某版本在某题型上全军覆没」的组合，判定为结构性冲突。

    为什么要单独识别：
        报告原来把所有格式失败都归为「改 prompt 的格式约束即可」。
        但有些失败是**要求之间互斥**造成的，改约束等于取消该版本本身：
          · P5_cot 要求输出「步骤／答案」两行 → 永远不可能是纯净 JSON
          · P3_format 要求「只输出答案本身」 → 拒答题被压成 null
        把结构冲突当成可修问题，会给出错误的工作方向。

    判据：该版本在该题型上 ≥3 条样本，且 strict 满分率为 0。
    """
    types, cell = type_matrix(records)
    out = []
    for v in versions:
        for t in types:
            vals = cell.get((v, t), [])
            if len(vals) >= 3 and sum(1 for x in vals if x == 1.0) == 0:
                out.append({"version": v, "type": t, "n": len(vals)})
    return out


def gap_cases(records: list[dict], limit: int | None = None) -> list[dict]:
    """内容对但格式不达标：loose 满分、strict 不到满分。"""
    rows = [r for r in records if r["score"]["loose"] == 1.0 and r["score"]["strict"] < 1.0]
    rows.sort(key=lambda r: r["score"]["strict"])
    return rows if limit is None else rows[:limit]


def fail_cases(records: list[dict], limit: int) -> list[dict]:
    """未满分的样本：既包含 0 分也算 0.5 分。

    只列 0 分会漏掉"差一点"的样本——而它们往往才是改 prompt 最能捞回来的分。
    """
    rows = [r for r in records if r["score"]["strict"] < 1.0]
    rows.sort(key=lambda r: (r["score"]["strict"], r["score"]["type"], r["version"], r["id"]))
    return rows[:limit]


def calibration_part(records: list[dict], samples: dict[str, dict]) -> list[str]:
    """6.2 尺子校准（负对照）：人为污染正确答案，看尺子能不能抓出来。

    这是 kappa 失效时唯一还能用的证据——不依赖模型犯错。
    """
    from calibrate import run_calibration

    responses: dict[str, str] = {}
    for r in records:
        if r["id"] not in responses or r["version"] == "P1_base":
            responses[r["id"]] = r["output"]

    cal = run_calibration(samples, responses)
    if not cal["baselines"]:
        return ["### 6.2 尺子校准（负对照）\n",
                "_没有满分回答可作为底稿，无法做污染测试。_\n"]

    total, hit = cal["total"], cal["hit"]
    rate = hit / total if total else 0.0
    lines = [
        "### 6.2 尺子校准（负对照：人为污染正确答案）\n",
        f"底稿 {cal['baselines']} 条满分回答，施加 {total} 次污染，"
        f"尺子捕获 **{hit}/{total} = {rate * 100:.0f}%**\n",
        "| 污染 | 期望被抓到的方式 | 捕获/总数 | 捕获率 | 评价 |",
        "|---|---|---|---|---|",
    ]
    for (name, expect), (n, h) in sorted(cal["stat"].items(), key=lambda x: -x[1][0]):
        r = h / n
        verdict = "[OK] 可靠" if r == 1.0 else ("[WARN] 有盲区" if r >= 0.5 else "[BAD] 抓不到")
        how = "内容判错" if expect == "content" else "内容对、格式判错"
        lines.append(f"| {name} | {how} | {h}/{n} | {r * 100:.0f}% | {verdict} |")

    lines.append("")
    if cal["misses"]:
        lines += [f"**盲区（{len(cal['misses'])} 条命中失败）**：\n",
                  "| 污染 | 样本 | 期望 | 尺子实际给出的判分 |", "|---|---|---|---|"]
        for name, sid, expect, detail in cal["misses"][:10]:
            lines.append(f"| {name} | {sid} | {expect} | "
                         f"{str(detail).replace('|', '/')[:55]} |")
        lines.append("")
    else:
        lines += ["**没有盲区**：所有污染都被抓住了。\n"]

    if cal["invalids"]:
        lines += [f"**注入器失效 {len(cal['invalids'])} 条（不算尺子的错，先修 "
                  f"`calibrate.py`）**：\n",
                  "| 污染 | 样本 | 原因 |", "|---|---|---|"]
        for name, sid, why in cal["invalids"][:5]:
            lines.append(f"| {name} | {sid} | {str(why).replace('|', '/')[:50]} |")
        lines.append("")
    return lines


def consistency_section(records: list[dict], samples: dict[str, dict]) -> str:
    human_path = EVAL / "labels_human_20.jsonl"
    # 按「样本」统计而不是「记录」——否则 5 个版本会把分母放大 5 倍，
    # 和下面按样本算的 kappa 表对不上，读者会以为数字矛盾。
    all_ids = {r["id"] for r in records}
    fmt_bad_ids = {r["id"] for r in records if not r["score"].get("format_ok", True)}

    lines = [
        "## 6 尺子可信度（三件证据）\n",
        "> 判断「尺子准不准」不能只看一个数：kappa 在模型全对时会退化，"
        "所以这里同时给 kappa、AC1、校准捕获率。\n",
        "### 6.1 人工一致性：kappa 与 AC1\n",
    ]

    if not human_path.exists():
        lines += ["_还没有 `labels_human_20.jsonl`。先跑 "
                  "`python experiments/eval/annotate.py` 人工盲标 30 条。_\n"]
    else:
        human = {r["id"]: r["label"] for r in load_jsonl(human_path)}
        human_dist: dict[float, int] = {}
        for v in human.values():
            human_dist[v] = human_dist.get(v, 0) + 1

        lines += [
            "> 人工标注判的是**内容对不对**，所以只有 `loose`（纯内容维度）能和它比。",
            "> `strict` 额外把格式算进去，与只看内容的人**天生不可比**。\n",
            f"人工标注分布：`{human_dist}`"
            + ("　**集中在单一档位 → kappa 必然退化，请看 AC1 列**"
               if len(human_dist) == 1 else ""),
            f"格式不达标的样本：**{len(fmt_bad_ids)}/{len(all_ids)}** 个"
            f"（这是 strict 与 loose 差异的唯一来源）\n",
            "| 尺子 | 维度 | n | po | pe | **kappa** | 分档 | **AC1** | 分档 | 能否进门禁 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        loose_res = None
        for name, label, fname in (("loose", "内容", "labels_rule_loose.jsonl"),
                                   ("strict", "内容+格式", "labels_rule_strict.jsonl")):
            rule = {r["id"]: r["label"] for r in load_jsonl(EVAL / fname)}
            shared = sorted(set(human) & set(rule))
            if not shared:
                continue
            a = [human[i] for i in shared]
            b = [rule[i] for i in shared]
            k = cohen_kappa(a, b)
            ac = gwet_ac1(a, b)
            # 注意：不要用 verdict 做变量名，否则会遮蔽 kappa.verdict()
            gate = (interpret(ac["alpha"]) if name == "loose"
                    else "（仅参考，不作否决依据）")
            if name == "loose":
                loose_res = (k, ac)
            lines.append(
                f"| `{name}` | {label} | {k['n']} | {k['po']:.3f} | {k['pe']:.3f} | "
                f"{k['kappa']:.3f} | {grade(k['kappa'])} | "
                f"**{ac['alpha']:.3f}** | {grade(ac['alpha'])} | {gate} |")

        lines.append("")
        if loose_res:
            k, ac = loose_res
            # 判定只走 kappa.verdict()，与命令行 compare() 保持同一句话
            if is_degenerate(k):
                lines += [
                    f"**kappa（{k['kappa']:.3f}）已退化**：po={k['po']:.3f} 与 "
                    f"pe={k['pe']:.3f} 几乎相等，说明标注分布过度偏斜。",
                    f"此时以 **AC1 = {ac['alpha']:.3f}（{grade(ac['alpha'])}）** 为准——"
                    f"它扣除了偶然后仍保留 {ac['alpha'] * 100:.1f}% 的一致性。",
                    "",
                ]
            else:
                lines += [f"**内容尺子：kappa={k['kappa']:.3f}，AC1={ac['alpha']:.3f}，"
                          f"两者接近说明分布未严重偏斜，可直接采信。**", ""]
            lines += [f"**判定：{verdict(k, ac)}**", ""]
            lines += ["按顺序排查分歧（`python experiments/eval/analyze_diff.py` 列出明细）：",
                      "1. 分歧集中在哪个题型——若集中在某类，多半是规范写得太粗",
                      "2. 哪边更可能是错的——人太宽还是规则太严",
                      "3. 期望值本身是否写错",
                      ""]

    lines += calibration_part(records, samples)

    lines += ["### 6.3 综合结论\n"]
    if not human_path.exists():
        lines += ["- 缺人工标注，暂缺 kappa / AC1 两行证据",
                  "- 校准捕获率见 6.2，可先行判断规则是否可靠",
                  "- 建议：先跑 `annotate.py` 补齐人工标注，再重出报告", ""]
    else:
        lines += ["- kappa 退化时以 AC1 为准；两者都低才说明尺子真的与人不一致",
                  "- 校准捕获率 < 100% 的项，必须先修规则再进步禁",
                  "- 三件证据都通过（AC1 ≥ 0.61 且捕获率 100%），才能设为阻断门禁", ""]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ 组装
def build_report(run_path: Path, meta: dict, records: list[dict],
                 samples: dict[str, dict], versions: list[str], top: int) -> str:
    covered = {r["id"] for r in records}

    # meta 里未必有 model —— 新版 run.py 只写在每条记录的 params 里。
    # 缺了就会在概览里印出「—」，等于丢掉了"这份报告是哪个模型跑的"这个关键信息。
    model = meta.get("model")
    if not model:
        model = next((r.get("model") for r in records if r.get("model")), "—")

    toks = [r["tokens"] for r in records if r["tokens"]]
    durs = [r["elapsed_s"] for r in records if r["elapsed_s"] is not None]

    lines = [
        f"# 评测报告：{run_path.stem}\n",
        "## 1 概览\n",
        "| 项 | 值 |", "|---|---|",
        f"| 运行 ID | `{meta.get('run_id', run_path.stem)}` |",
        f"| 开始时间 | {meta.get('started_at', '—')} |",
        f"| 模型 / 温度 | {model} / {meta.get('temperature', '—')} |",
        f"| 版本数 | {len(versions)} |",
        f"| 有效记录 | {len(records)} |",
        f"| 评测集条数 | {len(samples)} |",
        f"| 已覆盖样本 | {len(covered)} |",
        f"| 总 token / 平均 | {sum(toks) if toks else '—'} / "
        f"{(sum(toks) // len(toks)) if toks else '—'} |",
        f"| 总耗时 / P95 | {f'{sum(durs):.0f}s' if durs else '—'} / "
        f"{f'{quantile(durs, 0.95):.2f}s' if durs else '—'} |",
        "",
        "> ⚠️ 本报告基于**单次运行**（temperature 固定、无重复采样）。"
        "某个版本 100% 的成绩里含多少运气成分，本次数据无法区分——"
        "要判断稳定性，需对同一配置重复跑 3 次比较波动。\n",
    ]
    missing = sorted(set(samples) - covered)
    if missing:
        lines += [f"> 以下样本本次没有结果，未计入统计（共 {len(missing)} 条）："
                  f"`{', '.join(missing)}`\n"]

    lines += ["## 2 版本总表\n",
              "| 版本 | n | loose 满分率 | loose 均分 | strict 满分率 | strict 均分 "
              "| **格式合规率** | 平均 token | P50 | P95 | 含代码块 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in version_table(records, versions):
        lines.append(f"| {r['version']} | {r['n']} | {r['loose_full']} | {r['loose_avg']} | "
                     f"**{r['strict_full']}** | {r['strict_avg']} | "
                     f"{r['fmt_rate']} | {r['token']} | "
                     f"{r['p50']} | {r['p95']} | {r['fence']} |")
    lines += ["",
              "> 读法：`loose 满分率` 是内容对不对；`格式合规率` 是格式合不合规。"
              "两者都高才是 `strict` 满分。**掉分先看是哪一列掉的**，"
              "不然会误判成「模型变笨了」。\n"]

    types, cell = type_matrix(records)
    lines += ["## 3 strict 满分率 × 题型\n",
              "> 每格括号里是该格的样本数。样本数 < 3 时百分比波动极大"
              "（1 条之差就是 20~30 个百分点），不要据此下结论。\n",
              "| 版本 | " + " | ".join(
                  f"{t}(n={max(len(cell.get((v, t), [])) for v in versions)})"
                  for t in types) + " |",
              "---|" * (len(types) + 1)]
    for v in versions:
        cells = []
        for t in types:
            vals = cell.get((v, t), [])
            cells.append(pct(sum(1 for x in vals if x == 1.0) / len(vals)) if vals else "—")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines.append("")

    # 3.1 跑之前就排除掉的组合（由 run.py 的 INCOMPATIBLE 决定，写在 meta.skipped）
    #     和 3.2 的区别：3.1 是「事先知道必失败所以不跑」，3.2 是「跑了才发现全灭」。
    skipped = meta.get("skipped") or []
    if skipped:
        pairs: dict[tuple[str, str], int] = {}
        for it in skipped:
            key = (it.get("version"), it.get("type"))
            pairs[key] = pairs.get(key, 0) + 1
        lines += ["### 3.1 本次主动跳过的组合（设计冲突）\n",
                  "| 版本 | 题型 | 条数 | 说明 |", "|---|---|---|---|"]
        for (v, t), n in pairs.items():
            lines.append(f"| {v} | {t} | {n} | 该版本的要求与此题型互斥，跑了必失败 |")
        lines += ["",
                  "> 这些记录**没有产生，也没有计入任何分母**。"
                  "排除它们之后各版本的满分率才可比——否则一个版本会被注定失败的样本稀释。"
                  "（配置位置：`experiments/run.py` 的 `INCOMPATIBLE`）\n"]

    conflicts = structural_conflicts(records, versions)
    if conflicts:
        lines += ["### 3.2 结构性冲突（不是改 prompt 能解决的）\n",
                  "| 版本 | 题型 | 样本数 | 说明 |", "|---|---|---|---|"]
        for c in conflicts:
            lines.append(f"| {c['version']} | {c['type']} | {c['n']} | "
                         f"该版本在此题型上全军覆没，通常源于两条要求互斥 |")
        lines += ["",
                  "> 这类失败的共同特征：**改格式约束等于取消这个版本本身**。"
                  "例如要求「分步骤输出」与要求「整段是纯净 JSON」不可能同时满足。"
                  "它们不是缺陷，而是 prompt 设计方案的固有代价——"
                  "报告里应当作为结论记录，而不是放进「待优化清单」。\n"]

    gaps = gap_cases(records)
    lines += [f"## 4 两把尺子的差异（共 {len(gaps)} 条：内容对、格式不达标）\n"]
    if gaps:
        lines += ["| 版本 | 样本 | 类型 | strict | 判分细节 |", "|---|---|---|---|---|"]
        for r in gaps[:top]:
            d = str(r["score"]["detail"]).replace("|", "/")[:70]
            lines.append(f"| {r['version']} | {r['id']} | {r['score']['type']} | "
                         f"{r['score']['strict']} | {d} |")
    lines.append("")

    fails = fail_cases(records, top)
    all_fails = [r for r in records if r["score"]["strict"] < 1.0]

    # 当所有失败都是"内容对但格式不达标"时，第 5 节与第 4 节内容完全重复，
    # 直接指回第 4 节，避免读者以为漏看了什么
    if len(all_fails) == len(gaps) and gaps:
        lines += [f"## 5 未满分样本\n",
                  f"本次 **{len(all_fails)} 条未满分全部是「内容对、格式不达标」**，"
                  f"明细见第 4 节，此处不再重复列表。\n"]
    else:
        lines += [f"## 5 未满分样本 Top {len(fails)}（共 {len(all_fails)} 条）\n"]
        if fails:
            lines += ["| 版本 | 样本 | 类型 | strict | 内容 / 格式 | 判分细节 | 回答摘要 |",
                      "|---|---|---|---|---|---|---|"]
            for r in fails:
                out = r["output"].replace("\n", " ").replace("|", "/")[:55]
                d = str(r["score"]["detail"]).replace("|", "/")[:45]
                sc = r["score"]
                dims = f"{sc.get('content')} / {'✓' if sc.get('format_ok') else '✗'}"
                lines.append(f"| {r['version']} | {r['id']} | {sc['type']} | {sc['strict']} | "
                             f"{dims} | {d} | {out} |")
            lines += ["", "> 「内容 / 格式」列：内容分 / 格式是否合规。"
                          "`1.0 / ✗` 表示答对了但格式不行——这类改 prompt 最容易拿回分。"]
    lines.append("")

    lines.append(consistency_section(records, samples))

    table = version_table(records, versions)
    if table:
        def rate(row):
            return float(row["strict_full"].rstrip("%"))

        lines.append("## 7 结论\n")
        if len(table) == 1:
            only = table[0]
            lines += [
                f"- 本次只跑了一版 **{only['version']}**（strict 满分率 {only['strict_full']}，"
                f"loose 满分率 {only['loose_full']}），**没有版本对比**",
                "- 要做 prompt 对比，去掉 `--versions` 让 5 版全跑",
            ]
        else:
            # 排序：满分率降序；同分时 token 少者优先（并列第一要选便宜的，不能随机选）
            def _tok(r):
                return int(r["token"]) if r["token"].isdigit() else 10 ** 9

            ordered = sorted(table, key=lambda r: (-rate(r), _tok(r)))
            best = ordered[0]
            top_rate = rate(best)
            tied = [r for r in ordered if rate(r) == top_rate]
            worst = ordered[-1]

            if len(tied) > 1:
                names = "、".join(f"{r['version']}（{r['token']} tok）" for r in tied)
                lines += [
                    f"- **并列最好：{names}**——`strict` 都是 {best['strict_full']}，"
                    f"按成本取 **{best['version']}**",
                ]
            else:
                lines += [
                    f"- 表现最好：**{best['version']}**（strict 满分率 {best['strict_full']}，"
                    f"loose 满分率 {best['loose_full']}，格式合规率 {best['fmt_rate']}，"
                    f"平均 token {best['token']}）",
                ]
            lines.append(f"- 表现最差：{worst['version']}（strict 满分率 {worst['strict_full']}）")

            # 并列最差时也要全列出来，否则读者会以为只有一个版本垫底
            tied_worst = [r for r in ordered if rate(r) == rate(worst)]
            if len(tied_worst) > 1:
                names = "、".join(r["version"] for r in tied_worst)
                lines[-1] = (f"- 表现最差（并列 {len(tied_worst)} 个）：{names}"
                             f"（strict 均为 {worst['strict_full']}）")

            # 与「次高」的差距：并列的版本不算次高
            others = [r for r in ordered if rate(r) < top_rate]
            one_sample = 100.0 / max(int(best["n"]), 1)
            if others:
                second = others[0]
                gap = top_rate - rate(second)
                if gap <= one_sample:
                    lines += [
                        f"- ⚠️ 与次高（{second['version']}）仅差 {gap:.1f} 个百分点，"
                        f"在 n={best['n']} 下不到 1 条样本之差 —— **属于噪声，不能据此选版本**。"
                        f"要比出真实差异，需各重复跑 3 次看波动",
                    ]
            elif top_rate >= 99.9:
                # 所有版本都满分 → 评测集对这个模型已经饱和，退化成一个"通关测试"
                lines += [
                    f"- 🚫 **评测集已饱和**：全部 {len(table)} 个版本 strict 都是 "
                    f"{best['strict_full']}，这套题已经无法区分 prompt 优劣。"
                    f"继续调 prompt 不会有信息量，**必须提高题目难度**"
                    f"（加长上下文干扰、加多步推理、加对抗样本），否则后续所有对比结论都是空的",
                ]

            # 即使没到"全部满分"，只要最差的版本也很高，区分度同样不足
            if rate(worst) >= 95.0 and not (top_rate >= 99.9 and not others):
                lines += [
                    f"- 🚫 **评测集接近饱和**：最差的版本 strict 也有 {worst['strict_full']}，"
                    f"{len(table)} 个版本挤在 {rate(worst):.1f}%~{top_rate:.1f}% 之间。"
                    f"这套题已基本无法区分 prompt 优劣，"
                    f"**下一步应提高题目难度，而不是继续调 prompt**",
                ]

        # 结构性冲突与"可修"的格式差异必须分开讲，否则会给出错误的工作方向
        if conflicts:
            names = "、".join(f"{c['version']}×{c['type']}" for c in conflicts)
            lines += [f"- **结构性冲突（改 prompt 解决不了）：{names}**——"
                      f"这些组合是两条要求互斥导致的，属于方案固有代价，应作为结论记录",
                      f"- 可修的格式差异：**{len(gaps) - len(conflicts)} 条**"
                      f"（已排除结构性冲突涉及的组合）"]
        else:
            lines += [f"- **{len(gaps)} 条样本「内容对但格式不达标」**——"
                      f"这是最容易捞回来的分，改 prompt 的格式约束即可"]

        # 最危险的一类失败单独点出来
        empty = [r for r in records if r["score"].get("empty_output")]
        if empty:
            vs = sorted({r["version"] for r in empty})
            lines += [f"- ⚠️ **{len(empty)} 条拒答题返回了空值**（版本：{', '.join(vs)}）——"
                      f"空值在 JSON 层面合法，上游极易当成成功响应。"
                      f"建议在门禁里加独立断言拦截 null/None/空串"]

        # 成本对比：换来的收益值不值
        if len(table) >= 2:
            cheap = min(table, key=lambda r: int(r["token"]) if r["token"].isdigit() else 10 ** 9)
            dear = max(table, key=lambda r: int(r["token"]) if r["token"].isdigit() else 0)
            if cheap["token"].isdigit() and dear["token"].isdigit() and int(cheap["token"]) > 0:
                ratio = int(dear["token"]) / int(cheap["token"])
                lines += [f"- 成本：最省 token 的是 {cheap['version']}（{cheap['token']}），"
                          f"最贵的是 {dear['version']}（{dear['token']}，约 {ratio:.1f} 倍）；"
                          f"对照两者 strict 满分率，判断这笔钱值不值"]

        lines += ["- 下一步：先处理「可修的格式差异」，再按单次运行结果圈定要重复验证的版本",
                  ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成评测报告（Markdown）")
    ap.add_argument("--run-id", default="", help="results/ 下的文件名（不含 .jsonl）")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args(argv)

    evalset = load_jsonl(EVAL / "evalset_v1.jsonl")
    if not evalset:
        raise SystemExit("缺少 evalset_v1.jsonl，先跑 build_evalset.py")
    samples = {s["id"]: s for s in evalset}

    run_path = pick_run(args.run_id)
    raw = load_jsonl(run_path)
    meta = next((r for r in raw if r.get("kind") == "meta"), {})
    records = score_all(raw, samples)
    if not records:
        raise SystemExit(f"{run_path.name} 里没有可用的回答（output/response 全空？）")

    versions = meta.get("versions") or sorted({r["version"] for r in records})
    md = build_report(run_path, meta, records, samples, versions, args.top)
    out = EVAL / f"REPORT_{run_path.stem}.md"
    out.write_text(md, encoding="utf-8")

    print(f"已生成 {out.name}（{len(md.splitlines())} 行）")
    print(f"  来源：{run_path.name}｜版本：{', '.join(versions)}")
    print(f"  有效记录 {len(records)} 条，覆盖样本 {len({r['id'] for r in records})}/{len(samples)}")
    print("\n--- 预览（总表） ---")
    for r in version_table(records, versions):
        print(f"  {r['version']:<12} n={r['n']:<3} loose={r['loose_full']:<7} "
              f"strict={r['strict_full']:<7} token={r['token']:<5} p95={r['p95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
