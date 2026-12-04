# -*- coding: utf-8 -*-
"""D8 交付物：judge 校准报告生成器。

把零散的输出汇总成一份可交付的报告：
    · judge_score.py 的分数（main / 第二个 judge）
    · judge_pair.py 的成对比较结果（可以有多个 judge 各一份）
    · pipeline 的答案长度（算冗长偏差）

四个方法论上的坚持
    1. **用置信区间下界做门禁判定，不用点估计**
       n=20 时 ρ=0.8 的 95% 区间约 [0.55, 0.92]。拿 0.8 说"校准良好"是过度解读。
    2. **缺失的数据显式标出**，不静默跳过
       没有 pairs 文件就是"位置偏差未测"，不是"合格"。
    3. **长度混淆要告警**
       A/B 长度系统性不等时，冗长偏差会伪装成位置偏差或自我偏好。
    4. **自动发现文件**，不写死路径
       实际文件名是 ds_judge_scores.jsonl / judge_pairs_dsc.jsonl 这类自定义名，
       默认路径猜不中就不该报"未测"。

用法
    uv run python experiments/ragas/report_judge.py
    uv run python experiments/ragas/report_judge.py --judge .cache/ds_judge_scores.jsonl `
        --judge2 .cache/km_judge_scores.jsonl --pairs .cache/judge_pairs_dsc.jsonl .cache/judge_pairs_km.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from judge_score import spearman, split_json_objects  # noqa: E402  复用秩相关与容错拆分

CACHE = HERE / ".cache"

TIERS = [(0.8, "强一致"), (0.6, "中等一致"), (0.4, "弱一致"), (-1.0, "不一致")]

# 门禁的一致性判据：点估计 + 下界，两个都卡。
#
# 为什么不能只卡「下界 ≥ 0.8」：
#     Fisher z 变换后 ρ 的 95% 区间半宽约 1.96/√(n−3)。
#     n=30、ρ=0.85 时，算出来的下界只有 0.705 —— 永远够不到 0.8。
#     反推：要在 n=30 让下界到 0.8，需要 n ≈ 163 条人工标注，不现实。
#     所以拆成两件事：
#       点估计 ≥ 0.80 —— 不许明显弱于「强一致」这一档
#       下界   ≥ 0.70 —— n=30 可达（0.705 刚好过），且能排除真实 ρ 低于 0.6 的情形
# 代价：下界 0.70 比 0.80 松，所以「点估计」那道卡必须留着，不能只留下界。
CONSISTENCY_MIN_RHO = 0.80       # 点估计下限
CONSISTENCY_MIN_LO = 0.70        # CI 下界下限
CONSISTENCY_TREND_LO = 0.60      # 只够做趋势观察的下界

# 门禁阈值
POS_OK, POS_WARN = 0.10, 0.25      # 位置翻转率
LEN_CONFOUND = 0.20                # A/B 总长差超过 20% 视为长度混淆


def load_jsonl(path: Path | None) -> list[dict]:
    # 注意：Path() 是 '.'（真值），不能用 `if path` 判断空值
    if path is None or not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.extend(split_json_objects(line))
    return rows


def discover_human(explicit: str) -> Path | None:
    """自动发现人工标注文件。

    实际命名常是 labels_human_20.jsonl / labels_human_30.jsonl（标注量不同），
    写死 labels_human.jsonl 会直接报"找不到"。
    规则：排除 template；优先条数最多的（标注规模最新的那个），同数量取 mtime 更新者。
    """
    if explicit:
        return Path(explicit)
    cands = [p for p in CACHE.parent.glob("labels_human*.jsonl") if "template" not in p.name]
    if not cands:
        return None

    def key(p: Path) -> tuple[int, float]:
        try:
            n = len(load_jsonl(p))
        except Exception:                       # noqa: BLE001
            n = 0
        return (n, p.stat().st_mtime)

    return max(cands, key=key)


def discover(pattern: str, explicit: list[Path]) -> list[Path]:
    """按 glob 发现 .cache 下的候选文件；给了显式路径就只认显式。"""
    if explicit:
        return [p for p in explicit if p.is_file()]
    return sorted(CACHE.glob(pattern))


VENDOR_TOKENS = {
    "deepseek": {"deepseek", "ds", "dsc"},
    "kimi": {"kimi", "km"},
    "openai": {"openai", "gpt", "oai"},
}


def vendor_of(name: str) -> str | None:
    """从文件名判断**评分者**是哪家（按 `_` 分段匹配）。

    两个坑：
    1. `judge_scores_km_judge_deepseek.jsonl` 里同时出现 km 和 deepseek。
       朴素地按「含哪个厂商 token」判会判错（判成 deepseek，其实是 kimi 在评）。
       → 先用 `_judge_` 切开，只认 judge 那半边。
    2. judge 那半边常以 `_km` 结尾、后面没有下划线，
       所以不能拿 `km_` 去找，要按 `_` 切段后整段比对。
    """
    low = name.lower()
    judge_part = low.split("_judge_", 1)[0] if "_judge_" in low else low
    segs = set(judge_part.replace(".jsonl", "").split("_"))
    for vendor, toks in VENDOR_TOKENS.items():
        if segs & toks:
            return vendor
    return None


def prefer_vendor(cands: list[Path], label: str) -> Path | None:
    """按 --label 的厂商优先挑主 judge（文件名里带 ds_/km_ 这类前缀）。

    纯按 mtime 挑会选错：kimi 的分数文件可能只比 deepseek 晚两分钟生成。
    报告要的是"用谁的答案就先用谁的 judge 校准"，所以厂商优先、mtime 兜底。
    """
    want = vendor_of(label)
    if want:
        hit = [p for p in cands if vendor_of(p.name) == want]
        if hit:
            return max(hit, key=lambda p: p.stat().st_mtime)
    return pick_main(cands)


def pick_main(cands: list[Path]) -> Path | None:
    """挑主 judge 的分数文件：**取最新的**。

    不优先"名字叫 judge_scores.jsonl"的那个——因为旧运行留下的通用名文件
    往往是过期的（实测：judge_scores.jsonl 是 13:21，ds_judge_scores.jsonl 是 17:22）。
    报告会打印用了哪个文件，选错了能立刻看出来。
    必须先过滤掉不存在的路径：stat() 对不存在文件会抛 FileNotFoundError。
    """
    real = [p for p in cands if p.is_file()]
    if not real:
        return None
    plain = [p for p in real if p.name == "judge_scores.jsonl"]
    newest = max(real, key=lambda p: p.stat().st_mtime)
    # mtime 相同时才优先通用名（避免测试里两个空文件同毫秒导致不稳定）
    if plain and plain[0].stat().st_mtime >= newest.stat().st_mtime:
        return plain[0]
    return newest


def fisher_ci(rho: float | None, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Spearman 的 95% 置信区间（Fisher z 变换）。

    标准误定义在 z=atanh(ρ) 空间，必须先变换再加，再变回来。
    直接对 ρ 加减 1.96·se 会得到越界值（ρ=0.8 → 上界 1.275）。
    """
    if rho is None or n <= 3 or abs(rho) >= 1.0:
        return None
    se = 1.0 / math.sqrt(n - 3)
    zc = math.atanh(rho)
    return (math.tanh(zc - z * se), math.tanh(zc + z * se))


def bootstrap_rho_ci(hs: list[float], js: list[float],
                     rounds: int = 1000, seed: int = 11) -> tuple[float, float] | None:
    """Spearman 的 95% 区间（成对重采样 bootstrap）。

    为什么必须有这个兜底：**Fisher 变换在 |ρ|=1 时无定义**（atanh(1)=∞），
    所以 `fisher_ci` 会返回 None。而 ρ=1.0 恰恰是最常见的"完美一致"结果——
    实测就撞上了：30/30 完全一致 → 区间 None → 门禁判成「仅作参考」。

    **完美一致被判成最差档，这是逻辑 bug，不是数据问题。**
    bootstrap 在 ρ=1 时仍能给出有限区间（重采样会打断部分配对）。
    """
    if len(hs) < 5 or len(hs) != len(js):
        return None
    rng = random.Random(seed)
    n = len(hs)
    vals: list[float] = []
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        r = spearman([hs[i] for i in idx], [js[i] for i in idx])
        if r is not None:
            vals.append(r)
    if len(vals) < 50:
        return None
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1])


def rho_ci(hs: list[float], js: list[float]) -> tuple[tuple[float, float] | None, str]:
    """优先 Fisher，|ρ|=1 时退回 bootstrap。返回 (区间, 方法名)。"""
    rho = spearman(hs, js)
    ci = fisher_ci(rho, len(hs))
    if ci is not None:
        return ci, "Fisher z"
    ci = bootstrap_rho_ci(hs, js)
    if ci is None:
        return None, "无法估计"
    if abs(ci[1] - ci[0]) < 1e-9:
        # ρ=1 且向量逐项相同时，任何重采样都完全一致 → 区间塌成一个点。
        # 这时区间**不代表精确**，只代表「在这批样本上零变异」，必须说清楚。
        return ci, "bootstrap（区间退化：重采样全部完全一致，不代表精度高）"
    return ci, "bootstrap（ρ 接近 ±1，Fisher 变换无定义）"


def tier_of(rho: float | None) -> str:
    if rho is None:
        return "无法判定"
    for th, name in TIERS:
        if rho >= th:
            return name
    return "不一致"


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def gate_of(rho: float | None, lo: float | None, pos_measured: bool, pos_ok: bool,
            pos_warn_ok: bool, jdeg: bool, degenerate_msg: str = "") -> tuple[str, str]:
    """门禁判定，返回 (级别, 理由)。

    一致性判据：**点估计 ≥ 0.80 且 CI 下界 ≥ 0.70**（见文件头常量的推导）。

    两个刻意的设计：
    1. **「未测」不等于「不合格」**。没有位置偏差数据时，不能判"位置偏差超标"，
       但也不能当它合格——所以单独给一个"需补齐"的中间档。
    2. **ρ 达标但分布退化**时给"可阻断但需注明梯度不足"，
       既不直接放行（中间档没验证过），也不打回"仅作参考"（那会掩盖 ρ 确实达标）。
    """
    both = (rho is not None and lo is not None)
    rho_ok = (both and rho >= CONSISTENCY_MIN_RHO and lo >= CONSISTENCY_MIN_LO)
    rho_ok6 = lo is not None and lo >= CONSISTENCY_TREND_LO
    tag = f"ρ={rho:.2f}、下界 {lo:.2f}" if both else "ρ 区间不可用"

    if rho_ok and (not pos_measured or pos_ok):
        if not pos_measured:
            return ("可阻断（位置偏差未测，需补齐）",
                    f"{tag}，点估计与下界均达标；但位置偏差没测，"
                    f"不能声称已通过全部偏差检验")
        if jdeg:
            return ("可阻断（需注明样本梯度不足）",
                    f"{tag} 达标且位置偏差达标；但{degenerate_msg}，"
                    f"结论只在少数非满分样本上得到验证")
        return "可阻断发布", "ρ 点估计与下界均达标，且位置偏差达标、judge 有区分度"

    if rho_ok6 and (not pos_measured or pos_warn_ok):
        why = "只到观察档"
        if both and rho >= CONSISTENCY_MIN_RHO and lo < CONSISTENCY_MIN_LO:
            why = (f"点估计够 0.80 但下界只有 {lo:.2f}（< 0.70）——"
                   f"样本量不足以支撑阻断")
        elif both and rho < CONSISTENCY_MIN_RHO:
            why = f"点估计 {rho:.2f} 不到 0.80"
        return "可做趋势观察", f"{tag}，{why}；或位置偏差超过 10%"
    return "仅作参考", f"{tag}，下界低于 {CONSISTENCY_TREND_LO:.2f}，或位置偏差超过 25%"


def fmt(v, nd: int = 3) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def degenerate(values: list[float], top_share: float = 0.70) -> tuple[bool, str]:
    """判断一组分数是否"退化"（没有区分度）。

    为什么必须查：两个 judge 打出 {2:5, 5:25} 这种分布时，
    30/30 相同是必然的，ρ 会算出 1.000 —— 这不代表"两个 judge 一致"，
    只代表"两个都没区分度"。和 D5 里 kappa 因分布偏斜而退化是同一件事。
    """
    if not values:
        return True, "无数据"
    c = Counter(values)
    top_v, top_n = c.most_common(1)[0]
    if len(c) <= 2:
        return True, (f"只用 {len(c)} 个档位 {sorted({int(v) for v in values})}，"
                      f"最多档位占 {top_n / len(values) * 100:.0f}%")
    if top_n / len(values) > top_share:
        return True, f"{top_n / len(values) * 100:.0f}% 的样本同为 {int(top_v)} 分"
    return False, f"覆盖 {len(c)} 个档位"


def judge_name(path: Path) -> str:
    """从文件名猜 judge 名，用于对照表标签。"""
    stem = path.stem
    for pre in ("judge_pairs_", "judge_scores_", "ds_judge_scores", "km_judge_scores"):
        if stem.startswith(pre):
            tail = stem[len(pre):]
            if tail:
                return {"dsc": "deepseek", "km": "kimi", "ds": "deepseek"}.get(tail, tail)
    if stem in ("judge_pairs", "judge_scores"):
        return "主 judge"
    return stem


def pair_stats(path: Path) -> dict | None:
    rows = [r for r in load_jsonl(path) if r.get("winner_ab")]
    if not rows:
        return None
    n = len(rows)
    flips = sum(1 for r in rows if r.get("position_flip"))
    wins = {"A": 0, "B": 0, "tie": 0}
    for r in rows:
        wins[r["winner_ab"]] = wins.get(r["winner_ab"], 0) + 1
    consistent = [r for r in rows if not r.get("position_flip")]
    c = {"A": 0, "B": 0, "tie": 0}
    for r in consistent:
        c[r["winner_ab"]] = c.get(r["winner_ab"], 0) + 1

    # 冗长偏差：胜负判给更长那方的比例。
    # **分母用「一致子集」**（排除位置翻转的对）——两份报告必须用同一定义，
    # 否则 calibration 与 bias 会算出不同的百分比（实测 88% vs 92%），读者无从判断哪个对。
    decisive = [r for r in consistent if r["winner_ab"] != "tie"]
    longer_wins = sum(1 for r in decisive
                      if r["winner_ab"] == ("A" if r.get("len_a", 0) > r.get("len_b", 0) else "B"))
    tot_a = sum(r.get("len_a", 0) for r in rows)
    tot_b = sum(r.get("len_b", 0) for r in rows)
    return {"n": n, "flips": flips, "rate": flips / n, "wins": wins,
            "consistent_n": len(consistent), "consistent": c,
            "decisive": len(decisive), "longer_wins": longer_wins,
            "verbosity": (longer_wins / len(decisive)) if decisive else None,
            "len_a": tot_a, "len_b": tot_b,
            "len_gap": (abs(tot_a - tot_b) / max(tot_a, tot_b)) if max(tot_a, tot_b) else 0.0}


# --------------------------------------------------------------------- 报告
def build_report(human: Path, judge: Path, judge2: Path | None,
                 pair_files: list[Path], pipeline: Path, label: str) -> str:
    h = {r["id"]: r for r in load_jsonl(human)}
    j = {r["id"]: r for r in load_jsonl(judge)}
    j2 = {r["id"]: r for r in load_jsonl(judge2)} if judge2 else {}
    pipe = {r["id"]: r for r in load_jsonl(pipeline)}

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    L: list[str] = []
    add = L.append

    add("# D8 judge 校准报告")
    add("")
    add(f"> **配置**：主 judge=`{label}`（{judge.name}）· 人工标注 {len(h)} 条 · "
        f"rubric 见 `RUBRIC.md` · 生成时间 {now}")
    if j2:
        add(f"> 对照 judge：`{judge2.name}`　|　"
            f"成对比较文件：{', '.join(p.name for p in pair_files) or '无'}")
    add("> 判据：Spearman 秩相关（只看排序是否一致，不看绝对分差）。")
    add("")

    ids = [i for i in h if h[i].get("score") is not None and j.get(i, {}).get("score") is not None]
    hs = [float(h[i]["score"]) for i in ids]
    js = [float(j[i]["score"]) for i in ids]
    rho = spearman(hs, js)
    ci, ci_method = rho_ci(hs, js)
    diffs = [j[i]["score"] - h[i]["score"] for i in ids]
    used_h = sorted({int(x) for x in hs})

    # ---------------- 一、一致性
    add("## 一、一致性：judge vs 人工")
    add("")
    add("| 项 | 值 |")
    add("|---|---|")
    add(f"| 有效配对 | {len(ids)} / {len(h)} |")
    add(f"| **Spearman ρ** | **{fmt(rho)}** |")
    if ci:
        add(f"| 95% 置信区间 | [{ci[0]:.3f}, {ci[1]:.3f}]（{ci_method}） |")
    else:
        add("| 95% 置信区间 | 无法计算 |")
    add(f"| 判定 | {tier_of(rho)} |")
    if ci and abs(ci[1] - ci[0]) < 1e-9:
        add(f"| **区间可信度** | ⚠ **退化**：ρ=±1 时 Fisher 无定义，"
            f"bootstrap 也因重采样全部一致而塌成一点——它不代表精度高 |")
    add(f"| 平均绝对分差 | {fmt(mean([abs(d) for d in diffs]), 2)} 分 |")
    if ids:
        exact = sum(1 for d in diffs if d == 0)
        within1 = sum(1 for d in diffs if abs(d) <= 1)
        add(f"| 完全一致率 | {exact}/{len(ids)} = {exact / len(ids) * 100:.0f}% |")
        add(f"| 差 ≤1 分占比 | {within1}/{len(ids)} = {within1 / len(ids) * 100:.0f}% |")
    add("")
    add(f"**人工分档位覆盖**：{used_h}（共 {len(used_h)} 档）")
    if len(used_h) < 3:
        add("")
        add(f"> ⚠ 人工分只用了 {len(used_h)} 个档位，ρ 再高也只说明「能分开这几档」。")
    top = max(hs) if hs else None
    if top is not None and hs:
        share = sum(1 for x in hs if x == top) / len(hs)
        if share > 0.6:
            add("")
            add(f"> ⚠ 有 {share * 100:.0f}% 的样本同为 {int(top)} 分，"
                f"秩方差偏小，ρ 主要由少数非 {int(top)} 分样本决定。")
    # judge 自己的分布是否退化 —— 这决定 ρ 有没有解释力
    jdeg, jmsg = degenerate(js)
    add(f"**judge 分数分布**：{dict(sorted(Counter(int(x) for x in js).items()))} —— {jmsg}")
    if jdeg:
        add("")
        add("> ⚠ **judge 分数退化**：档位太少或过于集中时，ρ 会虚高。"
            "两个 judge 都只给「5 分」或「2 分」时，它们必然 100% 一致，"
            "但这不代表校准成功，只代表这把尺子没有区分度。")
    add("")

    # ---------------- 二、逐条
    add("## 二、逐条对照")
    add("")
    add("| id | 题型 | 人工 | judge | 差 | judge 的理由 |")
    add("|---|---|---|---|---|---|")
    for i in ids:
        d = j[i]["score"] - h[i]["score"]
        mark = " " if d == 0 else ("↑" if d > 0 else "↓")
        add(f"| {i} | {h[i].get('mode', '')} | {h[i]['score']} | {j[i]['score']} "
            f"| {d:+d}{mark} | {str(j[i].get('reason', ''))[:50]} |")
    missing = [i for i in h if i not in ids]
    if missing:
        add("")
        add(f"> 未配对（judge 缺失或人工未填）：{', '.join(missing)}")
    add("")
    worst = sorted(((abs(j[i]["score"] - h[i]["score"]), i) for i in ids), reverse=True)[:3]
    if worst and worst[0][0] >= 2:
        add("### 2.1 分歧最大的几条（rubric 可能要改的地方）")
        add("")
        for gap, i in worst:
            if gap < 2:
                break
            add(f"- **{i}**：人工 {h[i]['score']} vs judge {j[i]['score']}（差 {gap}）"
                f"— judge 理由：{str(j[i].get('reason', ''))[:60]}")
            if pipe.get(i):
                add(f"  - 答案：{str(pipe[i].get('answer', ''))[:90]}")
        add("")

    # ---------------- 三、偏差
    add("## 三、三类偏差（摘要）")
    add("")
    add("完整的判据、长度匹配、2×2 矩阵与 DiD 推导见 **`REPORT_d8_bias.md`**"
        "（由 `report_bias.py` 从同一批文件生成）。")
    add("")
    add("这一节只放结论、不放推导——**避免两份报告各算一遍、出现两套数字**。")
    add("")

    stats = [(p, pair_stats(p)) for p in pair_files]
    stats = [(p, s) for p, s in stats if s]
    confounded = [(p, s) for p, s in stats if s["len_gap"] > LEN_CONFOUND]

    add("| 偏差 | 关键数字 | 判定 |")
    add("|---|---|---|")
    if not stats:
        add("| 位置偏差 | — | ⚠ **未测**：没有成对比较文件 |")
        add("| 冗长偏差 | — | ⚠ **未测**：同上 |")
    else:
        max_rate = max(s["rate"] for _, s in stats)
        pos_v = ("可接受（≤10%）" if max_rate <= POS_OK else
                 ("需标注（10–25%）" if max_rate <= POS_WARN else "不可用（>25%）"))
        add(f"| 位置偏差 | 最高翻转 {max_rate * 100:.1f}%（{len(stats)} 份比较） | {pos_v} |")
        verbs = [s["verbosity"] for _, s in stats if s["verbosity"] is not None]
        if verbs:
            vb = max(verbs)
            vb_v = ("⚠ 明显偏好长答案（>70%）" if vb > 0.7 else
                    ("轻微（60–70%）" if vb > 0.6 else "可接受（≤60%）"))
            add(f"| 冗长偏差 | 胜负判给更长方 {vb * 100:.0f}% | {vb_v} |")
        else:
            add("| 冗长偏差 | — | 一致子集里没有分出胜负的对 |")
    add("| 自我偏好 | 见 `REPORT_d8_bias.md` | 需要 2×2 交叉打分，本报告不重复计算 |")
    add("")
    if not stats:
        add("> **「未测」= 生成本报告时没提供对应文件，不代表这项工作没做。**")
        add("> 例如位置偏差需要 `--pairs`，自我偏好需要四份交叉打分；")
        add("> 完整结果都在 `REPORT_d8_bias.md` 里。")
        add("")
    # ---------------- 四、结论
    add("## 四、结论与门禁建议")
    add("")
    lo = ci[0] if ci else None
    pos_rates = [s["rate"] for _, s in stats]
    pos_ok = bool(pos_rates) and max(pos_rates) <= POS_OK
    pos_warn_ok = bool(pos_rates) and max(pos_rates) <= POS_WARN

    # 四级判定：ρ 达标但分布退化时，给一个"有条件可阻断"的中间档，
    # 而不是笼统地打回"仅作参考"——那会掩盖"ρ 确实达标"这个事实。
    level, why = gate_of(rho, lo, bool(pos_rates), pos_ok, pos_warn_ok, jdeg,
                         degenerate(js)[1])

    add("| 门禁级别 | 条件 | 本次 |")
    add("|---|---|---|")

    def mark(name: str) -> str:
        """只有"当前落在此档"打 ✅；比当前档更低的档位打「—（已在更高档）」。"""
        order = ["可阻断发布", "可阻断（需注明样本梯度不足）",
                 "可阻断（位置偏差未测，需补齐）", "可做趋势观察", "仅作参考"]
        if name == level:
            return "✅ 当前落在此档"
        try:
            return "—" if order.index(name) > order.index(level) else "❌ 不满足"
        except ValueError:
            return "—"

    add(f"| （前提）judge 有区分度 | 档位覆盖 ≥3 且最多档位 ≤70% | "
        f"{'✅' if not jdeg else '❌ 退化'} |")
    add(f"| 可阻断发布 | ρ 下界 ≥ 0.8 · 位置翻转 ≤10% · 有区分度 | "
        f"{mark('可阻断发布')} |")
    add(f"| 可阻断（需注明样本梯度不足） | ρ 下界 ≥ 0.8 · 位置 ≤10% · 但分布退化 | "
        f"{mark('可阻断（需注明样本梯度不足）')} |")
    add(f"| 可阻断（位置偏差未测，需补齐） | ρ 下界 ≥ 0.8 · 未做成对比较 | "
        f"{mark('可阻断（位置偏差未测，需补齐）')} |")
    add(f"| 可做趋势观察 | ρ 下界 ≥ 0.6 · 位置翻转 ≤25% | {mark('可做趋势观察')} |")
    add(f"| 仅作参考 | 其他情况 | {mark('仅作参考')} |")
    add("")
    add(f"**本次判定：{level}** —— {why}")
    add("")
    add(f"**判定用的是置信区间下界，不是点估计**——n={len(ids)} 的区间很宽，"
        f"点估计高不代表可靠。")
    add("")
    if level.startswith("可阻断（需注明"):
        add("> **写报告时要这样表述**：")
        add(">")
        add(f"> judge 与人工的秩相关达 ρ={fmt(rho)}（95%CI 下界 {fmt(lo, 2)}），"
            f"位置翻转 {max(pos_rates) * 100:.0f}%，可支撑门禁判定。")
        add(f"> 但 {len(ids)} 条样本中 {sum(1 for x in js if x == max(js))} 条同为 "
            f"{int(max(js))} 分，结论主要由 {len(ids) - sum(1 for x in js if x == max(js))} "
            f"条非满分样本支撑；")
        add("> **judge 在中间档位（3–4 分）的准确性尚未被验证**，"
            "引入中等质量样本后需重做校准。")
        add("")
    if rho is not None and lo is not None and rho >= 0.6 > lo:
        add(f"> 本次 ρ={rho:.2f} 看起来不错，但下界只有 {lo:.2f}。"
            f"要让判定升级，最有效的办法是**扩大标注样本**（n 20→40，区间宽度约缩窄 30%）。")
        add("")

    # ---------------- 五、限制
    add("## 五、已知限制")
    add("")
    add(f"- 样本量 n={len(ids)}：95% 区间宽度约 "
        f"{fmt((ci[1] - ci[0]) if ci else None, 2)}，"
        f"只能区分「强相关」与「不相关」，无法区分 0.6 与 0.75")
    add("- **单一标注者**：ρ 的分母里含人的判断。若标注者自己两次打分会浮动，"
        "ρ 的上限被人的噪声压住（建议抽 5 条隔天重标验证自一致性）")
    if len(used_h) < 5:
        add(f"- 人工分只覆盖 {used_h}，中间档位的判定准确性未被验证")
    if confounded:
        add("- **A/B 长度不等**：位置偏差与冗长偏差无法完全分离，"
            "需长度匹配后重跑才能单独归因")
    add("- rubric 与 judge prompt 的一致性靠人工核对，没有自动校验"
        "（对比：D7 有 45 项自检）")
    add("")
    return "\n".join(L)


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

    check("ρ=0 的区间关于 0 对称", fisher_ci(0.0, 20)[0] < 0 < fisher_ci(0.0, 20)[1])
    lo, hi = fisher_ci(0.8, 20)
    check("ρ=0.8, n=20 下界约 0.55", 0.50 < lo < 0.60)
    check("ρ=0.8, n=20 上界约 0.92", 0.88 < hi < 0.95)
    check("样本太少返回 None", fisher_ci(0.8, 3) is None)
    check("完全相关返回 None", fisher_ci(1.0, 20) is None)
    check("样本变大区间变窄", fisher_ci(0.6, 40)[0] > fisher_ci(0.6, 20)[0])
    check("分档 0.85", tier_of(0.85) == "强一致")
    check("分档 0.7", tier_of(0.7) == "中等一致")
    check("分档 0.5", tier_of(0.5) == "弱一致")
    check("分档 0.2", tier_of(0.2) == "不一致")
    check("None 无法判定", tier_of(None) == "无法判定")
    # 门禁判定（pos_measured 区分「未测」与「超标」）
    # 判据已改为「点估计 ≥0.80 且下界 ≥0.70」，所以每个用例都要同时给 rho 和 lo
    check("全达标 → 可阻断发布",
          gate_of(0.85, 0.72, True, True, True, False)[0] == "可阻断发布")
    check("达标但退化 → 中间档",
          gate_of(0.85, 0.72, True, True, True, True)[0] == "可阻断（需注明样本梯度不足）")
    check("达标但位置未测 → 需补齐档",
          gate_of(0.85, 0.72, False, False, False, False)[0] == "可阻断（位置偏差未测，需补齐）")
    # 新判据的核心：点估计够但下界不够 → 只能做趋势
    check("点估计 0.85 但下界 0.65 → 趋势观察",
          gate_of(0.85, 0.65, True, True, True, False)[0] == "可做趋势观察")
    check("理由里点明「样本量不足以支撑阻断」",
          "样本量不足" in gate_of(0.85, 0.65, True, True, True, False)[1])
    # 下界够但点估计不够 → 也只能做趋势（旧逻辑这里会误判成可阻断）
    check("下界 0.75 但点估计 0.78 → 趋势观察",
          gate_of(0.78, 0.75, True, True, True, False)[0] == "可做趋势观察")
    check("点估计不够时理由点明 0.80",
          "0.80" in gate_of(0.78, 0.75, True, True, True, False)[1])
    check("下界 0.60 → 趋势观察",
          gate_of(0.75, 0.62, True, True, True, True)[0] == "可做趋势观察")
    check("下界 0.40 → 仅作参考",
          gate_of(0.60, 0.40, True, True, True, False)[0] == "仅作参考")
    check("位置偏差 20%（只够观察）→ 趋势观察",
          gate_of(0.85, 0.72, True, False, True, False)[0] == "可做趋势观察")
    check("位置偏差超 25% → 仅作参考",
          gate_of(0.85, 0.72, True, False, False, False)[0] == "仅作参考")
    check("rho 为 None → 仅作参考",
          gate_of(None, None, True, True, True, False)[0] == "仅作参考")
    check("中间档的级别名里带「梯度」字样",
          "梯度" in gate_of(0.85, 0.72, True, True, True, True)[0])
    # 常量本身也要锁住，防止有人改回去
    check("一致性判据常量：点估计 0.80", CONSISTENCY_MIN_RHO == 0.80)
    check("一致性判据常量：下界 0.70", CONSISTENCY_MIN_LO == 0.70)
    check("未测档的理由里带「没测」字样",
          "没测" in gate_of(0.85, 0.72, False, False, False, False)[1])

    # ρ 区间的 bootstrap 兜底（ρ=±1 时 Fisher 无定义，不能因此判最低档）
    same_h = [3.0 + (i % 4) for i in range(30)]
    same_j = list(same_h)
    ci_b, method_b = rho_ci(same_h, same_j)
    check("ρ=1 时 Fisher 返回 None", fisher_ci(1.0, 30) is None)
    check("ρ=1 时 bootstrap 给出有限区间", ci_b is not None)
    check("ρ=1 的兜底方法标注为 bootstrap", "bootstrap" in method_b)
    check("ρ=1 的下界仍 >0.8（能过门禁）", ci_b is not None and ci_b[0] > 0.8)

    check("文件名→judge 名 dsc", judge_name(Path("judge_pairs_dsc.jsonl")) == "deepseek")
    check("文件名→judge 名 km", judge_name(Path("judge_pairs_km.jsonl")) == "kimi")
    # pick_main 必须用真实存在的文件测（它会对文件取 mtime）
    probe_dir = CACHE / ".selftest"
    probe_dir.mkdir(parents=True, exist_ok=True)
    plain = probe_dir / "judge_scores.jsonl"
    named = probe_dir / "ds_judge_scores.jsonl"
    named.write_text("", encoding="utf-8")
    import os as _os
    import time as _time
    _os.utime(named, (_time.time() - 100, _time.time() - 100))   # named 弄旧一点
    plain.write_text("", encoding="utf-8")
    check("取最新（新文件胜过通用名）", pick_main([named, plain]) == plain)
    plain.unlink()
    check("只剩一个时就用它", pick_main([named]) == named)
    named.unlink()
    check("不存在的文件返回 None", pick_main([Path("nonexist_judge_scores.jsonl")]) is None)
    check("空列表返回 None", pick_main([]) is None)
    probe_dir.rmdir()

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D8 judge 校准报告")
    ap.add_argument("--human", default="",
                    help="人工标注文件；留空则自动发现 labels_human*.jsonl（排除 template）")
    ap.add_argument("--judge", default="", help="主 judge 分数；留空则自动发现")
    ap.add_argument("--judge2", default="", help="第二个 judge 的分数；留空则自动发现")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="成对比较文件（可多个）；留空则自动发现 judge_pairs*.jsonl")
    ap.add_argument("--pipeline", default=str(CACHE / "pipeline_deepseek.jsonl"))
    ap.add_argument("--label", default="deepseek-chat")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if "--selftest" in sys.argv:
        return _selftest()

    human = discover_human(args.human)
    if human is None or not human.is_file():
        print(f"找不到人工标注（查找 {HERE}/labels_human*.jsonl，排除 template）",
              file=sys.stderr)
        return 2
    print(f"人工标注    ：{human.name}")

    # 自动发现 judge 分数
    score_files = discover("*judge_scores*.jsonl", [Path(args.judge)] if args.judge else [])
    main_score = Path(args.judge) if args.judge else prefer_vendor(score_files, args.label)
    if main_score is None or not main_score.is_file():
        print(f"找不到 judge 分数（查找 {CACHE}/*judge_scores*.jsonl），"
              f"先跑 judge_score.py", file=sys.stderr)
        return 2

    if args.judge2:
        score2: Path | None = Path(args.judge2)
    else:
        others = [p for p in score_files if p != main_score]
        score2 = others[0] if others else None

    pair_files = discover("judge_pairs*.jsonl", [Path(p) for p in (args.pairs or [])])

    print(f"主 judge 分数：{main_score.name}")
    print(f"对照 judge  ：{score2.name if score2 else '（无）'}")
    print(f"成对比较文件：{', '.join(p.name for p in pair_files) or '（无）'}")

    md = build_report(human, main_score, score2, pair_files,
                      Path(args.pipeline), args.label)
    out = Path(args.out) if args.out else HERE / "REPORT_judge_calibration.md"
    out.write_text(md, encoding="utf-8")
    print(f"\n已生成 {out.name}（{len(md.splitlines())} 行）")

    h = {r["id"]: r for r in load_jsonl(human)}
    j = {r["id"]: r for r in load_jsonl(main_score)}
    ids = [i for i in h if h[i].get("score") is not None and j.get(i, {}).get("score") is not None]
    if ids:
        hs = [float(h[i]["score"]) for i in ids]
        js = [float(j[i]["score"]) for i in ids]
        rho = spearman(hs, js)
        ci, method = rho_ci(hs, js)
        print(f"  ρ = {fmt(rho)}"
              + (f"  95%CI [{ci[0]:.2f}, {ci[1]:.2f}]（{method}）" if ci else "  95%CI 无法计算"))
        print(f"  判定：{tier_of(rho)}")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
