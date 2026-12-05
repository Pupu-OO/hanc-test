# -*- coding: utf-8 -*-
"""D9：门禁执行器——读规则 + 读分数，判定通过 / 阻断。

它回答的问题
    这次跑分，该不该拦这个 PR？

它**不回答**的问题
    阈值该定多少 —— 那是 `noise_band.py` 的活。
    本脚本只负责"拿事先定好的规则去判"，不现场改规则。

为什么要把"定规则"和"执行规则"分开
    如果脚本自己算阈值，就等于"看到结果再定标准"，那是 p-hacking。
    规则写进 `gate_rules.yaml`、提交进仓库、PR 里只读不写，
    这样"这次为什么被拦"才可复现、可追责。

退出码（CI 靠它判断）
    0  全部通过
    1  触发硬门禁（action: block）
    2  配置或数据有问题（文件缺失、字段不对）
    软门禁（action: warn）不影响退出码，只在输出里标 ⚠。

用法
    python gate_check.py --rules gate_rules.yaml \
        --scores .cache/judge_scores_pr.jsonl \
        --pipeline .cache/pipeline_pr.jsonl

    可选 --pairs .cache/pairs_pr.jsonl   # 有的话会检查位置翻转率
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent


# --------------------------------------------------------------------- 读文件
def load_rules(path: Path) -> dict:
    """支持 .json（标准库）和 .yaml（需要 pyyaml）。"""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise SystemExit(
                f"读取 {path.name} 需要 pyyaml：\n"
                f"  uv add pyyaml\n"
                f"或者把规则改成 .json（结构完全一样）")
        return yaml.safe_load(text)
    return json.loads(text)


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            from judge_score import split_json_objects
            rows.extend(split_json_objects(line))
    return rows


# --------------------------------------------------------------------- 判定
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def parse_cmp(spec) -> tuple[str, float]:
    """把 ">= 4" / ">4" / 4 这类写法统一成 (运算符, 数值)。

    为什么需要：yaml 里写 `score: ">= 4"` 比写 `score: 4` 更清楚，
    但读取时要能把比较式拆开。默认按 `>=` 处理纯数字。
    """
    if isinstance(spec, (int, float)):
        return (">=", float(spec))
    s = str(spec).strip().replace(" ", "")
    for op in (">=", "<=", "==", "!=", ">", "<"):
        if s.startswith(op):
            return (op, float(s[len(op):]))
    return (">=", float(s))


def cmp_ok(value: float, op: str, target: float) -> bool:
    return {
        ">=": value >= target, "<=": value <= target,
        "==": value == target, "!=": value != target,
        ">": value > target, "<": value < target,
    }[op]


def evaluate(rules: dict, score_rows: list[dict],
             pair_rows: list[dict] | None = None,
             metric_rows: list[dict] | None = None) -> dict:
    """按规则逐条判定，返回 {checks, blocked, warnings}。

    注意数据来自**两个不同文件**：
        score_rows   judge_score.py 产的 1–5 分 → 判通过条数
        metric_rows  run.py 产的 RAGAS 四指标   → 判连续阈值
    混在一个文件里是错的（它们的 id 集合、有效样本数都不同）。
    """
    checks: list[dict] = []
    warnings: list[str] = []
    n = len(score_rows)

    # ---- 样本量检查（样本量变了，噪声和阈值都得重算）
    want_n = (rules.get("meta") or {}).get("noise_estimated_at_n")
    if want_n and n != want_n:
        warnings.append(
            f"样本量变了：阈值是在 n={want_n} 上估的，实际 n={n}。"
            f"最小可检测差异会变，**必须重跑 noise_band.py 重算阈值**。")

    # ---- 连续指标
    for m in rules.get("metrics") or []:
        name = m.get("name", "")
        action = m.get("action", "block")
        # `score` 字段在 judge_scores_*.jsonl 里，其余 RAGAS 指标在 scores_*.jsonl 里。
        # 不按名字路由的话，加一条 `- name: score` 会让它去 RAGAS 文件里找 score，
        # 永远找不到 → 永远判 ❌ → 门禁每天都在拦自己。
        if name == "score":
            src = score_rows
            if not src:
                checks.append({"name": name, "kind": "metric", "ok": True,
                               "action": "skip", "value": None,
                               "detail": "score 来自 --scores，但该文件为空"})
                continue
        else:
            if metric_rows is None:
                checks.append({"name": name, "kind": "metric", "ok": True,
                               "action": "skip", "value": None,
                               "detail": "未提供 --metrics（RAGAS 指标文件），跳过"})
                continue
            src = metric_rows
        vals = [float(r[name]) for r in src if r.get(name) is not None]
        if not vals:
            checks.append({"name": name, "kind": "metric", "ok": False,
                           "action": action, "value": None,
                           "detail": "没有任何有效值（全为 None）"})
            continue
        val = mean(vals)
        th = m.get("threshold")
        if th is None:
            # 明确声明「本指标不做连续阈值判定」（如 faithfulness 饱和）
            checks.append({"name": name, "kind": "metric", "ok": True,
                           "action": "skip", "value": val,
                           "detail": f"threshold=null，跳过连续判定"
                                     f"（fallback: {m.get('fallback', '无')}）"})
            continue
        ok = val >= float(th)
        # 配置自检：阈值不能高于基线。高于的话，基线自己都过不了这条门禁。
        # 实测坑：baseline=0.757 用 round 取两位会变成 0.76，比基线还大。
        bl = m.get("baseline")
        if bl is not None and float(th) > float(bl) + 1e-9:
            warnings.append(
                f"{name}: threshold {float(th):.2f} > baseline {float(bl):.3f} —— "
                f"**基线自己都过不了这条门禁**，配置有误（应该用 floor 而不是 round）")
        checks.append({"name": name, "kind": "metric", "ok": ok,
                       "action": action, "value": val, "threshold": float(th),
                       "detail": f"{val:.3f} vs 阈值 {float(th):.2f}"
                                 f"（基线 {bl} − 噪声 {m.get('noise')}）"})

    # ---- 通过条数（分布退化时唯一有效的判据）
    pc = rules.get("pass_criteria") or {}
    if pc.get("score") is not None:
        op, pass_score = parse_cmp(pc["score"])
        k = sum(1 for r in score_rows
                if r.get("score") is not None
                and cmp_ok(float(r["score"]), op, pass_score))
        min_k = pc.get("min_pass_count")
        lo, hi = wilson_ci(k, n) if n else (0.0, 1.0)
        ok = (min_k is None) or (k >= int(min_k))
        checks.append({
            "name": f"通过条数（score {op} {pass_score:g}）", "kind": "pass_count",
            "ok": ok, "action": "block", "value": k,
            "threshold": int(min_k) if min_k is not None else None,
            "detail": f"{k}/{n} = {k / n * 100 if n else 0:.0f}%"
                      f"（Wilson [{lo * 100:.0f}%, {hi * 100:.0f}%]）"
                      + (f"，阈值 ≥{min_k} 条" if min_k is not None else "，未设条数阈值"),
        })

    # ---- 成对比较（位置翻转率）
    pw = rules.get("pairwise") or {}
    if pw.get("enabled") and pair_rows is not None:
        usable = [r for r in pair_rows if r.get("winner_ab")]
        max_flip = float(pw.get("max_flip_rate", 0.10))
        flip_action = pw.get("on_flip_exceed", "warn")   # 默认只警告
        min_pairs = int(pw.get("min_pairs", 12))
        if not usable:
            checks.append({"name": "成对比较", "kind": "pairwise", "ok": False,
                           "action": "warn", "value": 0,
                           "detail": "没有可用的成对结果"})
        else:
            flips = sum(1 for r in usable if r.get("position_flip"))
            rate = flips / len(usable)
            consistent = len(usable) - flips
            ok_flip = rate <= max_flip
            ok_pairs = consistent >= min_pairs
            checks.append({
                "name": "位置翻转率", "kind": "pairwise",
                "ok": ok_flip, "action": flip_action, "value": rate,
                "threshold": max_flip,
                # 翻转率高 = 这次比较不可信，不是模型变差 → 默认只警告 + 建议重跑
                "detail": f"{flips}/{len(usable)} = {rate * 100:.1f}%"
                          f"（阈值 ≤{max_flip * 100:.0f}%）"
                          + ("，judge 不稳 → 结论不可信，建议重跑而非拦 PR"
                             if not ok_flip else ""),
            })
            checks.append({
                "name": "一致子集对数", "kind": "pairwise",
                "ok": ok_pairs, "action": "warn", "value": consistent,
                "threshold": min_pairs,
                "detail": f"{consistent} 对（建议 ≥{min_pairs}，否则结论不稳）",
            })
    elif pw.get("enabled"):
        warnings.append("pairwise.enabled=true 但没传 --pairs，位置偏差未检查")

    blocked = any(not c["ok"] and c["action"] == "block" for c in checks)
    return {"checks": checks, "blocked": blocked, "warnings": warnings, "n": n}


def bootstrap_diff_ci(diffs: list[float], n_boot: int = 2000,
                      seed: int = 0, alpha: float = 0.05):
    """配对差值的 bootstrap 均值置信区间，返回 (mean, lo, hi)。

    为什么用配对差值而不是两批独立均值：
        同一批题的两个版本相减，题目难度在差里抵消，
        剩下的波动只来自「这次改动」和「judge 抖动」，
        标准误通常比「题间差异」小一个量级。

    为什么用 bootstrap 而不是 t 检验：
        指标取值有界（0–1）且常出现并列（很多 1.000），
        近似正态的假设不成立。bootstrap 不要求分布形状。
    """
    if not diffs:
        return None, None, None
    import random
    rng = random.Random(seed)
    n = len(diffs)
    m = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[max(0, int(alpha / 2 * n_boot))]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot) - 1)]
    return m, lo, hi


PAIRED_MIN_PAIRS = 8       # 少于 8 对，bootstrap CI 不稳，只记 skip


def _model_guard(cur_rows: list[dict], base_rows: list[dict]) -> dict | None:
    """基线与当前的 judge 模型是否可比。

    为什么必须先校验：
        配对差值的全部意义是「同一道题、同一个判分标准下的变化」。
        如果 judge 换了模型，Δ 里就混进了「两个模型的打分尺度差异」，
        此时报「显著下降」是错的 —— 可能是新模型整体更严。

    返回 None 表示可比；否则返回一条 check（action=skip），配对判定直接跳过。
    """
    cur = {str(r.get("judge_model")) for r in cur_rows if r.get("judge_model")}
    bas = {str(r.get("judge_model")) for r in base_rows if r.get("judge_model")}

    if not bas:
        return {"name": "配对·前置校验", "kind": "paired", "ok": True,
                "action": "skip", "value": None, "threshold": None,
                "detail": "基线没有 judge_model 字段（旧版产物），无法校验模型一致性"
                          "；建议用当前 judge 重跑一次基线"}
    if not cur:
        return {"name": "配对·前置校验", "kind": "paired", "ok": True,
                "action": "skip", "value": None, "threshold": None,
                "detail": "当前产物没有 judge_model 字段，无法校验模型一致性"}
    if cur != bas:
        return {"name": "配对·前置校验", "kind": "paired", "ok": False,
                "action": "warn", "value": None, "threshold": None,
                "detail": f"judge 模型不同：基线 {sorted(bas)} vs 当前 {sorted(cur)}"
                          f" → **差值不可比，已跳过配对判定**"
                          f"（先用同一模型重跑基线）"}
    return None


def paired_checks(rules: dict, cur_rows: list[dict], base_rows: list[dict],
                  score_file: bool) -> list[dict]:
    """逐题配对差值判据。返回 check 列表。

    参数 score_file：
        True  = 处理 `score`（来自 judge_scores_*.jsonl）
        False = 处理 RAGAS 指标（来自 scores_*.jsonl）

    判定口径（关键）：
        CI 上界 < 0  → 显著下降 → 按该指标的 action 处理（block / warn）
        CI 下界 > 0  → 显著提升 → ✅（记录改善，不阻断）
        CI 含 0      → 无显著变化 → ✅
    """
    out: list[dict] = []
    if not base_rows:
        return out
    guard = _model_guard(cur_rows, base_rows)
    if guard is not None:
        return [guard]
    bmap = {r["id"]: r for r in base_rows if r.get("id")}

    for m in rules.get("metrics") or []:
        name = m.get("name", "")
        is_score = (name == "score")
        if is_score != score_file:
            continue

        pairs = []
        for r in cur_rows:
            i = r.get("id")
            if i is None or i not in bmap:
                continue
            cv, bv = r.get(name), bmap[i].get(name)
            if cv is None or bv is None:
                continue
            pairs.append(float(cv) - float(bv))

        if len(pairs) < PAIRED_MIN_PAIRS:
            out.append({"name": f"配对·{name}", "kind": "paired", "ok": True,
                        "action": "skip", "value": None, "threshold": 0.0,
                        "detail": f"只有 {len(pairs)} 对可比样本"
                                  f"（需 ≥{PAIRED_MIN_PAIRS}），跳过配对判定"})
            continue

        mean, lo, hi = bootstrap_diff_ci(pairs)
        action = m.get("action", "block")
        ok = hi >= 0.0                       # 上界不为负 = 没有显著下降
        if hi < 0:
            verdict = "显著下降"
        elif lo > 0:
            verdict = "显著提升"
        else:
            verdict = "无显著变化"
        out.append({
            "name": f"配对·{name}", "kind": "paired",
            "ok": ok, "action": action, "value": mean, "threshold": 0.0,
            "detail": f"Δ={mean:+.3f}，95% CI [{lo:+.3f}, {hi:+.3f}]，"
                      f"n={len(pairs)} 对 → {verdict}"
                      + ("；**题目难度已抵消，这是本次改动造成的真实变化**"
                         if action == "block" else ""),
        })
    return out


def render(result: dict, mode: str = "regression") -> str:
    L: list[str] = []
    add = L.append
    add(f"> 模式：{'故障注入（期望被拦）' if mode == 'fault' else '回归（期望通过）'}")
    add("")
    add("| 检查项 | 值 | 阈值 | 判定 | 说明 |")
    add("|---|---|---|---|---|")
    for c in result["checks"]:
        mark = ("—" if c["action"] == "skip" else
                ("✅" if c["ok"] else
                 ("❌" if c["action"] == "block" else "⚠")))
        val = "—" if c["value"] is None else (
            f"{c['value']:.3f}" if isinstance(c["value"], float) else str(c["value"]))
        th = c.get("threshold")
        th_s = "—" if th is None else (
            f"{th:.2f}" if isinstance(th, float) else str(th))
        add(f"| {c['name']} | {val} | {th_s} | {mark} | {c['detail']} |")
    add("")
    for w in result["warnings"]:
        add(f"> ⚠ {w}")
    if result["warnings"]:
        add("")
    if mode == "fault":
        add(f"**判定：{'✅ 拦住了（阳性对照通过）' if result['blocked'] else '❌ 漏报（故障没被拦住）'}**")
    else:
        add(f"**判定：{'❌ 阻断（触发硬门禁）' if result['blocked'] else '✅ 通过'}**")
    add("")
    return "\n".join(L)


def _force_utf8() -> None:
    """把 stdout/stderr 切到 UTF-8。

    为什么必须有：Windows 下把输出重定向到文件时，默认编码是 GBK，
    而报告里的 ✅ ❌ ⚠ — 都不在 GBK 里 → UnicodeEncodeError → 进程退出码 1。
    在 fault 模式下这个 1 会被误读成「门禁漏报」，其实门禁判对了。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8()
    ap = argparse.ArgumentParser(description="D9 门禁执行器")
    ap.add_argument("--mode", choices=["regression", "fault"], default="regression",
                    help="regression=期望通过；fault=期望被拦（测门禁灵敏度）")
    ap.add_argument("--rules", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--metrics", default="",
                    help="RAGAS 四指标文件（run.py 产出，与 --scores 分开）")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--pipeline", default="", help="仅用于校验样本量是否对得上")
    # ↓ 配对差值判据：传入**基线版本**的产物，就能算「同一道题掉了多少」
    ap.add_argument("--baseline-scores", default="",
                    help="基线版本的 judge_scores（配 --scores 用）")
    ap.add_argument("--baseline-metrics", default="",
                    help="基线版本的 RAGAS scores（配 --metrics 用）")
    args = ap.parse_args(argv)

    rules_p, scores_p = Path(args.rules), Path(args.scores)
    if not rules_p.is_file():
        print(f"找不到规则文件：{rules_p}", file=sys.stderr)
        return 2
    if not scores_p.is_file():
        print(f"找不到分数文件：{scores_p}", file=sys.stderr)
        return 2

    rules = load_rules(rules_p)
    scores = load_rows(scores_p)
    pairs = load_rows(Path(args.pairs)) if args.pairs and Path(args.pairs).is_file() else None
    metric_rows = (load_rows(Path(args.metrics))
                   if args.metrics and Path(args.metrics).is_file() else None)

    if args.pipeline and Path(args.pipeline).is_file():
        n_pipe = len(load_rows(Path(args.pipeline)))
        if n_pipe != len(scores):
            print(f"⚠ 管道 {n_pipe} 条 vs 分数 {len(scores)} 条，不一致", file=sys.stderr)

    result = evaluate(rules, scores, pairs, metric_rows)

    # ---- 配对差值判据（可选）：把「有没有退化」和「离基线多远」分开问
    base_scores = (load_rows(Path(args.baseline_scores))
                   if args.baseline_scores and Path(args.baseline_scores).is_file() else None)
    base_metrics = (load_rows(Path(args.baseline_metrics))
                    if args.baseline_metrics and Path(args.baseline_metrics).is_file() else None)
    extra: list[dict] = []
    if base_scores:
        extra += paired_checks(rules, scores, base_scores, score_file=True)
    if base_metrics and metric_rows:
        extra += paired_checks(rules, metric_rows, base_metrics, score_file=False)
    if extra:
        result["checks"] = result["checks"] + extra
        # 配对判据里 action=block 且 ok=False 的，也算阻断
        result["blocked"] = result["blocked"] or any(
            (not c["ok"]) and c["action"] == "block" for c in extra)
    elif args.baseline_scores or args.baseline_metrics:
        result["warnings"].append(
            "传了 --baseline-* 但没算出配对判据：检查基线与当前是否为同一批 id")

    print(render(result, args.mode))

    if args.mode == "fault":
        # 故障注入模式下，「通过」= 门禁把注入的故障拦住了
        if result["blocked"]:
            print("✅ 阳性对照通过：注入的故障被门禁拦住了")
            return 0
        print("❌ 门禁漏报：注入的故障没有被拦住 —— 阈值太松，去调低", file=sys.stderr)
        return 1
    return 1 if result["blocked"] else 0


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

    # ---- 配对差值
    import random as _rnd
    _rng = _rnd.Random(7)
    same = [0.0] * 12                                  # 完全相同 → CI 含 0
    drop = [-0.30] * 12                                # 稳定下降
    noisy = [(-1) ** i * 0.02 for i in range(12)]       # 噪声，均值≈0

    m1, lo1, hi1 = bootstrap_diff_ci(same)
    check("配对：全等 → 均值 0", abs(m1) < 1e-9)
    check("配对：全等 → CI 含 0", lo1 <= 0 <= hi1)

    m2, lo2, hi2 = bootstrap_diff_ci(drop)
    check("配对：稳定下降 → 均值 -0.30", abs(m2 + 0.30) < 1e-9)
    check("配对：稳定下降 → 上界 < 0（显著）", hi2 < 0)

    m3, lo3, hi3 = bootstrap_diff_ci(noisy)
    check("配对：纯噪声 → CI 含 0", lo3 <= 0 <= hi3)
    check("配对：空输入 → (None,None,None)",
          bootstrap_diff_ci([]) == (None, None, None))

    # 样本量不足 → skip
    _rules = {"metrics": [{"name": "context_precision", "action": "block"}]}
    _cur = [{"id": f"q{i:02d}", "context_precision": 0.5,
             "judge_model": "deepseek-chat"} for i in range(1, 5)]
    _base = [{"id": f"q{i:02d}", "context_precision": 0.9,
              "judge_model": "deepseek-chat"} for i in range(1, 5)]
    _pc = paired_checks(_rules, _cur, _base, score_file=False)
    check("配对：对子不足 → skip", _pc and _pc[0]["action"] == "skip")

    # 够 8 对且显著下降 → ok=False
    _cur = [{"id": f"q{i:02d}", "context_precision": 0.5,
             "judge_model": "deepseek-chat"} for i in range(1, 13)]
    _base = [{"id": f"q{i:02d}", "context_precision": 0.9,
              "judge_model": "deepseek-chat"} for i in range(1, 13)]
    _pc = paired_checks(_rules, _cur, _base, score_file=False)
    check("配对：显著下降 → 判为不通过", _pc and _pc[0]["ok"] is False)
    check("配对：说明里带 CI", _pc and "95% CI" in _pc[0]["detail"])

    # ---- 配对前置校验：judge 模型必须一致
    _base_ok = [{"id": f"q{i:02d}", "context_precision": 0.9,
                 "judge_model": "deepseek-chat"} for i in range(1, 13)]
    _cur_ok = [{"id": f"q{i:02d}", "context_precision": 0.5,
                "judge_model": "deepseek-chat"} for i in range(1, 13)]
    _cur_bad = [{"id": f"q{i:02d}", "context_precision": 0.5,
                 "judge_model": "kimi"} for i in range(1, 13)]

    _g = paired_checks(_rules, _cur_ok, _base_ok, score_file=False)
    check("配对：模型一致 → 正常判定（不是前置校验）",
          _g and _g[0]["name"] != "配对·前置校验")

    _g = paired_checks(_rules, _cur_bad, _base_ok, score_file=False)
    check("配对：模型不同 → 只出前置校验",
          len(_g) == 1 and _g[0]["name"] == "配对·前置校验")
    check("配对：模型不同 → 跳过而非判退化",
          _g[0]["action"] == "warn" and "不可比" in _g[0]["detail"])

    _base_old = [{"id": f"q{i:02d}", "context_precision": 0.9} for i in range(1, 13)]
    _g = paired_checks(_rules, _cur_ok, _base_old, score_file=False)
    check("配对：基线无 judge_model → 跳过并提示重跑",
          _g and _g[0]["action"] == "skip" and "重跑" in _g[0]["detail"])

    base_rules = {
        "metrics": [{"name": "context_recall", "baseline": 0.944,
                     "noise": 0.072, "threshold": 0.80, "action": "block"}],
        "pass_criteria": {"score": 4, "min_pass_count": 22},
        "meta": {"noise_estimated_at_n": 30},
    }

    def rows(scores: list[float]) -> list[dict]:
        return [{"id": f"q{i:02d}", "score": s, "context_recall": 0.9}
                for i, s in enumerate(scores)]

    # 全好 → 通过
    r = evaluate(base_rules, rows([5] * 26 + [2] * 4), None, rows([5] * 30))
    check("26/30 通过、recall 0.9 → 不阻断", not r["blocked"])

    # 通过条数不够 → 阻断
    r = evaluate(base_rules, rows([5] * 20 + [2] * 10))
    check("20/30 通过 → 阻断", r["blocked"])
    check("阻断项是「通过条数」",
          any(c["name"].startswith("通过条数") and not c["ok"] for c in r["checks"]))

    # 指标跌破 → 阻断
    bad_metrics = [{"id": f"q{i:02d}", "context_recall": 0.5} for i in range(30)]
    good_scores = rows([5] * 30)
    r = evaluate(base_rules, good_scores, None, bad_metrics)
    check("context_recall 0.5 < 0.80 → 阻断", r["blocked"])

    # 软门禁不阻断
    warn_rules = json.loads(json.dumps(base_rules))
    warn_rules["metrics"][0]["action"] = "warn"
    r = evaluate(warn_rules, good_scores, None, bad_metrics)
    check("action=warn 时跌线不阻断", not r["blocked"])
    check("但仍标 ⚠", any(not c["ok"] for c in r["checks"]))

    # threshold=null 跳过
    null_rules = json.loads(json.dumps(base_rules))
    null_rules["metrics"][0]["threshold"] = None
    null_rules["metrics"][0]["fallback"] = "pass_count"
    r = evaluate(null_rules, good_scores, None, bad_metrics)
    check("threshold=null 不阻断", not r["blocked"])

    # 样本量变化 → 警告
    r = evaluate(base_rules, rows([5] * 20))
    check("n 与 noise_estimated_at_n 不符 → 有警告", len(r["warnings"]) > 0)
    check("警告里提到重算", any("重算" in w for w in r["warnings"]))

    # 位置翻转
    pair_rules = json.loads(json.dumps(base_rules))
    pair_rules["pairwise"] = {"enabled": True, "max_flip_rate": 0.10, "min_pairs": 5}
    pairs_flip = [{"winner_ab": "A", "position_flip": i < 4} for i in range(30)]
    r = evaluate(pair_rules, rows([5] * 30), pairs_flip, rows([5] * 30))
    check("翻转超标默认只警告，不阻断", not r["blocked"])
    pair_rules["pairwise"]["on_flip_exceed"] = "block"
    r = evaluate(pair_rules, rows([5] * 30), pairs_flip, rows([5] * 30))
    check("显式 on_flip_exceed=block 才阻断", r["blocked"])
    pairs_ok = [{"winner_ab": "A", "position_flip": i < 2} for i in range(30)]
    r = evaluate(pair_rules, rows([5] * 30), pairs_ok, rows([5] * 30))
    check("翻转 2/30 = 6.7% ≤ 10% → 不阻断", not r["blocked"])

    # 空分数
    r = evaluate(base_rules, [])
    check("空分数不崩", "blocked" in r)

    # 配置自检：阈值高于基线要报警
    bad_rules = json.loads(json.dumps(base_rules))
    bad_rules["metrics"][0]["baseline"] = 0.757
    bad_rules["metrics"][0]["threshold"] = 0.76
    r = evaluate(bad_rules, rows([5] * 30), None, rows([5] * 30) if False else
                 [{"id": f"q{i:02d}", "context_recall": 0.9} for i in range(30)])
    check("threshold > baseline 会产生警告", any("过不了这条门禁" in w for w in r["warnings"]))

    # score 指标必须从 score_rows 读，不能去 RAGAS 文件里找
    sc_rules = json.loads(json.dumps(base_rules))
    sc_rules["metrics"] = [{"name": "score", "baseline": 4.5,
                            "noise": 0.4, "threshold": 3.77, "action": "block"}]
    r = evaluate(sc_rules, rows([5] * 26 + [2] * 4), None, None)
    check("score 从 score_rows 读到值", any(
        c["name"] == "score" and c["value"] is not None for c in r["checks"]))
    check("均值 4.6 > 3.77 → 不阻断", not r["blocked"])
    r2 = evaluate(sc_rules, rows([4] * 24 + [1] * 6), None, None)
    check("整体掉一档：均值 3.4 < 3.77 → 阻断", r2["blocked"])

    # 比较式解析（yaml 里常写 ">= 4"）
    check('parse_cmp(">= 4") → (>=, 4)', parse_cmp(">= 4") == (">=", 4.0))
    check("parse_cmp(4) 默认 >=", parse_cmp(4) == (">=", 4.0))
    check("cmp_ok 大于等于", cmp_ok(5, ">=", 4) and not cmp_ok(3, ">=", 4))
    str_rules = json.loads(json.dumps(base_rules))
    str_rules["pass_criteria"]["score"] = ">= 4"
    r = evaluate(str_rules, rows([5] * 26 + [2] * 4))
    check('score 写成 ">= 4" 也能跑', not r["blocked"])

    # Wilson
    lo, hi = wilson_ci(26, 30)
    check("Wilson(26/30) 下界约 0.70", abs(lo - 0.70) < 0.02)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
