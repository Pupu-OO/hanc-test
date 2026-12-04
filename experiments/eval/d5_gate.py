# -*- coding: utf-8 -*-
"""D5 验收门禁：逐项判定「D5 是否完成、能不能进 D6」。

为什么需要脚本而不是靠感觉：
    D5 的验收项有 8 条，散落在评测集、标注规范、标注文件、判分器、校准里。
    手工核对容易漏（尤其是"标注覆盖率"这种会随加题而恶化的项），
    而且每次加题后覆盖率会变，必须能一键重跑。

用法：
    python experiments/eval/d5_gate.py                      # 检查当前工作区
    python experiments/eval/d5_gate.py --project D:\\Python\\hanc-test   # 检查指定项目
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL = Path(__file__).parent
sys.path.insert(0, str(EVAL))

from calibrate import run_calibration          # noqa: E402
from kappa import cohen_kappa, gwet_ac1, grade, is_degenerate  # noqa: E402
from scorers import score                       # noqa: E402

REQUIRED_SAMPLE_FIELDS = ("id", "type", "input", "scoring", "difficulty", "tags")
MIN_SAMPLES = 30
MIN_LABEL_COVERAGE = 0.80


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def pick_latest_run(results_dir: Path) -> Path | None:
    files = [f for f in sorted(results_dir.glob("*.jsonl")) if "smoke" not in f.stem]
    if not files:
        return None
    return max(files, key=lambda f: len(load_jsonl(f)))


def responses_from(run_path: Path) -> dict[str, str]:
    got: dict[str, str] = {}
    for r in load_jsonl(run_path):
        if r.get("kind") == "meta":
            continue
        sid = str(r.get("sample_id") or r.get("id") or "")
        ver = r.get("prompt_ver") or r.get("version")
        text = r.get("output") or r.get("response") or ""
        if sid and text and (sid not in got or ver == "P1_base"):
            got[sid] = text
    return got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D5 验收门禁")
    ap.add_argument("--project", default="",
                    help="项目根目录；留空则检查当前工作区")
    args = ap.parse_args(argv)

    root = Path(args.project).resolve() if args.project else EVAL.parent.parent
    exp = root / "experiments"
    ev_dir, data_dir, res_dir = exp / "eval", exp / "data", exp / "results"

    rows: list[tuple[str, str, str]] = []      # (项, 状态, 说明)
    advice: list[str] = []

    def _mtime(p: Path) -> float:
        return p.stat().st_mtime if p.exists() else 0.0

    # ── 0 派生文件新鲜度（最先查：陈旧的派生文件会让后面几项算在旧数据上）──
    # 这是一个真实的坑：评测集扩到 38 条后，labels_rule_* 仍是 30 行，
    # 一致性就只能算交集 30 条，新加的 8 条标注等于白标了。
    evalset_path = ev_dir / "evalset_v1.jsonl"
    derived = ["labels_rule_loose.jsonl", "labels_rule_strict.jsonl", "scores_detail.jsonl"]
    stale = [f for f in derived if (ev_dir / f).exists()
             and _mtime(ev_dir / f) < _mtime(evalset_path)]
    missing_derived = [f for f in derived if not (ev_dir / f).exists()]

    run_path = pick_latest_run(res_dir)
    report_gap = ""
    if run_path:
        rep = ev_dir / f"REPORT_{run_path.stem}.md"
        if not rep.exists():
            report_gap = f"最新 run {run_path.stem} 还没出报告"
        elif _mtime(rep) < _mtime(run_path):
            report_gap = f"REPORT_{run_path.stem}.md 早于该 run"

    if missing_derived:
        rows.append(("0 派生文件新鲜度", "FAIL", f"缺 {missing_derived}，先跑 rule_labels.py"))
    elif stale:
        rows.append(("0 派生文件新鲜度", "FAIL",
                     f"{', '.join(stale)} 比 evalset 旧 → 需重跑 rule_labels.py"))
        advice.append("重跑 `rule_labels.py`：它按样本逐个打分，"
                      "评测集扩到 38 条后必须重跑，否则一致性只算到旧的 30 条，"
                      "新标注的 8 条不会进入指标")
    else:
        rows.append(("0 派生文件新鲜度", "PASS", "标签文件不早于评测集"))
    if report_gap:
        rows.append(("0b 最新 run 的报告", "WARN", report_gap))
        advice.append(f"跑 `report.py --run-id {run_path.stem}` 生成"
                      f" REPORT_{run_path.stem}.md，否则看不到这批新题的结论")

    # ── 1 评测集 ────────────────────────────────────────────────
    evalset = load_jsonl(ev_dir / "evalset_v1.jsonl")
    if not evalset:
        rows.append(("1 评测集存在", "FAIL", "缺 eval/evalset_v1.jsonl，先跑 build_evalset.py"))
        print_report(rows, advice)
        return 1

    missing_fields = [
        s["id"] for s in evalset
        if any(f not in s or s.get(f) in (None, "", []) for f in REQUIRED_SAMPLE_FIELDS)
    ]
    rows.append((
        f"1 评测集 ≥{MIN_SAMPLES} 条", "PASS" if len(evalset) >= MIN_SAMPLES else "FAIL",
        f"{len(evalset)} 条"))
    rows.append((
        "2 三要素齐全（input/expect/scoring + 难度 + 标签）",
        "PASS" if not missing_fields else "FAIL",
        "全部齐全" if not missing_fields else f"缺字段：{missing_fields[:5]}"))

    # ── 3 难度分层 ──────────────────────────────────────────────
    diff = {}
    for s in evalset:
        diff[s["difficulty"]] = diff.get(s["difficulty"], 0) + 1
    ok_tiers = set(diff) == {"easy", "medium", "hard"} and min(diff.values()) >= 3
    rows.append(("3 难度分层三档都有", "PASS" if ok_tiers else "FAIL",
                 " / ".join(f"{k} {v}" for k, v in sorted(diff.items()))))

    # ── 4 标注规范 ──────────────────────────────────────────────
    guide = ev_dir / "ANNOTATION_GUIDE.md"
    has_guide = guide.exists() and len(guide.read_text(encoding="utf-8")) > 800
    rows.append(("4 标注规范存在且非空", "PASS" if has_guide else "FAIL",
                 "ANNOTATION_GUIDE.md" if has_guide else "缺失或过短"))

    # ── 5 人工标注覆盖率 ────────────────────────────────────────
    human_path = ev_dir / "labels_human_20.jsonl"
    human = {r["id"]: r["label"] for r in load_jsonl(human_path)}
    ids = {s["id"] for s in evalset}
    covered = ids & set(human)
    rate = len(covered) / len(ids) if ids else 0
    rows.append((
        f"5 标注覆盖率 ≥{int(MIN_LABEL_COVERAGE * 100)}%",
        "PASS" if rate >= MIN_LABEL_COVERAGE else "FAIL",
        f"{len(covered)}/{len(ids)} = {rate * 100:.0f}%"))
    if rate < 1.0:
        unlabeled = sorted(ids - set(human))
        advice.append(f"补标 {len(unlabeled)} 条未标注样本：{', '.join(unlabeled[:10])}"
                      + (" …" if len(unlabeled) > 10 else ""))

    # ── 6 一致性指标 ────────────────────────────────────────────
    rule_loose = {r["id"]: r["label"] for r in load_jsonl(ev_dir / "labels_rule_loose.jsonl")}
    shared = sorted(set(human) & set(rule_loose))
    if not shared:
        rows.append(("6 一致性指标已产出", "FAIL", "缺 labels_rule_loose / labels_human"))
    else:
        a = [human[i] for i in shared]
        b = [rule_loose[i] for i in shared]
        k = cohen_kappa(a, b)
        ac = gwet_ac1(a, b)
        degenerate = is_degenerate(k)
        passed = ac["alpha"] >= 0.61
        note = (f"AC1={ac['alpha']:.3f}（{grade(ac['alpha'])}）"
                + ("，kappa 已退化" if degenerate else f"，kappa={k['kappa']:.3f}"))
        rows.append(("6 一致性 AC1 ≥ 0.61", "PASS" if passed else "FAIL", note))
        if degenerate:
            advice.append("kappa 退化（标注分布偏斜）属正常，报告里以 AC1 为准即可；"
                          "但根治办法是让评测集出现更多错误样本")

    # ── 7 双人标注（排期表的明确要求）─────────────────────────────
    # 注意：不能只数文件个数。同一个人的备份、或者「人 + 模型」两份文件，
    # 都会被 naive 判断误当成双人标注。这里按**标签内容**去重：
    # 内容完全相同的文件视为同一套标注的副本。
    label_files = sorted(ev_dir.glob("labels_human*.jsonl"))
    by_content: dict[tuple, list[str]] = {}
    for f in label_files:
        d = {r["id"]: r["label"] for r in load_jsonl(f)}
        if d:
            by_content.setdefault(tuple(sorted(d.items())), []).append(f.name)

    distinct_sets = list(by_content.values())
    # 文件名里出现模型名，多半是「模型标注」而不是第二个人的标注 ——
    # 这两者在排期表里的意义完全不同：前者是 judge 校准，后者才是双人一致性。
    MODEL_HINTS = ("deepseek", "gpt", "claude", "qwen", "llama", "model", "llm", "judge")

    def _looks_like_model(names: list[str]) -> bool:
        return any(any(h in n.lower() for h in MODEL_HINTS) for n in names)

    if len(distinct_sets) >= 2:
        # 真有两套独立标注 → 直接算一致率
        names = [grp[0] for grp in distinct_sets]
        d1 = {r["id"]: r["label"] for r in load_jsonl(ev_dir / names[0])}
        d2 = {r["id"]: r["label"] for r in load_jsonl(ev_dir / names[1])}
        sh = sorted(set(d1) & set(d2))
        if len(sh) < 10:
            rows.append(("7 双人标注", "WARN", f"两套标注只有 {len(sh)} 条交集，不足以算一致性"))
        else:
            k2 = cohen_kappa([d1[i] for i in sh], [d2[i] for i in sh])
            a2 = gwet_ac1([d1[i] for i in sh], [d2[i] for i in sh])
            metric = (f"n={len(sh)}，kappa={k2['kappa']:.3f}，AC1={a2['alpha']:.3f}"
                      + ("（kappa 退化，以 AC1 为准）" if is_degenerate(k2) else ""))
            if _looks_like_model(distinct_sets[1]):
                rows.append((
                    "7 双人标注（排期表要求）", "WARN",
                    f"{names[0]} vs {names[1]}：{metric}"))
                advice.append(
                    f"第二套标注是 {names[1]}，从文件名看像**模型标注**而不是第二个人。"
                    "这不是排期表要的「双人标注」，但它是 **judge 校准的预演**，价值同样高——"
                    "报告里要写清是「人 vs 模型」还是「人 vs 人」，别混着说")
            else:
                rows.append(("7 双人标注（人 vs 人）",
                             "PASS" if a2["alpha"] >= 0.61 else "WARN",
                             f"{names[0]} vs {names[1]}：{metric}"))
    else:
        dup = [f for grp in distinct_sets for f in grp]
        rows.append((
            "7 双人标注（排期表要求）", "WARN",
            f"只有 1 套独立标注（文件 {len(label_files)} 个：{', '.join(dup)}，内容相同）"))
        advice.append(
            "双人标注未做——排期表明确要求。两个选择：(a) 请第二个人独立标同一批，"
            "文件取名 labels_human_b.jsonl，本脚本会自动算「人 vs 人」的 kappa；"
            "(b) 书面记录用「规则 vs 人」替代并写明原因（无第二标注者）。"
            "**面试会问这一点**")

    # ── 8 判分器校准 ────────────────────────────────────────────
    run_path = pick_latest_run(res_dir)
    ev_by_id = {s["id"]: s for s in evalset}
    if not run_path:
        rows.append(("8 判分器校准 100%", "FAIL", "results/ 里没有实验记录"))
    else:
        responses = responses_from(run_path)
        cal = run_calibration(ev_by_id, responses)
        if not cal["baselines"]:
            rows.append(("8 判分器校准 100%", "FAIL", "没有满分回答可作为校准底稿"))
        else:
            pct = cal["hit"] / cal["total"] if cal["total"] else 0
            rows.append(("8 判分器校准 100%", "PASS" if pct == 1.0 else "FAIL",
                         f"{cal['hit']}/{cal['total']} = {pct * 100:.0f}%"
                         + (f"（{cal['invalid']} 条注入失效）" if cal["invalid"] else "")))

    # ── 9 D6 依赖（与 D5 无关，但同日开工要用）──────────────────────
    # D6 要 embedding + 向量库。检查三条路里有没有一条是通的：
    #   A. chromadb / faiss（向量库）
    #   B. fastembed / sentence-transformers（embedding；后者会拉 torch，很重）
    #   C. ollama 里已有 embedding 模型（走 HTTP，零 Python 依赖，最轻）
    pyproject = root / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8").lower() if pyproject.exists() else ""
    vector_ok = any(p in text for p in ("chromadb", "faiss", "lancedb", "hnswlib"))
    embed_ok = any(p in text for p in ("sentence-transformers", "fastembed", "onnxruntime"))

    ollama_embed = []
    try:
        import urllib.request
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            name = (m.get("name") or "").lower()
            if any(h in name for h in ("embed", "bge", "m3", "nomic", "gte")):
                ollama_embed.append(m.get("name"))
    except Exception:                     # 服务没起、超时，都不算错误
        pass

    if vector_ok and embed_ok:
        rows.append(("9 D6 依赖（向量库 + embedding）", "PASS", "pyproject 已声明"))
    elif vector_ok and ollama_embed:
        rows.append(("9 D6 依赖（向量库 + embedding）", "PASS",
                     f"向量库已装，embedding 走 ollama：{', '.join(ollama_embed)}"))
    elif ollama_embed and not vector_ok:
        rows.append(("9 D6 依赖（向量库 + embedding）", "WARN",
                     f"embedding 有（ollama: {', '.join(ollama_embed)}），但缺向量库"))
        advice.append("向量库还没装。低配机器建议 `uv add chromadb`，"
                      "或先用 numpy 手写余弦相似度跑通 demo（30 条语料完全够）")
    else:
        rows.append(("9 D6 依赖（向量库 + embedding）", "WARN",
                     "pyproject 无向量库/embedding，ollama 也无 embedding 模型"))
        advice.append(
            "D6 需要 embedding + 向量库，三条路按轻重排："
            "(C) 最轻——`ollama pull nomic-embed-text`（约 274MB），走 HTTP，零 Python 依赖，"
            "最符合你「按内存选型」的题目；"
            "(A) 次轻——`uv add fastembed`（ONNX 运行时，不装 torch）；"
            "(B) 最重——`sentence-transformers` 会拉 torch（约 2.5GB），13.7GB 内存的机器跑得动但没必要")

    # ── 10 评测集区分度（建议项，不阻塞 D6）────────────────────────
    # 模型全对时这套题就退化成"通关测试"，无法再区分 prompt 优劣。
    # 这不是 D5 的验收硬项（D5 只要"链路能跑通"），但 D9 设门禁前必须解决。
    if run_path:
        raw = load_jsonl(run_path)
        per_ver: dict[str, list[float]] = {}
        for r in raw:
            if r.get("kind") == "meta":
                continue
            sid = str(r.get("sample_id") or r.get("id") or "")
            ver = r.get("prompt_ver") or r.get("version") or "?"
            text = r.get("output") or r.get("response") or ""
            if not sid or not text or sid not in ev_by_id:
                continue
            per_ver.setdefault(ver, []).append(score(ev_by_id[sid], text)["strict"])
        if per_ver:
            rates = {v: sum(1 for x in xs if x == 1.0) / len(xs) for v, xs in per_ver.items()}
            lowest = min(rates.values())
            low_v = min(rates, key=rates.get)
            rows.append((
                "10 评测集区分度（建议项）",
                "WARN" if lowest >= 0.95 else "PASS",
                f"最低 {low_v} {lowest * 100:.1f}%（{'接近饱和' if lowest >= 0.95 else '仍有区分度'}）"))
            if lowest >= 0.95:
                advice.append(
                    "评测集接近饱和：所有版本都 ≥95%，无法区分 prompt 优劣。"
                    "D5 的交付目的（证明链路能跑通）已达，但 **D9 设门禁阈值前必须加更难的题**，"
                    "否则门禁无法判断一次改动是好是坏")

    return print_report(rows, advice)


def print_report(rows: list[tuple[str, str, str]], advice: list[str]) -> int:
    print("=" * 78)
    print("D5 验收门禁")
    print("=" * 78)
    for name, status, note in rows:
        mark = {"PASS": "[PASS]", "FAIL": "[FAIL]", "WARN": "[WARN]"}[status]
        print(f"{mark} {name:<38} {note}")

    fails = [r for r in rows if r[1] == "FAIL"]
    warns = [r for r in rows if r[1] == "WARN"]
    passes = [r for r in rows if r[1] == "PASS"]

    print("-" * 78)
    print(f"通过 {len(passes)} 项，未达标 {len(fails)} 项，待确认 {len(warns)} 项")
    print()
    if fails:
        print("D5 尚未完成。必须补：")
        for name, _, note in fails:
            print(f"  · {name} —— {note}")
    else:
        print("D5 的硬性验收项全部通过。")
    if warns:
        print()
        print("需要书面说明或补做的：")
        for name, _, note in warns:
            print(f"  · {name} —— {note}")

    if advice:
        print()
        print("建议动作：")
        for i, a in enumerate(advice, 1):
            print(f"  {i}. {a}")

    print()
    print("=" * 78)
    if fails:
        print("结论：**有未达标项，补齐后再判 D5 收口**")
        print("      （多数情况只是重跑脚本，几分钟；不是重新做实验）")
    else:
        print("结论：**D5 硬性验收全部通过，可以进 D6**")
        print("      （D6 是 RAG 独立主题，不依赖本评测集的难度）")
    print("=" * 78)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
