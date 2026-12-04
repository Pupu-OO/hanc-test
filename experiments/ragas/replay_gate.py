# -*- coding: utf-8 -*-
"""D9：门禁回放——用当前 rules 重新判历史版本。

先说清楚「录制」这一步到底录什么
    scores / judge_scores 本来就在 `.cache` 里，门禁也只读它们，
    **所以不需要把文件复制一份**——这是冗余的。
    真正需要"录"下来的只有 `.cache` 里没有的三类信息：

        ① 标签与期望判定：这条数据是「好版本应通过」还是「故障应拦住」
        ② prompt 指纹     ：当时用的 SCORE_PROMPT 是哪一版（rubric 改了分数就不可比）
        ③ 完整性指纹      ：文件 sha（防被手改 / 被同名新结果覆盖）

    所以本脚本只维护一个 JSON 清单，指向 `.cache` 里的原文件，不复制数据。
    回放时逐项校验，任何一项对不上就标「不可比」——宁可不给结论，也不给假结论。

为什么值得留一个脚本，而不是手工写一张表
    改阈值是 D9/D10 的高频动作（调松紧、扩样本后重算）。
    每次都要手工重跑 6 个文件、抄 6 行表，容易抄错、容易漏。
    一条命令 1 秒钟出全表，才能真的做到「改完就验」。

用法
    # 登记一个历史版本（只需一次）
    python replay_gate.py add --label final_normal \
        --judge-scores .cache/judge_scores_final.jsonl \
        --scores .cache/scores_ds_score_metrics_hybrid.jsonl \
        --judge deepseek-chat --expect pass

    # 改完 gate_rules.yaml 后回放
    python replay_gate.py replay --rules gate_rules.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from gate_check import evaluate, load_rows, load_rules  # noqa: E402

MANIFEST = HERE / ".cache" / "replay_manifest.json"


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def sha_ids(rows: list[dict]) -> str:
    ids = sorted(str(r.get("id", "")) for r in rows)
    return hashlib.sha256("|".join(ids).encode()).hexdigest()[:16]


def current_prompt_sha() -> str:
    try:
        from judge_score import SCORE_PROMPT
        return hashlib.sha256(SCORE_PROMPT.encode()).hexdigest()[:16]
    except Exception:
        return "unknown"


def load_manifest() -> list[dict]:
    if not MANIFEST.is_file():
        return []
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def save_manifest(entries: list[dict]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve(p: str) -> Path:
    """清单里存相对路径，优先按当前工作目录找，其次按脚本目录。"""
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    alt = HERE / p
    return alt if alt.exists() else path


# --------------------------------------------------------------------- 登记
def add(label: str, judge_scores: str, scores: str, judge: str, expect: str) -> int:
    js = resolve(judge_scores)
    if not js.is_file():
        print(f"找不到 judge scores：{js}", file=sys.stderr)
        return 2
    sc = resolve(scores) if scores else None
    if sc is not None and not sc.is_file():
        print(f"找不到 scores：{sc}", file=sys.stderr)
        return 2

    jr = load_rows(js)
    vals = [float(r["score"]) for r in jr if r.get("score") is not None]
    entry = {
        "label": label,
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge_scores": str(judge_scores),
        "scores": str(scores) if scores else None,
        "judge": judge,
        "expect": expect,
        # ① 元信息（.cache 里没有的）
        "prompt_sha": current_prompt_sha(),
        "sample_sha": sha_ids(jr),
        "n_samples": len(jr),
        # ② 完整性（防手改 / 防被同名新结果覆盖）
        "judge_sha": sha_file(js),
        "scores_sha": sha_file(sc) if sc else None,
        # ③ 登记时的判定要素，回放时可发现「数据换了」
        "recorded": {
            "pass_count": sum(1 for x in vals if x >= 4),
            "mean_score": round(sum(vals) / len(vals), 4) if vals else None,
        },
    }

    entries = [e for e in load_manifest() if e.get("label") != label]
    entries.append(entry)
    save_manifest(entries)
    print(f"已登记：{label}  （清单共 {len(entries)} 条 → {MANIFEST.name}）")
    print(f"  judge={judge}  prompt_sha={entry['prompt_sha']}  "
          f"通过={entry['recorded']['pass_count']}/{entry['n_samples']}  期望={expect}")
    return 0


# --------------------------------------------------------------------- 回放
def check_comparable(entry: dict) -> list[str]:
    """返回不可比的原因列表；空列表 = 可比。"""
    reasons: list[str] = []
    if entry.get("prompt_sha") != current_prompt_sha():
        reasons.append("prompt 变了")
    js = resolve(entry.get("judge_scores", ""))
    if not js.is_file():
        reasons.append("judge 分数文件缺失")
    elif entry.get("judge_sha") and sha_file(js) != entry["judge_sha"]:
        reasons.append("judge 分数文件被改/被覆盖")
    if entry.get("scores"):
        sc = resolve(entry["scores"])
        if not sc.is_file():
            reasons.append("RAGAS 分数文件缺失")
        elif entry.get("scores_sha") and sha_file(sc) != entry["scores_sha"]:
            reasons.append("RAGAS 分数文件被改/被覆盖")
    return reasons


def replay(rules_path: Path, only: str = "") -> int:
    rules = load_rules(rules_path)
    entries = load_manifest()
    if only:
        entries = [e for e in entries if e.get("label") == only]
    if not entries:
        print(f"清单为空：{MANIFEST}", file=sys.stderr)
        return 2

    L: list[str] = []
    add_ = L.append
    add_("# 门禁回放")
    add_("")
    add_("> 不复制数据，直接读 `.cache` 里的原文件；清单只记元信息与完整性指纹。")
    add_("")
    rules_sha = sha_file(rules_path) if rules_path.is_file() else "unknown"
    add_(f"> 规则：`{rules_path.name}`（sha `{rules_sha}`）　|　版本 {len(entries)} 个")
    add_(f"> 当前 prompt_sha `{current_prompt_sha()}`")
    add_("")
    add_("| 版本 | judge | 可比? | 通过条数 | 均值 | 判定期望 | 实际判定 | 登记时 | 符合 |")
    add_("|---|---|---|---|---|---|---|---|---|")

    bad = incomparable = 0
    for e in entries:
        reasons = check_comparable(e)
        comparable = not reasons
        js = resolve(e.get("judge_scores", ""))
        sc = resolve(e["scores"]) if e.get("scores") else None
        if not js.is_file():
            add_(f"| `{e.get('label')}` | {e.get('judge')} | ❌ 文件缺失 | — | — | "
                 f"{e.get('expect')} | — | — | — |")
            incomparable += 1
            continue

        jr = load_rows(js)
        sr = load_rows(sc) if sc and sc.is_file() else []
        result = evaluate(rules, jr, None, sr or None)

        vals = [float(r["score"]) for r in jr if r.get("score") is not None]
        pc = sum(1 for x in vals if x >= 4)
        mu = f"{sum(vals) / len(vals):.3f}" if vals else "—"
        verdict = "拦" if result["blocked"] else "通过"
        expect = e.get("expect", "?")
        ok = (verdict == "拦") == (expect == "block")
        rec = e.get("recorded") or {}
        drift = "" if rec.get("pass_count") == pc else f"⚠{rec.get('pass_count')}→{pc}"

        add_(f"| `{e.get('label')}` | {e.get('judge')} | "
             f"{'✅' if comparable else '❌ ' + '/'.join(reasons)} | "
             f"{pc}/{len(vals)}{drift} | {mu} | {expect} | **{verdict}** | "
             f"{rec.get('pass_count', '?')} | "
             f"{'—' if not comparable else ('✅' if ok else '❌')} |")
        if comparable:
            if not ok:
                bad += 1
        else:
            incomparable += 1

    ok_n = len(entries) - bad - incomparable
    add_("")
    add_(f"**结果：符合 {ok_n} / 不符合 {bad} / 不可比 {incomparable}**")
    add_("")
    if incomparable:
        add_("> 「不可比」不参与结论：prompt 或数据与登记时不同，判定不一致说明不了任何问题。")
        add_("")
    if bad:
        add_("> ⚠ 有「不符合」：要么阈值失误杀了好版本，要么期望标错了。两种都必须查。")
        add_("")

    text = "\n".join(L)
    print(text)
    out = HERE / "REPORT_gate_replay.md"
    out.write_text(text, encoding="utf-8")
    print(f"已写入 {out.name}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="门禁回放（不复制数据，只维护清单）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="登记一个历史版本")
    a.add_argument("--label", required=True)
    a.add_argument("--judge-scores", required=True)
    a.add_argument("--scores", default="")
    a.add_argument("--judge", default="unknown")
    a.add_argument("--expect", choices=["pass", "block"], required=True)

    r = sub.add_parser("replay", help="用当前规则回放所有已登记版本")
    r.add_argument("--rules", required=True)
    r.add_argument("--only", default="")

    args = ap.parse_args(argv)
    if args.cmd == "add":
        return add(args.label, args.judge_scores, args.scores, args.judge, args.expect)
    return replay(Path(args.rules), args.only)


# --------------------------------------------------------------------- 自检
def _selftest() -> int:
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        if cond:
            nonlocal ok
            ok += 1
        else:
            nonlocal fail
            fail += 1
            print(f"  [FAIL] {name}")

    check("id 指纹与顺序无关",
          sha_ids([{"id": "a"}, {"id": "b"}]) == sha_ids([{"id": "b"}, {"id": "a"}]))
    check("id 指纹随内容变", sha_ids([{"id": "a"}]) != sha_ids([{"id": "b"}]))
    check("prompt 指纹非空", len(current_prompt_sha()) >= 8)

    # 完整往返：登记 → 回放 → 改文件 → 应报不可比
    global MANIFEST
    old = MANIFEST
    tmp = HERE / ".cache" / "_replay_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        MANIFEST = tmp / "manifest.json"
        MANIFEST.unlink(missing_ok=True)
        (tmp / "js.jsonl").write_text(
            "\n".join(json.dumps({"id": f"q{i:02d}", "score": 5 if i < 26 else 2})
                      for i in range(30)) + "\n", encoding="utf-8")
        (tmp / "sc.jsonl").write_text(
            "\n".join(json.dumps({"id": f"q{i:02d}", "context_recall": 0.94})
                      for i in range(30)) + "\n", encoding="utf-8")
        (tmp / "r.json").write_text(json.dumps({
            "metrics": [{"name": "context_recall", "baseline": 0.944, "noise": 0.072,
                         "threshold": 0.80, "action": "block"}],
            "pass_criteria": {"score": ">= 4", "min_pass_count": 22},
            "meta": {"noise_estimated_at_n": 30},
        }), encoding="utf-8")

        check("登记返回 0", add("good", str(tmp / "js.jsonl"), str(tmp / "sc.jsonl"),
                                "test", "pass") == 0)
        entries = load_manifest()
        check("清单 1 条", len(entries) == 1)
        check("记了通过条数 26", entries[0]["recorded"]["pass_count"] == 26)
        check("记了两个指纹",
              len(entries[0]["prompt_sha"]) >= 8 and len(entries[0]["judge_sha"]) >= 8)
        check("可比（未改动）", check_comparable(entries[0]) == [])
        check("回放 pass 版本返回 0", replay(tmp / "r.json") == 0)

        # 改文件 → 应判不可比
        (tmp / "js.jsonl").write_text(
            "\n".join(json.dumps({"id": f"q{i:02d}", "score": 1}) for i in range(30)) + "\n",
            encoding="utf-8")
        reasons = check_comparable(load_manifest()[0])
        check("文件被改 → 报不可比", any("被改" in r for r in reasons))

        # 同名再登记会覆盖，不会重复
        add("good", str(tmp / "sc.jsonl"), str(tmp / "sc.jsonl"), "test", "pass")
        check("同一 label 不重复", len(load_manifest()) == 1)
    finally:
        MANIFEST = old
        for f in tmp.glob("*"):
            f.unlink(missing_ok=True)
        tmp.rmdir()

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
