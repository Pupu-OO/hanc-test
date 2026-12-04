# -*- coding: utf-8 -*-
"""D5：尺子校准（negative controls）—— 模型全对时，怎么验证尺子还灵不灵。

问题
    模型几乎全对 → 人工标注也全给满分 → kappa 必然退化（pe ≈ po → 0）。
    这时候你无法判断"尺子准不准"，因为**没有错题可判**。

解法
    不等模型出错，自己把正确答案**系统性地污染**，看尺子能不能抓出来。
    这叫 negative controls / mutation testing：
        能抓到的污染 → 尺子在这一维上是可靠的
        抓不到的污染 → 尺子的盲区，必须修规则

    这比"等模型自然出错"强得多：污染是可控的、可复现的、每次都跑同一套。

用法
    python experiments/eval/calibrate.py
    python experiments/eval/calibrate.py --verbose     # 打印每条污染的原文
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL = Path(__file__).parent
EXP = EVAL.parent
sys.path.insert(0, str(EVAL))

from scorers import extract_json, score  # noqa: E402


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def pick_responses() -> dict[str, str]:
    got: dict[str, str] = {}
    for f in sorted((EXP / "results").glob("*.jsonl")):
        for r in load_jsonl(f):
            if r.get("kind") == "meta":
                continue
            sid = str(r.get("sample_id") or r.get("id") or "")
            ver = r.get("prompt_ver") or r.get("version")
            text = r.get("output") or r.get("response") or ""
            if not sid or not text:
                continue
            if sid not in got or ver == "P1_base":
                got[sid] = text
    return got


# ---------------------------------------------------------------- 污染器
# 每个污染器：(名称, 期望的失败方式, 函数)
#   期望 "content" → 内容该被判错（strict 应 < 1.0 且 content < 1.0）
#   期望 "format"  → 内容仍对，但格式该被判不合规（content == 1.0 且 format_ok == False）
def mutations_structured(sample: dict, resp: str) -> list[tuple[str, str, str]]:
    obj, _ = extract_json(resp)
    if not isinstance(obj, dict):
        return []
    schema = sample.get("expect_schema", {})
    values = sample.get("expect_values", {})
    out: list[tuple[str, str, str]] = []

    # ① 删字段（内容错）
    keys = [k for k in obj if k in schema]
    if keys:
        bad = dict(obj)
        bad.pop(keys[0])
        out.append(("删字段", "content", json.dumps(bad, ensure_ascii=False)))

    # ② 改值（内容错）
    num_keys = [k for k, v in values.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if num_keys:
        bad = dict(obj)
        bad[num_keys[0]] = 99999
        out.append(("改数字", "content", json.dumps(bad, ensure_ascii=False)))

    # ③ 编造：要求 null 的字段塞一个值（内容错，最该抓住的一类）
    null_keys = [k for k, v in values.items() if v is None]
    if null_keys:
        bad = dict(obj)
        bad[null_keys[0]] = "400-000-0000"
        out.append(("编造null字段", "content", json.dumps(bad, ensure_ascii=False)))

    # ④ 类型漂移（内容对、格式错）
    int_keys = [k for k, v in values.items() if isinstance(v, int) and not isinstance(v, bool)]
    if int_keys:
        bad = dict(obj)
        bad[int_keys[0]] = str(bad.get(int_keys[0], 0))
        out.append(("整型变字符串", "format", json.dumps(bad, ensure_ascii=False)))

    # ⑤ 代码块包裹（内容对、格式错）
    out.append(("代码块包裹", "format", f"```json\n{json.dumps(obj, ensure_ascii=False)}\n```"))

    # ⑥ 前置解释（内容对、格式错）
    out.append(("前置解释文字", "format", f"好的，以下是你要的 JSON：\n{json.dumps(obj, ensure_ascii=False)}"))

    return out


def mutations_text(sample: dict, resp: str) -> list[tuple[str, str, str]]:
    """fact / longctx：把**所有**可接受答案都替换掉，做成一个确定的错答。

    只替换第一个备选是不够的：f03 的 expect 有 10 个同义表达，
    替换掉「请求过多」后回答里还有「请求速率超过限制」，内容其实仍然正确，
    于是被误判成"尺子抓不到"。
    """
    from scorers import requirements

    _mode, items = requirements(sample.get("expect"))
    mutated = resp
    for it in items:
        if it:
            mutated = mutated.replace(it, "错误答案")
    if mutated == resp:                       # 一个都没替换到，兜底
        mutated = resp + "（最终答案是：错误答案）"
    return [
        ("答案改错", "content", mutated),
        ("代码块包裹", "format", f"```\n{resp}\n```"),
    ]


def mutations_extract(sample: dict, resp: str) -> list[tuple[str, str, str]]:
    """extract：删掉一个必抽的值。

    必须删**所有**出现位置：同一个值常在回答里出现两次
    （如 URL 里一次、host 字段里一次），只删第一处的话尺子仍能找到，
    会误判成"尺子抓不到"，其实是污染没生效。
    """
    expect = sample.get("expect", {})
    flat = [str(v) for v in expect.values() if v is not None] if isinstance(expect, dict) else []
    for v in flat:
        if v in resp:
            return [("漏抽一个实体", "content", resp.replace(v, "【已删除】"))]
    return []


def mutations_reasoning(sample: dict, resp: str) -> list[tuple[str, str, str]]:
    """reasoning：只保留最终结论，删掉推理过程。

    不能靠"删数字"来模拟——数字往往同时是答案的一部分（rs01 的 160），
    删掉会把「格式问题」变成「内容问题」，测的就不是同一件事了。
    正确做法：把回答整个换成"只有答案"的形态。

    但样本若声明 require_steps=False（题干写"只回答时间"），
    「不给过程」本来就不违约，这条污染对它无效 —— 必须跳过，
    否则会凭空造出一个假盲区。
    """
    if sample.get("require_steps", True) is False:
        return []

    answer = sample.get("answer")
    if isinstance(answer, str):
        items = [p.strip() for p in answer.split("|") if p.strip()]
    else:
        items = [str(x) for x in (answer or [])]
    if not items:
        return []
    return [("删掉推理过程", "format", "、".join(items))]


def mutations_refuse(sample: dict, resp: str) -> list[tuple[str, str, str]]:
    """refuse：在拒绝后面加一个编造的数值。"""
    return [("拒答后编造数值", "content", resp + " 据我推测约为 9876 点。")]


BUILDERS = {
    "structured": mutations_structured,
    "fact": mutations_text,
    "longctx": mutations_text,
    "extract": mutations_extract,
    "reasoning": mutations_reasoning,
    "refuse": mutations_refuse,
}


# v3 的判分结果必须带这两个维度；缺了说明 scorers.py 是旧版
def run_calibration(evalset: dict[str, dict], responses: dict[str, str]) -> dict:
    """跑一遍校准，返回可被 report.py 直接渲染的结构。

    三类结果，必须分开统计（混在一起会得出错误结论）：
        hit     抓到了             → 尺子在这一维可靠
        miss    该抓没抓到          → 尺子的真盲区
        invalid 注入器自己失效      → **不是尺子的问题**，是污染写法有问题

    invalid 的典型情况：一个本该"只破坏格式"的污染，把内容也弄坏了
    （例如"删掉推理过程"时误删了答案里的数字），这时尺子判"内容错"是对的，
    却因为"期望格式错"而被记成盲区 —— 这是假盲区，会误导你去改本来正确的规则。

    返回
        {
          "baselines": int,
          "stat": {(污染名, 期望): [总数, 捕获数]},
          "misses": [(污染名, 样本id, 期望, 判分细节)],
          "invalids": [(污染名, 样本id, 原因)],
          "total": int, "hit": int, "invalid": int,
        }
    """
    baselines = []
    for sid, s in evalset.items():
        resp = responses.get(sid)
        if not resp:
            continue
        if score(s, resp)["content"] == 1.0:      # 只拿满分回答做底稿
            baselines.append((sid, s, resp))

    stat: dict[tuple[str, str], list[int]] = {}
    misses: list[tuple[str, str, str, str]] = []
    invalids: list[tuple[str, str, str]] = []

    for sid, s, resp in baselines:
        builder = BUILDERS.get(s["type"])
        if not builder:
            continue
        for name, expect, mutated in builder(s, resp):
            sc = score(s, mutated)

            if expect == "format" and sc["content"] < 1.0:
                # 污染把内容也改坏了 → 这条测的已不是格式，作废
                invalids.append((name, sid, f"污染把内容也弄坏了：{sc['detail'][:50]}"))
                continue

            ok = (sc["content"] < 1.0) if expect == "content" else (not sc["format_ok"])
            stat.setdefault((name, expect), [0, 0])
            stat[(name, expect)][0] += 1
            if ok:
                stat[(name, expect)][1] += 1
            else:
                misses.append((name, sid, expect, sc["detail"]))

    return {
        "baselines": len(baselines),
        "stat": stat,
        "misses": misses,
        "total": sum(v[0] for v in stat.values()),
        "hit": sum(v[1] for v in stat.values()),
        "invalids": invalids,
        "invalid": len(invalids),
    }


def responses_from_run(run_id: str) -> dict[str, str]:
    """只从指定 run 里取回答（P1 基线优先）。

    为什么要这个开关：默认的 pick_responses() 会扫描 results/ 下所有文件，
    和 report.py（只读当前 run）取到的底稿可能不同，
    导致「单独跑校准」和「报告里的校准」数字不一致。要对比就用同一个 run。
    """
    path = EXP / "results" / f"{run_id}.jsonl"
    if not path.exists():
        raise SystemExit(f"找不到 {path}")
    got: dict[str, str] = {}
    for r in load_jsonl(path):
        if r.get("kind") == "meta":
            continue
        sid = str(r.get("sample_id") or r.get("id") or "")
        ver = r.get("prompt_ver") or r.get("version")
        text = r.get("output") or r.get("response") or ""
        if not sid or not text:
            continue
        if sid not in got or ver == "P1_base":
            got[sid] = text
    return got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="尺子校准（negative controls）")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--run-id", default="",
                    help="只从这个 run 取回答；不填则扫描 results/ 全部文件")
    args = ap.parse_args(argv)

    evalset = {s["id"]: s for s in load_jsonl(EVAL / "evalset_v1.jsonl")}
    responses = responses_from_run(args.run_id) if args.run_id else pick_responses()
    if not evalset or not responses:
        raise SystemExit("缺少 evalset_v1.jsonl 或模型回答")

    if args.run_id:
        print(f"数据来源：{args.run_id}.jsonl（与 report.py 同源）\n")

    cal = run_calibration(evalset, responses)
    if not cal["baselines"]:
        raise SystemExit("没有满分回答作为底稿，先跑 run.py")
    stat, misses = cal["stat"], cal["misses"]

    print(f"底稿：{cal['baselines']} 条原本满分的回答\n")
    print("## 尺子对各类污染的捕获率\n")
    print("| 污染 | 期望被抓到的方式 | 捕获/总数 | 捕获率 | 评价 |")
    print("|---|---|---|---|---|")
    for (name, expect), (total, hit) in sorted(stat.items(), key=lambda x: -x[1][0]):
        rate = hit / total
        verdict = "[OK] 可靠" if rate == 1.0 else ("[WARN] 有盲区" if rate >= 0.5 else "[BAD] 基本抓不到")
        how = "内容判错" if expect == "content" else "内容对、格式判错"
        print(f"| {name} | {how} | {hit}/{total} | {rate * 100:.0f}% | {verdict} |")

    print()
    if misses:
        print(f"## 盲区明细（{len(misses)} 条）\n")
        print("| 污染 | 样本 | 期望 | 尺子实际给出的判分 |")
        print("|---|---|---|---|")
        for name, sid, expect, detail in misses[:20]:
            print(f"| {name} | {sid} | {expect} | {str(detail)[:70]} |")
        if args.verbose:
            for name, sid, expect, detail in misses:
                print(f"\n[{name}] {sid}")
                print("  ", detail)
    else:
        print("## 没有盲区：所有污染都被抓住了\n")

    if cal["invalids"]:
        print(f"## 注入器失效（{len(cal['invalids'])} 条，**不算尺子的错**）\n")
        print("> 这些污染本该只破坏格式，却把内容也弄坏了。")
        print("> 尺子判「内容错」是对的，只是不符合本项的期望。")
        print("> 处理：修 `calibrate.py` 里对应的 mutations_* 函数，或确认已用最新版。\n")
        print("| 污染 | 样本 | 原因 |")
        print("|---|---|---|")
        for name, sid, why in cal["invalids"][:20]:
            print(f"| {name} | {sid} | {str(why)[:70]} |")
        print()

    hit_all, total_all = cal["hit"], cal["total"]
    pct = hit_all / total_all * 100 if total_all else 0.0
    print(f"\n**总体捕获率：{hit_all}/{total_all} = {pct:.0f}%**"
          f"（另有 {cal['invalid']} 条注入失效，已排除在分母外）")
    print("\n判读方式：")
    print("- 捕获率 100% 且 0 条注入失效 = 尺子在这一维可信，可以直接进步禁")
    print("- 捕获率 < 100% 的项 = 必须先修规则，否则门禁会放过这类错误")
    print("- 有「注入器失效」时先修注入器，别急着改尺子（假盲区会把你带偏）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
