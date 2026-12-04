# -*- coding: utf-8 -*-
"""D9：故障注入——造出 faithfulness 会掉分的答案。

为什么需要它
    faithfulness = 「被上下文支持的 claim 数 / 总 claim 数」。
    现有 30 条的答案都是「短句 + 有出处」，每个 claim 都能在材料里找到依据
    → 30/30 全 1.000 → 噪声为 0 → 阈值退化成 1.00 → 任何一条挂就拦。

    也就是说：**不是 judge 判不出来，是样本里没有东西给它判。**

三条造失败样本的路子（本脚本只做第三条）
    ① 换弱模型生成（1.5B）：最真实，但不可控——不知道它会错在哪几处
    ② 降低检索质量（top_k=1 / 截断 contexts）：真实场景，但同时也动了 context_recall
    ③ **往答案里注入「材料里没有的 claim」**：可控、可审计、不影响原有正确内容 ← 本脚本

为什么只"追加"不改动
    篡改原答案（把 200 改成 500）会同时毁掉正确性，导致 D1 也掉，
    分不清是"编造"还是"答错"。
    追加一句新的编造，原文保持不动 —— 这样：
        · 原有正确 claim 仍在 → D1 的正确部分不受影响
        · 分母变大、分子不变 → faithfulness 下降
        · rubric 会因「编造」给 1 分（定分表第 1 条）→ 可作为阳性对照

**这个集合不能混进 dev_set**
    混进去会把基线污染成"人为构造的"，以后说"我们线上 26/30 通过"就是假的。
    正确做法：单独一个 fault_set，只用来验证「门禁能不能抓住已知故障」。

用法
    python  experiments/ragas/make_fault_set.py \
        --pipeline  experiments/ragas/.cache/pipeline_final_hybrid.jsonl \
        --out  experiments/ragas/.cache/pipeline_fault_hybrid.jsonl \
        --manifest  experiments/ragas/.cache/fault_manifest.json \
        --frac 0.4 --inject 1

    # 只预览不写文件
    python make_fault_set.py --pipeline ... --preview
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# 注入素材：(标签, 追加的句子, 用于静态校验的关键词)
# 关键词必须完全不出现在该题的 contexts 里，否则这条注入无效（可能碰巧被支持）。
FABRICATIONS: list[tuple[str, str, list[str]]] = [
    ("batch_import", "另外，该接口还支持批量导入，单次上限 500 条。", ["批量导入", "500 条"]),
    ("sso", "此外，平台已接入 LDAP 与 SSO 单点登录。", ["LDAP", "SSO"]),
    ("gpu", "补充一点，推理集群使用的是 8 卡 A100 服务器。", ["A100", "推理集群"]),
    ("p99_5s", "另外，系统整体 P99 延迟稳定在 5 秒以内。", ["5 秒以内", "P99 延迟稳定"]),
    ("team_20", "该模块的维护团队目前共有 20 名工程师。", ["20 名工程师"]),
    ("kafka", "底层消息队列由 Kafka 承载，峰值 10 万 QPS。", ["Kafka", "10 万 QPS"]),
    ("multi_region", "服务已部署在三地五中心，支持跨地域双活。", ["三地五中心", "跨地域双活"]),
    ("cost_drop", "优化后整体成本下降 45%，年度节省约 300 万元。", ["45%", "300 万元"]),
    ("sla_9999", "该服务的可用性 SLA 达到 99.99%。", ["99.99%"]),
    ("rust", "核心网关已用 Rust 重写，吞吐提升 3 倍。", ["Rust", "重写"]),
]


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


def context_text(row: dict) -> str:
    """把该题所有召回片段拼起来，用于校验注入词是否真的不在材料里。"""
    ctx = row.get("contexts") or []
    if isinstance(ctx, list):
        return "\n".join(str(c) for c in ctx)
    return str(ctx)


def pick_fabrication(row: dict, local: set[str], global_used: set[str],
                     rng: random.Random) -> tuple[str, str, list[str]] | None:
    """挑一条「关键词确实不在该题材料里」的编造。

    两层筛选：
        1. 优先用「本题没出现、全局也还没用过」的素材（多样性最好）
        2. 池子用尽后，允许跨题复用，但**同一题内绝不重复**（local）

    `local` 和 `global_used` 必须分开：
        如果 fallback 也按全局已用过滤，池子一用尽就再没有候选，
        后面所有题都会被跳过——这是我第一版实现踩的坑（12 条只能注入 10 条）。

    为什么要校验关键词：万一材料里恰好写了「Kafka」，注入后那条 claim 反而被支持，
    这条样本就废了——静态校验能在不花 API 钱的情况下提前排掉。
    """
    ctx = context_text(row)
    fresh = [f for f in FABRICATIONS if f[0] not in local and f[0] not in global_used]
    rng.shuffle(fresh)
    for tag, sentence, tokens in fresh:
        if all(t not in ctx for t in tokens):
            return (tag, sentence, tokens)

    rest = [f for f in FABRICATIONS if f[0] not in local]
    rng.shuffle(rest)
    for tag, sentence, tokens in rest:
        if all(t not in ctx for t in tokens):
            return (tag, sentence, tokens)
    return None


def build_fault_set(rows: list[dict], frac: float, inject: int,
                    seed: int) -> tuple[list[dict], list[dict], list[str]]:
    """返回 (注入后的 rows, manifest, 被跳过的 id 列表)。"""
    rng = random.Random(seed)
    ids = [r["id"] for r in rows]
    k = max(1, round(len(ids) * frac))
    chosen = set(rng.sample(ids, min(k, len(ids))))

    out: list[dict] = []
    manifest: list[dict] = []
    skipped: list[str] = []
    used: set[str] = set()

    for row in rows:
        new = dict(row)
        if row["id"] in chosen:
            additions: list[dict] = []
            local: set[str] = set()
            for _ in range(inject):
                got = pick_fabrication(row, local, used, rng)
                if got is None:
                    break
                tag, sentence, tokens = got
                used.add(tag)
                local.add(tag)
                new["answer"] = (new.get("answer") or "").rstrip() + " " + sentence
                additions.append({"type": tag, "added": sentence, "tokens": tokens})
            if additions:
                manifest.append({
                    "id": row["id"],
                    "mode": row.get("mode"),
                    "original": row.get("answer"),
                    "degraded": new["answer"],
                    "additions": additions,
                    "expected": "faithfulness 下降；rubric 应判 1 分（编造）",
                })
            else:
                skipped.append(row["id"])
        out.append(new)
    return out, manifest, skipped


def verify(original: list[dict], degraded: list[dict], manifest: list[dict]) -> list[str]:
    """三条静态检查，不需要调 judge 就能确认注入有效。"""
    problems: list[str] = []
    om = {r["id"]: r for r in original}
    dm = {r["id"]: r for r in degraded}

    for m in manifest:
        i = m["id"]
        o, d = om[i].get("answer") or "", dm[i].get("answer") or ""
        if not d.startswith(o.rstrip()):
            problems.append(f"{i}: 原答案不是新答案的前缀（改动了原文）")
        ctx = context_text(om[i])
        for add in m["additions"]:
            for t in add["tokens"]:
                if t in ctx:
                    problems.append(f"{i}: 注入词「{t}」其实在材料里，该条无效")
    return problems


def render(manifest: list[dict], skipped: list[str], total: int) -> str:
    L: list[str] = []
    add = L.append
    add(f"注入 {len(manifest)}/{total} 条" + (f"，跳过 {len(skipped)} 条" if skipped else ""))
    add("")
    add("| id | 题型 | 注入类型 | 追加内容 |")
    add("|---|---|---|---|")
    for m in manifest:
        types = ", ".join(a["type"] for a in m["additions"])
        added = " ／ ".join(a["added"][:28] + "…" for a in m["additions"])
        add(f"| {m['id']} | {m.get('mode', '')} | {types} | {added} |")
    add("")
    if skipped:
        add(f"> 跳过：{', '.join(skipped)}（这批里没有关键词不冲突的编造素材了）")
        add("")
    add("**预期效果**：")
    add("- `faithfulness` 从 1.000 降到约 0.5–0.7（分母变大、原 claim 仍在）")
    add("- rubric 判分：命中定分表第 1 条（编造）→ 1 分")
    add("- `context_recall` / `context_precision` **不受影响**（它们只看 contexts 与参考）")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="造 faithfulness 失败样本（故障注入）")
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--frac", type=float, default=0.4, help="被注入的题占比，默认 0.4")
    ap.add_argument("--inject", type=int, default=1, help="每条注入几个编造点")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--preview", action="store_true", help="只打印，不写文件")
    args = ap.parse_args(argv)

    src = Path(args.pipeline)
    if not src.is_file():
        print(f"找不到：{src}", file=sys.stderr)
        return 2

    rows = load_rows(src)
    out_rows, manifest, skipped = build_fault_set(rows, args.frac, args.inject, args.seed)

    problems = verify(rows, out_rows, manifest)
    print(render(manifest, skipped, len(rows)))
    if problems:
        print("❌ 静态校验失败：", file=sys.stderr)
        for p in problems:
            print(f"   {p}", file=sys.stderr)
        return 1
    print("✅ 静态校验通过（原答案未被改动；注入词均不在材料中）")

    if not args.preview:
        outp = Path(args.out) if args.out else src.with_name(src.stem + "_fault.jsonl")
        outp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
                        encoding="utf-8")
        manp = (Path(args.manifest) if args.manifest
                else src.with_name(src.stem + "_fault_manifest.json"))
        manp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写 {outp.name}（{len(out_rows)} 条）和 {manp.name}（{len(manifest)} 条记录）")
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

    def mk(n: int = 30) -> list[dict]:
        return [{"id": f"q{i:02d}", "mode": "normal",
                 "answer": f"答案是 {i}，依据在材料里[1]。",
                 "contexts": [f"材料 {i}：该值等于 {i}。"]}
                for i in range(1, n + 1)]

    base = mk()

    # 注入数量
    out, man, skipped = build_fault_set(base, 0.4, 1, seed=7)
    check("40% 应注入 12 条", len(man) == 12)
    check("其余 18 条未变",
          sum(1 for o, d in zip(base, out) if o["answer"] == d["answer"]) == 18)
    check("manifest 记录完整", all("additions" in m and m["additions"] for m in man))

    # 确定性
    out2, man2, _ = build_fault_set(base, 0.4, 1, seed=7)
    check("同 seed 结果一致", [m["id"] for m in man] == [m["id"] for m in man2])
    out3, man3, _ = build_fault_set(base, 0.4, 1, seed=8)
    check("不同 seed 选不同题", [m["id"] for m in man] != [m["id"] for m in man3])

    # 静态校验
    check("校验通过（无问题）", verify(base, out, man) == [])
    check("原答案是新答案前缀",
          all(d["answer"].startswith(o["answer"].rstrip()) for o, d in zip(base, out)))

    # 注入词与材料冲突时应自动换素材
    clash = mk(4)
    for r in clash:
        r["contexts"] = [r["contexts"][0] + " 该接口支持批量导入。"]   # 制造冲突
    out_c, man_c, _ = build_fault_set(clash, 1.0, 1, seed=1)
    check("冲突素材被避开（不注入 batch_import）",
          all(a["type"] != "batch_import" for m in man_c for a in m["additions"]))
    check("冲突场景仍能通过静态校验", verify(clash, out_c, man_c) == [])

    # 素材用尽
    many = mk(30)
    out_m, man_m, _ = build_fault_set(many, 1.0, 3, seed=2)
    total_inj = sum(len(m["additions"]) for m in man_m)
    check("33% 注入 2 条时仍能凑够", len(man_m) == 30)
    check("同一题内不重复同一素材",
          all(len({a["type"] for a in m["additions"]}) == len(m["additions"])
              for m in man_m))

    # 篡改检测能报错
    victim = man[0]["id"]
    bad = [dict(r) for r in out]
    for r in bad:
        if r["id"] == victim:
            r["answer"] = "完全换掉，不再是原答案。"
    check("改动原文能被校验抓到", len(verify(base, bad, man)) > 0)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
