# -*- coding: utf-8 -*-
"""D7 主流程：跑 RAG 管道 → 用四指标打分 → 存结果。

两步分开、各自可缓存，这是刻意的：
    管道输出（contexts / answer）要花钱、要调云端；
    打分（4 指标 × 30 条）也要花钱。
    改了指标实现就重跑第二步，不要连管道一起重跑。

为什么指标失败要记成 null 而不是 0：
    一个「judge 输出不可解析」被记成 0 分，和「模型确实答错」在报告里长得一样。
    前者是基础设施问题，后者是质量问题，混在一起会得出错误结论。
    （和 D6 里「空回答被当成答错」是同一类错误。）

用法
    匹配· --pipeline-provider deepseek --judge-provider deepseek
    uv run python experiments/ragas/run.py --pipeline-provider ollama --judge-provider ollama --limit 5
    uv run python experiments/ragas/run.py --rescore            # 只重打分，不重跑管道
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
RAG = HERE.parent / "rag"
CACHE = HERE / ".cache"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RAG))

import eval_set                                   # noqa: E402
import rag                                        # noqa: E402
from metrics import (JudgeError, METRICS, judge_model_name,  # noqa: E402
                     looks_like_reasoning, set_judge_model)

METRIC_NAMES = list(METRICS)

# 向量库后端：auto = 优先 Chroma（与 D6 交付物一致），无 chromadb 时回退 numpy
BACKEND = "auto"
RETRIEVAL = "hybrid"        # dense = 纯向量；hybrid = 向量 + BM25（RRF 融合）
CHUNK_SIZE = 300
TOP_K = 5

SPLIT_FILE = HERE / "split_v1.json"
PR_SUBSET_SIZE = 20         # PR 快套件的条数（排期表要求）
PR_SUBSET_SEED = 20261201   # 从 regression 里分层抽 20 条，固定 seed 才可复现


# ------------------------------------------------------------------ 子集与 contexts
def subset_ids(name: str) -> set[str] | None:
    """按 `split_v1.json` 取子集；返回 None 表示「全部」。

    why 要分 dev / regression：
        门禁跑在 regression 上，基线也只能从 regression 算（同源）。
        dev 只用来调 prompt，不参与定阈值——否则就是用复习题考试。

    why pr20 要分层抽：
        regression 里 12 normal / 6 vocab / 5 multi_hop / 7 long_doc，
        直接取前 20 条会全是 q01–q20，题型比例失真。
        按比例抽 8/4/3/5 = 20 条，两种集合的题型构成才一致。
    """
    if name == "all" or not name:
        return None
    if not SPLIT_FILE.is_file():
        raise SystemExit(f"找不到 {SPLIT_FILE.name}，先跑 expand_eval_set.py --write")
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    if name in ("dev", "val", "regression"):
        return set(split[name])
    if name == "pr20":
        rows = {r["id"]: r["mode"] for r in eval_set.as_rows()}
        reg = split["regression"]
        by_mode: dict[str, list[str]] = {}
        for i in reg:
            by_mode.setdefault(rows[i], []).append(i)
        import random
        rng = random.Random(PR_SUBSET_SEED)
        picked: list[str] = []
        for mode in sorted(by_mode):
            ids = sorted(by_mode[mode])
            rng.shuffle(ids)
            k = max(1, round(len(ids) * PR_SUBSET_SIZE / len(reg)))
            picked += ids[:k]
        return set(picked[:PR_SUBSET_SIZE])
    raise SystemExit(f"未知 subset：{name}（可选 all / dev / regression / pr20）")


FIXTURES = HERE / "fixtures"


def fixture_path() -> Path:
    """预生成 contexts 的存放位置。

    为什么放 ixtures/ 而不是 .cache/：
        .cache/ 被 .gitignore 忽略，文件进不了仓库 →
        CI 里 --skip-retrieval 就找不到它，等于这套机制不存在。
        ixtures/ 是正式目录（进 git），CI checkout 后直接可用。
    """
    return FIXTURES / f"contexts_fixture_{RETRIEVAL}.jsonl"


def fixture_meta_path() -> Path:
    return FIXTURES / f"contexts_fixture_{RETRIEVAL}.meta.json"


def corpus_sha() -> str:
    """语料指纹：改了 corpus.py 的任何正文，这个值就变。

    为什么需要：fixture 里存的是「某版语料 + 某套检索参数」下的召回结果。
    语料一改，旧 fixture 就过期了——但它看起来完全正常，
    最危险的不是报错，而是**悄悄用旧上下文跑新语料**，结论全错还查不出来。
    """
    import hashlib
    try:
        import corpus as _corpus
    except Exception:
        return "unknown"
    raw = "\n".join(f"{d['id']}\t{d['text']}" for d in _corpus.DOCS)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def current_fixture_meta() -> dict:
    return {
        "retrieval": "hybrid(rrf)" if _uses_hybrid() else "dense",
        "chunk_size": CHUNK_SIZE,
        "top_k": TOP_K,
        "corpus_sha": corpus_sha(),
    }


def check_fixture_fresh(meta_path: Path) -> list[str]:
    """比对 fixture 生成时的配置与当前配置，返回不一致项。

    任何一项不一致 → 这批 contexts 已经不能代表当前检索，
    用它跑出来的指标（尤其是 context_recall / precision）没有意义。
    """
    if not meta_path.is_file():
        return [f"缺少 {meta_path.name}（无法确认 fixture 是否过期）"]
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    cur = current_fixture_meta()
    labels = {"retrieval": "检索方式", "chunk_size": "分块大小",
              "top_k": "top_k", "corpus_sha": "语料指纹"}
    diffs = [f"{labels.get(k, k)}：{old.get(k)!r} → {cur[k]!r}"
             for k in cur if old.get(k) != cur[k]]
    return diffs


def load_fixture(path: Path) -> dict[str, dict]:
    """读「预生成 contexts」：CI 里没有 ollama，检索跑不起来，只能用它。

    这个文件是本地跑一次 `--dump-contexts` 生成的，
    内容就是每题召回哪些片段——把它提交进仓库，CI 才能在不装 ollama 的情况下跑评测。
    代价：CI 覆盖不到检索端（contexts 固定 → recall/precision 恒等于基线），
    这一点必须在报告里写明，不能当成「检索也验过了」。
    """
    if not path.is_file():
        raise SystemExit(
            f"找不到 contexts fixture：{path}\n"
            f"  本地跑一次：python experiments/ragas/run.py --dump-contexts\n"
            f"  该文件应当提交进 git（{FIXTURES.name}/ 不在 .gitignore 里）\n"
            f"  （需要本地 ollama + nomic-embed-text）")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def dump_contexts() -> int:
    """本地一次性生成 contexts fixture（需要 ollama）。

    存的是**完整 hits**（含 id / text / score / title），不是纯文本：
        `rag.answer()` 会把 `相似度 {score}` 拼进 prompt。
        如果只存文本、回放时补一个假 score，CI 里的 prompt 和本地就不一样了——
        那评测的就不是同一个东西。
    """
    rag.build(chunk_size=CHUNK_SIZE, backend=BACKEND)
    rows = []
    items = eval_set.as_rows()
    for i, item in enumerate(items, 1):
        hits = _search(item["question"])
        rows.append({"id": item["id"], "hits": hits})
        print(f"  [{i}/{len(items)}] {item['id']} 召回 {len(hits)} 段")
    fixture_path().parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(fixture_path(), rows)
    fixture_meta_path().write_text(json.dumps(
        {**current_fixture_meta(),
         "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
         "n_samples": len(rows)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    size_kb = fixture_path().stat().st_size / 1024
    print(f"contexts fixture 已存 {fixture_path().relative_to(HERE)}（{len(rows)} 条，{size_kb:.0f} KB）")
    print("提交进 git 后，CI 里就能用 --skip-retrieval 跑评测")
    return 0


def _uses_hybrid() -> bool:
    return RETRIEVAL != "dense"


def _search(question: str) -> list[dict]:
    """统一的检索入口：让『用哪条检索』只在这一处决定。"""
    if _uses_hybrid():
        from hybrid import hybrid_search
        return hybrid_search(question, k=TOP_K, chunk_size=CHUNK_SIZE,
                             method="rrf", backend=BACKEND)
    rag_retrieve = rag.retrieve
    return rag_retrieve(question, k=TOP_K, chunk_size=CHUNK_SIZE, backend=BACKEND)


def _suffix(subset: str = "all") -> str:
    """文件名后缀：只有非 all 的集合才加，避免和历史文件不兼容。

    为什么必须区分：`--subset pr20` 和全量跑如果共用同一个缓存文件名，
    后跑的会覆盖先跑的——CI 跑一次 PR 就把全量结果冲掉了。
    """
    return "" if subset in ("", "all") else f"_{subset}"


def prompt_tag() -> str:
    """外部 prompt 的指纹后缀；内置 prompt 返回空串。

    为什么内置 prompt 不加后缀：
        CI 与历史产物都按 `pipeline_deepseek_hybrid_regression.jsonl` 找文件，
        给内置 prompt 也加指纹会让所有既有文件失效、CI 全部找不到文件。

    为什么外部 prompt 必须加：
        `--label base` 和 `--label demo` 的区别**只在 prompt**，
        而 pipeline 复用只看 id → demo 会白拿 base 的答案，演示直接失效。
    """
    path = os.environ.get("HANC_RAG_PROMPT_FILE")
    if not path:
        return ""
    try:
        import hashlib
        # **直接读文件**算指纹，不用 rag.RAG_PROMPT。
        # 原因：调用方（如 evaluate.py 的父进程）import run 时已经把内置 prompt
        # 固化在 rag 模块里了，那时 HANC_RAG_PROMPT_FILE 还没设 → rag.RAG_PROMPT
        # 仍是内置那份 → 算出来的指纹和子进程看到的不一致，导致
        # "子进程写 a1b2c3d4 文件、父进程去找无指纹的基线文件"。
        # strip() 后再算：只差首尾空白的两份 prompt 语义相同。
        text = Path(path).read_text(encoding="utf-8")
        digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:8]
        return f"_{digest}"
    except Exception:
        # 读不到就没法算指纹：用 unknown 隔离，也绝不复用基线答案
        return "_unknown"


def pipeline_path(provider: str, subset: str = "all", tag: str | None = None) -> Path:
    """tag 为空时保持旧文件名（CI 兼容）；外部 prompt 由 prompt_tag() 给后缀。"""
    tag = prompt_tag() if tag is None else tag
    return CACHE / f"pipeline_{provider}{tag}_{RETRIEVAL}{_suffix(subset)}.jsonl"


def scores_path(label: str, subset: str = "all") -> Path:
    return CACHE / f"scores_{label}_{RETRIEVAL}{_suffix(subset)}.jsonl"


def meta_path(label: str, subset: str = "all") -> Path:
    """记录这次跑用了什么配置——报告头要读它，否则结果不可复现。"""
    return CACHE / f"meta_{label}_{RETRIEVAL}{_suffix(subset)}.json"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


# ------------------------------------------------------------------ 第一步：管道
def collect_pipeline(provider: str, limit: int | None = None, force: bool = False,
                     subset: str = "all", use_fixture: bool = False,
                     allow_stale: bool = False) -> list[dict]:
    path = pipeline_path(provider, subset)
    want = subset_ids(subset)
    items = [r for r in eval_set.as_rows() if want is None or r["id"] in want]
    if limit:
        items = items[:limit]

    # 增量：只补「缓存里没有的题」。
    # 旧逻辑是「文件存在就整份复用」——扩集后会把新增的题静默忽略，
    # 报告照样出，但只有一半样本，属于最危险的那种错。
    cached: dict[str, dict] = {}
    if path.exists() and not force:
        cached = {r["id"]: r for r in _read_jsonl(path)}
        reused = [it["id"] for it in items if it["id"] in cached]
        need_ids = {it["id"] for it in items if it["id"] not in cached}
        if not need_ids:
            print(f"复用已有管道输出：{len(reused)} 条（{path.name}，要重建加 --force-pipeline）")
            return [cached[i] for i in (it["id"] for it in items)]
        print(f"管道缓存命中 {len(reused)} 条，需补跑 {len(need_ids)} 条"
              f"（{path.name}）")
        items = [it for it in items if it["id"] in need_ids]
    scope = "全部" if subset in ("", "all") else subset
    print(f"跑管道：{len(items)} 条（provider={provider}，集合={scope}"
          + ("，用预生成 contexts" if use_fixture else "") + "）")

    fixture = None
    if use_fixture:
        stale = check_fixture_fresh(fixture_meta_path())
        if stale and not allow_stale:
            raise SystemExit(
                "contexts fixture 已过期，不能用来跑评测：\n  " + "\n  ".join(stale) +
                "\n\n  这批 contexts 是旧配置下召回的，用它算出来的" +
                " context_recall / context_precision 没有意义。\n" +
                "  处理方式（二选一）：\n" +
                "    ① 本地重生成并提交：python experiments/ragas/run.py --dump-contexts\n" +
                "    ② 明知过期仍要跑（仅调试）：加 --allow-stale-fixture")
        if stale and allow_stale:
            print("⚠ 用过期 fixture 跑（--allow-stale-fixture）：" + "；".join(stale))
        fixture = load_fixture(fixture_path())
    if fixture is not None:
        missing = [it["id"] for it in items if it["id"] not in fixture]
        if missing:
            raise SystemExit(
                f"contexts fixture 缺 {len(missing)} 条：{missing[:8]}…\n"
                f"  重跑：python experiments/ragas/run.py --dump-contexts")
        # 用 fixture 时不需要建索引，也不需要 ollama
    else:
        rag.build(chunk_size=CHUNK_SIZE, backend=BACKEND)

    rows = []
    for i, item in enumerate(items, 1):
        if fixture is not None:
            hits = fixture[item["id"]]["hits"]
        else:
            hits = _search(item["question"])
        answer = rag.answer(item["question"], hits, provider)
        rows.append({
            "id": item["id"], "mode": item["mode"],
            "question": item["question"], "ground_truth": item["ground_truth"],
            "paraphrases": item.get("paraphrases", []),
            "answer": answer,
            "contexts": [h["text"] for h in hits],
            "context_ids": [h["id"] for h in hits],
        })
        print(f"  [{i}/{len(items)}] {item['id']} 回答 {len(answer)} 字")
    merged = dict(cached)
    merged.update({r["id"]: r for r in rows})
    ordered = [merged[r["id"]] for r in
               ([x for x in eval_set.as_rows() if want is None or x["id"] in want])]
    _write_jsonl(path, ordered)
    print(f"管道输出已存 {path.name}（{len(ordered)} 条）")
    return ordered


# ------------------------------------------------------------------ 第二步：打分
def _metric_settled(old: dict, name: str) -> bool:
    """这个指标算不算「已经处理过、不必重算」。

    两种算结算：
        · 有值
        · 明确是空转（status=no_answer）—— 那是合法缺失，不是失败

    invalid（judge 返回空/不可解析/校验失败）**不算结算**，必须重试。
    实测踩过：context_precision 因 prompt 没写清 N 而长度不符，
    但同一条的 faithfulness 有值 → 旧逻辑认为整条已完成 → 永不重试，
    那 2 条就这样永久缺失。
    """
    if old.get(name) is not None:
        return True
    return old.get(f"{name}_status") == "no_answer"


def _score_reusable(old: dict | None, row: dict) -> bool:
    """这条题的旧分数能不能复用。

    三个条件缺一不可：
        ① 缓存里有这条题
        ② **答案没变**（重跑管道换了模型，答案就会变）
        ③ 至少有一个指标算出了值（全是 None 说明上次全失败了，要重试）

    为什么 ② 是最关键的一条：
        只看 ①②里的①，就会出现「答案已换、分数照用」——
        报告里的分数对应的不是当前这份回答，而它看起来完全正常。
    """
    if old is None:
        return False
    if old.get("answer") != row.get("answer"):
        return False
    return all(_metric_settled(old, n) for n in METRIC_NAMES)


def score_all(rows: list[dict], judge: str, label: str, force: bool = False,
              subset: str = "all") -> list[dict]:
    """按 id 增量打分：只补「没分数」或「答案变了」的题。

    两条复用前提，缺一不可：
        ① 这条题在缓存里**有分数**
        ② 它的 **answer 没变**

    为什么 ② 必须有：
        重跑管道换了模型 / 改了 prompt，答案会变。
        如果只看 ① 就复用，报告里的分数对应的是旧答案——
        分数看着正常，但它测的不是现在这份回答。这是最隐蔽的一类错。
    """
    path = scores_path(label, subset)
    cached: dict[str, dict] = {}
    if path.exists() and not force:
        cached = {r["id"]: r for r in _read_jsonl(path)}

    cur_judge = judge_model_name(judge)
    hit = [r for r in rows
           if _score_reusable(cached.get(r["id"]), r)
           and cached[r["id"]].get("judge_model") == cur_judge]
    need = [r for r in rows
            if not (_score_reusable(cached.get(r["id"]), r)
                    and cached[r["id"]].get("judge_model") == cur_judge)]
    answer_changed = [r["id"] for r in need
                      if r["id"] in cached and cached[r["id"]].get("answer")
                      != r.get("answer")]
    if answer_changed:
        print(f"⚠ 有 {len(answer_changed)} 条答案变了，旧分数作废，需要重打")
    if not need:
        print(f"复用已有打分：{len(hit)} 条（{path.name}，要重算加 --force-score）")
        return [cached[r["id"]] for r in rows]

    print(f"打分：缓存命中 {len(hit)} 条，需补打 {len(need)} 条 × "
          f"{len(METRIC_NAMES)} 指标 ≈ {len(need) * len(METRIC_NAMES)} 次 judge 调用"
          f"（judge={judge}）")
    out = []
    for i, row in enumerate(need, 1):
        rec = dict(row)
        rec["judge_model"] = cur_judge
        for name in METRIC_NAMES:
            try:
                res = METRICS[name](row, judge)
                if res.get("no_answer"):
                    rec[name] = None
                    rec[f"{name}_status"] = "no_answer"
                else:
                    rec[name] = res["score"]
                    rec[f"{name}_status"] = "ok"
                rec[f"{name}_detail"] = res["detail"]
            except (JudgeError, RuntimeError) as exc:
                rec[name] = None                       # 记 null，不是 0
                rec[f"{name}_status"] = "invalid"
                rec[f"{name}_detail"] = f"INVALID: {exc}"
        got = [f"{n}={rec[n]}" for n in METRIC_NAMES]
        print(f"  [{i}/{len(need)}] {row['id']:<4} " + "  ".join(got))
        out.append(rec)

    merged = dict(cached)
    merged.update({r["id"]: r for r in out})
    ordered = [merged[r["id"]] for r in rows]
    _write_jsonl(path, ordered)
    print(f"打分结果已存 {path.name}（{len(ordered)} 条）")
    return ordered


# ------------------------------------------------------------------ 汇总
def summarize(scored: list[dict]) -> dict:
    def status_of(r: dict, name: str) -> str:
        st = r.get(f"{name}_status")
        if st:
            return st
        return "ok" if r.get(name) is not None else "invalid"

    def mean_of(name: str, rows: list[dict]) -> tuple[float | None, int, int, int]:
        vals = [r[name] for r in rows if r.get(name) is not None]
        invalid = sum(1 for r in rows if status_of(r, name) == "invalid")
        no_answer = sum(1 for r in rows if status_of(r, name) == "no_answer")
        return (round(sum(vals) / len(vals), 4) if vals else None,
                len(vals), invalid, no_answer)

    summary = {"n": len(scored), "overall": {}, "by_mode": {}}
    for name in METRIC_NAMES:
        m, ok, bad, na = mean_of(name, scored)
        summary["overall"][name] = {"mean": m, "valid": ok,
                                     "invalid": bad, "no_answer": na}

    modes = sorted({r["mode"] for r in scored})
    for mode in modes:
        rows_m = [r for r in scored if r["mode"] == mode]
        summary["by_mode"][mode] = {
            "n": len(rows_m),
            **{name: mean_of(name, rows_m)[0] for name in METRIC_NAMES},
        }
    return summary


def print_summary(summary: dict) -> None:
    print()
    print("=" * 84)
    print("RAGAS 四指标汇总")
    print("=" * 84)
    print(f"{'指标':<20}{'均值':>8}{'有效':>6}{'无效':>6}{'空转':>6}")
    print("-" * 84)
    for name, v in summary["overall"].items():
        mean = "—" if v["mean"] is None else f"{v['mean']:.3f}"
        print(f"{name:<20}{mean:>8}{v['valid']:>6}{v['invalid']:>6}"
              f"{v.get('no_answer', 0):>6}")

    print()
    print(f"{'模式':<14}{'n':>3}" + "".join(f"{n[:12]:>14}" for n in METRIC_NAMES))
    print("-" * 84)
    for mode, v in summary["by_mode"].items():
        cells = "".join(
            f"{'—' if v[n] is None else f'{v[n]:.3f}':>14}" for n in METRIC_NAMES)
        print(f"{mode:<14}{v['n']:>3}{cells}")

    total_invalid = sum(v["invalid"] for v in summary["overall"].values())
    total_no_answer = sum(v.get("no_answer", 0) for v in summary["overall"].values())
    if total_invalid:
        print()
        print(f"⚠ 有 {total_invalid} 个指标值无效（judge 返回空/不可解析），未计入均值。")
    if total_no_answer:
        print(f"⚠ 有 {total_no_answer} 个指标值来自「空转」样本（答案只说资料里没有），"
              f"也不计入均值——否则 faithfulness 会被这类样本拉高，掩盖检索失败。")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RAGAS 四指标评测")
    ap.add_argument("--pipeline-provider", default="deepseek")
    ap.add_argument("--judge-provider", default="deepseek",
                    help="judge 必须用云端：1.5B 的判定不可信")
    ap.add_argument("--judge-model", default="deepseek-chat",
                    help="覆盖 judge 模型（例：deepseek-chat）。推理模型会把 token 花在思考上，"
                         "导致 max_tokens 被吃光、返回空内容")
    ap.add_argument("--label", default="",
                    help="本次运行的标签，决定缓存文件名（默认：judge 名）。"
                         "多次迭代建议用不同标签，便于生成对照表")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subset", default="all",
                    choices=["all", "dev", "val", "regression", "pr20"],
                    help="跑哪个子集：all=60 条；dev/val/regression 来自 split_v1.json；"
                         "pr20=从 regression 分层抽 20 条（CI 快套件）")
    ap.add_argument("--skip-retrieval", action="store_true",
                    help="不跑检索，改用预生成 contexts fixture（CI 没有 ollama）")
    ap.add_argument("--allow-stale-fixture", action="store_true",
                    help="明知 contexts fixture 过期仍用它跑（仅调试，结论不可用）")
    ap.add_argument("--dump-contexts", action="store_true",
                    help="本地生成 contexts fixture 后退出（需要 ollama）")
    ap.add_argument("--force-pipeline", action="store_true")
    ap.add_argument("--force-score", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="只重打分")
    args = ap.parse_args(argv)

    if args.dump_contexts:
        return dump_contexts()

    errs = eval_set.validate()
    if errs:
        print("评测集自检失败：" + "；".join(errs), file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    if args.judge_model:
        set_judge_model(args.judge_model)
    effective_judge = judge_model_name(args.judge_provider)
    if looks_like_reasoning(effective_judge):
        print(f"⚠ judge 用的是推理模型 {effective_judge}："
              f"它的 content 会被思考 token 吃空（finish_reason='length'），", file=sys.stderr)
        print(f"  大量指标会记成 invalid。建议 --judge-model deepseek-chat", file=sys.stderr)

    label = args.label or args.judge_provider
    rows = collect_pipeline(args.pipeline_provider, args.limit, args.force_pipeline,
                            subset=args.subset, use_fixture=args.skip_retrieval,
                            allow_stale=args.allow_stale_fixture)
    scored = score_all(rows, args.judge_provider, label,
                       args.force_score or args.rescore, subset=args.subset)
    summary = summarize(scored)
    print_summary(summary)

    meta = {
        "label": label,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pipeline_provider": args.pipeline_provider,
        "judge_provider": args.judge_provider,
        "judge_model": effective_judge,
        "retrieval": "hybrid(rrf)" if _uses_hybrid() else "dense",
        "retrieval_source": "fixture（CI 无 ollama）" if args.skip_retrieval else "live",
        "subset": args.subset,
        "chunk_size": CHUNK_SIZE,
        "top_k": TOP_K,
        "n_samples": len(scored),
        # 这批答案是哪版 prompt 产的 —— 没有这个字段就无法判断是否可比
        "prompt_file": os.environ.get("HANC_RAG_PROMPT_FILE") or "内置（rag.py）",
        "prompt_tag": prompt_tag() or "内置",
    }
    meta_path(label, args.subset).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out = CACHE / f"summary_{label}_{RETRIEVAL}{_suffix(args.subset)}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"汇总已存 {out.name}；配置已存 {meta_path(label, args.subset).name}")
    if args.skip_retrieval:
        print("⚠ 本次用预生成 contexts：context_recall / context_precision 恒等于基线，"
              "**不代表检索已验证**")
    print(f"耗时 {time.perf_counter() - t0:.1f} 秒")
    print(f"下一步：python experiments/ragas/report.py --label {label}")
    return 0


# ------------------------------------------------------------------ 自检
def _selftest() -> int:
    """只测不花钱的部分：子集选择、路径后缀、fixture 读写。

    为什么不测端到端：那要调云端 API 和 ollama，自检必须是零成本、可离线跑的。
    """
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {name}")

    # 模块级导入是否真的可见
    # 为什么单独测：这些名字曾写在 main() 里的局部 import，
    # 结果 score_all（模块级函数）看不到它们，运行时才 NameError。
    import sys as _sys
    _me = _sys.modules[__name__]
    check("judge_model_name 在模块级可见", hasattr(_me, "judge_model_name"))
    check("looks_like_reasoning 在模块级可见", hasattr(_me, "looks_like_reasoning"))
    check("set_judge_model 在模块级可见", hasattr(_me, "set_judge_model"))

    # 路径后缀
    check("all 不加后缀", _suffix("all") == "" and _suffix("") == "")
    check("非 all 加后缀", _suffix("pr20") == "_pr20")
    check("pipeline_path 按 subset 区分",
          pipeline_path("deepseek", "pr20", "") != pipeline_path("deepseek", "all", ""))
    # 显式给 tag：外部 prompt 必须和内置的落到不同文件
    check("外部 prompt 与内置 prompt 的 pipeline 不同",
          pipeline_path("deepseek", "regression", "_abcd1234")
          != pipeline_path("deepseek", "regression", ""))
    check("tag 为空时文件名保持旧格式",
          pipeline_path("deepseek", "regression", "").name
          == "pipeline_deepseek_hybrid_regression.jsonl")
    check("不同 tag → 不同文件",
          pipeline_path("deepseek", "regression", "_aaaa")
          != pipeline_path("deepseek", "regression", "_bbbb"))
    # 只差首尾空白的两份 prompt 应算出同一个 tag
    import hashlib as _h
    a = _h.sha256("abc".strip().encode()).hexdigest()[:8]
    b = _h.sha256("  abc\n".strip().encode()).hexdigest()[:8]
    check("首尾空白不影响指纹", a == b)

    # 指纹必须只由「文件内容」决定 —— 与当前进程里 rag.RAG_PROMPT 是否被覆盖无关
    import os as _os
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                     encoding="utf-8") as fh:
        fh.write("资料：\n{context}\n\n问题：{question}\n")
        tmp = fh.name
    try:
        old_env = _os.environ.get("HANC_RAG_PROMPT_FILE")
        _os.environ["HANC_RAG_PROMPT_FILE"] = tmp
        tag_a = prompt_tag()
        _os.environ["HANC_RAG_PROMPT_FILE"] = tmp
        tag_b = prompt_tag()
        check("同一文件两次调用指纹相同", tag_a == tag_b and tag_a.startswith("_"))
        check("指纹长度固定（_ + 8 位）", len(tag_a) == 9)
        _os.environ["HANC_RAG_PROMPT_FILE"] = str(Path(tmp).parent / "no_such.txt")
        check("文件不存在时返回 _unknown", prompt_tag() == "_unknown")
        if old_env is None:
            del _os.environ["HANC_RAG_PROMPT_FILE"]
        else:
            _os.environ["HANC_RAG_PROMPT_FILE"] = old_env
    finally:
        _os.unlink(tmp)

    # 子集
    if not SPLIT_FILE.is_file():
        print(f"  [SKIP] 缺 {SPLIT_FILE.name}，跳过子集测试")
    else:
        import json as _json
        split = _json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
        all_ids = {r["id"] for r in eval_set.as_rows()}
        check("all 返回 None", subset_ids("all") is None)
        d = subset_ids("dev")
        v = subset_ids("val")
        r = subset_ids("regression")
        check("dev 条数 = split 记录", len(d) == len(split["dev"]))
        check("val 条数 = split 记录", len(v) == len(split["val"]))
        check("regression 条数 = split 记录", len(r) == len(split["regression"]))
        check("dev 与 regression 不相交", not (d & r))
        check("dev 与 val 不相交", not (d & v))
        check("val 与 regression 不相交", not (v & r))
        check("三层并集 = 全部题目", (d | r | v) == all_ids)
        p20 = subset_ids("pr20")
        check("pr20 是 20 条", len(p20) == 20)
        check("pr20 取自 regression", p20 <= r)
        # pr20 应尽量分层：至少覆盖 3 种题型
        modes = {row["mode"] for row in eval_set.as_rows() if row["id"] in p20}
        check(f"pr20 覆盖至少 3 种题型（实际 {sorted(modes)}）", len(modes) >= 3)
        check("pr20 可复现", subset_ids("pr20") == p20)

    # fixture 读写
    tmp = CACHE / "_selftest_fixture.jsonl"
    CACHE.mkdir(parents=True, exist_ok=True)
    _write_jsonl(tmp, [{"id": "q01", "hits": [{"id": "d01#0", "text": "x", "score": 0.9}]}])
    fx = load_fixture(tmp)
    check("fixture 读回 1 条", len(fx) == 1)
    check("fixture 保留 score", fx["q01"]["hits"][0]["score"] == 0.9)
    tmp.unlink(missing_ok=True)

    # fixture meta：一致 → 无差异；改一项 → 报出来
    mtmp = CACHE / "_selftest_fixture.meta.json"
    cur = current_fixture_meta()
    mtmp.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
    check("配置一致时无差异", check_fixture_fresh(mtmp) == [])
    changed = dict(cur, chunk_size=999)
    mtmp.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    diffs = check_fixture_fresh(mtmp)
    check("分块大小变了会被发现", any("分块大小" in d for d in diffs))
    changed = dict(cur, corpus_sha="deadbeef")
    mtmp.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    check("语料变了会被发现", any("语料指纹" in d for d in check_fixture_fresh(mtmp)))
    mtmp.unlink(missing_ok=True)
    check("meta 缺失也会报警", check_fixture_fresh(CACHE / "_nope.meta.json") != [])

    # 增量判定：三个条件逐个验
    row_a = {"id": "q01", "answer": "A"}
    check("无缓存 → 需重打", not _score_reusable(None, row_a))
    # 现在要求「全部指标都结算」，所以四条都得有值
    check("答案一致 + 四个指标都有值 → 可复用",
          _score_reusable({"answer": "A", "faithfulness": 0.9,
                          "answer_relevancy": 0.9, "context_precision": 0.9,
                          "context_recall": 0.9}, row_a))
    check("答案变了 → 必须重打",
          not _score_reusable({"answer": "旧答案", "faithfulness": 0.9,
                              "answer_relevancy": 0.9, "context_precision": 0.9,
                              "context_recall": 0.9}, row_a))
    check("任一指标 invalid → 要重试",
          not _score_reusable({"answer": "A", "faithfulness": 1.0,
                              "answer_relevancy": 0.9, "context_precision": None,
                              "context_recall": 1.0,
                              "context_precision_status": "invalid"}, row_a))
    check("空转的 None 不算失败 → 可复用",
          _score_reusable({"answer": "A", "faithfulness": None,
                          "faithfulness_status": "no_answer",
                          "answer_relevancy": 0.9, "context_precision": 1.0,
                          "context_recall": 1.0}, row_a))
    check("答案一致但指标全 None → 要重试",
          not _score_reusable({"answer": "A", "faithfulness": None}, row_a))

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
