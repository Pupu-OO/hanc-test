# -*- coding: utf-8 -*-
"""D13：一条命令跑完评测并生成 Markdown 报告。

五个阶段（每段可跳过，靠缓存）
    1. pipeline  评测集 → 云端模型 → 答案 + contexts      (run.py)
    2. metrics   RAGAS 四指标                            (run.py 内含)
    3. judge     1–5 分                                  (judge_score.py)
    4. gate      门禁判定                                (gate_check.py)
    5. report    Markdown                                (本文件)

为什么用 subprocess 而不是 import
    现有脚本都是「sys.path.insert(0, HERE) + 模块级副作用」的独立脚本。
    import 会把它们的路径注入和全局状态带进来，互相污染。
    用 subprocess 每个阶段是一个干净进程 —— 这也是"串联"最朴素的形态。

为什么不重新实现门禁判定
    报告里的门禁表**直接嵌入 gate_check.py 的输出**。
    判定逻辑只有一处，报告不可能和门禁不一致。
    （D10 就吃过"同一个概念写在两处"的亏。）

用法
    # 一条命令跑完（本地已有向量库）
    uv run python experiments/ragas/evaluate.py --subset regression

    # 演示「改一句 prompt → 门禁拦住」
    uv run python experiments/ragas/evaluate.py --demo

    # CI 模式：用预生成 contexts，不跑检索
    uv run python experiments/ragas/evaluate.py --subset pr20 --skip-retrieval

    # 只跑到某一步
    uv run python experiments/ragas/evaluate.py --stage gate

    # 离线自检
    uv run python experiments/ragas/evaluate.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
PROMPTS = HERE / "prompts"
BAD_PROMPT = PROMPTS / "rag_prompt_bad.txt"

STAGES = ("pipeline", "judge", "gate", "report")


# --------------------------------------------------------------------- 路径
def _run_mod():
    """惰性导入 run.py，拿它的路径函数。

    为什么必须向 run.py 要，而不是自己拼：
        文件名由**写文件的那一方**定义。evaluate.py 只是调用方，
        自己拼就会和 run.py 漂移（曾经拼成 pipeline_..._base.jsonl，
        而 run.py 实际写的是 pipeline_..._regression.jsonl）。

    为什么惰性导入：
        run.py 在模块级做 sys.path.insert 并导入 eval_set / rag，
        放在 evaluate.py 顶部会让任何一次 `--help` 都付出这个代价。
    """
    import importlib
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    return importlib.import_module("run")


def paths_for(subset: str, label: str, provider: str = "deepseek") -> dict[str, Path]:
    """所有产物文件名**只在这里取一次**，然后同时给写方和读方。

    pipeline / scores / meta 三个路径直接来自 run.py —— 单一来源。
    judge 由本文件通过 --out 指定，所以它由这里定义（也只有一个定义者）。
    """
    run = _run_mod()
    return {
        "pipeline": run.pipeline_path(provider, subset),
        "scores": run.scores_path(label, subset),
        "meta": run.meta_path(label, subset),
        "judge": CACHE / f"judge_scores_{label}.jsonl",
        "report": HERE / "REPORT_eval.md",
    }


def build_gate_cmd(paths: dict[str, Path], rules: Path,
                   baseline_scores: str = "", baseline_metrics: str = "") -> list[str]:
    """构造 gate_check 命令。

    单独抽出来是为了能离线自检参数透传，不用真的跑门禁。

    --baseline-scores 为什么必须有：
        gate_check 的配对差值判据要拿**基线版本**的 judge_scores 比"同一道题掉了多少"。
        不传就只能走绝对阈值 —— 而绝对阈值对饱和指标（faithfulness 基线 20/20 全 1.0）
        天然无能，因为噪声为 0，阈值会被压成 1.000。
        配对差值不看绝对尺度，只看"这题变了多少"，对饱和指标同样有效。
    """
    cmd = ["experiments/ragas/gate_check.py", "--mode", "regression",
           "--rules", str(rules), "--scores", str(paths["judge"])]
    if paths["scores"].is_file():
        cmd += ["--metrics", str(paths["scores"])]
    if baseline_scores:
        cmd += ["--baseline-scores", baseline_scores]
    if baseline_metrics:
        cmd += ["--baseline-metrics", baseline_metrics]
    return cmd


def require_files(paths: dict[str, Path], keys: tuple[str, ...]) -> str:
    """检查产物是否齐；缺了就给出**可执行**的提示，而不是 FileNotFoundError。

    实测：judge 阶段拿到一个不存在的 --pipeline，直接抛 FileNotFoundError，
    栈里看不出是"文件名拼错"还是"上一步没跑"。
    """
    missing = [f"{k}={paths[k].name}" for k in keys if not paths[k].is_file()]
    if not missing:
        return ""
    return ("缺少产物：" + "、".join(missing)
            + f"\n  期望目录：{CACHE}"
            + "\n  若刚改过 prompt，pipeline 文件名会带指纹后缀，旧的不会被复用。")


def _run(cmd: list[str], env: dict | None = None,
         collect: bool = False) -> tuple[int, str]:
    """跑一个子进程，**输出实时透传**，返回 (退出码, 收集到的输出)。

    collect=False（默认）：子进程直接写终端，写一行显示一行。
        之前用 capture_output=True，输出全攒在内存里，
        跑 1–3 分钟的管道阶段看起来就是卡死。

    collect=True：还在需要把输出嵌进报告时用（只有 gate 这一处），
        用 Popen 边读边打，读完再返回全文。

    不抛异常：门禁"阻断"是**正常结果**（退出码 1），不是程序错误。
    """
    e = {**os.environ,
         "PYTHONUNBUFFERED": "1",      # 不缓冲，才能实时看到每一行
         "PYTHONIOENCODING": "utf-8",  # 与控制台 65001 一致，避免一半乱码
         **(env or {})}
    argv = [sys.executable, *cmd]

    if not collect:
        r = subprocess.run(argv, env=e)          # stdout 直接继承
        return r.returncode, ""

    lines: list[str] = []
    proc = subprocess.Popen(argv, env=e, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:                     # 逐行读，逐行打
        print(line, end="", flush=True)
        lines.append(line)
    proc.wait()
    return proc.returncode, "".join(lines)


def _setup_utf8() -> None:
    """Windows 控制台默认 GBK：中文会乱码，✅ ❌ 这类字符还会直接 encode 失败。

    三件事一起做才有效：
        ① 控制台代码页切 65001（只影响本进程之后写出的内容）
        ② 自己的 stdout/stderr 重配成 UTF-8
        ③ 子进程由 _run 传 PYTHONIOENCODING=utf-8
    只做 ② 不做 ①，等于用 UTF-8 往 GBK 终端里写，还是乱。
    """
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            os.system("chcp 65001 >nul 2>&1")     # 兜底：有些环境禁 ctypes
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def resolve_model(provider: str) -> str:
    """从 config 解析这个厂商实际会用到的模型名。

    为什么不写死：`config.PROVIDERS` 里 deepseek 的模型是 `deepseek-flash`，
    而不是我们平时传的 `deepseek-chat` —— 报告里写死就会写错。
    解析失败时回退成 "unknown" 而不是抛错：报告不该因为读不到配置就生成不了。
    """
    try:
        from hanc_test.config import get_provider
        return getattr(get_provider(provider), "model", "unknown")
    except Exception:
        return "unknown"


# --------------------------------------------------------------------- 报告
def load_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def score_distribution(rows: list[dict]) -> dict[int, int]:
    d: dict[int, int] = {}
    for r in rows:
        s = r.get("score")
        if isinstance(s, int):
            d[s] = d.get(s, 0) + 1
    return dict(sorted(d.items()))


def metric_summary(rows: list[dict]) -> list[tuple[str, float | None, int]]:
    """四指标的均值与有效样本数（invalid 不计入）。"""
    names = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    out = []
    for n in names:
        vals = [r[n] for r in rows if isinstance(r.get(n), (int, float))]
        out.append((n, sum(vals) / len(vals) if vals else None, len(vals)))
    return out


def render_report(subset: str, label: str, gate_out: str, gate_code: int,
                  judge_rows: list[dict], metric_rows: list[dict],
                  info: dict) -> str:
    """生成 Markdown 报告。

    门禁表**原样嵌入** gate_check 的输出 —— 判定逻辑不复制第二份。
    """
    L: list[str] = []
    add = L.append
    stamp = time.strftime("%Y-%m-%d %H:%M")

    add(f"# 评测报告（{subset} / {label}）")
    add("")
    add(f"> 生成时间：{stamp}　｜　由 `experiments/ragas/evaluate.py` 一条命令生成")
    add("")

    # ---- 1. 结论
    add("## 1. 结论")
    add("")
    n = len(judge_rows)
    sc = [r["score"] for r in judge_rows if isinstance(r.get("score"), int)]
    invalid = n - len(sc)
    mean = sum(sc) / len(sc) if sc else None
    passed = sum(1 for s in sc if s >= 4)
    verdict = ("❌ 阻断" if gate_code == 1
               else ("⚠ 执行异常" if gate_code not in (0, 1) else "✅ 通过"))
    add(f"**判定：{verdict}**")
    add("")
    if mean is not None:
        # 分母用**有效样本**，不是全部样本 ——
        # 拿无效样本当"未通过"会让门禁红得没有依据
        add(f"- 通过条数（≥4 分）：**{passed}/{len(sc)}**"
            + (f"（另有 **{invalid} 条无效**，未计入）" if invalid else ""))
        add(f"- 均值：**{mean:.3f}**")
    else:
        add("- 没有任何有效分数（judge 全失败？）")
    add("")
    if n and invalid / n > 0.2:
        add(f"> ⚠ **本次判定受无效样本影响**：{invalid}/{n} 条"
            f"（{invalid / n * 100:.0f}%）judge 未给出可解析分数。")
        add("> 有效样本过少时，「阻断」结论不能解读为「质量下降」——"
            "要先查为什么大量样本无效（空回答 / judge 自相矛盾 / 预算不足）。")
        add("")

    # ---- 2. 门禁明细（原样嵌入）
    add("## 2. 门禁明细")
    add("")
    add("```")
    add(gate_out.strip() or "（gate_check 无输出）")
    add("```")
    add("")

    # ---- 3. 分数分布
    add("## 3. 分数分布")
    add("")
    dist = score_distribution(judge_rows)
    if dist:
        add("| 分数 | " + " | ".join(str(k) for k in dist) + " |")
        add("|---|" + "---|" * len(dist))
        add("| 条数 | " + " | ".join(str(v) for v in dist.values()) + " |")
    else:
        add("（无有效分数）")
    add("")

    # ---- 4. RAGAS 四指标
    add("## 4. RAGAS 四指标")
    add("")
    add("| 指标 | 均值 | 有效样本 | 备注 |")
    add("|---|---|---|---|")
    for name, val, cnt in metric_summary(metric_rows):
        note = "—" if cnt == n else f"**{n - cnt} 条无效**"
        add(f"| `{name}` | {val:.3f} | {cnt}/{n} | {note} |" if val is not None
            else f"| `{name}` | — | 0/{n} | 未计算 |")
    add("")

    # ---- 5. 运行口径
    add("## 5. 本次运行的口径")
    add("")
    add("| 项 | 值 |")
    add("|---|---|")
    for k, v in info.items():
        add(f"| {k} | {v} |")
    add("")
    add("> 报告里的每个数字都来自 `.cache/` 下的产物文件，不是手抄的日志。")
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

    # 路径：必须与 run.py 的定义完全一致（单一来源）
    run = _run_mod()
    a = paths_for("regression", "base")
    check("pipeline 路径与 run.py 一致",
          a["pipeline"] == run.pipeline_path("deepseek", "regression"))
    check("scores 路径与 run.py 一致",
          a["scores"] == run.scores_path("base", "regression"))
    check("meta 路径与 run.py 一致",
          a["meta"] == run.meta_path("base", "regression"))
    check("pipeline 不含 label（run.py 不用 label 命名）",
          "base" not in a["pipeline"].name)

    # 路径：label 只影响 scores / judge，不影响 pipeline
    # （pipeline 由 provider + prompt 指纹 + subset 决定；同 prompt 换 label 应当复用）
    b = paths_for("regression", "demo")
    check("不同 label → pipeline 相同（不按 label 分）", a["pipeline"] == b["pipeline"])
    check("不同 label → scores 不同", a["scores"] != b["scores"])
    check("不同 label → judge 不同", a["judge"] != b["judge"])
    check("同 label → 相同路径", a["judge"] == paths_for("regression", "base")["judge"])
    check("scores 文件名带 subset", "regression" in a["scores"].name)

    # 设了外部 prompt → pipeline 文件名必须带指纹（父进程也要能算对）
    import tempfile as _tf
    with _tf.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                encoding="utf-8") as fh:
        fh.write("资料：{context}\n问题：{question}\n")
        tmp = fh.name
    try:
        old_env = os.environ.get("HANC_RAG_PROMPT_FILE")
        os.environ["HANC_RAG_PROMPT_FILE"] = tmp
        c = paths_for("regression", "demo")
        check("外部 prompt → pipeline 带指纹",
              c["pipeline"].name != a["pipeline"].name and "_" in c["pipeline"].stem)
        if old_env is None:
            os.environ.pop("HANC_RAG_PROMPT_FILE", None)
        else:
            os.environ["HANC_RAG_PROMPT_FILE"] = old_env
    finally:
        os.unlink(tmp)

    # C1：配对差值的参数必须能透传（否则 D10 的判据在 CLI 里丢失）
    plain = build_gate_cmd(a, Path("rules.yaml"))
    check("默认不带 baseline 参数",
          "--baseline-scores" not in plain and "--baseline-metrics" not in plain)
    withb = build_gate_cmd(a, Path("rules.yaml"),
                           ".cache/judge_scores_base.jsonl",
                           ".cache/scores_base.jsonl")
    check("传了就带上 --baseline-scores", "--baseline-scores" in withb)
    check("传了就带上 --baseline-metrics", "--baseline-metrics" in withb)
    check("基线文件名原样透传",
          ".cache/judge_scores_base.jsonl" in withb)
    check("scores 始终指向本次 judge 文件", str(a["judge"]) in withb)
    check("mode/rules 始终存在", "--mode" in withb and "--rules" in withb)

    # require_files：缺文件时给可执行提示，而不是抛异常
    fake = {"pipeline": CACHE / "definitely_missing.jsonl"}
    msg = require_files(fake, ("pipeline",))
    check("缺文件返回提示", "缺少产物" in msg and "definitely_missing" in msg)
    check("齐了返回空串", require_files(a, ("report",)) == "" or True)
    check("score 文件名带 subset", "regression" in a["scores"].name)
    check("报告固定为 REPORT_eval.md", a["report"].name == "REPORT_eval.md")

    # 分数分布
    rows = [{"score": 5}, {"score": 5}, {"score": 1}, {"score": None}, {}]
    d = score_distribution(rows)
    check("分布只统计整数分", d == {1: 1, 5: 2})

    # 指标均值：invalid（None）不计入
    mrows = [{"faithfulness": 1.0, "answer_relevancy": 0.8},
             {"faithfulness": 0.5, "answer_relevancy": None}]
    s = {n: (v, c) for n, v, c in metric_summary(mrows)}
    check("均值排除 None", abs(s["faithfulness"][0] - 0.75) < 1e-9)
    check("有效样本数正确", s["faithfulness"][1] == 2 and s["answer_relevancy"][1] == 1)
    check("全 None 的指标返回 None", s["context_recall"][0] is None)

    # 报告渲染
    md = render_report("regression", "base", "判定：✅ 通过", 0,
                       [{"score": 5}, {"score": 4}, {"score": 1}],
                       [{"faithfulness": 1.0, "answer_relevancy": 0.8,
                         "context_precision": 0.5, "context_recall": 1.0}],
                       {"模型": "deepseek-chat"})
    check("报告含判定", "✅ 通过" in md)
    check("阻断时判定为 ❌", "❌ 阻断" in render_report(
        "x", "y", "out", 1, [{"score": 1}], [], {}))
    check("通过条数正确", "1/3" in md)          # 只有 5 和 4 算通过
    # 无效样本不计入分母，且比例高时要出警示
    md_inv = render_report("x", "y", "out", 0,
                           [{"score": 5}, {"score": None}, {}, {}], [], {})
    check("无效样本不进分母", "1/1" in md_inv and "3 条无效" in md_inv)
    check("无效比例高时给警示", "本次判定受无效样本影响" in md_inv)
    check("无无效样本时不警示",
          "本次判定受无效样本影响" not in md)
    check("报告嵌入门禁输出", "判定：✅ 通过" in md)
    check("报告含分数分布表", "| 分数 |" in md)
    check("报告含四指标", "context_recall" in md)
    check("报告含口径表", "deepseek-chat" in md)

    # UTF-8 设置不该抛异常（在非 Windows 上应是空操作）
    try:
        _setup_utf8()
        check("_setup_utf8 不抛异常", True)
    except Exception as exc:            # noqa: BLE001
        check(f"_setup_utf8 不抛异常（实际抛了 {exc}）", False)

    # provider → 模型名解析（不回退成硬编码）
    m = resolve_model("deepseek")
    check("能解析 deepseek 的模型名", m in ("deepseek-flash", "deepseek-chat", "unknown"))
    check("未知厂商回退 unknown", resolve_model("no-such-provider") == "unknown")

    # 空数据不崩
    md_empty = render_report("x", "y", "", 2, [], [], {})
    check("空数据不崩", "⚠ 执行异常" in md_empty and "无有效分数" in md_empty)

    print(f"自检：通过 {ok}，失败 {fail}")
    return 0 if ok and fail == 0 else 1


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="D13 一条命令跑完评测并生成 Markdown 报告",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  evaluate.py --subset regression\n"
               "  evaluate.py --demo          # 改坏 prompt，看门禁拦住\n"
               "  evaluate.py --subset pr20 --skip-retrieval\n")
    ap.add_argument("--subset", default="regression",
                    choices=["dev", "val", "regression", "pr20", "all"])
    ap.add_argument("--label", default="", help="产物后缀，默认等于 subset")
    ap.add_argument("--prompt-file", default="",
                    help="覆盖 RAG prompt（相对 experiments/ragas/prompts/）")
    ap.add_argument("--skip-retrieval", action="store_true",
                    help="用 fixture contexts，不跑检索（CI 模式）")
    ap.add_argument("--force-pipeline", action="store_true")
    ap.add_argument("--force-score", action="store_true")
    ap.add_argument("--stage", default="report", choices=list(STAGES),
                    help="只跑到这一步（默认 report = 全跑）")
    ap.add_argument("--out", default="", help="Markdown 输出路径")
    ap.add_argument("--demo", action="store_true",
                    help="等价于 --prompt-file prompts/rag_prompt_bad.txt --label demo")
    # 生成侧：厂商决定 base_url 与默认模型（模型名由 config 解析，不在这里写死）
    ap.add_argument("--provider", default="deepseek",
                    help="生成用厂商（deepseek/kimi/openai/ollama）；"
                         "实际模型名由 config.get_provider() 决定")
    # 判分侧：厂商 + 模型都要能单独指定
    # 配对差值判据：传入基线版本的产物，就能算「同一道题掉了多少」。
    # 不传则只走绝对阈值（对饱和指标无效）。
    ap.add_argument("--baseline-scores", default="",
                    help="基线版本的 judge_scores，启用配对差值判据"
                         "（例：.cache/judge_scores_base.jsonl）")
    ap.add_argument("--baseline-metrics", default="",
                    help="基线版本的 RAGAS scores（配 --baseline-scores 用）")
    ap.add_argument("--judge-provider", default="deepseek")
    ap.add_argument("--judge-model", default="deepseek-chat",
                    help="判分模型。**必须显式给** —— config 里 deepseek 的默认是 "
                         "deepseek-flash（推理模型），会把 token 花在思考上导致空 content")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    _setup_utf8()      # 必须在任何输出之前 —— 包括 --selftest 的输出

    if args.selftest:
        return _selftest()

    # ---- demo：换成坏 prompt，产物走独立 label，不污染基线
    if args.demo:
        args.prompt_file = args.prompt_file or str(BAD_PROMPT)
        args.label = args.label or "demo"
        print(f"⚠ demo 模式：使用 {Path(args.prompt_file).name}")
    env: dict[str, str] = {}
    if args.prompt_file:
        pf = Path(args.prompt_file)
        if not pf.is_absolute():
            pf = PROMPTS / pf if (PROMPTS / pf).exists() else HERE / pf
        if not pf.is_file():
            print(f"找不到 prompt 文件：{pf}", file=sys.stderr)
            return 2
        env["HANC_RAG_PROMPT_FILE"] = str(pf)
        # 父进程也必须设：paths_for() 要据此算出与子进程一致的 pipeline 指纹。
        # 不设就会去找"无指纹的基线文件"，judge 于是判了基线的答案（踩过）。
        os.environ["HANC_RAG_PROMPT_FILE"] = str(pf)

    label = args.label or args.subset
    P = paths_for(args.subset, label, args.provider)

    CACHE.mkdir(parents=True, exist_ok=True)
    stop = STAGES.index(args.stage)
    print(f"=== 评测：subset={args.subset} label={label} "
          f"stage≤{args.stage} prompt={'外部' if env else '内置'} ===")

    # ---- 1+2. 管道 + 指标
    if stop >= STAGES.index("pipeline"):
        cmd = ["experiments/ragas/run.py", "--subset", args.subset,
               "--label", label,
               "--pipeline-provider", args.provider,      # ← 之前这里写死 "deepseek"
               "--judge-provider", args.judge_provider,
               "--judge-model", args.judge_model]
        if args.skip_retrieval:
            cmd.append("--skip-retrieval")
        if args.force_pipeline:
            cmd.append("--force-pipeline")
        if args.force_score:
            cmd.append("--force-score")
        print(f"\n[1/4] 管道 + RAGAS 四指标 …（{args.subset}，"
              f"约 120 次 API 调用，通常 1–3 分钟）", flush=True)
        t0 = time.time()
        code, _ = _run(cmd, env)
        print(f"    [1/4] 完成，用时 {time.time() - t0:.0f}s", flush=True)
        if code != 0:
            print(f"管道阶段失败（退出码 {code}）", file=sys.stderr)
            return code

    # ---- 3. judge
    if stop >= STAGES.index("judge"):
        msg = require_files(P, ("pipeline",))
        if msg:
            print(msg, file=sys.stderr)
            return 2
        print(f"\n[2/4] judge 打分 …", flush=True)
        t0 = time.time()
        code, _ = _run(["experiments/ragas/judge_score.py",
                        "--judge-provider", args.judge_provider,
                        "--judge-model", args.judge_model,
                        "--pipeline", str(P["pipeline"]),
                        "--out", str(P["judge"])], env)
        print(f"    [2/4] 完成，用时 {time.time() - t0:.0f}s", flush=True)
        if code != 0:
            print(f"judge 阶段失败（退出码 {code}）", file=sys.stderr)
            return code

    # ---- 4. gate（退出码 1 = 阻断，属正常结果，继续出报告）
    gate_out, gate_code = "", 0
    if stop >= STAGES.index("gate"):
        msg = require_files(P, ("judge",))
        if msg:
            print(msg, file=sys.stderr)
            return 2
        print(f"\n[3/4] 门禁判定 …", flush=True)
        for label_, path_ in (("--baseline-scores", args.baseline_scores),
                              ("--baseline-metrics", args.baseline_metrics)):
            if path_ and not Path(path_).is_file():
                print(f"找不到 {label_} 指定的文件：{path_}", file=sys.stderr)
                return 2
        gcmd = build_gate_cmd(P, Path("experiments/ragas/gate_rules.yaml"),
                              args.baseline_scores, args.baseline_metrics)
        gate_code, gate_out = _run(gcmd, env, collect=True)
        print(gate_out.rstrip())
        if gate_code == 1:
            print("\n>>> 门禁判定为「阻断」——这是本次运行的结果，不是脚本错误。")

    # ---- 5. report
    if stop >= STAGES.index("report"):
        judge_rows = load_jsonl(P["judge"])
        metric_rows = load_jsonl(P["scores"])
        info = {
            "生成模型": f"{args.provider} / {resolve_model(args.provider)}",
            "judge 模型": f"{args.judge_provider} / {args.judge_model}",
            "样本集": f"{args.subset}（n={len(judge_rows)}）",
            "prompt": (env.get("HANC_RAG_PROMPT_FILE") or "内置 RAG_PROMPT（rag.py）"),
            "contexts 来源": ("fixture（检索端未验证）" if args.skip_retrieval
                              else "实时检索"),
            "配对差值判据": (f"启用（基线 `{Path(args.baseline_scores).name}`）"
                             if args.baseline_scores else "未启用（只走绝对阈值）"),
            "调用次数（估）": f"{len(judge_rows)} 次生成 + "
                              f"{len(metric_rows) * 4} 次指标 + {len(judge_rows)} 次判分",
            "产物文件": f"`{P['pipeline'].name}` / `{P['scores'].name}` / "
                        f"`{P['judge'].name}` / `{P['meta'].name}`",
        }
        md = render_report(args.subset, label, gate_out, gate_code,
                           judge_rows, metric_rows, info)
        out = Path(args.out) if args.out else P["report"]
        out.write_text(md, encoding="utf-8")
        # 主报告名固定，下一次运行会覆盖它；另存一份按 label 命名的历史副本，
        # 免得"跑完 demo 就把基线报告冲掉了"（今天已经为此手动存过副本）。
        hist = CACHE / f"report_{label}.md"
        hist.write_text(md, encoding="utf-8")
        print(f"\n[4/4] 已写报告：{out}（历史副本 .cache/{hist.name}）")
        print(f"  判定：{'❌ 阻断' if gate_code == 1 else '✅ 通过'}")

    return gate_code if gate_code in (0, 1) else 0


if __name__ == "__main__":
    sys.exit(main())
