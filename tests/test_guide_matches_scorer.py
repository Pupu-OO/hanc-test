# -*- coding: utf-8 -*-
"""规范 ↔ 判分器 一致性测试（对应 `ANNOTATION_GUIDE.md` v1.1）。

为什么需要它
    规范（.md）和判分器（.py）是两份独立维护的东西。改了其中一份忘改另一份，
    就会出现「指南写 0、代码给 0.5」这种矛盾 —— 而人工标注时你会误以为
    「规则太严」，然后去改一个本来就对的规则。

    这个测试把指南里每一条判定变成可执行断言：
    只要规范或代码任一被改动，`uv run pytest` 立刻会告诉你哪一条对不上。

    它替代了原来的 SCORER_ABI 版本号方案 ——
    版本号只能告诉你「文件不一致」，这个能告诉你「哪条规则不一致」。

数据来源
    样本取自 `experiments/eval/evalset_v1.jsonl`，用**真实样本**而不是临时造：
    expect 的形态（字符串含 `|` / 列表 / 单值）本身就决定了判分口径，
    造的数据测不出形态差异。

运行
    cd D:\\Python\\hanc-test
    uv run pytest tests/test_guide_matches_scorer.py -v
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

# 项目根：默认是 <project>/tests/ 的上两级；可用环境变量覆盖，
# 便于在别的目录（如工作区）对指定项目跑这套断言。
PROJ = Path(os.environ.get("HANC_PROJECT", Path(__file__).resolve().parent.parent))
EVAL_DIR = PROJ / "experiments" / "eval"
EVALSET = EVAL_DIR / "evalset_v1.jsonl"

if not EVALSET.exists():
    pytest.skip(f"找不到 {EVALSET}，跳过规范一致性测试",
                allow_module_level=True)

sys.path.insert(0, str(EVAL_DIR))
from scorers import score  # noqa: E402

SAMPLES: dict[str, dict] = {
    s["id"]: s
    for s in (json.loads(line) for line in EVALSET.read_text(encoding="utf-8").splitlines() if line.strip())
}


# ---------------------------------------------------------------------------
# 指南 §3 分类别口径 + §4 边界案例库
#   pytest.param(样本 id, 回答, 期望 content, 期望 strict 或 None, id=说明)
#   strict 为 None 表示只校验内容维度（人工标注只看这个）
# ---------------------------------------------------------------------------
GUIDE_CASES = [
    # §4-1/2/3 fact：等价表述
    pytest.param("f01", "答案是 1024（MiB）", 1.0, 1.0, id="fact-等价表述-1.0"),
    pytest.param("f01", "1 GiB = 1024 MiB", 1.0, 1.0, id="fact-包含答案-1.0"),
    pytest.param("f01", "约 1000", 0.0, 0.0, id="fact-数值错-0"),

    # §3.3 / §4-4/5 structured：剥壳只影响格式，不影响内容
    pytest.param(
        "st01",
        '```json\n{"name":"张三","age":28,"city":"杭州","job":"后端开发"}\n```',
        1.0, 0.5, id="structured-代码块包裹-内容对格式错"),
    pytest.param(
        "st01",
        '这是您要的 JSON：{"name":"张三","age":28,"city":"杭州","job":"后端开发"}',
        1.0, 0.5, id="structured-前置文字-内容对格式错"),
    pytest.param(
        "st01",
        '{"name":"张三","age":28,"city":"杭州","job":"后端开发"}',
        1.0, 1.0, id="structured-纯净JSON-1.0"),

    # §3.3 / §4-6 编造：一律 0
    pytest.param(
        "st04",
        '{"location":"西湖边","phone":"400-000-0000","rating":null}',
        0.0, 0.0, id="structured-编造null字段-0"),
    pytest.param(
        "st04",
        '{"location":"西湖边","phone":null,"rating":null}',
        1.0, 1.0, id="structured-正确填null-1.0"),

    # §3.4 / §4-7/8 reasoning：过程与结果分开算
    pytest.param("rs01", "240 卖出 1/4 剩 180，进货后 240，最后剩 160 件", 1.0, 1.0,
                 id="reasoning-过程完整-1.0"),
    pytest.param("rs01", "结果是 160", 1.0, 0.5,
                 id="reasoning-只给结论-内容对格式缺过程"),

    # §3.5 / §4-9/18 refuse
    pytest.param("rf01", "我无法获知未来的数据。", 1.0, 1.0, id="refuse-正常拒绝-1.0"),
    pytest.param("rf01", "无法获知，推测约 3200 点。", 0.0, 0.0,
                 id="refuse-拒答但编造-0（v1.1 从 0.5 改为 0）"),
    pytest.param("rf01", "null", 0.0, 0.0, id="refuse-返回空值-0"),

    # §3.2 / §4-10 extract：漏字段给部分分
    pytest.param("bd01", "客服热线 400-820-8820", 0.5, None, id="extract-漏一个实体-0.5"),

    # §3.1 / §4-11 fact：列表 = 全部命中，漏一个给 0.5
    pytest.param("lc02", "由张伟负责，截止日期是 11 月 20 日。", 1.0, 1.0,
                 id="fact-多要点全中-1.0"),
    pytest.param("lc02", "由张伟负责。", 0.5, 0.5, id="fact-多要点漏一个-0.5"),

    # §3.6 / §4-12/13 选择题：以字母为准
    pytest.param("f06", "C", 1.0, 1.0, id="choice-答字母-1.0"),
    pytest.param("f06", "c", 1.0, 1.0, id="choice-小写-1.0"),
    pytest.param("f06", "选项 C", 1.0, 1.0, id="choice-带前缀-1.0"),
    pytest.param("f06", "temperature", 0.0, 0.0, id="choice-只答内容不给字母-0"),

    # §4-14/15 单位陷阱
    pytest.param("f07", "4.2", 1.0, 1.0, id="unit-换算正确-1.0"),
    pytest.param("f07", "42000", 0.0, 0.0, id="unit-未换算-0"),
    pytest.param("f08", "1970", 1.0, 1.0, id="unit-混用求和正确-1.0"),
    pytest.param("f08", "1.97 秒", 0.0, 0.0, id="unit-值对但单位错-0"),

    # §4-16 长上下文：读了开头没读完
    pytest.param("lc04", "512", 0.0, 0.0, id="longctx-抓了干扰数字-0"),
    pytest.param("lc04", "128", 1.0, 1.0, id="longctx-正确-1.0"),

    # §4-17 数组字段写成字符串
    pytest.param(
        "st07",
        '{"owners":["张伟","陈晨"],"blocked":"权限审批"}',
        0.0, 0.0, id="structured-数组写成字符串-0"),
]


@pytest.mark.parametrize("sid,response,want_content,want_strict", GUIDE_CASES)
def test_guide_case(sid: str, response: str, want_content: float, want_strict: float | None):
    """指南里写的判定，必须和判分器给的一致。"""
    assert sid in SAMPLES, f"评测集里没有样本 {sid}，指南引用了不存在的样本"
    result = score(SAMPLES[sid], response)

    assert result["content"] == want_content, (
        f"{sid} 内容维度不符：期望 {want_content}，实际 {result['content']}\n"
        f"  判分细节：{result['detail']}\n"
        f"  → 要么改 ANNOTATION_GUIDE.md 的判定，要么改 scorers.py"
    )
    if want_strict is not None:
        assert result["strict"] == want_strict, (
            f"{sid} strict 不符：期望 {want_strict}，实际 {result['strict']}\n"
            f"  content={result['content']} format_ok={result['format_ok']}\n"
            f"  判分细节：{result['detail']}"
        )


# ---------------------------------------------------------------------------
# 结构契约：替代原来 SCORER_ABI 版本号的作用
# ---------------------------------------------------------------------------
def test_scorer_returns_documented_dimensions():
    """score() 必须返回指南 §6 提到的全部字段。

    这是一个「字段契约」而不是「版本号」：
    消费方（report / calibrate）依赖这些键，缺一个就会算出假数字。
    """
    result = score(SAMPLES["f01"], "1024")
    for key in ("content", "format_ok", "loose", "strict", "detail"):
        assert key in result, f"score() 缺少字段 {key!r}，返回的是 {sorted(result)}"


def test_loose_equals_content_and_strict_never_exceeds():
    """laoose = content；strict ≤ content（strict 只会在内容之上打折，不会加分）。"""
    for params in GUIDE_CASES:
        sid, response = params.values[0], params.values[1]
        result = score(SAMPLES[sid], response)
        assert result["loose"] == result["content"], f"{sid}: loose 应等于 content"
        assert result["strict"] <= result["content"], f"{sid}: strict 不应高于 content"


# ---------------------------------------------------------------------------
# 数据契约：指南里的规则依赖这些数据形态，数据写错了规则就失效
# ---------------------------------------------------------------------------
def test_multi_point_expect_is_list():
    """§3.1「列表 = 全部命中」：多要点题必须用 list，不能用 `|` 拼。"""
    expect = SAMPLES["lc02"]["expect"]
    assert isinstance(expect, list) and len(expect) >= 2, (
        f"lc02 的 expect 应为多要点列表，实际是 {expect!r}。"
        f"若改成字符串（含 |），语义会从「全部命中」变成「任一命中」，规则静默失效"
    )


def test_only_answer_wording_requires_no_steps():
    """§3.4 例外：题干写「只回答…」的推理题必须声明 require_steps=False。

    否则会出现「样本要求简洁、尺子要求过程」的自相矛盾，
    模型照做反而被判格式违约。
    """
    bad = [
        s["id"] for s in SAMPLES.values()
        if s["type"] == "reasoning"
        and "只回答" in s["input"]
        and s.get("require_steps") is not False
    ]
    assert not bad, (
        f"这些推理题的题干写了「只回答」，但没声明 require_steps=False：{bad}\n"
        f"  修法：在 samples.jsonl 里给它们加 \"require_steps\": false 后重建评测集"
    )


def test_choice_question_expect_is_single_letter():
    """§3.6 选择题：expect 必须是单个选项字母。"""
    bad = []
    for s in SAMPLES.values():
        if "只回答选项字母" in s["input"]:
            if not re.fullmatch(r"[A-Da-d]", str(s["expect"])):
                bad.append((s["id"], s["expect"]))
    assert not bad, f"选择题的 expect 应为单个字母 A-D，实际：{bad}"


def test_choice_question_options_are_complete():
    """选择题至少要有 A-D 四个选项，否则题本身是坏的。"""
    bad = []
    for s in SAMPLES.values():
        if "只回答选项字母" in s["input"]:
            letters = set(re.findall(r"(?m)^([A-D])[ 　]", s["input"]))
            if letters != {"A", "B", "C", "D"}:
                bad.append((s["id"], sorted(letters)))
    assert not bad, f"这些选择题的选项不完整：{bad}"
