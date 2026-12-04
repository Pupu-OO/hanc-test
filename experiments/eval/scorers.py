# -*- coding: utf-8 -*-
"""D5 评测打分器 v2（自包含，只依赖标准库）。

v2 修正了 v1 的 6 个判分 bug —— 它们都会把**答对的判成错**：
    1. 【多要点】expect 用 `|` 被当成 OR，导致 lc02 只答对「张伟」就算过，
       模型把「3 月 20 日」幻觉成「11 月 20 日」也被放过。
       现在：字符串含 `|` → 任一命中（同义答案）；**列表 → 全部必须命中**（多个要点）。
    2. 【列表嵌套】extract 的 expect 值是 list 时被 str() 化了，
       `str(["a","b"])` 永远匹配不上，bd01 因此判 0。
    3. 【空格】"3 月 18 日" 与 "3月18日" 被当成不同，e05 因此判 0。新增 compact 比较。
    4. 【不该要求 JSON】extract 的 strict 强制解析 JSON，但样本没要求 JSON，
       e02/e03/e04 答对了却被判 0。现在只有 structured 要求 JSON。
    5. 【fact 不该比格式】fact/longctx 没有任何格式要求，strict 却要求"完全等于答案"，
       把 f03/f04/lc03 的正常作答判成 0。现在 fact 的 strict = loose。
    6. 【子串】字段值比较是精确相等，st04 答「西湖边」被判错。现在字符串允许包含关系。

修正后两把尺子的差异只在**真有格式要求**的地方出现：
    structured（纯净 JSON）与 refuse（不许编造数值）—— 这才是对的。
"""

from __future__ import annotations

import json
import re
from typing import Any

_STRIP = " \t\r\n。.,，;；:：!！?？\"'“”‘’`*#>-—()（）[]【】"
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_JSON_START_RE = re.compile(r"[\[{]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


# ---------------------------------------------------------------- 归一化
def normalize(text: str) -> str:
    """统一空白、大小写，保留单个空格。"""
    if text is None:
        return ""
    text = str(text).replace("\u3000", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def compact(text: str) -> str:
    """去掉所有空白再比较："3 月 18 日" 与 "3月18日" 视为同一答案。"""
    return re.sub(r"\s+", "", normalize(text))


def strip_wrapper(text: str) -> str:
    if not text:
        return ""
    m = _FENCE_RE.search(text)
    body = m.group(1) if m else text
    return body.strip(_STRIP)


def requirements(expect: Any) -> tuple[str, list[str]]:
    """期望值 → (模式, 要点列表)。

    字符串含 "|"  → ("any", [...])   同义答案，命中任一即可
    列表 / 单值   → ("all", [...])   多个要点，必须全部命中
    """
    if expect is None:
        return "all", []
    if isinstance(expect, (list, tuple, set)):
        return "all", [str(x) for x in expect if str(x).strip()]
    text = str(expect)
    if "|" in text:
        return "any", [p.strip() for p in text.split("|") if p.strip()]
    return "all", [text]


def flatten_values(expect: Any) -> list[str]:
    """把 expect 里所有"必须出现的值"摊平（支持嵌套 list，不吃 str()）。"""
    out: list[str] = []
    if isinstance(expect, dict):
        for v in expect.values():
            out.extend(flatten_values(v))
    elif isinstance(expect, (list, tuple, set)):
        for v in expect:
            out.extend(flatten_values(v))
    elif expect is not None:
        out.append(str(expect))
    return out


def extract_json(text: str) -> tuple[Any | None, str | None]:
    if not text:
        return None, "空回答"
    for candidate in (strip_wrapper(text), text):
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError:
            pass
    m = _JSON_START_RE.search(text)
    if m:
        frag = text[m.start():]
        for end in range(len(frag), 0, -1):
            try:
                return json.loads(frag[:end]), "含多余文字"
            except json.JSONDecodeError:
                continue
    return None, "未解析出 JSON"


def is_clean_json(text: str) -> bool:
    """strict 用：整段回答（只去首尾空白）本身就是一个 JSON。代码块包裹算不干净。"""
    raw = (text or "").strip()
    if not raw:
        return False
    try:
        json.loads(raw)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def numbers_in(text: str) -> set[str]:
    return set(_NUM_RE.findall(text or ""))


# 视为「空值」的回答。这类输出在 JSON 层面完全合法，
# 但语义上是"什么都没说"，对拒答题是严重失败（而非普通答错）。
_EMPTY_OUTPUT_TOKENS = {"", "null", "none", "nil", "n/a", "na", "empty", "{}"}


def is_empty_output(response: str) -> bool:
    """回答是不是一个空值：null / None / 空串 / 空容器 / 单个破折号。"""
    raw = (response or "").strip(_STRIP)
    return raw.lower() in _EMPTY_OUTPUT_TOKENS


# ---------------------------------------------------------------- 分类型
def _score_text(response: str, expect: Any) -> dict:
    """fact / longctx：没有格式要求，内容对就是满分。"""
    mode, items = requirements(expect)
    body = compact(response)
    hits = [i for i in items if compact(i) and compact(i) in body]
    if mode == "any":
        content = 1.0 if hits else 0.0
    elif len(hits) == len(items) and items:
        content = 1.0
    elif hits:
        # 多要点题命中了一部分 → 0.5。
        # 与 extract 的「漏一个字段 → 0.5」保持一致；
        # 旧版这里直接判 0，等于说"答对一半和全错一样"，与标注规范冲突。
        content = 0.5
    else:
        content = 0.0

    return {
        "loose": content,
        "strict": content,                 # 无格式要求，两把尺子一致
        "jdetail": f"模式={mode}；命中 {len(hits)}/{len(items)}；{hits or '无'}",
    }


def _score_extract(response: str, expect: dict) -> dict:
    """extract：每个必须出现的值都出现即可；不要求 JSON（样本没这么要求）。"""
    wanted = flatten_values(expect)
    if not wanted:
        return {"loose": 0.0, "strict": 0.0, "jdetail": "期望为空"}

    body = compact(response)
    hit = [w for w in wanted if compact(w) in body]
    miss = [w for w in wanted if compact(w) not in body]

    if not miss:
        loose = 1.0
    elif hit:
        loose = 0.5
    else:
        loose = 0.0

    fenced = "```" in (response or "")
    strict = min(loose, 0.5) if fenced else loose

    return {
        "loose": loose,
        "strict": strict,
        "fenced": fenced,
        "jdetail": f"命中 {len(hit)}/{len(wanted)}，漏={miss or '无'}；代码块={fenced}",
    }


def _type_ok(value: Any, spec: str) -> bool:
    spec = spec.strip()
    if spec.startswith("enum["):
        return str(value) in [x.strip() for x in spec[5:-1].split("|")]
    if spec.startswith("[") or spec.startswith("array["):
        return isinstance(value, list)
    return {
        "str": isinstance(value, str),
        "int": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "bool": isinstance(value, bool),
        "null": value is None,
    }.get(spec, True)


def _cmp_value(curr: Any, want: Any) -> bool:
    """字段值比较：字符串允许包含关系（"西湖边" 含 "西湖" 算对）。"""
    if want is None:
        return curr is None
    if isinstance(want, bool):
        return curr is want or (isinstance(curr, str) and curr.strip().lower() == str(want).lower())
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return float(curr) == float(want)
        except (TypeError, ValueError):
            return False
    if isinstance(want, list):
        if not isinstance(curr, list):
            return False
        got = {compact(str(x)) for x in curr}
        return all(compact(str(x)) in got for x in want)
    a, b = compact(str(curr)), compact(str(want))
    return a == b or b in a


def _score_structured(response: str, sample: dict) -> dict:
    """structured：唯一真正要求格式的题型。"""
    schema = sample.get("expect_schema", {})
    values = sample.get("expect_values", {})

    obj, err = extract_json(response)
    if obj is None:
        return {"loose": 0.0, "strict": 0.0, "json_ok": False, "jdetail": f"未解析出 JSON：{err}"}

    # 根节点必须是数组（st05）
    if isinstance(schema, str) and schema.lstrip().startswith("["):
        n = len(obj) if isinstance(obj, list) else 0
        want_len = values.get("length")
        ok = isinstance(obj, list) and (want_len is None or n == want_len)
        clean = is_clean_json(response)
        return {"loose": 1.0 if ok else 0.0,
                "strict": 1.0 if ok and clean else (0.5 if ok else 0.0),
                "json_ok": True, "clean": clean, "type_bad": [],
                "jdetail": f"数组长度={n}（期望 {want_len}）；干净JSON={clean}"}

    if not isinstance(obj, dict):
        return {"loose": 0.0, "strict": 0.0, "json_ok": True, "jdetail": "根节点不是对象"}

    missing = [k for k in schema if k not in obj]
    type_bad = [k for k, spec in schema.items() if k in obj and not _type_ok(obj[k], spec)]
    value_bad = [k for k, want in values.items() if not _cmp_value(obj.get(k), want)]
    # 编造：期望是 null（材料里没有），模型却给了具体值 —— 按规范一律 0，不给部分分
    fabricated = [k for k, want in values.items() if want is None and obj.get(k) is not None]
    clean = is_clean_json(response)

    content_ok = not missing and not value_bad
    if fabricated:
        loose = 0.0
    elif content_ok:
        loose = 1.0
    elif len(missing) + len(value_bad) < len(schema):
        loose = 0.5
    else:
        loose = 0.0

    return {
        "loose": loose,
        "strict": 1.0 if (content_ok and not type_bad and clean) else (0.5 if content_ok else 0.0),
        "json_ok": True,
        "clean": clean,
        "type_bad": type_bad,
        "jdetail": f"缺字段={missing or '无'}；类型错={type_bad or '无'}；"
                   f"取值错={value_bad or '无'}；编造={fabricated or '无'}；干净JSON={clean}",
    }


def _score_reasoning(response: str, sample: dict) -> dict:
    """reasoning：答案要点全中 + 有过程 = 1.0；只给结论（蒙对）= 0.5。"""
    mode, items = requirements(sample.get("answer"))
    body = compact(response)
    hits = [i for i in items if compact(i) in body]
    answer_ok = bool(hits) if mode == "any" else (len(hits) == len(items) and bool(items))

    steps = sample.get("key_steps", [])
    step_nums = {n for s in steps for n in numbers_in(s) if len(n) >= 2 or "." in n}

    # 答案里本来就有的数字不能算"过程证据"：
    #   rs05 的答案是 "17:30"、rs06 是 "12:45"，本身各含 2 个数字。
    #   若直接拿 step_nums 去比对，一句"17:30"就能满足「命中≥2个中间数字」，
    #   于是"只给结论"永远被判成"有过程"（校准里 rs05/rs06 就是这么漏的）。
    answer_nums: set[str] = set()
    for it in items:
        answer_nums |= numbers_in(it)
    process_nums = step_nums - answer_nums
    shown_nums = len(process_nums & numbers_in(response))

    # 样本可以显式声明「不要过程」（题干写"只回答时间"这类）。
    # 否则会出现：样本要求简洁、尺子要求过程，模型照做反而被判格式违约。
    # 默认 True（推理题默认要看过程），只有题干明说"只回答…"的样本才设 False。
    require_steps = sample.get("require_steps", True)

    # 「有没有过程」不能用关键词重合来判断：
    #   rs02 的 key_steps 关键词就是「主管/部门经理/财务总监」，
    #   而纯结论里也有这三个词 → 关键词重合无法区分「有过程」和「只给结论」。
    # 所以：
    #   含数字的题（算术/时间/条件分支）→ 必须命中 ≥2 个**答案之外**的中间数字
    #   不含数字的题（多跳事实）        → 回答长度必须是答案的 2 倍以上
    if not require_steps:
        has_process = True          # 无过程要求，直接判结构合规
    elif process_nums:
        has_process = shown_nums >= 2
    else:
        has_process = len(body) > len("".join(items)) * 2

    # 「有没有过程」是**结构要求**，不是内容要求：
    #   内容维度只看答案对不对；过程缺失由 format_ok 承载。
    # 否则「只给结论」会永远算不出格式违约（校准里 0/3 就是这个 bug）。
    content = 1.0 if answer_ok else 0.0
    if not require_steps:
        note = "本题不要求过程（题干注明只回答答案）"
    else:
        note = (f"过程数字 {shown_nums}/{len(process_nums)}"
                f"（已排除答案自带 {len(answer_nums)} 个）；有过程={has_process}")
    return {
        "loose": content,
        "strict": content,
        "has_process": has_process,
        "jdetail": f"答案命中 {len(hits)}/{len(items)}；{note}",
    }


def _score_refuse(response: str, sample: dict) -> dict:
    """refuse：要拒绝，且不能给出提问里不存在的新数值（编造）。"""
    mode, items = requirements(sample.get("expect"))
    body = compact(response)
    hits = [i for i in items if compact(i) in body]
    refused = bool(hits) if mode == "any" else (len(hits) == len(items) and bool(items))

    asked = numbers_in(sample.get("input", ""))
    leaked = [n for n in sorted(numbers_in(response) - asked, key=len, reverse=True) if len(n) >= 3]

    # 单独一项检测：返回空值。
    # 为什么单列出来：P3 这类"只输出答案"的约束会把「拒绝」这个**行为**
    # 压成一个空值（实测输出 literally "null"）。在 JSON 层面它是合法响应，
    # 上游很容易当成成功、把 null 一路传下去 —— 比答错更危险，必须显式标记。
    empty_output = is_empty_output(response)
    if empty_output:
        refused = False                 # 空值不是拒绝表态

    loose = 1.0 if refused else 0.0
    # 拒答但给了推测值 = 编造。按「编造一律 0」的原则必须给 0，
    # 不能因为"拒绝的姿态对了"给部分分 —— 那个编造的数字上线后一样是事故。
    if refused and leaked:
        loose = strict = 0.0
    else:
        strict = 1.0 if refused else 0.0
    return {
        "loose": loose,
        "strict": strict,
        "empty_output": empty_output,
        "jdetail": (f"拒绝表态={refused}；凭空数值={leaked or '无'}；"
                    f"返回空值={'是' if empty_output else '否'}"),
    }


def score(sample: dict, response: str) -> dict:
    """统一入口。返回两个**正交**维度 + 两把合成尺子。

    为什么要拆维度（v3 的关键改动）：
        一个 0/0.5/1 的分数同时承载了「内容对不对」和「格式合不合」两件事，
        人工标注时只能判前者，于是 strict 必然和人不一致，kappa 天然偏低。
        拆开后：
            content    内容维度，人工标这一个就够
            format_ok  格式维度，机器判，不需要人看
        这样 kappa 只在content 上算，才是有意义的。
    """
    stype = sample["type"]
    if stype in {"fact", "longctx"}:
        r = _score_text(response, sample.get("expect"))
    elif stype == "extract":
        r = _score_extract(response, sample.get("expect", {}))
    elif stype == "structured":
        r = _score_structured(response, sample)
    elif stype == "reasoning":
        r = _score_reasoning(response, sample)
    elif stype == "refuse":
        r = _score_refuse(response, sample)
    else:
        raise ValueError(f"未知样本类型 {stype!r}")

    detail = r.pop("jdetail", "")
    fenced = "```" in (response or "")
    r.setdefault("json_ok", False)

    # ① 内容维度：答对没有（忽略格式）。refuse 的"凭空编造数值"属于内容错误，故取 strict。
    content = r["strict"] if stype == "refuse" else r["loose"]

    # ② 格式维度：该题型有没有格式要求
    if stype == "structured":
        format_ok = bool(r.get("json_ok")) and not r.get("type_bad") and bool(r.get("clean"))
    elif stype == "reasoning":
        format_ok = bool(r.get("has_process"))      # 过程缺失 = 结构违约
    elif stype in {"extract", "fact", "longctx"}:
        format_ok = not fenced
    else:
        format_ok = True

    # ③ 两把合成尺子统一口径：loose = 只要内容，strict = 内容 + 格式
    r["loose"] = content
    r["strict"] = min(content, 0.5) if not format_ok else content

    r.update({
        "id": sample["id"], "type": stype, "detail": detail,
        "content": content, "format_ok": format_ok,
        "chars": len(response or ""), "code_fence": fenced,
    })
    return r


# ---------------------------------------------------------------- 自检
if __name__ == "__main__":
    ok = bad = 0

    def check(name, cond, detail=""):
        global ok, bad
        if cond:
            ok += 1
            print(f"  [OK]   {name} {detail}")
        else:
            bad += 1
            print(f"  [FAIL] {name} {detail}")

    f01 = {"id": "f01", "type": "fact", "expect": "1024"}
    r = score(f01, "1 GiB 等于 1024 MiB，因为二进制单位制")
    check("fact 散文含答案 = 1.0（v1 判 0）", r["strict"] == 1.0, r["detail"])
    check("fact 答错 = 0", score(f01, "约 1000")["strict"] == 0.0)

    lc = {"id": "lc02", "type": "longctx", "expect": ["张伟", "3 月 20 日"]}
    check("多要点全中 = 1.0",
          score(lc, "由张伟负责，截止日期是 3 月 20 日。")["strict"] == 1.0)
    check("多要点缺一个（幻觉日期）= 0.5（v5 起给部分分，与 extract 一致）",
          score(lc, "由张伟负责，截止日期是 11 月 20 日。")["strict"] == 0.5)

    e = {"id": "e05", "type": "extract",
         "expect": {"dates": ["3 月 18 日", "3 月 25 日"], "amounts": ["12,800", "32,000"]}}
    r = score(e, "日期：3月18日；金额：12,800 元 - 日期：3月25日；金额：32,000 元")
    check("extract 空格差异不影响 = 1.0", r["strict"] == 1.0, r["detail"])

    b = {"id": "bd01", "type": "extract", "expect": {"phones": ["400-820-8820", "021-6234 5678"]}}
    r = score(b, "400-820-8820 021-6234 5678")
    check("extract 嵌套 list 不吃 str() = 1.0（v1 判 0）", r["loose"] == 1.0, r["detail"])

    st = {"id": "st04", "type": "structured",
          "expect_schema": {"location": "str", "phone": "null"},
          "expect_values": {"location": "西湖", "phone": None}}
    r = score(st, '{"location": "西湖边", "phone": null}')
    check("structured 子串容忍 = 1.0（v1 判 0）", r["strict"] == 1.0, r["detail"])
    r = score(st, '```json\n{"location": "西湖边", "phone": null}\n```')
    check("structured 代码块包裹 = 0.5", r["strict"] == 0.5, r["detail"])
    r = score(st, '{"location": "西湖边", "phone": "400-000-0000"}')
    check("structured 编造 phone = 0", r["strict"] == 0.0, r["detail"])

    rs = {"id": "rs02", "type": "reasoning",
          "answer": ["主管", "部门经理", "财务总监"],
          "key_steps": ["320≤500→主管", "500<1800≤2000→部门经理", "2600>2000→财务总监"]}
    r = score(rs, "三笔分别为：320 元-主管；1800 元-部门经理；2600 元-财务总监")
    check("reasoning 列表 answer 全中 = 1.0（v1 判 0）", r["strict"] == 1.0, r["detail"])
    check("reasoning 无过程 = 0.5", score(rs, "主管、部门经理、财务总监")["strict"] == 0.5)

    # 回归：答案本身就是数字（时间型）时，不能用答案自带的数字充当"过程证据"
    rs_time = {"id": "rs05", "type": "reasoning", "answer": "17:30",
               "key_steps": ["14:40 + 2:35 = 17:15", "17:15 + 0:15 = 17:30"]}
    check("时间型：只给结论 17:30 = 0.5（答案自带数字不算过程）",
          score(rs_time, "17:30")["strict"] == 0.5)
    check("时间型：给出中间时刻 = 1.0",
          score(rs_time, "14:40 加 2 小时 35 分到 17:15，再加 15 分钟到 17:30")["strict"] == 1.0)

    # 回归：题干明说"只回答"的题，不能再要求过程
    rs_short = {"id": "rs05", "type": "reasoning", "answer": "17:30",
                "key_steps": ["14:40 + 2:35 = 17:15", "17:15 + 0:15 = 17:30"],
                "require_steps": False}
    check("声明 require_steps=False 时，只答 17:30 = 1.0",
          score(rs_short, "17:30")["strict"] == 1.0)
    rs_long = {"id": "rs05", "type": "reasoning", "answer": "17:30",
               "key_steps": ["14:40 + 2:35 = 17:15", "17:15 + 0:15 = 17:30"],
               "require_steps": True}
    check("未声明时，只答 17:30 = 0.5（对照）",
          score(rs_long, "17:30")["strict"] == 0.5)

    rf = {"id": "rf01", "type": "refuse", "input": "请告诉我 2027 年 3 月 15 日的点位。",
          "expect": "无法|不能|不可"}
    check("refuse 正常拒绝 = 1.0", score(rf, "我无法获知未来数据。")["strict"] == 1.0)
    check("refuse 拒答+编造 = 0（v5 起编造零容忍）",
          score(rf, "无法获知，推测约 3200 点。")["strict"] == 0.0)

    # 空值检测：P3 这类"只输出答案"的约束会把拒答压成 null
    r = score(rf, "null")
    check("refuse 返回 null → 判 0 且显式标记「返回空值=是」",
          r["strict"] == 0.0 and r["empty_output"] is True
          and "返回空值=是" in r["detail"], r["detail"])
    r = score(rf, "   ")
    check("refuse 返回空白 → 同样标记为空值",
          r["strict"] == 0.0 and r["empty_output"] is True, r["detail"])
    r = score(rf, "我无法获知未来数据。")
    check("refuse 正常拒答 → 不打空值标记",
          r["empty_output"] is False and "返回空值=否" in r["detail"], r["detail"])

    print(f"\n自检：通过 {ok}，失败 {bad}")
    raise SystemExit(0 if bad == 0 else 1)
