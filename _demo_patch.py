# -*- coding: utf-8 -*-
"""PR 演示用的补丁脚本：把 rag.answer 的返回值截断到 20 字。

为什么单独成文件，而不是写在 pr_demo.ps1 的 here-string 里
    Windows PowerShell 5.1 对 here-string 有几个硬要求：
      · 文件必须是 CRLF 换行
      · 含中文时必须带 BOM（否则按 GBK 读，中文乱码导致解析失败）
    把 python 代码放进独立 .py 文件，ps1 只剩一行调用，
    就绕开了这些编码/换行陷阱。

用法
    uv run python _demo_patch.py
    退出码 0=成功，2=找不到唯一目标行（不瞎改）
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys

TARGET = pathlib.Path("experiments/rag/rag.py")
PATTERN = re.compile(r"return _chat\(([^\n]*?)\)\s*$", re.M)
SUFFIX = '[:20]   # DEMO: 故意截断，模拟生成退化'


def main() -> int:
    if not TARGET.is_file():
        print(f"找不到 {TARGET}", file=sys.stderr)
        return 2

    src = TARGET.read_text(encoding="utf-8")

    # 幂等：已经打过补丁就直接成功返回，避免重跑演示时报错
    if "DEMO: 故意截断" in src:
        print("已经打过补丁，跳过")
        return 0

    matches = list(PATTERN.finditer(src))
    if len(matches) != 1:
        print(f"找到 {len(matches)} 处 return _chat(...)，无法唯一定位。", file=sys.stderr)
        print("请手动把 answer() 的 return 改成 'return _chat(...)[:20]'", file=sys.stderr)
        return 2

    m = matches[0]
    new_line = f"return _chat({m.group(1)}){SUFFIX}"
    out = src[: m.start()] + new_line + src[m.end():]

    # 打补丁后必须还能通过语法检查，否则不写盘
    try:
        ast.parse(out)
    except SyntaxError as exc:
        print(f"补丁后语法不通，已放弃：{exc}", file=sys.stderr)
        return 2

    TARGET.write_text(out, encoding="utf-8")     # 不带 BOM
    print("已把 rag.answer 的返回值截断到 20 字")
    print(f"  改动行：{new_line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
