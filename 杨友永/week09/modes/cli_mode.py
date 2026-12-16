"""方式一：CLI —— 不发请求给大模型，直接调函数。

这是"没有 Agent"的基线：参数由人给，执行路径写死。
对比另外两种方式，能清楚看到 Agent 帮我们省掉了什么。
"""
from __future__ import annotations

import json

from tools.weather import DISPATCH, TOOL_SPECS


def list_tools() -> None:
    print("可用工具：")
    for spec in TOOL_SPECS:
        fn = spec["function"]
        params = ", ".join(fn["parameters"]["properties"].keys())
        print(f"  {fn['name']:<18} {fn['description'][:40]}")
        print(f"  {'':<18} 参数：{params}")


def run(tool: str = "get_weather", args: dict | None = None) -> str:
    args = args or {"city": "宁德"}
    if tool not in DISPATCH:
        return f"未知工具：{tool}（可选：{', '.join(DISPATCH)}）"
    print(f"[CLI] 直接调用 {tool}({json.dumps(args, ensure_ascii=False)})")
    result = DISPATCH[tool](**args)
    print(f"[CLI] 结果：\n{result}")
    return result
