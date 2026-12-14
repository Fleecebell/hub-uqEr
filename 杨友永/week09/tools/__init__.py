"""工具层（harness）：把 weather_agent 的能力包装成 LLM 可调用的工具。

对外只有两样东西：
    TOOL_SPECS  —— 给 LLM 看的工具说明书（JSON Schema）
    dispatch    —— 工具名 → 真正执行的函数
"""
from tools.weather import DISPATCH, TOOL_SPECS, call_tool

__all__ = ["TOOL_SPECS", "DISPATCH", "call_tool"]
