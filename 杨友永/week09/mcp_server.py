"""MCP Server：把同一批天气工具通过 MCP 协议暴露出去。

和 Function Call 的区别：
    Function Call —— 工具 schema 由**你的代码**塞进 prompt
    MCP          —— 工具 schema 由**独立的服务进程**提供，
                    客户端先 list_tools 再 call_tool，工具可跨进程/跨语言复用

运行（通常由客户端自动拉起，无需手动执行）：
    python mcp_server.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# mcp 2.x 把 FastMCP 改名为 MCPServer；这里兼容 1.x / 2.x 两种安装
try:
    from mcp.server.mcpserver import MCPServer as _Server   # mcp >= 2.0
except ImportError:                                          # pragma: no cover
    try:
        from mcp.server.fastmcp import FastMCP as _Server    # mcp 1.x
    except ImportError as e:
        raise SystemExit(
            "缺少 mcp 依赖，服务无法启动。\n"
            f"  当前解释器：{sys.executable}\n"
            f"  安装命令：{sys.executable} -m pip install mcp"
        ) from e

from tools.weather import get_forecast, get_weather, get_weather_trace, geocode_city  # noqa: E402

mcp = _Server("weather-harness")


@mcp.tool()
def tool_get_weather(city: str) -> str:
    """查询城市的当前天气与未来3天预报（一步到位）。"""
    return get_weather(city)


@mcp.tool()
def tool_geocode_city(city: str) -> str:
    """把城市名转成经纬度，用于分步查询。"""
    return geocode_city(city)


@mcp.tool()
def tool_get_forecast(latitude: float, longitude: float) -> str:
    """根据经纬度查询当前天气与未来3天预报。"""
    return get_forecast(latitude, longitude)


@mcp.tool()
def tool_get_weather_trace(city: str) -> str:
    """查询天气并返回内部决策轨迹，用于排查失败原因。"""
    return get_weather_trace(city)


if __name__ == "__main__":
    mcp.run()          # 默认 stdio 传输
