"""天气工具集：三种调用方式（CLI / Function Call / MCP）共用同一份实现。

设计说明：
  * 提供**两个粒度**，方便对比：
      - get_weather(city)                      粗粒度，一次拿到完整报告
      - geocode_city + get_forecast            细粒度，让 LLM 自己编排两步
  * 所有工具都返回字符串，不抛异常 —— LLM 需要能"读懂失败原因"
  * 细粒度工具复用了 WeatherAgent 内部的地名消歧逻辑，避免两份实现
"""
from __future__ import annotations

from weather_agent import WeatherAgent, get_weather as _get_weather
from weather_agent import get_weather_trace as _get_weather_trace


def _agent() -> WeatherAgent:
    return WeatherAgent()


# --------------------------------------------------------------------------- #
# 工具实现
# --------------------------------------------------------------------------- #
def get_weather(city: str) -> str:
    """查询城市的当前天气与未来 3 天预报（一步到位）。"""
    return _get_weather(city)


def get_weather_trace(city: str) -> str:
    """查询天气并附带 Agent 内部决策轨迹，用于排查"为什么没查到"。"""
    text, steps = _get_weather_trace(city)
    lines = [text, "", "内部决策："]
    for s in steps:
        lines.append(f"  step{s['step']}: {s['action']} "
                     f"{'✓' if s['ok'] else '✗'} {s['observation']}")
    return "\n".join(lines)


def geocode_city(city: str) -> str:
    """城市名 → 经纬度（含"宁德 vs 宁德市"这类地名消歧）。"""
    agent = _agent()
    state = {"city": city, "failures": {}}
    obs = agent._tool_geocode(state)
    if not obs["ok"]:
        return f"地名解析失败：{obs['error']}"
    c = state["coords"]
    return (f"{c['country']} {c['admin1']} {c['name']} "
            f"坐标 {c['lat']:.2f}, {c['lon']:.2f}")


def get_forecast(latitude: float, longitude: float) -> str:
    """根据经纬度查询当前天气与未来 3 天预报。"""
    agent = _agent()
    state = {"coords": {"lat": latitude, "lon": longitude,
                        "name": "", "country": "", "admin1": ""},
             "failures": {}}
    obs = agent._tool_forecast(state)
    if not obs["ok"]:
        return f"天气数据获取失败：{obs['error']}"
    data = state["weather"]
    cur, daily = data["current"], data["daily"]
    from weather_agent import WEATHER_CODE_MAP

    lines = [
        f"当前：{WEATHER_CODE_MAP.get(cur.get('weather_code'), cur.get('weather_code'))}，"
        f"{cur.get('temperature_2m')}°C，湿度 {cur.get('relative_humidity_2m')}%，"
        f"风速 {cur.get('wind_speed_10m')} km/h",
        "未来 3 天：",
    ]
    for i, day in enumerate(daily.get("time", [])[:3]):
        desc = WEATHER_CODE_MAP.get(daily["weather_code"][i], "")
        lines.append(f"  {day}：{desc}，{daily['temperature_2m_max'][i]}°C / "
                     f"{daily['temperature_2m_min'][i]}°C，"
                     f"降水 {daily['precipitation_sum'][i]} mm")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 给 LLM 的说明书 + 派发表
# --------------------------------------------------------------------------- #
TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询中国城市的当前天气与未来3天预报。适合用户直接问天气时一次调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 宁德、北京、上海"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "geocode_city",
            "description": "把城市名转成经纬度。只有当你需要先确认城市位置、或要分两步查询时才用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 宁德、上海"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "根据经纬度查询天气。通常配合 geocode_city 使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "latitude": {"type": "number", "description": "纬度"},
                    "longitude": {"type": "number", "description": "经度"},
                },
                "required": ["latitude", "longitude"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather_trace",
            "description": "查询天气并返回内部决策轨迹。仅用于排查查询失败的原因。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"},
                },
                "required": ["city"],
            },
        },
    },
]

DISPATCH = {
    "get_weather": get_weather,
    "geocode_city": geocode_city,
    "get_forecast": get_forecast,
    "get_weather_trace": get_weather_trace,
}


def call_tool(name: str, arguments: dict) -> str:
    """统一的工具调用入口：名称 + 参数字典 → 文本结果。"""
    fn = DISPATCH.get(name)
    if fn is None:
        return f"未知工具：{name}"
    try:
        return fn(**arguments)
    except TypeError as e:
        return f"参数错误：{e}"
    except Exception as e:                       # 兜底：工具永不抛给 LLM
        return f"工具执行异常：{type(e).__name__}: {e}"
