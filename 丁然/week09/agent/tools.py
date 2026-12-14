"""工具注册表与三个工具实现。

一个工具 = 名字 + 给模型看的描述 + JSON Schema 参数 + 真正执行的函数。
同一份 schema 有两个出口：
  - `openai_tools()`      给原生 function calling 模式当 `tools` 参数
  - `tools_prompt_block()` 拼成文本塞进 ReAct 的 system prompt
两处共用一份定义，工具描述不会随模式漂移。

所有工具一律返回字符串（通常是 JSON），失败也返回 `{"error": ...}`，
绝不向 agent 循环抛异常——模型需要读到错误信息才有机会自我纠正。
"""

from __future__ import annotations

import ast
import json
import operator
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

HTTP_TIMEOUT = 15.0
MAX_EXPRESSION_LEN = 200
MAX_POWER_EXPONENT = 100
MAX_ABS_RESULT = 1e100


# --------------------------------------------------------------------- 工具定义


@dataclass(frozen=True)
class ToolSpec:
    """一个可被 agent 调用的工具。"""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., str]

    def openai_schema(self) -> dict[str, Any]:
        """转成 OpenAI / DeepSeek 的 tools 数组元素。"""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


def _error(message: str) -> str:
    return _json({"error": message})


# ------------------------------------------------------------------ 工具一：计算


_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float | int:
    """在白名单语法树里递归求值，越界即抛 ValueError。"""

    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("只支持数字字面量")
        return node.value
    if isinstance(node, ast.UnaryOp):
        unary = _UNARY_OPS.get(type(node.op))
        if unary is None:
            raise ValueError(f"不支持的一元运算：{type(node.op).__name__}")
        return unary(_eval_node(node.operand))
    if isinstance(node, ast.BinOp):
        binary = _BIN_OPS.get(type(node.op))
        if binary is None:
            raise ValueError(f"不支持的运算符：{type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER_EXPONENT:
            raise ValueError(f"指数过大（上限 {MAX_POWER_EXPONENT}），拒绝计算")
        result = binary(left, right)
        if isinstance(result, complex):
            raise ValueError("结果为复数，超出本工具范围")
        if abs(result) > MAX_ABS_RESULT:
            raise ValueError("结果过大，拒绝计算")
        return result
    raise ValueError(f"不支持的语法节点：{type(node).__name__}")


def calculate(expression: str) -> str:
    """安全四则运算：ast 解析 + 白名单，绝不调用 eval。"""

    expression = (expression or "").strip()
    if not expression:
        return _error("expression 不能为空")
    if len(expression) > MAX_EXPRESSION_LEN:
        return _error(f"表达式过长（上限 {MAX_EXPRESSION_LEN} 字符）")
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return _error(f"计算失败：{exc}")
    except RecursionError:
        return _error("表达式嵌套过深")

    pretty = int(value) if isinstance(value, float) and value.is_integer() else value
    return _json({"expression": expression, "result": pretty})


# ------------------------------------------------------------------ 工具二：时间


def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """返回指定时区的当前日期、时间与星期。"""

    timezone = (timezone or "Asia/Shanghai").strip()
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return _error(f"无法识别的时区：{timezone}，请用 IANA 名称，例如 Asia/Shanghai")

    now = datetime.now(tz)
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return _json(
        {
            "timezone": timezone,
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": weekdays[now.weekday()],
            "utc_offset": now.strftime("%z"),
        }
    )


# ------------------------------------------------------------------ 工具三：天气


_WEATHER_CODES = {
    0: "晴",
    1: "晴间少云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "轻度毛毛雨",
    53: "毛毛雨",
    55: "强毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "小阵雨",
    81: "阵雨",
    82: "强阵雨",
    85: "小阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}


def _http_get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(f"{url}?{query}", method="GET")
    request.add_header("User-Agent", "week09-react-agent-demo/1.0")
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def get_weather(city: str) -> str:
    """查城市当前天气：Open-Meteo 免费接口，无需 API Key。"""

    city = (city or "").strip()
    if not city:
        return _error("city 不能为空")

    try:
        geo = _http_get_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            {"name": city, "count": 1, "language": "zh", "format": "json"},
        )
        results = geo.get("results") or []
        if not results:
            return _error(f"找不到城市：{city}")
        place = results[0]
        forecast = _http_get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "wind_speed_10m,weather_code",
                "timezone": "auto",
            },
        )
    except urllib.error.HTTPError as exc:
        return _error(f"天气接口 HTTP {exc.code}")
    except urllib.error.URLError as exc:
        return _error(f"天气接口网络不可达：{exc.reason}")
    except (TimeoutError, json.JSONDecodeError) as exc:
        return _error(f"天气接口响应异常：{exc}")

    current = forecast.get("current") or {}
    code = current.get("weather_code")
    return _json(
        {
            "city": place.get("name"),
            "country": place.get("country"),
            "admin": place.get("admin1"),
            "observed_at": current.get("time"),
            "weather": _WEATHER_CODES.get(code, f"未知天气码 {code}"),
            "temperature_c": current.get("temperature_2m"),
            "feels_like_c": current.get("apparent_temperature"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "source": "open-meteo.com",
        }
    )


# -------------------------------------------------------------------- 注册表


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="calculate",
        description="对数学表达式求值，支持 + - * / // % ** 与括号。需要精确算术时使用。",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "待计算的表达式，例如 (23*47+8)/3 或 2**10",
                }
            },
            "required": ["expression"],
        },
        func=calculate,
    ),
    ToolSpec(
        name="get_current_time",
        description="获取指定时区的当前日期、时间与星期。",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA 时区名，默认 Asia/Shanghai",
                    "default": "Asia/Shanghai",
                }
            },
        },
        func=get_current_time,
    ),
    ToolSpec(
        name="get_weather",
        description="查询城市当前天气（温度、体感、湿度、风速、天气现象）。",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名，中文或英文，例如 北京 / Shanghai"}
            },
            "required": ["city"],
        },
        func=get_weather,
    ),
]

TOOL_MAP: dict[str, ToolSpec] = {tool.name: tool for tool in TOOLS}


def openai_tools() -> list[dict[str, Any]]:
    """function calling 模式的 tools 参数。"""

    return [tool.openai_schema() for tool in TOOLS]


def tools_prompt_block() -> str:
    """ReAct 模式的工具说明书（纯文本）。"""

    lines: list[str] = []
    for tool in TOOLS:
        properties = tool.parameters.get("properties") or {}
        required = set(tool.parameters.get("required") or [])
        args = []
        for arg_name, spec in properties.items():
            suffix = "" if arg_name in required else "，可选"
            args.append(f"{arg_name}({spec.get('type', 'string')}{suffix}): {spec.get('description', '')}")
        arg_text = "；".join(args) if args else "无参数"
        lines.append(f"- {tool.name}：{tool.description}\n  参数：{arg_text}")
    return "\n".join(lines)


def run_tool(name: str, arguments: str | dict[str, Any] | None) -> str:
    """按名字执行工具；参数解析、未知工具、异常都在这里兜住。"""

    spec = TOOL_MAP.get(name)
    if spec is None:
        return _error(f"不存在的工具：{name}，可用工具：{', '.join(TOOL_MAP)}")

    if arguments is None or arguments == "":
        kwargs: dict[str, Any] = {}
    elif isinstance(arguments, dict):
        kwargs = arguments
    else:
        raw = arguments.strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            raw = raw.split("\n", 1)[-1] if raw.lower().startswith("json") else raw
        try:
            kwargs = json.loads(raw)
        except json.JSONDecodeError as exc:
            return _error(f"Action Input 不是合法 JSON：{exc}；原文：{arguments[:200]}")
        if not isinstance(kwargs, dict):
            return _error("Action Input 必须是 JSON 对象（键值对）")

    try:
        return spec.func(**kwargs)
    except TypeError as exc:
        return _error(f"参数不匹配 {name}：{exc}")
    except Exception as exc:  # 工具内部任何异常都不允许炸掉 agent 循环
        return _error(f"工具 {name} 执行异常：{type(exc).__name__}: {exc}")
