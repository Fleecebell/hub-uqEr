"""
工具注册表：schema 与 dispatch 都只在这里定义一次。

工具描述不是写给人看的，是写给模型看的 —— 模型完全靠 description 决定调哪个
工具、传什么参数。所以每条描述都写了两件事：**什么时候用它**，以及
**什么时候不该用它**（边界比能力更能防误选）。

dispatch 的铁律：**永远不抛异常**。一次调用失败也必须变成结构化结果，
否则一次参数写错就把整条 Agent 循环打断，也就看不到「失败之后怎么恢复」。
"""

import time

from . import messages, tools

# ---------------------------------------------------------------- Schema

UNIT_ENUM = [
    "mm", "cm", "m", "km", "in", "ft", "yd", "mi",
    "g", "kg", "t", "lb", "oz",
    "B", "KB", "MB", "GB", "TB",
    "s", "min", "h", "day",
    "C", "F", "K",
]

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": (
                "计算一条算术表达式：支持 + - * / // % ** 与括号，以及 "
                "sqrt / abs / round / min / max / pow / log / log10 / exp。"
                "凡是需要算出确切数字的场合都用它，不要心算。"
                "不要用它做单位换算（用 unit_convert），也不要用它编造数据。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "标准数学写法的一行表达式，例如 (1478.93*100+38)/7.15。"
                            "乘方写 **，开方写 sqrt(2)，不要写中文单位或等号。"
                        ),
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_convert",
            "description": (
                "在同一量纲内换算单位：长度（mm/cm/m/km/in/ft/yd/mi）、"
                "质量（g/kg/t/lb/oz）、数据量（B/KB/MB/GB/TB）、"
                "时间（s/min/h/day）、温度（C/F/K）。"
                "两个单位必须属于同一量纲；跨量纲（如米换千克）会报错。"
                "不要用它做汇率换算 —— 本工具没有货币。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "要换算的数值"},
                    "from_unit": {"type": "string", "enum": UNIT_ENUM, "description": "原单位"},
                    "to_unit": {"type": "string", "enum": UNIT_ENUM, "description": "目标单位"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "date_add",
            "description": (
                "把某个日期往后（或往前）推若干天，返回结果日期和星期。"
                "用于「N 天后是几号」「上个月的今天」这类问题。"
                "只做日期推算，不处理时区、节假日与交易日历。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "pattern": r"^\d{4}-\d{2}-\d{2}$",
                        "description": "起始日期，必须是 YYYY-MM-DD，例如 2026-12-25",
                    },
                    "days": {
                        "type": "integer",
                        "description": "要推的天数，负数表示往前推，例如 -10",
                    },
                },
                "required": ["date", "days"],
            },
        },
    },
]

TOOL_IMPLS = {
    "calc": tools.calc,
    "unit_convert": tools.unit_convert,
    "date_add": tools.date_add,
}

REQUIRED = {
    "calc": ["expression"],
    "unit_convert": ["value", "from_unit", "to_unit"],
    "date_add": ["date", "days"],
}

EXAMPLES = {
    "calc": 'expression="(1478.93*100+38)/7.15"',
    "unit_convert": "value=1, from_unit='m', to_unit='ft'",
    "date_add": "date='2026-12-25', days=30",
}


def get_specs() -> list[dict]:
    """给模型看的工具清单（OpenAI tools 格式）。"""
    return TOOL_SPECS


def dispatch(name: str, args: dict | None = None) -> dict:
    """执行一次工具调用。任何失败都返回结构化结果，不抛异常。"""
    started = time.perf_counter()
    args = args if isinstance(args, dict) else {}

    def done(**kw):
        kw.setdefault("data", None)
        kw["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return kw

    if name not in TOOL_IMPLS:
        return done(
            ok=False, error_type="exec_error",
            content=messages.fail_block(
                "工具", f"没有名为 {name!r} 的工具。可用工具：{'、'.join(TOOL_IMPLS)}。",
                ["从工具清单里选一个存在的工具", "不要臆造工具名"], label="不存在"),
        )

    missing = [k for k in REQUIRED[name] if args.get(k) in (None, "")]
    if missing:
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                name, "、".join(missing), "必填参数（不能为空）", "（缺失）",
                example=EXAMPLES[name]),
        )

    # 只把 schema 里声明过的参数传进去：模型偶尔会多塞一个字段，
    # 直接 **args 会抛 TypeError，而那本不是「工具坏了」，是参数不对。
    allowed = set(_spec_params(name))
    kwargs = {k: v for k, v in args.items() if k in allowed}

    try:
        return TOOL_IMPLS[name](**kwargs)
    except TypeError as e:
        return done(
            ok=False, error_type="param",
            content=messages.param_block(name, "参数", "与工具 schema 一致", str(e),
                                         example=EXAMPLES[name]),
        )
    except Exception as e:  # 兜底：绝不让一次调用打断整个循环
        return done(
            ok=False, error_type="exec_error",
            content=messages.fail_block(
                "工具", f"执行异常（{type(e).__name__}: {e}）。",
                ["检查参数是否合法", "换一种写法重试一次", "仍失败就如实说明"]),
        )


def _spec_params(name: str) -> dict:
    """从 schema 里取出某个工具声明的参数名，避免维护第二份清单。"""
    for spec in TOOL_SPECS:
        fn = spec["function"]
        if fn["name"] == name:
            return fn["parameters"]["properties"]
    return {}
