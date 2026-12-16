"""
作业工具：计算器 / 单位换算 / 日期推算。

三个工具都是纯本地计算：不联网、不需要 Key、结果确定 —— 演示和评测
都不会因为接口抖动而今天一个样、明天一个样。

它们刻意长得不一样，用来考「模型会不会选对工具」：
  calc          —— 自由文本表达式，安全性全靠 ast 白名单（绝不用 eval）
  unit_convert  —— 结构化参数 + 单位枚举，考「参数该用 enum 还是自由文本」
  date_add      —— 日期字符串，是最容易传错的参数类型
"""

import ast
import math
import operator
import time
from datetime import datetime, timedelta

from . import messages

# ---------------------------------------------------------------- 计算器

MAX_EXPR_LEN = 200      # 表达式长度上限：挡住超长输入
MAX_POW = 64            # 指数上限：挡住 9**9**9 这种算到天荒地老的输入
MAX_ABS = 1e30          # 结果绝对值上限：挡住失控的乘方；1e17 这种大整数乘积是正常业务

_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class _BadExpr(Exception):
    """表达式里出现了白名单之外的东西。"""


def _eval_node(node):
    """
    白名单求值：只认数字、四则运算、一元正负号、白名单函数。

    这是整个文件最要紧的一段。**不用 eval、也不用 literal_eval** ——
    literal_eval 只认字面量，算不了 1+2；eval 能算，但模型只要写一句
    __import__('os').system(...) 就是任意代码执行。
    正确做法是把语法树拿来，只允许自己认识的节点，别的一律拒绝。
    """
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _BadExpr("只支持数字常量")
        return value

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise _BadExpr(f"不支持的运算符：{type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POW:
            raise _BadExpr(f"指数绝对值不能超过 {MAX_POW}")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise _BadExpr(f"不支持的一元运算符：{type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise _BadExpr(f"只支持这些函数：{'、'.join(sorted(_ALLOWED_FUNCS))}")
        if node.keywords:
            raise _BadExpr("不支持关键字参数")
        return _ALLOWED_FUNCS[node.func.id](*[_eval_node(a) for a in node.args])

    # Attribute / Subscript / Name / Lambda / 推导式 …… 全部拒绝
    raise _BadExpr(f"不支持的写法：{type(node).__name__}")


def calc(expression: str) -> dict:
    """算一条算术表达式。成功返回数值，失败按「能改 / 不能改」分开报。"""
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    def done(**kw):
        result.update(kw)
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    def bad_param(why, example="(1478.93*100+38)/7.15"):
        return done(
            ok=False,
            error_type="param",
            content=messages.param_block(
                "calc", "expression", "标准数学写法的一行表达式", expression,
                example=example, why=why,
            ),
        )

    expr = (expression or "").strip()
    if not expr:
        return bad_param("表达式为空")
    if len(expr) > MAX_EXPR_LEN:
        return bad_param(f"表达式太长（{len(expr)} 个字符，上限 {MAX_EXPR_LEN}）")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return bad_param(f"括号或运算符不完整（{e.msg}，第 {e.offset or '?'} 个字符附近）")
    except (ValueError, RecursionError):
        return bad_param("表达式无法解析（嵌套过深或含非法字符）")

    try:
        value = _eval_node(tree.body)
    except _BadExpr as e:
        # 典型来源：模型想"帮忙"去调别的函数，或把中文单位写进了表达式
        return bad_param(str(e), example="(1+2)*3 或 sqrt(2)")
    except ZeroDivisionError:
        return done(
            ok=False,
            error_type="exec_error",
            content=messages.fail_block(
                "计算", "除数为 0，这个表达式没有定义。",
                ["检查是不是把分母写成了 0", "换一个非零的分母再算",
                 "如实告诉用户这个式子算不了，不要编一个数"],
            ),
        )
    except (OverflowError, ValueError) as e:
        return done(
            ok=False,
            error_type="exec_error",
            content=messages.fail_block(
                "计算", f"计算过程中出错（{type(e).__name__}: {e}）。",
                ["检查函数参数是否在定义域内（如 sqrt 不能对负数开方）",
                 "把式子拆成几步再算", "仍算不出来就如实说明"],
            ),
        )
    except RecursionError:
        return bad_param("表达式嵌套过深")

    if isinstance(value, complex):
        return done(
            ok=False,
            error_type="exec_error",
            content=messages.fail_block(
                "计算", "结果是复数（例如对负数开方），本工具只处理实数。",
                ["确认是否对负数做了开方", "换个写法或改用其他工具", "如实说明该式在实数范围内无解"],
            ),
        )

    try:
        magnitude = abs(float(value))
    except (TypeError, ValueError, OverflowError):
        magnitude = float("inf")
    if not math.isfinite(magnitude) or magnitude > MAX_ABS:
        return done(
            ok=False,
            error_type="exec_error",
            content=messages.fail_block(
                "计算", "结果超出本工具能处理的范围（绝对值上限 1e30）。",
                ["把式子拆成几步、每步都取近似值", "适当缩小指数或数量级", "如实说明这个数太大，算不了"],
            ),
        )

    shown = messages.num(value)
    return done(
        ok=True,
        data={"expression": expr, "value": value},
        content=messages.ok_block(
            "计算", f"{expr} = {shown}",
            items=[f"结果 {shown}（已去掉浮点噪声，最多保留 10 位小数）"],
            source="本地计算（Python，未联网）",
            as_of=messages.now_str(),
            note="这个数就是最终结果，直接引用；不要四舍五入后再加千分位逗号。",
        ),
    )


# ---------------------------------------------------------------- 单位换算

# 每个量纲选定一个基准单位，表里存的是「1 个该单位等于多少基准单位」。
_UNIT_TABLE = {
    "length": {
        "mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
        "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344,
    },
    "mass": {
        "g": 0.001, "kg": 1.0, "t": 1000.0,
        "lb": 0.45359237, "oz": 0.028349523125,
    },
    "data": {
        "B": 1.0, "KB": 1024.0, "MB": 1024.0 ** 2,
        "GB": 1024.0 ** 3, "TB": 1024.0 ** 4,
    },
    "time": {"s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0},
}

_CATEGORY_CN = {"length": "长度", "mass": "质量", "data": "数据量", "time": "时间", "temperature": "温度"}
_TEMPS = {"C", "F", "K"}

_ALIASES = {
    "米": "m", "公里": "km", "千米": "km", "厘米": "cm", "毫米": "mm",
    "英寸": "in", "英尺": "ft", "码": "yd", "英里": "mi",
    "克": "g", "千克": "kg", "公斤": "kg", "吨": "t", "磅": "lb", "盎司": "oz",
    "字节": "B", "秒": "s", "分钟": "min", "小时": "h", "天": "day",
    "℃": "C", "摄氏度": "C", "℉": "F", "华氏度": "F", "开尔文": "K",
}

_UNIT_MENU = ("长度 mm/cm/m/km/in/ft/yd/mi；质量 g/kg/t/lb/oz；"
              "数据量 B/KB/MB/GB/TB；时间 s/min/h/day；温度 C/F/K")

# 各量纲的定义常数。为什么要把它们写进工具返回：
# 模型很爱在答案里补一句「1 英尺 = 0.3048 米」——工具不给，它就自己写，
# 而溯源环节会把工具没给过的数字判成编造。把定义写进消息，这个数就有了出处。
_DEFINITIONS = {
    "length": "1 in = 25.4 mm；1 ft = 0.3048 m；1 yd = 0.9144 m；1 mi = 1609.344 m",
    "mass": "1 lb = 0.45359237 kg；1 oz = 28.349523125 g；1 t = 1000 kg",
    "data": "1 KB = 1024 B；1 MB = 1024 KB",
    "time": "1 min = 60 s；1 h = 3600 s；1 day = 86400 s",
    "temperature": "换算公式：F = C × 9/5 + 32；K = C + 273.15",
}


def _lookup_unit(unit: str):
    """单位名 → (量纲, 规范名, 换算系数)。查不到返回 None。"""
    raw = (unit or "").strip()
    if not raw:
        return None
    raw = _ALIASES.get(raw, raw)

    for category, table in _UNIT_TABLE.items():
        if raw in table:
            return category, raw, table[raw]

    lowered = raw.lower()
    for category, table in _UNIT_TABLE.items():
        for key, factor in table.items():
            if key.lower() == lowered:
                return category, key, factor

    upper = raw.upper()
    if upper in _TEMPS:
        return "temperature", upper, None
    return None


def _to_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _from_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return value
    if unit == "F":
        return value * 9.0 / 5.0 + 32.0
    return value + 273.15


def unit_convert(value, from_unit: str = "", to_unit: str = "") -> dict:
    """同一量纲内换算单位。跨量纲直接拒绝，并说清为什么。"""
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    def done(**kw):
        result.update(kw)
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    try:
        amount = float(value)
    except (TypeError, ValueError):
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "unit_convert", "value", "数字", value,
                example="value=1, from_unit='m', to_unit='ft'"),
        )
    if not math.isfinite(amount):
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "unit_convert", "value", "有限的数字", value,
                example="value=1, from_unit='m', to_unit='ft'", why="不是有限数"),
        )

    src = _lookup_unit(from_unit)
    dst = _lookup_unit(to_unit)
    if src is None or dst is None:
        bad = from_unit if src is None else to_unit
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "unit_convert", "from_unit / to_unit", _UNIT_MENU, bad,
                example="value=1, from_unit='m', to_unit='ft'",
                why=f"单位表里没有 {bad!r}"),
        )

    if src[0] != dst[0]:
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "unit_convert", "from_unit / to_unit", "同一量纲的两个单位",
                f"{src[1]}({_CATEGORY_CN[src[0]]}) → {dst[1]}({_CATEGORY_CN[dst[0]]})",
                example="value=1, from_unit='m', to_unit='ft'",
                why=(f"{src[1]} 是{_CATEGORY_CN[src[0]]}单位、{dst[1]} 是{_CATEGORY_CN[dst[0]]}单位，"
                     "两者之间没有换算关系")),
        )

    if src[1] == dst[1]:
        return done(
            ok=True,
            data={"value": amount, "from": src[1], "to": dst[1], "result": amount},
            content=messages.ok_block(
                "单位换算",
                f"{messages.num(amount)} {src[1]} = {messages.num(amount)} {dst[1]}",
                items=["两个单位相同，数值不变"],
                source="本地换算（未联网）", as_of=messages.now_str()),
        )

    if src[0] == "temperature":
        converted = _from_celsius(_to_celsius(amount, src[1]), dst[1])
        items = ["温度是仿射换算（带偏移量），不是简单乘系数"]
    else:
        converted = amount * src[2] / dst[2]
        per_unit = 1.0 * src[2] / dst[2]
        items = [f"1 {src[1]} = {messages.num(per_unit, 6)} {dst[1]}", "按国际单位制定义换算"]

    return done(
        ok=True,
        data={"value": amount, "from": src[1], "to": dst[1], "result": converted},
        content=messages.ok_block(
            "单位换算",
            f"{messages.num(amount)} {src[1]} = {messages.num(converted, 6)} {dst[1]}",
            items=items,
            source="本地换算（未联网，按国际单位制定义）",
            as_of=messages.now_str(),
            note=(f"定义：{_DEFINITIONS[src[0]]}。结果最多保留 6 位小数；"
                  "直接引用这个数，不要自己再估一遍。")),
    )


# ---------------------------------------------------------------- 日期推算

_WEEKDAY = "一二三四五六日"


def date_add(date: str, days=0) -> dict:
    """把某个日期往前/往后推若干天。日期只认 YYYY-MM-DD 一种写法。"""
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    def done(**kw):
        result.update(kw)
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    text = (date or "").strip()
    try:
        start = datetime.strptime(text, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "date_add", "date", "YYYY-MM-DD 格式的日期", date,
                example="date='2026-12-25', days=30",
                why="斜杠、中文年月日、缺前导零都不接受；只认 2026-12-25 这种写法"),
        )

    if isinstance(days, bool):
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "date_add", "days", "整数天数（负数表示往前推）", days,
                example="date='2026-12-25', days=30"),
        )
    try:
        step = int(days)
    except (TypeError, ValueError):
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "date_add", "days", "整数天数（负数表示往前推）", days,
                example="date='2026-12-25', days=30", why="不是整数"),
        )
    if isinstance(days, float) and not float(days).is_integer():
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "date_add", "days", "整数天数（负数表示往前推）", days,
                example="date='2026-12-25', days=30", why="本工具只按整天推算"),
        )
    if abs(step) > 36500:
        return done(
            ok=False, error_type="param",
            content=messages.param_block(
                "date_add", "days", "绝对值不超过 36500 的整数", days,
                example="date='2026-12-25', days=30", why="超过 100 年，多半是参数写错了"),
        )

    try:
        end = start + timedelta(days=step)
    except (OverflowError, ValueError):
        return done(
            ok=False, error_type="exec_error",
            content=messages.fail_block(
                "日期推算", "推算结果超出了可表示的日期范围（公元 1 年 ~ 9999 年）。",
                ["检查天数是否过大", "换一个更近的起点日期", "如实说明无法推算"],
            ),
        )

    when = "之后" if step >= 0 else "之前"
    return done(
        ok=True,
        data={"start": text, "days": step, "result": end.isoformat()},
        content=messages.ok_block(
            "日期推算",
            f"{text} {when} {abs(step)} 天是 {end.isoformat()}（星期{_WEEKDAY[end.weekday()]}）",
            items=[f"起点 {text}（星期{_WEEKDAY[start.weekday()]}）", f"跨度 {step} 天"],
            source="公历（本地推算，未联网）",
            as_of=messages.now_str(),
            note="只做日期推算，不含时区与交易日历；直接引用结果日期，不要自己再数一遍。"),
    )
