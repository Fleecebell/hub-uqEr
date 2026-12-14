"""
简易集算器：精确计算数学表达式（四则运算、取模、幂、括号）。

为什么要有这个工具：
  模型的算术不可靠——尤其是对工具返回的大数做除法、算涨跌幅时，
  心算错的数字一旦写进答案，溯源环节会直接判「编造」。
  「算出来的数要用工具算」必须给模型一个可用通道，光在提示词里喊没用。

为什么不用 eval：
  eval 一条字符串就是任意代码执行（eval("__import__('os').system(...)")）。
  这里用 ast 把表达式解析成语法树，只放行白名单节点——
  和 CLI 模式「子命令白名单 + shell=False」是同一个思想：
  表达力收窄，安全边界前置。表达式里出现变量名、函数调用、下标，
  一律拒绝，而不是「试着求值，出事再说」。
"""

import ast
import math
import operator
import time

from . import messages

# 运算符白名单：语法树上出现的节点不在表里就拒绝，不抛给 eval
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_LEN = 200       # 表达式长度上限：它是给模型算数的，不是给人写脚本的
_MAX_EXPONENT = 1000  # 幂指数上限：9**9**9 这类表达式会算到天荒地老


def _eval(node) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    # bool 是 int 的子类，True/False 不算合法数字，显式排除
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"指数过大（上限 {_MAX_EXPONENT}）")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval(node.operand))
    raise ValueError("表达式包含不支持的写法（只允许数字与 + - * / % ** 和括号）")


def _fmt(v: float | int) -> str:
    """
    整数不补小数位；浮点最多 6 位小数并去掉尾零。
    不带千分位逗号——模型抄写带逗号的数字容易漏位，这一点与 messages.num 一致。
    """
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return str(int(v))
    return messages.num(round(float(v), 6), nd=6).rstrip("0").rstrip(".")


def calculate(expression: str) -> dict:
    """
    精确求值一个数学表达式。永远是结构化返回，不抛异常。

    错误分两类，与消息层的硬规则对齐：
      - 表达式写错（非法字符、语法错、空串）→ param_block，给正确示例；
      - 求值出错（除零、溢出）→ fail_block，说明这不是「参数格式」问题。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    started = time.perf_counter()
    result["latency_ms"] = int((time.perf_counter() - started) * 1000)

    expr = str(expression or "").strip()
    if not expr:
        result["content"] = messages.param_block(
            "calculate", "expression", "一个数学表达式，如 (25.88 - 24.50) / 24.50 * 100",
            expression, example="expression=\"(25.88 - 24.50) / 24.50 * 100\"",
        )
        result["error_type"] = "exec_error"
        return result
    if len(expr) > _MAX_LEN:
        result["content"] = messages.param_block(
            "calculate", "expression", f"长度不超过 {_MAX_LEN} 个字符的数学表达式",
            f"长度 {len(expr)} 的字符串",
            example="expression=\"(1455.00 - 1300.00) / 1300.00 * 100\"",
        )
        result["error_type"] = "exec_error"
        return result

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        result["content"] = messages.param_block(
            "calculate", "expression", "合法的数学表达式（乘法写 * 不写 ×，除法写 / 不写 ÷）",
            expr, example="expression=\"(25.88 - 24.50) / 24.50 * 100\"，注意括号与运算符要配对",
        )
        result["error_type"] = "exec_error"
        return result

    try:
        value = _eval(tree)
    except ZeroDivisionError:
        result["content"] = messages.fail_block(
            "计算", "表达式里出现除以 0。",
            next_steps=["检查分母是否可能为 0（比如昨收价为 0 的停牌标的）", "分母为 0 时不要给比值，如实说明"],
        )
        result["error_type"] = "exec_error"
        return result
    except (ValueError, OverflowError) as e:
        result["content"] = messages.fail_block(
            "计算", f"无法完成求值：{e}",
            next_steps=["拆成多个小步骤分别调用 calculate", "检查是否用错了运算符"],
        )
        result["error_type"] = "exec_error"
        return result

    if not math.isfinite(float(value)):
        result["content"] = messages.fail_block(
            "计算", "结果溢出或为无穷大（数值过大）。",
            next_steps=["缩小数值范围或拆步计算", "不要把 inf 当作计算结果写进回答"],
        )
        result["error_type"] = "exec_error"
        return result

    result["ok"] = True
    result["data"] = {"expression": expr, "result": value}
    result["content"] = messages.ok_block(
        "计算", f"{expr} = {_fmt(value)}",
        source="本地精确计算",
        note="这是工具算出的精确结果，回答里直接引用，不要自己再算一遍。",
    )
    return result
