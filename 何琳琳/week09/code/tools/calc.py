"""计算器工具：只做四则运算与幂运算，绝不执行任意代码。

为什么不用 eval：
    eval("__import__('os').system('del /s /q C:\\\\')") 会真的执行。
    表达式来自模型，模型的输入来自用户 —— 用户可以让模型生成任意表达式。
    所以 eval = 把本机的执行权交给陌生人。
    正确做法：ast.parse 成语法树，白名单放行节点，再递归求值。
"""

import ast
import math
import operator

from . import messages

# ---------------------------------------------------------------- 白名单

# 允许的二元运算：+ - * / // % **
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

# 允许的一元运算：正号、负号
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPR_LEN = 200   # 表达式字符数上限
_MAX_POW_EXP = 100    # 指数绝对值上限，防 9**9**9 把进程算死


def _eval(node):
    """递归求值。遇到白名单外的节点一律抛 ValueError。"""

    # ① 数字字面量。注意 Python 里 bool 是 int 的子类，要单独排除
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("不接受布尔值")
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"只接受数字，收到 {type(node.value).__name__}")

    # ② 二元运算
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的运算符：{type(node.op).__name__}")
        left = _eval(node.left)
        right = _eval(node.right)
        # 幂运算单独限流：先算完指数再判断，防止指数爆炸
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW_EXP:
            raise ValueError(f"指数绝对值超过 {_MAX_POW_EXP}，拒绝计算")
        return op(left, right)

    # ③ 一元运算（正负号）
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的一元运算符：{type(node.op).__name__}")
        return op(_eval(node.operand))

    # ④ 其余全部拒绝：函数调用、属性访问、比较、下标、字典……
    raise ValueError(f"不支持的语法：{type(node).__name__}")


def calculate(expression: str) -> dict:
    """工具入口。返回结构与 tools/market.py 保持一致（五字段）。"""
    result = {"ok": False, "content": "", "error_type": None,
              "latency_ms": 0, "data": None}

    # ① 参数校验：空串、非字符串
    if not isinstance(expression, str) or not expression.strip():
        result["content"] = messages.param_block(
            "calculate", "expression", "非空字符串", expression, "128 * 0.15015")
        result["error_type"] = "exec_error"
        return result

    # ② 长度校验：防止塞一个几万字符的表达式
    if len(expression) > _MAX_EXPR_LEN:
        result["content"] = messages.param_block(
            "calculate", "expression", f"{_MAX_EXPR_LEN} 字符以内的表达式",
            expression[:40] + "...")
        result["error_type"] = "exec_error"
        return result

    # ③ 解析 + 求值
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval(tree.body)
    except SyntaxError:
        result["content"] = messages.param_block(
            "calculate", "expression", "合法的数学表达式（括号要成对）",
            expression, "(1478.93 * 0.15015) + 20")
        result["error_type"] = "exec_error"
        return result
    except ZeroDivisionError:
        result["content"] = messages.fail_block(
            "计算", "除数为 0，无法计算",
            ["检查分母是否为 0", "重试无用，请换表达式或参数"])
        result["error_type"] = "exec_error"
        return result
    except ValueError as e:
        result["content"] = messages.fail_block(
            "计算", f"表达式不支持：{e}",
            ["只使用数字和 + - * / // % ** 以及括号",
             "不要调用函数，不要用中文括号"])
        result["error_type"] = "exec_error"
        return result
    except OverflowError:
        result["content"] = messages.fail_block(
            "计算", "结果超出数值范围",
            ["减小数值或指数", "重试无用，请换表达式"])
        result["error_type"] = "exec_error"
        return result

    # ④ 结果兜底：复数、inf、nan 都不该递给模型
    if isinstance(value, complex):
        result["content"] = messages.fail_block(
            "计算", "结果为复数（负数开了非整数次方）",
            ["改用整数次方", "或确认表达式是否符合预期"])
        result["error_type"] = "exec_error"
        return result
    if isinstance(value, float) and not math.isfinite(value):
        result["content"] = messages.fail_block(
            "计算", "结果为无穷大或非数值",
            ["减小数值规模", "检查是否除以了 0"])
        result["error_type"] = "exec_error"
        return result

    # ⑤ 数值美化：0.1 + 0.2 会得到 0.30000000000000004
    if isinstance(value, float):
        value = round(value, 10)
        if value == int(value) and abs(value) < 1e15:
            value = int(value)

    result.update(
        ok=True,
        content=messages.ok_block(
            "计算", f"{expression} = {value}",
            source="本地计算（确定性）", as_of=messages.now_str()),
        data={"value": value, "expression": expression},
    )
    return result


if __name__ == "__main__":
    # 直接运行本文件可自测：python -m tools.calc（在 code 目录下）
    # 注意用 -m 而不是 python tools/calc.py，否则相对 import 会失败
    cases = [
        "(1478.93*0.15015)",           # 正常计算
        "100/0",                       # 除零
        "__import__('os').getcwd()",   # 注入攻击，应被拒
        "9**9**9",                     # 指数爆炸，应被拒
        "(-1)**0.5",                   # 复数结果，应被拒
    ]
    for c in cases:
        r = calculate(c)
        first = r["content"].splitlines()[0] if r["content"] else ""
        print(f"{c!r:<30} ok={r['ok']!s:<5} {first}")
