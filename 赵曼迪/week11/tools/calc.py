"""
计算器引擎：安全地算一个表达式，外加百分比工具。

为什么不直接用 eval()：
  eval 会执行任意 Python（`__import__('os').system(...)` 也能跑）。
  模型是可以被诱导输出任意字符串的，把它的输出交给 eval 等于把机器交出去。
  所以这里用 ast 解析成一棵语法树，只允许「数字 + 四则运算 + 括号 + 白名单函数」。

两个工具：
  calculate(expression)        通用表达式求值
  percentage(part, whole)      求占比（百分数）
"""

import ast
import math
import time

from . import messages

# 允许出现在表达式里的函数名 → 真实函数
_ALLOWED_FUNCS = {  #白名单：只有这些函数能出现在表达式里，其它一律拒绝
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
}

# 结果绝对值上限：防止 9**9**9 这类把进程算死
_MAX_ABS = 1e15   #结果绝对值上限：防止 9**9**9 这类把进程算死
# 乘方的指数上限
_MAX_EXPONENT = 64


class CalcError(ValueError):
    """表达式不合法、除零、结果溢出，都归一成这一类。"""


def _eval_node(node: ast.AST):  #递归求值：只认白名单里的节点类型（数字/加减乘除/乘方/括号/函数调用）
    """递归求值，只认白名单里的节点类型。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError(f"只支持数字，不支持 {type(node.value).__name__}")
        return node.value

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        raise CalcError("不支持这个一元运算符")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)

        if isinstance(node.op, ast.Add):
            out = left + right
        elif isinstance(node.op, ast.Sub):
            out = left - right
        elif isinstance(node.op, ast.Mult):
            out = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                raise CalcError("除数不能为 0")
            out = left / right
        elif isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise CalcError("除数不能为 0")
            out = left // right
        elif isinstance(node.op, ast.Mod):
            if right == 0:
                raise CalcError("取模的除数不能为 0")
            out = left % right
        elif isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:  #指数上限：防 9**9**9 这种"表达式很短、结果巨大"的炸弹
                raise CalcError(f"指数绝对值不能超过 {_MAX_EXPONENT}（防止结果爆炸）")
            out = left ** right
        else:
            raise CalcError("不支持这个二元运算符")

        if abs(out) > _MAX_ABS:
            raise CalcError(f"结果超出可表示范围（绝对值上限 {_MAX_ABS:.0e}）")
        return out

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalcError("只能调用白名单里的函数，不能调用属性或下标")
        name = node.func.id
        fn = _ALLOWED_FUNCS.get(name)
        if fn is None:
            raise CalcError(f"函数 {name!r} 不在白名单内，可用：" + "、".join(sorted(_ALLOWED_FUNCS)))
        if node.keywords:
            raise CalcError("调用函数时不支持关键字参数")
        args = [_eval_node(a) for a in node.args]
        try:
            return fn(*args)
        except (TypeError, ValueError) as e:
            raise CalcError(f"{name}() 调用失败：{e}") from e

    raise CalcError(f"表达式里不允许出现 {type(node).__name__} 这种写法")


def evaluate(expression: str) -> float:  #ast.parse(mode="eval")：只把字符串解析成语法树，**不执行任何代码**
    """把字符串表达式算成一个数。不合法一律抛 CalcError。"""
    text = (expression or "").strip()
    if not text:
        raise CalcError("表达式为空")
    if len(text) > 200:
        raise CalcError("表达式太长（上限 200 个字符）")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"不是合法的数学表达式：{e.msg}") from e
    return _eval_node(tree)


def calculate(expression: str) -> dict:  #工具一：通用表达式求值（永远返回字典，不抛异常）
    """
    工具一：通用表达式求值。

    支持的写法：数字、+ - * / // % **、括号、一元正负号，
    以及 sqrt / abs / round / floor / ceil / min / max。
    """
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    if not isinstance(expression, str):
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "calculate", "expression", "字符串形式的数学表达式",
                expression, example='expression="(12.5+7.5)*3"',
            ),
        )
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    try:
        value = evaluate(expression)
    except CalcError as e:
        result.update(
            error_type="exec_error",
            content=messages.fail_block(
                "计算", f"表达式 `{expression}` 算不了：{e}",
                next_steps=[
                    "检查是否用了不支持的符号（比如 × ÷，请写成 * /）",
                    "确认括号成对、没有多余的空格或中文字符",
                    "还不行就把它拆成两步，每步只做一次运算",
                ],
            ),
        )
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    result.update(
        ok=True,
        data={"expression": expression, "value": value},
        content=messages.ok_block(
            "计算",
            f"{expression} = {messages.num(value, 6)}",
            items=[f"精确值 {value!r}"],
            source="本地计算引擎（不联网）",
            as_of=messages.now_str(),
            note="这是精确计算结果；回答时请给出算式，不要只报一个数。",
        ),
    )
    result["latency_ms"] = int((time.perf_counter() - started) * 1000)
    return result


def percentage(part: object, whole: object) -> dict:  #工具二：求占比，单独成工具是为了演示"多工具编排"
    """
    工具二：求占比。结果形如「part 占 whole 的 x%」。

    单独做成一个工具而不是让模型自己除，是为了演示「多工具编排」：
    先 calculate 算出总量，再 percentage 求占比。
    """
    started = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    def _to_float(name: str, raw: object):
        try:
            return float(raw)
        except (TypeError, ValueError) as e:
            raise CalcError(f"{name} 不是数字：{raw!r}") from e

    try:
        p = _to_float("part", part)
        w = _to_float("whole", whole)
        if w == 0:
            raise CalcError("whole（总量）不能为 0，占比没有意义")
    except CalcError as e:
        result.update(
            error_type="exec_error",
            content=messages.param_block(
                "percentage", "part / whole",
                "两个数字，且 whole 不为 0",
                f"part={part!r}, whole={whole!r}",
                example="part=45, whole=200",
            ) + f"\n具体原因：{e}",
        )
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    pct = p / w * 100
    result.update(
        ok=True,
        data={"part": p, "whole": w, "percent": pct},
        content=messages.ok_block(
            "百分比",
            f"{messages.num(p)} 占 {messages.num(w)} 的 {messages.num(pct, 2)}%",
            items=[f"换算关系 {messages.num(p)} ÷ {messages.num(w)} × 100"],
            source="本地计算引擎（不联网）",
            as_of=messages.now_str(),
            note="百分比保留两位小数；需要更高精度请用 calculate 直接算。",
        ),
    )
    result["latency_ms"] = int((time.perf_counter() - started) * 1000)
    return result
