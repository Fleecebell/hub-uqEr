"""
工具返回消息的构造器。

核心认知：**工具的返回值不是日志，是提示词。**
它会被原样拼进上下文，直接决定模型下一步调什么、传什么、说不说真话。

四条硬规则：
1. 错误消息三要素：发生了什么 / 为什么 / 下一步怎么办；
2. 「参数写错了」与「这个式子本身无定义」必须分开 —— 前者让模型改写法重试，
   后者让模型停下来如实说算不了；
3. 成功消息必带来源与时间（有单位的带单位）；
4. 数值不带千分位逗号 —— 模型抄 "1,455.00" 时容易漏位，抄错的数字
   在溯源环节会被判成编造。

和课程相比只改了一处：课程的三态（empty / exec_error / timeout）是给网络接口
准备的；纯计算工具没有 empty 和 timeout，但多了一种「参数可改」的错，
所以这里把它单列成 param，让模型能分清「改写法」和「别白费力气」。
"""

import math
from datetime import datetime


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def num(v, nd: int = 10) -> str:
    """格式化成「能被模型直接抄走」的字符串：去掉浮点噪声、不带逗号。"""
    # 整数原样输出：121932631112635269 变成浮点会丢精度，而那正是最要命的
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return str(v)
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    text = f"{round(x, nd):.{nd}f}".rstrip("0").rstrip(".")
    return text or "0"


def ok_block(tag, headline, items=None, lines=None, source=None, as_of=None, note=None) -> str:
    """成功返回：标签 + 结论 + 关键字段 + 来源/时间 + 备注。"""
    out = [f"【{tag}】{headline}"]
    detail = " | ".join(x for x in (items or []) if x)
    if detail:
        out.append(detail)
    out.extend(x for x in (lines or []) if x)
    meta = []
    if source:
        meta.append(f"来源：{source}")
    if as_of:
        meta.append(f"时间：{as_of}")
    if meta:
        out.append(" · ".join(meta))
    if note:
        out.append(note)
    return "\n".join(out)


def param_block(tool, field, expected, got, example=None, why=None) -> str:
    """参数不合法：模型能改，所以必须给「期望格式 + 正确示例」。"""
    lines = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if why:
        lines.append(f"原因：{why}")
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式重新调用一次；不要原样重发。")
    return "\n".join(lines)


def fail_block(tag, reason, next_steps, label="无法计算") -> str:
    """这次计算本身不成立：改写法也救不回来，要说清楚并停下。"""
    lines = [f"【{tag}·{label}】{reason}"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这说明该计算本身不成立，不代表工具坏了；不要编一个数，也不要原样重试。")
    return "\n".join(lines)
