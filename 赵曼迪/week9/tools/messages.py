"""
工具返回消息的统一构造器（沿用原 week9 的四条硬规则）。

核心认知：**工具的返回值不是给人看的日志，是给模型看的提示词。**
它会被原样塞进上下文，直接决定模型下一步做什么。

四条规则：
  1. 错误消息三要素：发生了什么 / 为什么 / 下一步怎么办
  2. 「查不到」与「算不了」必须分开措辞，否则模型会去编
  3. 成功消息必带单位 / 时间 / 来源
  4. 长内容必须截断并说明还剩多少

计算器版说明：原项目的 `MESSAGE_STYLE`（terse/plain/full 三档）删掉了——
那套开关依赖"失败注入"才能做对照实验，本版工具失败是确定性的（除零、语法错），
不需要它；四个构造器的写法与措辞规则一字未改。
"""

from datetime import datetime


def _join(items: list[str] | None) -> str:
    return " | ".join(x for x in (items or []) if x)


def ok_block(  #成功消息：headline 一行结论，items 字段摘要（用 | 连），lines 逐条记录（换行）
    tag: str,
    headline: str,
    items: list[str] | None = None,
    lines: list[str] | None = None,
    source: str | None = None,
    as_of: str | None = None,
    note: str | None = None,
) -> str:
    """成功返回：headline 一行结论，items 字段摘要，lines 逐条记录。"""
    out = [f"【{tag}】{headline}"]
    detail = _join(items)
    if detail:
        out.append(detail)
    if lines:
        out.extend(lines)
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


def empty_block(tag: str, what: str, reasons: list[str], next_steps: list[str]) -> str:  #「没有这个数据」类：关键措辞是「这不是故障」，否则模型会反复重试或自己编一个
    """「没有这个数据」类结果。关键措辞是「这不是故障」。"""
    lines = [f"【{tag}·暂无数据】没有 {what}。"]
    if reasons:
        lines.append("可能原因：" + "；".join(reasons) + "。")
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：查不到就是查不到，不要用记忆或推测补一个数字。")
    return "\n".join(lines)


def fail_block(tag: str, reason: str, next_steps: list[str]) -> str:  #「调用/计算本身出错」类：和 empty_block 必须分开措辞，否则模型分不清「算不了」和「不存在」
    """「调用/计算本身出错」类结果。要和 empty_block 明确区分。"""
    lines = [f"【{tag}·调用失败】{reason}"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用本身出了问题，不代表结果不存在；不要据此编造数字。")
    return "\n".join(lines)


def param_block(tool: str, field: str, expected: str, got: object, example: str | None = None) -> str:  #参数错误：必须给「期望格式 + 正确示例」，否则模型只知道错了、不知道怎么改，会原样重发
    """参数错误。必须给出「期望格式 + 正确示例」，否则模型只会原样重发。"""
    lines = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式重新调用一次。")
    return "\n".join(lines)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def num(v: object, nd: int = 4) -> str:  #数值格式化：计算器版默认 4 位（原项目价格是 2 位）
    """
    数值格式化。

    刻意不用千分位逗号：模型抄写带逗号的数字容易漏位/多位，
    抄错的数字在溯源环节会被判成编造。
    """
    try:
        text = f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)
    # 去掉多余的尾随 0，但保留至少一位小数（2.0000 → 2.0）
    if "." in text:
        text = text.rstrip("0")
        if text.endswith("."):
            text += "0"
    return text
