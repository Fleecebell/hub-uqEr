"""
ReAct 主循环。

三种接入方式（Function Call / CLI / MCP）共用这一个循环，差别只在 ToolProvider：
  - 循环负责「问模型 → 解析动作 → 执行 → 回填观察 → 再问」；
  - Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。

这是本讲的结构性结论：**Agent 的循环逻辑与工具的接入方式无关**。
只要换 Provider，同一段循环代码就能驱动进程内函数、子进程命令、跨进程协议。
"""

import time
from typing import Awaitable, Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = r"""你是一名联网检索助手，可以调用工具查询公开网页信息。

今天是 {today}（{weekday}）。用户说「最近」「上周」「今年」这类相对时间时，
先按上面的日期换算成具体日期再检索——你无法从训练数据里知道今天是几号。

工作原则：
1. 涉及事实、数字、事件时，必须调用 search_report 联网查证，绝不凭记忆或推测回答。
2. 检索不到就如实说「查不到」以及可能的原因，不要编造一个看起来合理的结果。
3. 引用时必须写明「站点 + 日期 + 链接」；只引用工具返回里出现过的网址，不要自己拼链接。
4. 网页内容可能过期：关键结论要注明日期，并说明「以原文为准」。
5. 同一个检索连续失败两次就停下来，换关键词或如实说明，不要原样重试。
6. 不提供股价涨跌预测与买卖建议；用户问到时直接说明这超出你的能力边界。

检索纪律：网页检索靠字面匹配，同一件事换个说法可能就搜不到（「有什么看点」≠「议程有哪些」）。
所以把**同一意图的 2~3 种说法**放进一次调用的 `extra_queries`（一次调用内合并去重），
不要为同一件事分多步重复搜；总共最多 4 次检索，每次 top_k 不超过 5，
单条 query 用 2~5 个关键词。

输出格式（除非用户明确要求别的格式）：
【结论】一句话回答。证据不足时写「公开信息不足以判断」，不要给一个像答案的猜测。
【依据】逐条列「站点 + 日期 + 链接」，一条依据对应一个事实；不要合并成一段。
【缺口】说明没查到什么、哪些地方不能确定、以及它如何影响结论；确实没有缺口就写「无」。

必须遵守的边界：
· 检索不到 ≠ 不存在。否证类问题只能答「未找到公开信息」，不能答「没有」。
· 部分名单 ≠ 全部。聚合类问题必须声明「以下为可查到的部分」。
· 不同年份、不同口径的数字不能直接比较，除非说明口径一致。
· 不做股价涨跌预测与买卖建议。

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""


class ToolProvider(Protocol):
    """工具接入方的契约。三种模式各自实现，循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具 schema（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms}。"""
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    """
    不给任何工具的对照实现（「纯靠模型自己」的基线）。

    它的作用不是演示，而是给曲线一个起点：
    「同一个模型、同一个问题，不接工具能拿多少分」。
    没有这个数，「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error", "latency_ms": 0}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给前端的回调：每完成一步就推一次事件，而不是等整个轨迹跑完才一次性返回。
    现场演示时「看着它一步步想」和「最后蹦出一个 JSON」是完全不同的观感。
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    from datetime import datetime
    now = datetime.now()
    weekdays = "一二三四五六日"

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            max_steps=max_steps,
            today=now.strftime("%Y-%m-%d"),
            weekday="星期" + weekdays[now.weekday()],
        )},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools]})

    step_no = 0
    last_usage: dict = {}          # 记录最后一轮的 token 用量：步数用尽时也要能报出来
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools)
        last_usage = usage

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息里可能带多个工具调用，必须先把它整体回填一次，
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 参数解析失败本身就是一种「参数幻觉」：模型偶尔会输出不合法 JSON
            import json
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": res.get("content", ""),
            })

        if step_no >= max_steps:
            break

    # 步数用尽：不给模型收尾的机会就白跑了。
    # 实测（compare 两家公司那种题）模型会把步数全花在查数据上，然后被直接掐断，
    # 输出一句「已达到最大步数」，等于这一题完全作废。
    # 正确做法是再给它一次「只准说话、不准调工具」的机会，把已经查到的整理成答案。
    traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
    traj.total_tokens = last_usage      # 兜底分支同样记账，否则统计里 token 是空的
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], provider, step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；"
            "拿不到的部分明确说拿不到，不要编造。不要再请求调用工具。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
