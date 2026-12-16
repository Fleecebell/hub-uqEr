"""原生 function calling 版 agent。

和 react_agent 的区别只在"协议层"：
  - 工具的 JSON Schema 通过 `tools` 参数交给模型，不再写进 prompt；
  - 模型不再吐 `Action:` 文本，而是返回结构化的 `tool_calls`；
  - 工具结果以 `role="tool"` + `tool_call_id` 回填，而不是拼进 user 消息。

循环本身完全一样：调模型 → 有工具调用就执行 → 没有就收工。
"""

from __future__ import annotations

import json
from typing import Any

from .llm import DeepSeekClient
from .react_agent import AgentResult
from .tools import openai_tools, run_tool
from .trace import Trace

SYSTEM_PROMPT = """你是一个会使用工具的智能助手。

规则：
1. 需要实时信息或精确计算时，调用工具，不要凭记忆编造。
2. 可以连续多轮调用：拿到一个工具结果后，判断是否还需要下一个，需要就继续调用。
3. 一次可以并行调用多个互不依赖的工具。
4. 工具返回里如果有 "error" 字段，说明调用失败，请修正参数重试，或换一种方式完成。
5. 信息足够后用中文给出最终回答，必要时说明数据来源。

当前可用工具的能力由系统提供，你不需要猜测参数格式。"""


class FunctionCallAgent:
    """基于 tool_calls 的 agent 循环。"""

    def __init__(self, client: DeepSeekClient, *, max_steps: int = 6) -> None:
        self.client = client
        self.max_steps = max_steps
        self.tools = openai_tools()

    def run(self, question: str, trace: Trace) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        last_content = ""

        for step in range(1, self.max_steps + 1):
            reply = self.client.chat(messages, tools=self.tools)
            last_content = reply.content
            meta = f"{reply.elapsed:.1f}s · {reply.usage.get('total_tokens', '?')} tokens"

            if reply.tool_calls:
                trace.add(
                    "thought",
                    f"第 {step} 步",
                    reply.content or "（未输出文字，直接发起工具调用）",
                    meta=meta,
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": reply.content or "",
                        "tool_calls": [self._normalize_call(call) for call in reply.tool_calls],
                    }
                )
                for call in reply.tool_calls:
                    function = call.get("function") or {}
                    name = function.get("name") or ""
                    arguments = function.get("arguments") or "{}"
                    observation = run_tool(name, arguments)
                    trace.add("action", name, arguments)
                    trace.add("observation", "", observation)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id") or "",
                            "content": observation,
                        }
                    )
                continue

            if reply.content:
                trace.add("answer", "", reply.content, meta=meta)
                return AgentResult(
                    answer=reply.content, steps=step, stopped_reason="final", trace=trace
                )

            # 既没内容也没工具调用：一般是 finish_reason=length 截断
            trace.add("error", "空响应", f"finish_reason={reply.finish_reason or 'unknown'}")
            messages.append({"role": "user", "content": "上一轮没有任何输出，请继续：要么调用工具，要么直接回答。"})

        trace.add("error", "达到步数上限", f"max_steps={self.max_steps}，未收敛")
        return AgentResult(
            answer=f"达到最大步数 {self.max_steps} 仍未得出结论。最后内容：{last_content or '（空）'}",
            steps=self.max_steps,
            stopped_reason="max_steps",
            trace=trace,
        )

    @staticmethod
    def _normalize_call(call: dict[str, Any]) -> dict[str, Any]:
        """把 tool_call 规整成回填 messages 时的标准形态。"""

        function = call.get("function") or {}
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        return {
            "id": call.get("id") or "",
            "type": call.get("type") or "function",
            "function": {"name": function.get("name") or "", "arguments": arguments},
        }
