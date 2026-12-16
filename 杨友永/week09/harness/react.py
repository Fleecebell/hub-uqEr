"""ReAct 风格的 Function Calling 循环。

一句话：模型想调用工具 → 我们执行 → 把结果还给模型 → 模型再决定下一步，
直到它给出一句普通回答（不再要求调用工具）或达到 max_steps。

三种调用方式共用这套循环，区别只在于"工具从哪来"：
    Function Call 模式 —— 本地 TOOL_SPECS
    MCP 模式           —— 从 MCP server 拉取
"""
from __future__ import annotations

import json
from typing import Callable

from common.trajectory import Trajectory

SYSTEM_PROMPT = (
    "你是一个天气助手。回答必须基于工具返回的真实数据，不要编造。"
    "用户问天气时，优先调用 get_weather；只有需要分步排查时才用 geocode_city 与 get_forecast。"
    "如果工具返回失败原因，如实转述并给出改写建议。回答用中文。"
)


def run_agent(
    query: str,
    llm,
    tools: list[dict],
    dispatch: Callable[[str, dict], str],
    max_steps: int = 6,
    verbose: bool = True,
) -> tuple[str, Trajectory]:
    """执行一轮完整的 Agent 对话，返回 (最终回答, 轨迹)。"""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    traj = Trajectory(query=query, mode="react")

    for step in range(1, max_steps + 1):
        msg = llm.chat(messages, tools=tools)
        calls = msg.get("tool_calls") or []

        if not calls:
            answer = (msg.get("content") or "").strip()
            traj.add("final", "answer", {"text": answer})
            if verbose:
                traj.show()
            return answer, traj

        # 必须原样回填 assistant 的 tool_calls，否则下一轮上下文不合法
        messages.append({
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": calls,
        })

        for call in calls:
            fn = call["function"]
            name = fn["name"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}

            result = dispatch(name, args)
            traj.add("tool", name, {"args": args, "result": result})

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": str(result),
            })

    traj.add("final", "max_steps", {"steps": max_steps})
    if verbose:
        traj.show()
    return f"已达到最大步数 {max_steps}，未能得出最终结论。", traj
