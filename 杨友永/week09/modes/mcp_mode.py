"""方式三：MCP —— 工具由独立进程提供，客户端先发现再调用。

链路：
    启动子进程 mcp_server.py
        → initialize
        → list_tools（拿到 schema）
        → 把 schema 转成 OpenAI 格式喂给 LLM
        → LLM 要调工具 → session.call_tool → 结果回填 → 再问 LLM
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "mcp_server.py"


def _to_openai_specs(mcp_tools) -> list[dict]:
    """MCP 的 Tool 对象 → OpenAI function calling 的 schema。"""
    specs = []
    for t in mcp_tools:
        # mcp 1.x 用 inputSchema，2.x 改成 input_schema，两种都兼容
        schema = (getattr(t, "inputSchema", None)
                  or getattr(t, "input_schema", None)
                  or {"type": "object", "properties": {}})
        specs.append({
            "type": "function",
            "function": {
                # MCP 工具名带 tool_ 前缀，这里剥掉，让 LLM 看到更自然的函数名
                "name": t.name.replace("tool_", "", 1),
                "description": t.description or "",
                "parameters": schema,
            },
        })
    return specs


async def _run_async(query: str, verbose: bool) -> str:
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as e:
        raise SystemExit(
            "缺少 mcp 依赖，MCP 模式无法运行。\n"
            f"  当前解释器：{sys.executable}\n"
            "  安装命令：\n"
            f"    {sys.executable} -m pip install mcp\n"
            "  （Function Call 与 CLI 模式不需要 mcp，可先跑 --mode fc 验证）"
        ) from e

    from common.llm_client import DeepSeekClient
    from common.trajectory import Trajectory
    from harness.react import SYSTEM_PROMPT

    llm = DeepSeekClient()
    if verbose:
        print(f"[MCP] {llm.describe()}")
        print(f"[MCP] 拉起服务：{SERVER.name}")

    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(SERVER)], env=env)

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            listed = await session.list_tools()
            specs = _to_openai_specs(listed.tools)
            if verbose:
                print(f"[MCP] 发现 {len(specs)} 个工具："
                      f"{[s['function']['name'] for s in specs]}")

            # MCP 工具名带前缀，映射回真实名字供 call_tool 使用
            real_name = {t.name.replace("tool_", "", 1): t.name for t in listed.tools}

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ]
            traj = Trajectory(query=query, mode="mcp")

            for _ in range(6):
                msg = await asyncio.to_thread(llm.chat, messages, specs)
                calls = msg.get("tool_calls") or []

                if not calls:
                    answer = (msg.get("content") or "").strip()
                    traj.add("final", "answer", {"text": answer})
                    if verbose:
                        traj.show()
                    return answer

                messages.append({"role": "assistant",
                                 "content": msg.get("content") or "",
                                 "tool_calls": calls})

                for call in calls:
                    fn = call["function"]
                    name = fn["name"]
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}

                    result = await session.call_tool(real_name.get(name, name), args)
                    text = "\n".join(
                        getattr(c, "text", str(c)) for c in (result.content or [])
                    )
                    traj.add("tool", name, {"args": args, "result": text})

                    messages.append({"role": "tool",
                                     "tool_call_id": call["id"],
                                     "content": text})

            traj.add("final", "max_steps", {"steps": 6})
            if verbose:
                traj.show()
            return "已达到最大步数，未能得出结论。"


def run(query: str, verbose: bool = True) -> str:
    answer = asyncio.run(_run_async(query, verbose))
    print(f"\n[MCP] 最终回答：\n{answer}")
    return answer
