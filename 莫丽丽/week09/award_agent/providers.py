"""Model-facing tools with direct, MCP and no-tools evaluation modes."""
import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from .harness import error_result
from .library import Library


class NoTools:
    name = "no_tools"

    def openai_tools(self):
        return []

    async def call(self, tool_name, args):
        return error_result("disabled", "本组关闭工具。")


class MCPProvider:
    name = "mcp"

    def __init__(self, session, info, tools):
        self.session = session
        self.info = info
        self.schemas = [{"type": "function", "function": {
            "name": t.name, "description": t.description or "", "parameters": t.inputSchema,
        }} for t in tools]

    def openai_tools(self):
        return self.schemas

    async def call(self, tool_name, args):
        names = {item["function"]["name"] for item in self.schemas}
        if tool_name not in names or not isinstance(args, dict):
            return error_result("invalid_arguments", "检查工具名和 JSON 参数。")
        start = time.perf_counter()
        try:
            reply = await asyncio.wait_for(self.session.call_tool(tool_name, args), timeout=15)
            data = reply.structuredContent
            if data is None:
                data = json.loads(reply.content[0].text)
            status = data["status"]
            failure = "exec_error" if reply.isError else None
            if status in {"no_results", "notice_not_found", "insufficient_evidence", "cannot_compare"}:
                failure = "empty"
        except (asyncio.TimeoutError, TimeoutError):
            data = {"status": "timeout", "message": "MCP 调用超时，可重试一次。"}
            failure = "timeout"
        except Exception:
            data = {"status": "exec_error", "message": "MCP 返回异常，请检查服务器及工具协议。"}
            failure = "exec_error"
        return dict(ok=failure is None, error_type=failure, content=json.dumps(data, ensure_ascii=False),
                    latency_ms=round((time.perf_counter() - start) * 1000))


@asynccontextmanager
async def connect(mode):
    if mode == "function_call":
        yield Library()
        return
    if mode == "no_tools":
        yield NoTools()
        return
    if mode not in {"mcp", "remote"}:
        raise ValueError("未知工具模式")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamablehttp_client

    async with AsyncExitStack() as stack:
        if mode == "remote":
            url = os.getenv("AWARD_MCP_URL", "")
            parsed = urlsplit(url)
            local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            if not parsed.hostname or (parsed.scheme != "https" and not (local and parsed.scheme == "http")):
                raise ValueError("请配置兼容本项目工具的 HTTPS MCP 地址。")
            headers = {}
            if token := os.getenv("AWARD_MCP_TOKEN"):
                headers["Authorization"] = "Bearer " + token
            streams = await stack.enter_async_context(streamablehttp_client(url, headers=headers))
        else:
            params = StdioServerParameters(command=sys.executable, args=["-B", "-m", "award_agent.mcp_server"],
                                          cwd=str(Path(__file__).resolve().parents[1]),
                                          env={"PYTHONUTF8": "1"})
            streams = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(*streams[:2]))
        init = await asyncio.wait_for(session.initialize(), 20)
        listing = await asyncio.wait_for(session.list_tools(), 15)
        allowed = {"search_notices", "verify_award_amount", "read_notice", "compare_awards"}
        tools = [tool for tool in listing.tools if tool.name in allowed]
        if not {"search_notices", "verify_award_amount"} <= {t.name for t in tools}:
            raise ValueError("该服务需要实现项目的搜索与核对工具。")
        info = dict(server=init.serverInfo.name, protocol=init.protocolVersion,
                    transport="stdio" if mode == "mcp" else "streamable-http",
                    tools=[t.name for t in tools])
        yield MCPProvider(session, info, tools)


async def check(mode="mcp"):
    async with connect(mode) as provider:
        result = await provider.call("search_notices", {"company": "中国中铁", "keyword": "重大工程"})
        doc = json.loads(result["content"])["hits"][0]["doc_id"]
        result = await provider.call("verify_award_amount", {"doc_id": doc, "claimed_amount": "548.6亿元"})
        data = json.loads(result["content"])
        if data["status"] != "conflict":
            raise RuntimeError("核对结果与主案例不符")
        print(json.dumps({"connection": provider.info, "result": data}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(check("remote" if "--remote" in sys.argv else "mcp"))
