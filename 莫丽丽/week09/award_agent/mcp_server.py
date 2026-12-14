"""Run with python -m award_agent.mcp_server. stdout belongs to MCP."""
import asyncio
import json

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .library import Library

library = Library()
server = Server("award-notices")


@server.list_tools()
async def list_tools():
    return [types.Tool(name=f["name"], description=f["description"], inputSchema=f["parameters"])
            for item in library.openai_tools() for f in [item["function"]]]


@server.call_tool(validate_input=False)
async def call_tool(name, arguments):
    result = await library.call(name, arguments)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=result["content"])],
        structuredContent=json.loads(result["content"]),
        isError=result["error_type"] == "exec_error",
    )


async def main():
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
