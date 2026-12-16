"""临时脚本：列出 MCP server 暴露的工具（验证 docstring -> description 的转换）。"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent / "modes" / "mcp" / "server.py"


async def main() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            print(f"共 {len(listed.tools)} 个工具\n")
            for t in listed.tools:
                print(f"[{t.name}]")
                print(f"  desc: {(t.description or '').strip()}")
                print(f"  schema: {t.inputSchema}")
                print()


if __name__ == "__main__":
    asyncio.run(main())
