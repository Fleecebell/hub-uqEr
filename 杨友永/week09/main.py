"""统一入口：同一条天气需求，用三种方式跑一遍。

    python main.py --mode cli  --city 宁德
    python main.py --mode fc   --query "宁德今天天气怎么样"
    python main.py --mode mcp  --query "宁德今天天气怎么样"
    python main.py --mode all  --city 宁德
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description="天气助手：CLI / Function Call / MCP 三方式对比")
    ap.add_argument("--mode", default="cli", choices=["cli", "fc", "mcp", "all"])
    ap.add_argument("--city", default="宁德", help="CLI 模式用")
    ap.add_argument("--query", default=None, help="FC / MCP 模式的自然语言问题")
    ap.add_argument("--tool", default="get_weather", help="CLI 模式调用哪个工具")
    ap.add_argument("--args", default=None, help="CLI 模式的 JSON 参数，如 '{\"city\":\"上海\"}'")
    ap.add_argument("--quiet", action="store_true", help="不打印轨迹")
    a = ap.parse_args()

    query = a.query or f"{a.city}今天天气怎么样"

    if a.mode in ("cli", "all"):
        from modes import cli_mode
        args = json.loads(a.args) if a.args else {"city": a.city}
        cli_mode.run(a.tool, args)

    if a.mode in ("fc", "all"):
        from modes import function_call_mode
        function_call_mode.run(query, verbose=not a.quiet)

    if a.mode in ("mcp", "all"):
        from modes import mcp_mode
        mcp_mode.run(query, verbose=not a.quiet)


if __name__ == "__main__":
    main()
