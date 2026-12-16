"""环境自检：跑之前先执行，缺什么一目了然。

    python check_env.py
"""
from __future__ import annotations

import importlib
import sys

ROOT_MODULES = [
    ("openai", "Function Call / MCP 都需要"),
    ("httpx", "weather_agent 网络请求"),
    ("mcp", "仅 MCP 模式需要"),
]


def main() -> int:
    print(f"解释器：{sys.executable}")
    print(f"版本：  {sys.version.split()[0]}\n")

    missing = []
    for name, why in ROOT_MODULES:
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, "__version__", "ok")
            print(f"  ✓ {name:<10}{ver:<12}{why}")
        except ImportError:
            print(f"  ✗ {name:<10}{'缺失':<12}{why}")
            missing.append(name)

    # mcp 版本差异（1.x 用 FastMCP，2.x 用 MCPServer）
    if "mcp" not in missing:
        try:
            from mcp.server.mcpserver import MCPServer  # noqa: F401
            print("  ✓ mcp 2.x（MCPServer）")
        except ImportError:
            try:
                from mcp.server.fastmcp import FastMCP  # noqa: F401
                print("  ✓ mcp 1.x（FastMCP）")
            except ImportError:
                print("  ✗ mcp 版本无法识别")

    # API Key
    try:
        import config
        config.api_key()
        print(f"  ✓ DEEPSEEK_API_KEY（{config.model()} @ {config.base_url()}）")
    except Exception as e:
        print(f"  ✗ DEEPSEEK_API_KEY：{str(e).splitlines()[0]}")
        missing.append("DEEPSEEK_API_KEY")

    print()
    if missing:
        if any(m != "DEEPSEEK_API_KEY" for m in missing):
            print("安装缺失依赖：")
            print(f"  {sys.executable} -m pip install {' '.join(m for m in missing if m != 'DEEPSEEK_API_KEY')}")
        if "DEEPSEEK_API_KEY" in missing:
            print("配置 Key：")
            print("  echo 'DEEPSEEK_API_KEY=sk-xxx' > .env")
        return 1

    print("环境完整，可以运行：")
    print("  python main.py --mode cli --city 宁德")
    print("  python main.py --mode fc  --query '宁德今天天气怎么样'")
    print("  python main.py --mode mcp --query '宁德今天天气怎么样'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
