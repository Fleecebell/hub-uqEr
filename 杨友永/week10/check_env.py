"""环境自检：python check_env.py"""
from __future__ import annotations

import importlib
import sys

DEPS = [("openai", "DeepSeek 客户端"), ("httpx", "抓取网页"),
        ("bs4", "解析 HTML"), ("trafilatura", "正文抽取"), ("ddgs", "备用搜索引擎")]


def main() -> int:
    print(f"解释器：{sys.executable}\n{sys.version.split()[0]}\n")
    missing = []
    for name, why in DEPS:
        try:
            mod = importlib.import_module(name)
            print(f"  ✓ {name:<12}{getattr(mod,'__version__','ok'):<10}{why}")
        except ImportError:
            print(f"  ✗ {name:<12}{'缺失':<10}{why}")
            missing.append(name)

    try:
        import config
        config.api_key()
        print(f"  ✓ DEEPSEEK_API_KEY（{config.model()}）")
    except Exception as e:
        print(f"  ✗ DEEPSEEK_API_KEY：{str(e).splitlines()[0]}")
        missing.append("KEY")

    print()
    if missing:
        pkgs = [m for m in missing if m != "KEY"]
        if pkgs:
            print(f"安装依赖：\n  {sys.executable} -m pip install {' '.join(pkgs)}")
        if "KEY" in missing:
            print("配置 Key：\n  echo 'DEEPSEEK_API_KEY=sk-xxx' > .env")
        return 1

    print("环境完整：\n  python main.py \"你的问题\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
