"""
命令行入口：问一句，跑一遍，打印轨迹。

用法（在 code/ 目录下执行）：
  python week09/runner.py "1 米等于多少英尺？"
  python week09/runner.py "(1478.93*100+38)/7.15 是多少" --json

模型配置走环境变量，也支持写在 week09/.env 里（见 .env.example）：
  LLM_API_KEY   必填，也接受 DEEPSEEK_API_KEY
  LLM_BASE_URL  默认 https://api.deepseek.com
  LLM_MODEL     默认 deepseek-v4-flash

复用课程的两样东西、不碰第三样：
  复用 harness/react.py 的循环（作业考的是工具，不是重写循环）
  复用 common/llm_client.py 的客户端（换网关只改环境变量）
  换掉工具清单与 system prompt —— 它们本来就是这一层的变量
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from week09 import agent, console  # noqa: E402


def load_dotenv(path: Path) -> None:
    """极简 .env 读取：KEY=VALUE，忽略 # 注释与空行。已存在的环境变量优先。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def make_printer():
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>4}ms  {body[:150]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main(argv: list[str] | None = None) -> int:
    console.ensure_utf8()
    parser = argparse.ArgumentParser(description="第 9 周作业：自设计工具 + 工具调用")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    args = parser.parse_args(argv)

    load_dotenv(Path(__file__).resolve().parent / ".env")

    # 先确认课程依赖在不在：这条检查比「没配 Key」更靠前，
    # 否则位置放错的同学会先去折腾 Key，白费时间。
    try:
        agent.install_prompt()
    except RuntimeError as e:
        print(f"[环境错误] {e}")
        return 4

    if not (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")):
        print("[配置错误] 没有找到 LLM_API_KEY。两种配法任选一种：")
        print("  1) 把 week09/.env.example 复制成 week09/.env，填上 Key；")
        print('  2) PowerShell: $env:LLM_API_KEY = "sk-xxxx"')
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        traj = asyncio.run(agent.run(args.question, max_steps=args.max_steps, emit=emit))
    except Exception as e:  # 网络类错误单独给提示，别让学生看到一屏 traceback
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查 LLM_BASE_URL 是否能访问；需要额外请求头的网关用 LLM_EXTRA_HEADERS 传。")
            return 3
        raise

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
