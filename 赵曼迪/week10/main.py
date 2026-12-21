r"""
统一入口：在终端里跑一次 Agent 问答，并打印轨迹。

本目录（`D:\AI\week10\week10`）是**联网 RAG 版**，只剩一种接法：
  python main.py "DeepSeek 最新模型发布了吗"

与 `D:\AI\week10` 原版的差异：
  · `--mode` 只剩 function_call（cli / mcp 那两种接法本来就是旧工具的、跑不通，已删除）；
  · 去掉了 `--mock`（本版不再读本地 fixtures，工具是联网检索）；
  · `modes/function_call/runner.py` 修掉了「给 run_agent 传多余参数」的 bug。
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("function_call",)


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            print(f"  → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="联网 RAG Agent 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # 先确认模型配置有没有配好（客户端懒加载，不预检会在十几层调用栈后才炸）
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        from modes.function_call.runner import run as run_fc
        traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
    except Exception as e:
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 是否可访问；② 是否需要 LLM_EXTRA_HEADERS；")
            print("        ③ 检索工具走 Tavily/Bing，与模型网络是两条独立链路。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



#python run_demo.py "G20峰会有什么看点"
#python run_demo.py "今年有什么古筝的新作品"