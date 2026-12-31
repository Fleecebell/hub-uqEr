"""公告雷达入口：python main.py --serve 启动网页；python main.py --ask "..." 跑一次终端问答。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def ask(question: str, budget: int, strategy: str, max_steps: int) -> int:
    from memory.store import MemoryStore
    from tools import memory_tools
    from harness.context import ContextManager
    from harness.loop import run_agent
    import config
    store = MemoryStore(config.MEMORY_DB)
    memory_tools.bind_store(store)
    manager = ContextManager(budget=budget, strategy=strategy)
    entries, block = store.recall(question, counter=manager.counter, budget_tokens=config.MEMORY_BUDGET)
    history = []
    def emit(ev):
        if ev.get("type") == "tool_result":
            print(f"[工具] {ev['tool']} {'✓' if ev['ok'] else '✗'} {ev['latency_ms']}ms  {ev['observation'][:220].replace(chr(10),' ')}")
        elif ev.get("type") == "context":
            L = ev["ledger"]
            print(f"[上下文] 第{ev['round']}轮 {L['total_tokens']}/{L['budget']} tokens · {L['strategy']}" + (f" · 已压缩 {L['action']}" if L["compacted"] else ""))
        elif ev.get("type") == "error":
            print(f"[错误] {ev['message']}")
    try:
        traj = run_agent(question, history=history, memory_block=block, manager=manager,
                         max_steps=max_steps, emit=emit)
        print("\n" + "═" * 60 + "\n" + traj.final_answer)
        return 0
    except Exception as e:
        print(f"[失败] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="公告雷达 · 独立 harness")
    ap.add_argument("--serve", action="store_true", help="启动网页服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ask", help="命令行跑一次问答")
    ap.add_argument("--budget", type=int, default=64000)
    ap.add_argument("--strategy", default="truncate", choices=["none", "window", "truncate", "summary"])
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args()
    if args.serve:
        import uvicorn
        uvicorn.run("service.app:app", host=args.host, port=args.port, app_dir=str(ROOT))
        return 0
    if args.ask:
        return ask(args.ask, args.budget, args.strategy, args.max_steps)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


#网址：http://127.0.0.1:8765