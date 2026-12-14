"""命令行入口。"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict

from .demo import SCENARIOS, DemoClient
from .harness import Trajectory, run_agent
from .llm import ModelError
from .chat import answer
from .library import Library
from .tools import NoticeProvider, NoticeStore


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _show(trace: Trajectory) -> None:
    print(f"问题｜{trace.question}")
    for index, step in enumerate(trace.steps, 1):
        print(f"  [{index}] {step['tool']}  {json.dumps(step['args'], ensure_ascii=False)}")
        observation = step["observation"]
        if "hits" in observation and observation["hits"]:
            print("      " + " | ".join(
                f"{item['doc_id']} {item['title']}" for item in observation["hits"]
            ))
        elif "evidence" in observation:
            evidence = observation["evidence"]
            marker = "约 " if evidence["approximate"] else ""
            print(f"      {observation['status']}｜原文 {marker}{evidence['original_amount']}")
        else:
            print(f"      {observation['status']}｜{observation.get('message', '')}")
    print(f"回答｜{trace.final_answer}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="中标消息金额核对 Agent")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="用预设模型回包执行本地工具，免密钥")
    demo.add_argument("--case", choices=[*SCENARIOS, "all"], default="conflict")
    demo.add_argument("--json", action="store_true", help="输出完整结构化轨迹")
    ask = commands.add_parser("ask", help="让已配置的大模型决定工具调用")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["function_call", "mcp", "remote"], default="function_call")
    ask.add_argument("--json", action="store_true")
    search = commands.add_parser("search", help="单独执行资料搜索工具")
    search.add_argument("--company", default="")
    search.add_argument("--keyword", default="")
    search.add_argument("--top-k", type=int, default=3)
    verify = commands.add_parser("verify", help="单独执行金额核对工具")
    verify.add_argument("doc_id")
    verify.add_argument("claimed_amount", nargs="?")
    return parser


async def _execute(args: argparse.Namespace) -> int:
    provider = NoticeProvider(NoticeStore())
    if args.command == "demo":
        names = list(SCENARIOS) if args.case == "all" else [args.case]
        traces = [
            await run_agent(
                SCENARIOS[name].question, provider, DemoClient(SCENARIOS[name]),
            )
            for name in names
        ]
        if args.json:
            print(_json([asdict(trace) for trace in traces]))
        else:
            print("本地演示｜预设模型回包，真实执行本地工具")
            for trace in traces:
                print()
                _show(trace)
    elif args.command == "ask":
        if not args.question.strip():
            raise ValueError("请输入完整问题。")
        trace = await answer(args.question, "model", args.mode)
        if args.json:
            print(_json(trace))
        else:
            for step in trace["steps"]:
                print(step["tool"], step["args"], step["observation"]["status"])
            print(trace["final_answer"])
    else:
        provider = Library()
        if args.command == "search":
            tool = "search_notices"
            tool_args = {"company": args.company, "keyword": args.keyword, "top_k": args.top_k}
        else:
            tool = "verify_award_amount"
            tool_args = {"doc_id": args.doc_id, "claimed_amount": args.claimed_amount}
        result = await provider.call(tool, tool_args)
        print(_json(json.loads(result["content"])))
        return 2 if result["error_type"] == "exec_error" else 0
    return 0


def main() -> int:
    args = _parser().parse_args()
    try:
        return asyncio.run(_execute(args))
    except (ModelError, OSError, ValueError) as exc:
        print(f"运行失败｜{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
