"""week09 ReAct agent 命令行入口。

用法：
    python main.py                                        # 直接进交互模式，敲问题回车就出答案
    python main.py -q "北京现在多少度，换算成华氏度"        # 单问单答
    python main.py --mode fc                              # 换成原生 function calling 再交互
    python main.py --quiet                                # 只看答案，不打印思考轨迹

Key 直接取本机环境变量 DEEPSEEK_API_KEY；进程里没有时会自动去 ~/.zshrc 等
shell 配置里读那一行 export，不需要手动 source。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from agent.config import OUTPUT_DIR, Settings, mask_key
from agent.fc_agent import FunctionCallAgent
from agent.llm import DeepSeekClient, LLMError
from agent.react_agent import AgentResult, ReactAgent
from agent.tools import TOOLS
from agent.trace import Trace

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ReAct agent demo：不带参数直接进交互问答；文本协议 vs 原生 function calling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-q", "--question", help="只问一个问题就退出；不传则进交互模式")
    parser.add_argument(
        "--mode",
        choices=["react", "fc"],
        default="react",
        help="react=文本协议 ReAct（默认）；fc=原生 function calling",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="最大步数，默认 6")
    parser.add_argument("--model", default=None, help="模型名，默认 deepseek-chat")
    parser.add_argument("--quiet", action="store_true", help="不打印逐步轨迹，只看最终答案")
    parser.add_argument("--no-log", action="store_true", help="不写轨迹日志")
    return parser


def print_banner(settings: Settings, mode: str, max_steps: int) -> None:
    print("=" * 68)
    print(" ReAct Agent Demo")
    print(f" 工具：{', '.join(tool.name for tool in TOOLS)}    步数上限：{max_steps}")
    print("=" * 68)


def make_agent(mode: str, client: DeepSeekClient, max_steps: int):
    if mode == "fc":
        return FunctionCallAgent(client, max_steps=max_steps)
    return ReactAgent(client, max_steps=max_steps)


def run_question(
    question: str,
    *,
    mode: str,
    client: DeepSeekClient,
    max_steps: int,
    quiet: bool,
    save_log: bool,
) -> AgentResult:
    trace = Trace(mode=mode, model=client.settings.model, question=question, quiet=quiet)
    print(f"\n🙋 问题：{question}\n")
    agent = make_agent(mode, client, max_steps)
    result = agent.run(question, trace)

    print("-" * 68)
    if quiet:  # 非 quiet 时轨迹里已经打过 Final Answer，不再重复
        print(f"✅ 最终回答（{result.steps} 步 / {result.stopped_reason}）：")
        print(result.answer)
        print("-" * 68)
    print(
        f"完成：{result.steps} 步｜停止原因：{result.stopped_reason}｜"
        f"tokens：prompt={client.total_prompt_tokens} completion={client.total_completion_tokens}"
    )

    if save_log:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = OUTPUT_DIR / f"trace-{mode}-{stamp}.log"
        saved = trace.save(log_path)
        print(f"轨迹已保存：{saved.relative_to(Path.cwd()) if saved.is_relative_to(Path.cwd()) else saved}")
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        settings = Settings.load(model=args.model, max_steps=args.max_steps)
    except RuntimeError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    max_steps = settings.max_steps
    print_banner(settings, args.mode, max_steps)
    client = DeepSeekClient(settings)

    try:
        if args.question:
            # 带 -q：单问单答
            run_question(
                args.question,
                mode=args.mode,
                client=client,
                max_steps=max_steps,
                quiet=args.quiet,
                save_log=not args.no_log,
            )
            return 0

        # 不带 -q：默认进交互模式，敲问题回车就出答案
        print("直接输入问题，回车提交；输入 exit 退出。\n")
        while True:
            try:
                question = input("你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"exit", "quit", ":q"}:
                break
            if not question:
                continue
            run_question(
                question,
                mode=args.mode,
                client=client,
                max_steps=max_steps,
                quiet=args.quiet,
                save_log=not args.no_log,
            )
        return 0
    except LLMError as exc:
        print(f"\n模型调用失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
