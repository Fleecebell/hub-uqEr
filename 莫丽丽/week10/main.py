"""
统一入口：在终端里跑一次 Agent 问答，并打印轨迹。

用法：
  python main.py "茅台现在多少钱？"
  python main.py "茅台现价换算成美元是多少" --mode cli
  python main.py "宁德时代最近有什么新闻" --mode mcp

三种模式共用同一套工具、同一个循环、同一份轨迹，只是接入方式不同。
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("function_call", "cli", "mcp", "online")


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


def run_online(args: argparse.Namespace) -> int:
    import json
    from knowledge.online_rag import ask_online

    try:
        result = ask_online(args.question, mode=args.route, codes=args.codes, years=args.years,
                            graph_op=args.graph_op, evidence_only=args.evidence_only)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if result["answer"]:
            print(result["answer"])
        if result["snapshot"]:
            snapshot = result["snapshot"]
            print(f"年报 {len(snapshot['reports'])} 份 · 文本块 {snapshot['chunks']} 个 · "
                  f"关系边 {snapshot['edges']} 条 · 快照 {snapshot['id']}")
        status = result["graph"].get("status")
        if status == "unresolved":
            print("图谱查询需要明确公司名称或股票代码。")
        if status == "no_evidence":
            print("已查年报的图谱中未抽到符合条件的边。")
        for report in result["missing_reports"]:
            print(f"{report['stock_code']} {report['year']} · {report['reason']}", file=sys.stderr)
        for warning in result["warnings"]:
            print(warning, file=sys.stderr)
        for item in result["evidence"]:
            print(f"[{item['id']}] {item['title']} · {item['url']}")
            if args.evidence_only:
                print(item["text"])
    if result["mode"] != "web" and not result["snapshot"]:
        return 1
    if not result["evidence"] and not result["graph"]:
        return 1
    return 0 if args.evidence_only or result["answer"].strip() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="投研 Agent 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mock", action="store_true",
                        help="离线模式：工具改为回放录制好的真实响应，不联网")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    parser.add_argument("--route", choices=("auto", "web", "text", "graph", "both"), default="auto",
                        help="联网模式使用的检索路径")
    parser.add_argument("--codes", nargs="+", help="联网模式的股票代码")
    parser.add_argument("--years", nargs="+", help="联网模式的报告年度")
    parser.add_argument("--graph-op", choices=("chain", "listed", "related", "exists"), default="",
                        help="联网模式的图谱操作")
    parser.add_argument("--evidence-only", action="store_true", help="联网模式只取证据")
    args = parser.parse_args()

    if args.mode == "online":
        if args.mock:
            parser.error("联网模式不能与 --mock 一起使用。")
        return run_online(args)

    # mock 由一个环境变量控制，放在这里设置，registry 在调用时读取，
    # 所以不需要把 mock 开关一路透传到每个工具里。
    if args.mock:
        import os
        os.environ["TOOLS_MOCK"] = "1"
        print("[离线模式] 工具将回放 tools/fixtures.json 中的录制样例，不联网\n")

    # 先确认模型配置有没有配好。
    # 客户端是懒加载的：不预检的话，「没配 Key」会在十几层调用栈之后才炸，
    # 学生看到的是 traceback —— 其实只需要一句「去设环境变量」。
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
        if args.mode == "function_call":
            from modes.function_call.runner import run as run_fc
            traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
        elif args.mode == "cli":
            from modes.cli.runner import run as run_cli
            traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
        else:
            from modes.mcp.runner import run as run_mcp
            traj = run_mcp(args.question, emit=emit, max_steps=args.max_steps)
    except Exception as e:
        # 网络类错误单独给提示：公司网络对 api.deepseek.com 做 TLS 中间人时，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 是否能访问（公司网络可能对 api.deepseek.com 做 TLS 中间人）；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 只想验证流程可以先加 --mock（工具走离线样例，但模型调用仍需联网）。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
