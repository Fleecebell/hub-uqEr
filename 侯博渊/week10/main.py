#!/usr/bin/env python
"""命令行入口：一问一答、多轮对话、搜索自检、网页阅读、图谱查询、Web 服务。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 让 Windows 终端也能稳定输出中文与引用符号
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _short(text: str, limit: int = 260) -> str:
    s = " ".join(str(text or "").replace("\r", "").split())
    if len(s) <= limit:
        return s
    return s[:limit].rstrip() + "…"


def make_printer(verbose: bool = False, show_thought: bool = True):
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[Agent] 模型={event.get('model') or '(未显示)'}  "
                  f"工具={', '.join(event.get('tools') or [])}  上限={event.get('max_steps')} 步")
        elif etype == "tool_start":
            print(f"\n  -> 第 {event['step']} 步  {event['tool']}  "
                  f"{json.dumps(event.get('args') or {}, ensure_ascii=False)}")
            if show_thought and event.get("thought"):
                print(f"     思考：{_short(event['thought'], 200)}")
        elif etype == "step":
            s = event.get("step") or {}
            flag = "OK " if s.get("ok") else f"ERR({s.get('error_type')})"
            print(f"     [{flag}] {s.get('latency_ms', 0)}ms  {_short(s.get('observation'), 200)}")
            if verbose:
                print("     ---- observation ----")
                print(s.get("observation") or "")
                print("     ---------------------")
        elif etype == "final":
            t = event
            print(f"\n[答案]\n{t.get('answer')}")
            sources = t.get("sources") or []
            if sources:
                print("\n[本次涉及来源（含检索结果）]")
                for src in sources:
                    tag = "已打开" if src.get("opened") else "摘要"
                    print(f"  [{src['id']}] {src.get('title','')}\n"
                          f"       {src.get('url','')}  ({tag})")
            print(f"\n[统计] {len(t.get('steps') or [])} 步 / "
                  f"{t.get('total_ms', 0)}ms / token {t.get('total_tokens', {})}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def cmd_ask(args) -> int:
    from agent.config import get_settings
    from agent.llm import LLMClient, LLMConfigError, LLMError
    from agent.loop import run_agent
    from agent.session import Session

    try:
        settings = get_settings()
    except ValueError as e:
        print(f"[配置错误] {e}")
        return 2
    try:
        llm = LLMClient(settings)
    except LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2
    except LLMError as e:
        print(f"[模型错误] {e}")
        return 3

    if not args.json:
        print(f"[配置] 模型={settings.llm_model}  搜索={settings.search_label}")
    session = Session()
    emit = (lambda _e: None) if args.json else make_printer(args.verbose)
    try:
        traj = run_agent(args.question, session, llm=llm, max_steps=args.max_steps, emit=emit)
    except LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2
    except LLMError as e:
        print(f"[模型错误] {e}")
        return 3
    except KeyboardInterrupt:
        print("\n[已中断]")
        return 130
    except Exception as e:
        print(f"[运行错误] {type(e).__name__}: {e}")
        return 1

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        if not args.json:
            print(f"[已保存] {args.save}")
    return 0


def cmd_chat(args) -> int:
    from agent.config import get_settings
    from agent.llm import LLMClient, LLMConfigError, LLMError
    from agent.loop import run_agent
    from agent.session import Session

    try:
        settings = get_settings()
        llm = LLMClient(settings)
    except LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2
    except LLMError as e:
        print(f"[模型错误] {e}")
        return 3

    session = Session()
    print("观潮研究 Agent · 多轮对话")
    print(f"模型={settings.llm_model}  搜索={settings.search_label}")
    print("命令：/new 新对话   /sources 查看来源   /quit 退出")
    while True:
        try:
            question = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not question:
            continue
        if question in {"/quit", "/exit", "quit", "exit"}:
            print("再见。")
            return 0
        if question == "/new":
            session.reset()
            print("已开启新对话。")
            continue
        if question == "/sources":
            if not session.sources.ids:
                print("本次会话还没有来源。")
            else:
                for src in session.sources.snapshot():
                    tag = "已打开" if src["opened"] else "摘要"
                    print(f"[{src['id']}] {src['title']}  {src['url']}  ({tag})")
            continue
        if question == "/help":
            print("直接输入问题即可。Agent 会联网搜索、打开网页、查年报图谱，并带 [S#] 引用。")
            continue

        emit = make_printer(args.verbose)
        try:
            run_agent(question, session, llm=llm, max_steps=args.max_steps, emit=emit)
        except LLMError as e:
            print(f"\n[模型错误] {e}\n（可继续提问，或 /new 重新开始）")
        except KeyboardInterrupt:
            print("\n[已中断本轮]")
        except Exception as e:
            print(f"\n[运行错误] {type(e).__name__}: {e}")


def cmd_search(args) -> int:
    from agent.session import Session
    from agent.tools import search
    from agent.tools.base import ToolContext

    old_provider = os.environ.get("SEARCH_PROVIDER")
    try:
        if args.provider:
            os.environ["SEARCH_PROVIDER"] = args.provider
        session = Session()
        ctx = ToolContext(session=session, question=args.query)
        res = search.web_search(ctx, args.query, max_results=args.limit, site=args.site or "")
    finally:
        if old_provider is None:
            os.environ.pop("SEARCH_PROVIDER", None)
        else:
            os.environ["SEARCH_PROVIDER"] = old_provider

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(res.get("content") or "")
    return 0 if res.get("ok") else 1


def cmd_fetch(args) -> int:
    from agent.session import Session
    from agent.tools import fetch
    from agent.tools.base import ToolContext

    session = Session()
    ctx = ToolContext(session=session, question=args.focus or "")
    res = fetch.open_url(ctx, args.url, focus=args.focus or "", max_chars=args.max_chars)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(res.get("content") or "")
    return 0 if res.get("ok") else 1


def cmd_kg(args) -> int:
    from agent.session import Session
    from agent.tools import kg
    from agent.tools.base import ToolContext

    years = [x.strip() for x in (args.years or "").split(",") if x.strip()] or None
    session = Session()
    ctx = ToolContext(session=session, question="")
    res = kg.query_kg(ctx, args.op, company=args.company or "", party=args.party or "",
                      group=args.group or kg.DEFAULT_GROUP, years=years)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(res.get("content") or "")
    return 0 if res.get("ok") else 1


def cmd_serve(args) -> int:
    import uvicorn
    url = f"http://{args.host}:{args.port}"
    print(f"观潮研究 Agent Web：{url}")
    print("按 Ctrl+C 停止。")
    # 直接传 app 对象，避免从任意工作目录启动时字符串导入找不到 server 模块。
    from server import app
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="week10",
        description="观潮：具备联网搜索能力的多工具研究 Agent（第十周作业）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="一次 Agent 问答")
    p_ask.add_argument("question", help="要问的问题")
    p_ask.add_argument("--max-steps", type=int, default=None, help="工具调用上限，默认 8")
    p_ask.add_argument("--verbose", action="store_true", help="打印完整工具观察")
    p_ask.add_argument("--json", action="store_true", help="输出完整轨迹 JSON")
    p_ask.add_argument("--save", help="把轨迹 JSON 保存到文件")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="多轮对话（保留历史与来源编号）")
    p_chat.add_argument("--max-steps", type=int, default=None)
    p_chat.add_argument("--verbose", action="store_true")
    p_chat.set_defaults(func=cmd_chat)

    p_search = sub.add_parser("search", help="只调用联网搜索工具（不调模型）")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--site", default="")
    p_search.add_argument("--provider", default="", help="auto/so360/bing/bing_html/tavily")
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=cmd_search)

    p_fetch = sub.add_parser("fetch", help="只调用网页阅读工具（不调模型）")
    p_fetch.add_argument("url")
    p_fetch.add_argument("--focus", default="")
    p_fetch.add_argument("--max-chars", type=int, default=6000)
    p_fetch.add_argument("--json", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch)

    p_kg = sub.add_parser("kg", help="只调用年报图谱工具（不调模型）")
    p_kg.add_argument("--op", required=True, choices=["chain", "listed", "related", "exists"])
    p_kg.add_argument("--company", default="")
    p_kg.add_argument("--party", default="")
    p_kg.add_argument("--group", default="")
    p_kg.add_argument("--years", default="", help="逗号分隔，如 2023,2024")
    p_kg.add_argument("--json", action="store_true")
    p_kg.set_defaults(func=cmd_kg)

    p_serve = sub.add_parser("serve", help="启动 Web 界面")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8010)
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"ask", "chat", "search", "fetch", "kg", "serve"}
    # 支持更顺手的 `python main.py "问题"`，等价于 ask
    if argv and argv[0] not in commands and not argv[0].startswith("-"):
        argv.insert(0, "ask")

    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
