r"""
一键自检 + 演示：看「联网检索 + 大模型整理」这条链到底返回什么。

用法：
  python run_demo.py                              # 默认问题
  python run_demo.py "G20峰会有什么看点"
  python run_demo.py "..." --top_k 3 --skip-agent # 只跑检索，不调模型（不花钱）
  python run_demo.py "..." --provider bocha       # 强制指定检索源

它会做四件事：
  ① 体检环境：读 BOCHA_API_KEY / LLM_API_KEY，判定当前用哪个检索源
  ② 只跑工具：调 search_report，打印格式化结果 + 每条字段体检
  ③ 跑完整 Agent：模型自己决定调工具 → 读结果 → 组织答案（需要 LLM_API_KEY）
  ④ 落盘：把两次结果写到 outputs/demo_<时间戳>.json，方便回看

任何一步失败都不会崩，会告诉你「缺什么 / 下一步做什么」。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tools import registry, web_search          # noqa: E402
from tools.rag import search_report             # noqa: E402


def mask(v: str | None) -> str:
    """Key 只显示前 6 位，避免泄露。"""
    if not v:
        return "未设置"
    return (v[:6] + "..." + v[-2:]) if len(v) > 10 else "已设置"


def check_env() -> dict:
    print("=" * 72)
    print("① 环境体检")
    print("=" * 72)
    info = {
        "BOCHA_API_KEY": os.getenv("BOCHA_API_KEY", "").strip(),
        "TAVILY_API_KEY": os.getenv("TAVILY_API_KEY", "").strip(),
        "SERPER_API_KEY": os.getenv("SERPER_API_KEY", "").strip(),
        "LLM_API_KEY": (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip(),
        "WEB_SEARCH_PROVIDER": os.getenv("WEB_SEARCH_PROVIDER", "").strip(),
    }
    for k in ("BOCHA_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY", "LLM_API_KEY"):
        print(f"  {k:<18} {mask(info[k])}")
    provider = web_search.pick_provider()
    print(f"\n  → 当前检索源: {provider}")
    if provider == "bing":
        print("     （没有任何搜索 Key，走 Bing 兜底：零成本，但只有摘要、靠解析 HTML）")
    if not info["LLM_API_KEY"]:
        print("     ⚠ 未配置 LLM_API_KEY：第 ③ 步（完整问答）会被跳过")
    return info


def step_tool(question: str, top_k: int, provider: str) -> dict:
    print()
    print("=" * 72)
    print("② 只跑检索工具（不调模型、不花钱）")
    print("=" * 72)

    t0 = time.perf_counter()
    args = {"query": question, "top_k": top_k}
    if provider:
        args["provider"] = provider
    r = registry.dispatch("search_report", args)
    ms = int((time.perf_counter() - t0) * 1000)

    print(f"  调用: search_report({args})")
    print(f"  结果: ok={r['ok']}  error_type={r['error_type']}  {r['latency_ms'] or ms}ms")
    print()
    print("  ---- 模型会看到的内容（原样）----")
    for line in (r.get("content") or "").splitlines():
        print("  " + line)
    print("  ---- 内容结束 ----")

    data = r.get("data") or {}
    items = (data.get("results") or data.get("hits") or []) if isinstance(data, dict) else []
    if items:
        print(f"\n  ---- 字段体检（{len(items)} 条）----")
        for i, it in enumerate(items, 1):
            title = (it.get("title") or "")[:40]
            print(f"  [{i}] 标题={title!r}")
            print(f"      站点={it.get('site','')!r}  日期={it.get('date','')!r}  "
                  f"摘要长度={len(it.get('snippet') or '')}  链接={str(it.get('url'))[:60]}")
            if not it.get("date"):
                print("      ⚠ 日期为空：引用时无法注明年份，可能需要从正文里补")
            if not it.get("url"):
                print("      ⚠ 链接为空：模型无法给出来源")

    return {"args": args, "result": r}


def step_agent(question: str, top_k: int) -> dict:
    print()
    print("=" * 72)
    print("③ 跑完整 Agent（模型自己决定调工具）")
    print("=" * 72)

    if not (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")):
        print("  跳过：未配置 LLM_API_KEY（设好后重跑即可）")
        return {"skipped": "no-llm-key"}

    from common import llm_client
    from harness.react import run_agent
    from modes.function_call.runner import FunctionCallProvider

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"  跳过：{e}")
        return {"skipped": str(e)}

    started = time.perf_counter()

    def emit(event: dict) -> None:
        t = event.get("type")
        if t == "start":
            print(f"\n  [模式] {event['mode']}    [工具] {', '.join(event['tools'])}")
        elif t == "tool_start":
            print(f"    → 第 {event['step']} 步 {event['tool']} {event.get('args')}")
        elif t == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"      [{flag}] {s['latency_ms']:>5}ms  {body[:200]}")
        elif t == "final":
            traj = event["trajectory"]
            print(f"\n  [答案]\n  " + (traj["final_answer"] or "").replace("\n", "\n  "))
            print(f"\n  [统计] {traj['step_count']} 步 / 失败 {traj['error_count']} 次 / "
                  f"{traj['total_ms']}ms / token {traj['total_tokens']}")

    traj = asyncio.run(run_agent(question, FunctionCallProvider(),
                                 max_steps=6, emit=emit))
    print(f"  [墙钟] {int((time.perf_counter() - started) * 1000)}ms")
    return {"trajectory": traj.to_dict()}


def main() -> int:
    ap = argparse.ArgumentParser(description="联网 RAG 一键自检")
    ap.add_argument("question", nargs="?", default="G20峰会有什么看点")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--provider", default="", help="bing / bocha / tavily / serper / searxng")
    ap.add_argument("--skip-agent", action="store_true", help="只跑检索")
    args = ap.parse_args()

    print(f"\n问题: {args.question}\n")
    env = check_env()
    tool = step_tool(args.question, args.top_k, args.provider)

    agent = {"skipped": "--skip-agent"}
    if not args.skip_agent:
        agent = step_agent(args.question, args.top_k)

    out_dir = ROOT / "outputs"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"demo_{stamp}.json"
    payload = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": args.question,
        "provider": web_search.pick_provider(args.provider),
        "env_present": {k: bool(v) for k, v in env.items()},
        "tool": tool,
        "agent": agent,
    }
    saved = True
    try:
        out_dir.mkdir(exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:                     # 目录只读 / 被占用时不要崩，结果已在屏幕上
        saved = False
        print(f"\n⚠ 结果未能写入文件（{type(e).__name__}: {e}）")
        print(f"  目录: {out_dir}")
        print("  屏幕上已打印全部内容；如需存档，请检查该目录是否可写。")

    print()
    print("=" * 72)
    print(f"④ 结果已保存：{out}" if saved else "④ 结果未落盘（原因见上）")
    print("=" * 72)

    ok = tool["result"].get("ok")
    print("\n结论：" + ("检索链路正常 ✅" if ok else "检索失败 ❌（看上面 error_type）"))
    if ok and agent.get("trajectory"):
        print("      完整问答也跑通了 ✅")
    elif ok:
        print("      完整问答未跑（缺 LLM_API_KEY 或加了 --skip-agent）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
