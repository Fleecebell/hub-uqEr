"""联网搜索问答 RAG Agent —— 入口。

    python main.py "2026年前三季度中国GDP增速是多少？"
    python main.py "..." --pipeline     # 不用 Agent，跑固定流水线（对照）
    python main.py "..." --quiet        # 不打印轨迹
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_pipeline(question: str, verbose: bool = True) -> str:
    """对照组：搜索 → 抓前 3 页 → 检索 → 回答，不让模型决定。"""
    from common.llm import DeepSeek
    from tools.fetcher import fetch_url
    from tools.kb import KnowledgeBase
    from tools.web_search import web_search

    kb = KnowledgeBase()
    print(f"[pipeline] 搜索：{question}")
    res = web_search(question, 5)
    if not res["ok"]:
        return f"搜索失败：{res['error']}"

    for r in res["results"][:3]:
        page = fetch_url(r["url"])
        if page["ok"]:
            n = kb.add_page(r["url"], page["title"], page["text"])
            print(f"  抓取 {page['title'][:30]} → {n} 片段")

    hits = kb.search(question, 5)
    if verbose:
        print(f"  检索命中 {len(hits)} 条")

    context = kb.render_hits(hits)
    answer = DeepSeek().complete(
        "你是问答助手。只依据给定资料回答，末尾列出参考来源 URL。资料不足就说不知道。",
        f"问题：{question}\n\n资料：\n{context}",
    )
    return answer


def main() -> None:
    ap = argparse.ArgumentParser(description="联网搜索问答型 RAG Agent")
    ap.add_argument("question", help="要问的问题")
    ap.add_argument("--pipeline", action="store_true", help="用固定流水线而非 Agent")
    ap.add_argument("--quiet", action="store_true", help="不打印轨迹")
    ap.add_argument("--save", default=None, help="把轨迹存成 markdown")
    a = ap.parse_args()

    verbose = not a.quiet
    if a.pipeline:
        answer = run_pipeline(a.question, verbose)
        print("\n" + "=" * 60)
        print(answer)
        return

    from harness import WebRAGAgent

    agent = WebRAGAgent(verbose=verbose)
    if verbose:
        print(f"[agent] {agent.llm.describe()}  max_steps={agent.max_steps}")
    answer, traj = agent.run(a.question)

    print("\n" + "=" * 60)
    print(answer)
    if a.save:
        Path(a.save).write_text(traj.to_markdown(), encoding="utf-8")
        print(f"\n轨迹已保存：{a.save}")


if __name__ == "__main__":
    main()
