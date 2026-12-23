"""联网问答型 RAG Agent。

核心循环（ReAct + Function Calling）：
    web_search  → 找到候选来源
    fetch_page  → 抓正文并切片入库
    search_kb   → 从库里检索最相关的片段
    （模型基于片段作答，附来源编号）

与"一次性 pipeline"的区别：由模型自己决定搜什么、抓哪几页、要不要补搜。
"""
from __future__ import annotations

import json

import config
from common.trajectory import Trajectory
from tools.fetcher import fetch_url
from tools.kb import KnowledgeBase
from tools.web_search import web_search

SYSTEM_PROMPT = """你是一个联网检索问答助手，必须按下面的流程工作：

1. web_search(query)   —— 搜索一次，拿到候选网页
2. fetch_page(url)     —— **紧接着必须抓取**上面结果中最相关的 1~3 个页面
3. search_kb(query)    —— 从已抓取内容里检索与问题最相关的片段
4. 基于片段回答，末尾列「参考来源」

硬性要求：
- 搜索结果里通常只有部分页面能抓取成功（正文过短=JS 渲染页）。**抓取失败就换下一个链接**，不要因为一个失败就放弃。
- 至少成功抓取 1 个页面之后，才能进入 search_kb 和作答。
- 如果抓到的内容不足以回答，可以再搜索一次换个说法，但**必须再次抓取**。
- 回答里的每个事实都必须来自 search_kb 返回的片段，不要凭记忆补充。
- 所有来源都不可用时，如实说明"未能检索到可靠来源"，不要编造。
- 引用格式：[1]、[2] 对应 search_kb 输出的编号；末尾列出对应的 URL。
- 用中文回答，简洁准确。"""


class WebRAGAgent:
    def __init__(self, llm=None, max_steps: int | None = None,
                 verbose: bool = True) -> None:
        from common.llm import DeepSeek

        self.llm = llm or DeepSeek()
        self.kb = KnowledgeBase()
        self.max_steps = max_steps or config.MAX_STEPS
        self.verbose = verbose
        self.visited: set[str] = set()
        self.search_rounds = 0

    # ------------------------------------------------------------------ #
    # 工具实现
    # ------------------------------------------------------------------ #
    def _tool_web_search(self, query: str, max_results: int = 5) -> str:
        self.search_rounds += 1
        if self.search_rounds > 3:
            return "已搜索两轮，请基于现有资料作答，或说明资料不足。"
        res = web_search(query, max_results)
        if not res["ok"]:
            return f"搜索失败：{res['error']}\n可以换个关键词再试一次。"
        lines = [f"引擎：{res['engine']}，共 {len(res['results'])} 条"]
        for i, r in enumerate(res["results"], 1):
            lines.append(f"{i}. {r['title']}\n   URL: {r['url']}\n   {r['snippet'][:150]}")
        lines.append("\n👉 下一步：用 fetch_page 抓取上面最相关的 1~3 个链接"
                     "（跳过图片/视频/首页类）。抓取失败就换下一个。")
        return "\n".join(lines)

    def _tool_fetch_page(self, url: str) -> str:
        if url in self.visited:
            return f"该页面已抓取过（{url}），直接用 search_kb 检索即可。"
        if len(self.visited) >= config.MAX_PAGES:
            return f"已抓取 {config.MAX_PAGES} 个页面，达到上限。请基于现有内容作答。"
        page = fetch_url(url)
        if not page["ok"]:
            return f"抓取失败：{page['error']}"
        real = page.get("final_url") or url          # 百度链接是跳转，用落地点做来源
        n = self.kb.add_page(real, page["title"], page["text"])
        self.visited.add(url)
        self.visited.add(real)
        return (f"已抓取《{page['title']}》\n"
                f"正文 {page['chars']} 字，切成 {n} 个片段入库\n"
                f"当前知识库：{self.kb.stats()['pages']} 个页面 / "
                f"{self.kb.stats()['chunks']} 个片段")

    def _tool_search_kb(self, query: str, top_k: int = 5) -> str:
        hits = self.kb.search(query, top_k)
        return self.kb.render_hits(hits)

    # ------------------------------------------------------------------ #
    # 工具注册表
    # ------------------------------------------------------------------ #
    TOOL_SPECS = [
        {"type": "function", "function": {
            "name": "web_search",
            "description": "联网搜索，返回网页标题、链接和摘要。用于找信息来源。",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "max_results": {"type": "integer", "description": "返回条数，默认 5"},
            }, "required": ["query"]}}},
        {"type": "function", "function": {
            "name": "fetch_page",
            "description": "抓取网页正文并切片入库。对搜索结果里最相关的页面调用。",
            "parameters": {"type": "object", "properties": {
                "url": {"type": "string", "description": "网页链接"},
            }, "required": ["url"]}}},
        {"type": "function", "function": {
            "name": "search_kb",
            "description": "从已抓取的网页中检索与问题最相关的片段（带编号，可用于引用）。",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "检索关键词"},
                "top_k": {"type": "integer", "description": "返回片段数，默认 5"},
            }, "required": ["query"]}}},
    ]

    def dispatch(self, name: str, args: dict) -> str:
        fn = {"web_search": self._tool_web_search,
              "fetch_page": self._tool_fetch_page,
              "search_kb": self._tool_search_kb}.get(name)
        if fn is None:
            return f"未知工具：{name}"
        try:
            return fn(**args)
        except TypeError as e:
            return f"参数错误：{e}"
        except Exception as e:
            return f"工具异常：{type(e).__name__}: {e}"

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def run(self, question: str) -> tuple[str, Trajectory]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question}]
        traj = Trajectory(query=question, mode="web-rag")

        for step in range(1, self.max_steps + 1):
            msg = self.llm.chat(messages, tools=self.TOOL_SPECS)
            calls = msg.get("tool_calls") or []

            if not calls:
                answer = (msg.get("content") or "").strip()
                traj.add("final", "answer", {"text": answer})
                if self.verbose:
                    self._show(traj)
                return answer, traj

            messages.append({"role": "assistant",
                             "content": msg.get("content") or "",
                             "tool_calls": calls})

            for call in calls:
                fn = call["function"]
                name = fn["name"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.dispatch(name, args)
                traj.add("tool", name, {"args": args, "result": result[:400]})
                if self.verbose:
                    print(f"  [{step}] {name}({json.dumps(args, ensure_ascii=False)[:70]})")
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": result})

        if self.verbose:
            self._show(traj)
        return ("已达到最大步数，未能完成检索。"
                f"当前知识库：{self.kb.stats()}"), traj

    def _show(self, traj: Trajectory) -> None:
        print(f"\n--- 轨迹 ---")
        for s in traj.steps:
            print("  " + s.brief(90))
        print(f"--- 知识库：{self.kb.stats()} ---")
