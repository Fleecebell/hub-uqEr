"""
联网搜索小 Agent：模型决定搜什么、搜几次，代码负责执行、记账、兜底。

循环只有四步：
    1. 把工具 schema 和问题发给模型
    2. 模型返回 tool_calls（要搜什么）
    3. 代码执行搜索/抓取，把结果作为 tool 消息喂回去
    4. 回到 1，直到模型不再要工具、直接给答案

兜底（不写就会出事）：
    · 步数/搜索次数上限：模型可能「搜不到→换词→再搜」死循环
    · 相同请求去重：同一 query 重复搜，双重计费 + 重复占上下文
    · 工具失败当「观察结果」：把错误喂回模型它才能换词；直接崩就丢了前几跳
    · 步数耗尽强制收尾：用已有信息作答，不空手结束

用法：
    python agent.py --example q_doc_billing
    python agent.py --q "英伟达市值首次突破 4 万亿美元是哪天？当天纳指收盘多少？"
    python agent.py --list-examples

环境变量：DEEPSEEK_API_KEY（或 LLM_API_KEY）；可选 LLM_BASE_URL、LLM_MODEL。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from web_search import (
    WebSearchClient,
    WebSearchError,
    estimate_cost,
    format_fetch_for_model,
    format_results_for_model,
)

HERE = Path(__file__).resolve().parent
EXAMPLES_FILE = HERE / "examples" / "queries.json"
OUTPUT_DIR = HERE / "outputs"


class LLMConfigError(RuntimeError):
    pass


def _get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError("没有配置 Key：请设置 DEEPSEEK_API_KEY（或 LLM_API_KEY）。\n"
                             "  看示例题：python agent.py --list-examples")
    return OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, max_tokens: int = 2048):
    """返回 (message, usage)。模型可能给 tool_calls（要搜）或直接给正文（作答）。"""
    kwargs: dict = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,   # 0：同题尽量复现同一轨迹，便于对照
        "max_tokens": max_tokens,     # 给推理模型的思考 token 留余量，太小会正文为空
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    resp = _get_client().chat.completions.create(**kwargs)
    if not getattr(resp, "choices", None):
        raise RuntimeError("模型返回体异常：choices 为空")
    message = resp.choices[0].message
    usage = {"prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
             "completion": getattr(resp.usage, "completion_tokens", 0) or 0}
    return message, usage


# ── 系统提示词（多跳能不能发生，主要看这段话）──────────────────────────────────

SYSTEM_TEMPLATE = """你是一个联网检索助手。你可以调用工具：web_search（搜索网页）、fetch_page（抓取网页正文）。

规则：
1. 先判断回答问题需要哪几项事实，拆成一个个具体的搜索查询；每次只搜一件事。
2. 拿到结果后判断够不够回答：不够就换关键词再搜，或打开最相关的链接看正文。
   复合问题（比较、换算、时间线、多实体）通常需要多轮，不要试图一次搜完。
3. 关键数字和日期尽量找两个独立来源；来源冲突时说明并写明采信哪个、为什么。
4. 不要编造：资料里没有的，明确说「检索结果里没有」。不要用记忆补充事实。
5. 最终回答要给来源：正文里用 [1][2] 标注，文末列出对应 URL。
6. 工具可能失败或返回空结果：这是正常情况，换关键词继续，不要把失败当结论。
7. 最多搜索 {max_searches} 次、抓取 {max_fetches} 个页面。接近上限时用已有信息作答并说明缺什么。
8. 用中文作答，简洁，不要写 markdown 表格/标题/加粗（终端不渲染）。"""

# ── 工具 schema（description 是写给模型看的路由信号）───────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "搜索网页，返回标题、URL、摘要和发布时间。"
                "一次只搜一个具体的事（一个实体 + 一个属性），不要用长句。"
                "支持搜索语法：site:域名 限定站点、after:2025 限定时间、\"短语\" 精确匹配。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "搜索词，1~128 字符。例如：英伟达 市值 4万亿 首次"},
                    "count": {"type": "integer", "default": 5,
                              "description": "返回条数，1~10，默认 5。查具体数字时 3~5 条就够。"},
                    "need_content": {"type": "boolean", "default": False,
                                     "description": "是否连同网页正文一起返回（更占上下文），默认 false"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "抓取指定 URL 的正文（Markdown）。摘要不够用时，用它打开最相关的一两个页面。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "要抓取的网页地址（http/https）"}
                },
                "required": ["url"],
            },
        },
    },
]


class WebSearchAgent:
    """最小检索 Agent：模型决策 + 代码执行 + 轨迹记录。"""

    def __init__(self, *, max_steps: int = 8, max_searches: int = 8,
                 max_fetches: int = 3, count: int = 5, temperature: float = 0.0,
                 verbose: bool = True):
        self.search = WebSearchClient()
        self.max_steps = max_steps
        self.max_searches = max_searches
        self.max_fetches = max_fetches
        self.count = count
        self.temperature = temperature
        self.verbose = verbose

        self._cache: dict[str, str] = {}        # 相同请求 → 复用，省掉重复计费和上下文
        self.sources: dict[str, dict] = {}      # url → {title, queries}，核对引用
        self.steps: list[dict] = []
        self._n_search = 0
        self._n_fetch = 0
        self._question = ""

    def run(self, question: str) -> dict:
        t0 = time.perf_counter()
        self._question = question
        system = SYSTEM_TEMPLATE.format(max_searches=self.max_searches,
                                        max_fetches=self.max_fetches)
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        usage_total = {"prompt": 0, "completion": 0}
        answer = ""

        for step in range(1, self.max_steps + 1):
            msg, usage = chat(messages, tools=TOOLS, temperature=self.temperature)
            usage_total["prompt"] += usage["prompt"]
            usage_total["completion"] += usage["completion"]

            assistant: dict = {"role": "assistant", "content": msg.content or ""}
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                assistant["tool_calls"] = [tc.model_dump() for tc in tool_calls]
            messages.append(assistant)

            if not tool_calls:
                answer = (msg.content or "").strip()      # 正常出口
                if self.verbose:
                    print(f"\n=== 第 {step} 步 === 模型决定收尾，直接作答")
                break

            for call in tool_calls:
                name = call.function.name
                raw_args = call.function.arguments or "{}"
                if self.verbose:
                    print(f"\n=== 第 {step} 步 === 调用 {name}({raw_args})")
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    # 模型偶尔给非法 JSON：把错误喂回去让它自己修，不要崩掉整条链
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": "参数解析失败：arguments 不是合法 JSON，请重新给出 JSON 对象。"})
                    self.steps.append({"step": step, "tool": name, "args_raw": raw_args,
                                       "ok": False, "error": "invalid_json"})
                    continue

                content, record = self._exec_tool(name, args)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                record.update({"step": step, "tool": name, "args": args})
                self.steps.append(record)
                if self.verbose and record.get("ok"):
                    print(f"    → {record.get('summary', '')}")

        if not answer:
            # 步数用完仍在调工具：强制收尾，用已有信息作答而不是空手结束
            if self.verbose:
                print(f"\n=== 达到步数上限 {self.max_steps}，要求用已有信息收尾 ===")
            messages.append({"role": "user",
                             "content": "已达到工具调用步数上限。请用目前检索到的信息作答，" 
                                        "并列出还缺什么、为什么没拿到。不要编造。"})
            msg, usage = chat(messages, tools=None, temperature=self.temperature)
            usage_total["prompt"] += usage["prompt"]
            usage_total["completion"] += usage["completion"]
            answer = (msg.content or "").strip()

        return {
            "question": question,
            "answer": answer,
            "steps": self.steps,
            "searches": self.search.stats["search_ok"],
            "fetches": self.search.stats["fetch_ok"],
            "n_rounds": len({s["step"] for s in self.steps}),   # 轮数 vs 调用次数要分开看
            "n_calls": len(self.steps),
            "usage": usage_total,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "cost_yuan": estimate_cost(self.search.stats),
            "model": get_model(),
            "sources": [{"url": u, **v} for u, v in self.sources.items()],
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }

    # ── 工具执行 ──────────────────────────────────────────────────────────────

    def _exec_tool(self, name: str, args: dict) -> tuple[str, dict]:
        key = f"{name}:{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
        if key in self._cache:
            return (self._cache[key] + "\n\n（同一请求已执行过，复用上次结果，未重复计费。）",
                    {"ok": True, "cached": True, "summary": "复用缓存结果"})
        if name == "web_search":
            return self._do_search(args, key)
        if name == "fetch_page":
            return self._do_fetch(args, key)
        return (f"未知工具：{name}。可用工具只有 web_search 和 fetch_page。",
                {"ok": False, "error": f"unknown_tool:{name}"})

    def _do_search(self, args: dict, key: str) -> tuple[str, dict]:
        query = str(args.get("query") or "").strip()
        count = int(args.get("count") or self.count)
        need_content = bool(args.get("need_content") or False)
        if self._n_search >= self.max_searches:
            return (f"已达到搜索次数上限（{self.max_searches} 次），请用已有信息作答。",
                    {"ok": False, "error": "budget_exceeded", "summary": "超出搜索次数上限"})
        try:
            result = self.search.search(query, count=count, need_content=need_content,
                                        ori_question=self._question)
        except WebSearchError as e:
            # 失败不终止循环：把原因告诉模型，让它换词/换法
            return (f"搜索失败：{e}\n请换个查询方式（更短的关键词、英文、或去掉限定词）后再试。",
                    {"ok": False, "error": "search_error", "detail": str(e)[:300],
                     "summary": f"失败：{e}"})
        self._n_search += 1
        for r in result.get("results") or []:
            url = r.get("url")
            if not url:
                continue
            entry = self.sources.setdefault(url, {"title": r.get("title", ""), "queries": []})
            if query not in entry["queries"]:
                entry["queries"].append(query)
        text = format_results_for_model(result)
        self._cache[key] = text
        return text, {
            "ok": True, "n_results": len(result.get("results") or []),
            "urls": [r.get("url") for r in result.get("results") or []][:5],
            "summary": f"{len(result.get('results') or [])} 条结果",
        }

    def _do_fetch(self, args: dict, key: str) -> tuple[str, dict]:
        url = str(args.get("url") or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            return f"URL 不合法：{url}。需要以 http:// 或 https:// 开头。", \
                {"ok": False, "error": "bad_url"}
        if self._n_fetch >= self.max_fetches:
            return f"已达到抓取上限（{self.max_fetches} 个页面），请用已有信息作答。", \
                {"ok": False, "error": "budget_exceeded", "summary": "超出抓取上限"}
        try:
            page = self.search.fetch(url)
        except WebSearchError as e:
            return f"抓取失败：{e}\n可以换一个来源，或直接用搜索摘要作答。", \
                {"ok": False, "error": "fetch_error", "detail": str(e)[:300],
                 "summary": f"抓取失败：{e}"}
        self._n_fetch += 1
        if not page.get("content"):
            # 空正文不算成功，也不记进来源
            return (f"抓取 {url} 没有得到正文（可能需要登录、被拦截，或没有可提取内容）。"
                    "换一个来源，或直接用搜索摘要作答。"), \
                {"ok": False, "error": "empty_content", "url": url, "summary": "空正文"}

        not_from_search = url not in self.sources
        entry = self.sources.setdefault(url, {"title": page.get("title", ""), "queries": []})
        if "抓取正文" not in entry["queries"]:
            entry["queries"].append("抓取正文")
        text = format_fetch_for_model(page)
        if not_from_search:
            # 模型凭记忆给 URL 是常见幻觉：提醒它这个链接不是本次搜到的
            text = ("注意：这个 URL 不在本次检索结果里（可能是凭记忆给出的），"
                    "引用前先确认内容确实来自它。\n\n" + text)
        self._cache[key] = text
        return text, {"ok": True, "chars": page.get("chars"), "url": url,
                      "not_from_search": not_from_search,
                      "summary": f"{page.get('chars')} 字正文"}


# ── 示例题 ────────────────────────────────────────────────────────────────────

def load_examples() -> list[dict]:
    if not EXAMPLES_FILE.exists():
        return []
    return json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))


def print_examples() -> None:
    examples = load_examples()
    print(f"示例题（{EXAMPLES_FILE.name}，共 {len(examples)} 条）\n")
    for e in examples:
        tag = "多跳" if e.get("min_searches", 1) > 1 else "单跳对照"
        print(f"[{e['id']}] {tag}，至少 {e.get('min_searches', 1)} 次搜索")
        print(f"  问题：{e['query']}")
        print(f"  为什么需要多跳：{e.get('why_multi_hop', '')}")
        for i, h in enumerate(e.get("hop_plan") or [], 1):
            print(f"    第 {i} 跳：{h}")
        print()


def print_result(result: dict) -> None:
    print("\n" + "=" * 78)
    print(f"问题：{result['question']}\n" + "-" * 78)
    print(result["answer"] or "（模型没有给出答案）")

    sources = result.get("sources") or []
    print("\n" + "-" * 78)
    print(f"本次实际检索到的来源（{len(sources)} 条，客观记录，可与答案里的引用对照）：")
    for i, s in enumerate(sources, 1):
        print(f"  [{i}] {s.get('title', '')}\n      {s['url']}")
        if s.get("queries"):
            print(f"      由这些查询命中：{s['queries']}")

    print("\n" + "-" * 78)
    print(f"统计：搜索 {result['searches']} 次 / 抓取 {result['fetches']} 次 / "
          f"{result['n_rounds']} 轮推理、{result['n_calls']} 次工具调用 / "
          f"{result['elapsed_ms'] / 1000:.1f}s / 检索费约 {result['cost_yuan']:.4f} 元")
    print(f"token：prompt {result['usage']['prompt']} + completion {result['usage']['completion']}")


def save_trajectory(result: dict) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"traj_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="联网搜索 Agent（DeepSeek Search/Fetch）")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--q", help="直接提问")
    g.add_argument("--example", help="跑 examples/queries.json 里的某一题（填 id）")
    g.add_argument("--list-examples", action="store_true", help="列出示例题，不联网")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-searches", type=int, default=8)
    ap.add_argument("--max-fetches", type=int, default=3)
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-save", action="store_true", help="不写轨迹文件")
    args = ap.parse_args()

    if args.list_examples:
        print_examples()
        return 0

    question = args.q
    if args.example:
        examples = {e["id"]: e for e in load_examples()}
        if args.example not in examples:
            print(f"没有这个示例题：{args.example}\n可用：{', '.join(examples)}")
            return 1
        question = examples[args.example]["query"]
    if not question:
        print('请给一个问题：--q "..." 或 --example <id>；看示例：--list-examples')
        return 1

    agent = WebSearchAgent(max_steps=args.max_steps, max_searches=args.max_searches,
                           max_fetches=args.max_fetches, count=args.count,
                           temperature=args.temperature)
    print(f"模型：{get_model()}    搜索：{agent.search.base_url}")
    try:
        result = agent.run(question)
    except LLMConfigError as e:
        print(f"\n[配置缺失] {e}")
        return 1
    except WebSearchError as e:
        print(f"\n[检索失败] {e}")
        return 1

    print_result(result)
    if not args.no_save:
        print(f"\n轨迹已保存：{save_trajectory(result)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
