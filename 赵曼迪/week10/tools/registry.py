r"""
工具注册表（纯联网版）。

本项目只有一个工具：`search_report` —— 调搜索接口拿网页结果，交给模型整理回答。

没有的东西（相对 `D:\AI\week10` 原版）：
  · 没有本地检索（不 import knowledge.*，不需要 FAISS / BM25 / embedding 模型）
  · 没有图谱工具（query_graph 已随 knowledge/ 一起删除）
  · 没有 mock 回放（不需要离线样例）
"""

from . import rag

# 实现与 schema 分开放：TOOL_IMPLS 管「怎么执行」，TOOL_SPECS 管「模型看到什么」。
TOOL_IMPLS = {
    "search_report": rag.search_report,
}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_report",
            "description": (
                "联网搜索公开信息，返回带「标题 / 站点 / 日期 / 链接」的网页片段。"
                "适用于：事实查询、最新动态、政策与公告、产品发布、公司新闻。"
                "\n不要用于：股价涨跌预测、买卖建议（直接说明无法提供）。"
                "\n引用纪律：引用时必须写明「站点 + 日期 + 链接」；"
                "搜不到就如实说查不到，不要用记忆补充；网页内容可能过期，关键结论请注明日期。"
                "\n**搜索技巧**：网页检索靠字面匹配，同一件事换个说法可能就搜不到——"
                "如果一个问题有多种问法（如「有什么看点」「议程有哪些」「有哪些争议」），"
                "把其它说法放进 extra_queries，一次调用内合并去重，比分多步搜更省更快。"
                "\n**题型处理（按问题类型选策略）**："
                "\n① 单点事实（谁 / 多少 / 何时）→ 直接搜，拿到就答，给引用。"
                "\n② 多跳（A 的上级是谁、那个上级又管谁）→ 拆成几跳，每跳只查一个实体；"
                "下一跳的输入必须是上一跳结果里出现过的公司名，不要凭记忆替换。"
                "\n③ 聚合（一共几家 / 都有谁 / 全部清单）→ 优先找「名单 / 一览 / 列表 / 全部」类页面；"
                "拿不到完整名单时，必须写「以下为公开信息中可查到的部分」，"
                "禁止说「一共就 N 家」「全部就是这些」。"
                "\n④ 时序（三年有没有增减 / 历年对比）→ 每年单独搜，逐年标注来源与截止日；"
                "不同年份口径不同时要说明，不得把不同口径的数字直接相减。"
                "\n⑤ 否证（有没有这条关系 / 是否存在）→ 检索不到只能答「未找到公开信息」，"
                "不得答「没有」；只有找到覆盖该主体的完整披露清单时，才能下否定结论。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索词。写关键词而不是整句客套话，"
                                       "例如「DeepSeek 新模型 发布 2026」「民营经济 促进法 2026」。",
                    },
                    "company": {
                        "type": "string",
                        "description": "限定公司名，会拼进检索词（网页没有元数据过滤）。可省略。",
                    },
                    "year": {
                        "type": "string",
                        "description": "限定年份，会拼进检索词。可省略。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 5，最多 10。条数越多上下文越长，够用即可。",
                    },
                    "extra_queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "同一意图的**其它说法**，最多 2 个，会与 query 一起检索、"
                                       "按 URL 合并去重。例：主词「G20峰会 看点」，"
                                       "补充 [\"G20 议程\", \"G20 峰会 争议\"]。"
                                       "用在「换个说法才搜得到」的场景，比分多步搜索更省。",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def get_specs() -> list[dict]:
    """给 Python 侧用的精简视图（前端/CLI 展示用）。"""
    out = []
    for s in TOOL_SPECS:
        fn = s["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": fn["parameters"]["properties"],
            "required": fn["parameters"].get("required", []),
        })
    return out


def get_python_schema() -> list[dict]:
    """原样返回 OpenAI function-calling 的 schema（FunctionCallProvider 用它）。"""
    return TOOL_SPECS


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次接口报错就把整条 Agent 循环打断，模型没机会「看到失败并纠正」。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
