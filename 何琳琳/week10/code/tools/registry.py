"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

为什么集中在一处：
  三种接入方式如果各写一份工具定义，就会出现「FC 里叫 search_report、
  CLI 里叫 retrieve、MCP 里叫 rag」这种漂移，学生对比时完全对不上。
  工具名、参数名、返回结构在这里定一次，之后三种包装只是「怎么把它们暴露出去」。

本周只保留两个工具（知识层的两个能力）：
  search_report → 向量/BM25 检索（单点事实：答案在某一页上）
  query_graph   → 图谱查询（多跳/聚合/时序/否证：要「走」图才能答）

少了工具不是退化，是把注意力收回到「两类问题两种索引」这条主线上。
上一版的行情/新闻/汇率等工具已下线，文件保留备查（见 tools/market.py、news.py）。

工具描述（description）不是写给老师看的，是写给模型看的：
模型完全靠它决定调哪个工具。所以每个描述都写清三件事——
什么时候用它、什么时候**别**用它（点名另一个工具）、返回什么形状。
"""

from . import rag, kg, web_search, fetch_page
from . import mock_store

# ---------------------------------------------------------------- 工具实现

# 实现与 schema 分开放：`TOOL_IMPLS` 管「怎么执行」，`TOOL_SPECS` 管「模型看到什么」。
# 两者用同一个 name 对应，改实现不影响模型看到的路由信息，反之亦然。
TOOL_IMPLS = {
    # "search_report": rag.search_report,
    "query_graph": kg.query_graph,
    "web_search": web_search.web_search,
    "fetch_page": fetch_page.fetch_page,
}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    # {
    #     "type": "function",
    #     "function": {
    #         "name": "search_report",
    #         "description": (
    #             "在本课的年报语料里按问题检索最相关的段落，返回带「公司 年份 页码」的片段。"
    #             "用于回答**单点事实**：某个数字是多少、某个指标、某句表述——答案通常落在某一页上。"
    #             "\n不要用于："
    #             "① 需要多跳、聚合、按年比对、或判断「有没有」的问题 → 用 query_graph；"
    #             "② 行情（股价、市盈率）与预测，年报里没有这些。"
    #             "\n如果检索不到，如实说查不到，不要用记忆补充。"
    #         ),
    #         "parameters": {
    #             "type": "object",
    #             "properties": {
    #                 "query": {
    #                     "type": "string",
    #                     "description": "检索问句。建议只写「问什么」，不要在句子里带公司名与年份——"
    #                                    "那两个用下面两个参数传，工具会自动做过滤与查询改写。",
    #                 },
    #                 "company": {
    #                     "type": "string",
    #                     "description": "限定公司简称，如 萤石网络 / 海康威视 / 太极股份。可省略。",
    #                 },
    #                 "year": {
    #                     "type": "string",
    #                     "description": "限定年份，如 2023 / 2024 / 2025。可省略。",
    #                 },
    #                 "top_k": {
    #                     "type": "integer",
    #                     "description": "返回条数，默认 5，最多 10。条数越多上下文越长，够用即可。",
    #                 },
    #                 "mode": {
    #                     "type": "string",
    #                     "enum": ["hybrid", "vector", "bm25"],
    #                     "description": "检索方式。默认 hybrid；讲消融时可以显式指定单路做对照。",
    #                 },
    #             },
    #             "required": ["query"],
    #         },
    #     },
    # },
    {
        "type": "function",
        "function": {
            "name": "query_graph",
            "description": (
                "在控股关系与关联交易图上查询。用于回答**检索答不了**的四类问题："
                "多跳穿透（间接控股股东是谁、最终实控人是谁）、"
                "聚合全集（一共几家、都有谁）、"
                "时序变化（三年名单有没有增减）、"
                "否证（两家之间到底有没有那条关系）。"
                "\n不要用于：找单个数字或某段原文 → 用 search_report。"
                "\n返回每条边都带年份与页码，引用时要写出来。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["chain", "listed", "related", "exists"],
                        "description": (
                            "chain=往上追控股链；listed=某集团控制的上市公司名单；"
                            "related=公司与关联方的交易（可按年）；"
                            "exists=两家公司之间有没有直接关系（否证题用这个）。"
                        ),
                    },
                    "company": {
                        "type": "string",
                        "description": "主体公司简称。chain / related / exists 需要；exists 时是其中一方。",
                    },
                    "party": {
                        "type": "string",
                        "description": "关联方或另一家公司。related / exists 需要。",
                    },
                    "group": {
                        "type": "string",
                        "description": "listed 用：集团名称，默认中国电子科技集团有限公司。",
                    },
                    "years": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "related 用：限定年份，如 [\"2023\",\"2024\"]。省略则返回全部年份。",
                    },
                },
                "required": ["op"],
            },
        },
    },
{
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索公开网页，返回标题、URL 和一句摘要（最多 10 条）。"
                "用于需要**实时或外部信息**的问题：最近发生了什么、某产品/公司的最新动态、"
                "某个概念在网上的通用说法、需要给出可点击出处的结论。"
                "\n不要用于："
                "① 控股关系、关联方、一家集团下有哪些上市公司 → 用 query_graph（那是本地年报图谱，精确可证伪）；"
                "② 纯算术与单位换算；"
                "③ 你已经在上下文里有的知识——不必联网重复确认。"
                "\n返回的只是摘要，不一定相关：判断不了就直接说没搜到合适资料，不要编造网页内容。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "检索关键词，2–5 个词。只放实体名 + 一个限定词，"
                                       "例：「LangGraph 官方文档」「AutoGen GitHub」。"
                                       "不要写整句问句、不要带年份和「对比/排行/有哪些」这类词——"
                                       "这些词会让必应返回百科、门户等无关页。"},
                    "limit": {"type": "integer",
                              "description": "返回条数，默认 5，最多 10。够用即可，条数越多上下文越长。"},
                },
                "required": ["query"],
            },
        },
    },
{
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "打开一个网页，返回它的正文（纯文本，默认前 4000 字）。"
                "用于：搜索结果只给了标题和摘要、但回答需要原文里的具体数字/条款/原话时，"
                "先 web_search 拿到 URL，再对本工具抓一次正文。"
                "\n不要用于："
                "① 还没确定去哪页找 → 先 web_search；"
                "② 查控股关系、关联方、集团旗下有哪些上市公司 → 用 query_graph；"
                "③ 你必须传入完整 URL，本工具不会搜索、也不知道还有哪些页面。"
                "\n如果返回「读不到正文」，说明这页是 JS 渲染或反爬，此时只能引用摘要并如实说明。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string",
                            "description": "以 http:// 或 https:// 开头的完整网址，通常直接取自 web_search 返回的 URL。"},
                    "max_chars": {"type": "integer",
                                  "description": "最多返回多少字，默认 4000，范围 500–12000。原文很长且只需要开头时用默认值即可。"},
                },
                "required": ["url"],
            },
        },
    },
]


def get_specs() -> list[dict]:
    """给 Python 侧用的精简视图（CLI / MCP 包装与前端展示都用它）。"""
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
    """原样返回 OpenAI function-calling 的 schema。"""
    return TOOL_SPECS


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次接口报错就把整条 Agent 循环打断，学生看不到「失败后怎么恢复」。

    mock 模式（环境变量 TOOLS_MOCK=1）下先查离线样例：
    命中就直接回放，不联网。检索与图查询都是本地计算，一般不需要 mock；
    保留这个开关是为了让「离线演示」这条约定对全部工具一致。
    """
    # 找不到工具、参数不对、执行抛异常——全部转成结构化结果返回，不往外抛。
    # 原因：一次工具失败不该打断整条 Agent 循环。学生要看到的是
    # 「失败了 → 模型怎么反应 → 还能不能给出答案」，而不是一个栈回溯。
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    if mock_store.enabled():
        forced = mock_store.forced_result(name, args)
        if forced is not None:
            return forced
        hit = mock_store.lookup(name, args)
        if hit is not None:
            return hit

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
