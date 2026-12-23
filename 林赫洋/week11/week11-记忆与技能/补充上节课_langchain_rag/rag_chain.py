"""
RAG 问答链：检索 → 拼上下文 → 提示词 → 大模型 → 答案。

## 两种写法都在这一个文件里

| 写法 | 长相 | 什么时候用 |
|------|------|-----------|
| LCEL（默认） | `a \\| b \\| c`，把每一步当成可组合的函数 | 想完全控制中间过程、想拿到检索到的文档 |
| 经典链 `create_retrieval_chain` | 一个封装好的 RAG 链，传 `{"input": 问题}` | 教程里最常见，代码最短，但中间态不好取 |

两种写法跑出来的是同一条链路，只用一种也行。放在一起是为了看清
「框架多封装一层，换来了什么、又藏起了什么」。

> LangChain 1.x 把 `create_retrieval_chain` / `EnsembleRetriever` 这些「经典链」
> 挪到了 `langchain_classic` 包里，`langchain.chains` 这个路径已经不存在。
> 网上大量 0.1/0.2 时代的示例会在这里 import 失败 —— 见 README 的「1.x 的包拆分」。

## 用法

    python rag_chain.py                                    # 默认示例题
    python rag_chain.py --q "研发投入占比是多少" --company 萤石网络 --year 2024
    python rag_chain.py --style classic                    # 换成经典链写法
    python rag_chain.py --debug                            # 打印每一步中间态
    python rag_chain.py --dry-run                          # 只拼提示词，不调用模型

## 环境变量（OpenAI 兼容，换服务商只改环境变量）

    LLM_API_KEY        必填；也接受 DEEPSEEK_API_KEY
    LLM_BASE_URL       默认 https://api.deepseek.com
    LLM_MODEL          默认 deepseek-v4-flash
    LLM_EXTRA_HEADERS  可选，JSON。部分网关需要额外请求头；用环境变量传，不写进代码
    LLM_DISABLE_THINKING 设 1 关闭推理模型的思考模式（更省钱、正文不容易空）

没有 API Key 时不会崩：自动转到 dry-run，把「本来要发给模型的那段文本」打出来。
调试提示词、检查检索质量时，这个模式比真调模型有用得多。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# 先导入本地 embedding（会先加载 sentence-transformers/torch），
# 再导入 langchain_openai。这样 torch 系的本地库先完成初始化，
# 避免某些 Windows 环境下原生库加载顺序不同导致的崩溃。
from common.embeddings import LocalEmbeddings
from common.config import DEFAULT_MODEL_KEY, index_dir_for, llm_settings
from common.documents import format_docs
from common.prompts import DOCUMENT_PROMPT, build_chat_prompt, build_classic_prompt
from common.retrievers import (
    build_retriever,
    load_index_documents,
    load_vectorstore,
    rewrite_query_detail,
)

logger = logging.getLogger("rag_chain")


# ═══════════════════════════════════════════════════════════════════════════════
# 大模型：OpenAI 兼容，配置全走环境变量
# ═══════════════════════════════════════════════════════════════════════════════

def build_llm(settings: dict, temperature: float = 0.0):
    """
    构造 LangChain 的 ChatOpenAI。

    四个参数值得说明：

    `temperature=0`
        这一讲要复现「同一个问题、同一条链路」，温度高一点结果就飘，
        学生会以为是检索不稳定。作答类场景默认 0。

    `max_tokens=2048`
        推理型模型（先输出思考 token 再输出正文）如果上限给小了，
        思考会把额度吃光，正文变成空字符串——不是报错，是空。
        给足额度是成本最低的防线。

    `timeout` / `max_retries`
        网关抖一下不该让整条链挂掉。超时 + 重试一次是性价比最高的配置。

    `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`
        关掉思考模式。这是 vLLM / 部分网关认的写法；官方 DeepSeek 不认也无副作用
        （不认的网关会忽略未知字段）。用 LLM_DISABLE_THINKING=1 显式开启。

    `default_headers`
        额外请求头（如网关需要的路由头）。写在环境变量里而不是代码里：
        交付物里出现内网地址或密钥，是这个项目最容易出的事故。
    """
    from langchain_openai import ChatOpenAI

    kwargs = {
        "model": settings["model"],
        "api_key": settings["api_key"],
        "base_url": settings["base_url"],
        "temperature": temperature,
        "max_tokens": 2048,
        "timeout": 120,
        "max_retries": 1,
    }
    if settings.get("extra_headers"):
        kwargs["default_headers"] = settings["extra_headers"]
    if settings.get("disable_thinking"):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return ChatOpenAI(**kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
# 写法一：LCEL（推荐，中间态可见）
# ═══════════════════════════════════════════════════════════════════════════════

def build_prepare_chain(retriever, company: str | None, year: str | None):
    """
    只做「问题 → 提示词要用的两样东西」这三步，不调模型：

        str ──改写──▶ {"question": 原问题, "query": 改写后的问题}
            ──检索──▶ + {"docs": [Document, ...]}
            ──拼上下文──▶ + {"ctx": "资料：\\n\\n..."}

    为什么拆出来单独一个链：
      dry-run（只看提示词、不花钱）和真实调用要复用同一段准备逻辑，
      否则「dry-run 看到的提示词」和「真正发出去的」会渐渐不是一回事。

    每一步都返回 dict，用 `RunnablePassthrough.assign(...)` 往里加字段。
    这是 LCEL 里最实用的一个套路：**链的输入输出不必是同一个形状**，
    可以在中途不断「补字段」，最后再喂给提示词。
    """
    from langchain_core.runnables import RunnableLambda, RunnablePassthrough

    def _rewrite(question: str) -> dict:
        # 记住改写删了什么，后面打印中间态要用
        rw = rewrite_query_detail(question, company, year)
        return {"question": question, "query": rw["rewritten"], "removed": rw["removed"]}

    return (
        RunnableLambda(_rewrite)
        # 检索：retriever 收一个字符串，吐 list[Document]
        | RunnablePassthrough.assign(
            docs=RunnableLambda(lambda d: d["query"]) | retriever
        )
        # 拼上下文：把文档列表压成一段带页码标签的文本
        | RunnablePassthrough.assign(
            ctx=RunnableLambda(lambda d: format_docs(d["docs"]))
        )
    )


def build_lcel_chain(retriever, llm, company: str | None, year: str | None):
    """
    完整的 LCEL 链。最后一步 `RunnablePassthrough.assign(answer=...)`
    把模型的回答也塞进同一个 dict，于是调用一次能同时拿到
    「答案」和「它依据了哪些文档」——给引用、算溯源率都要靠这个。

    教科书上最短的形式是这样的（本脚本多绕了几步，为的是拿到 docs）：

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt | llm | StrOutputParser()
        )

    想看 token 用量的话，把结尾的 `StrOutputParser()` 去掉，
    换成 `| llm`：那样链的输出是 AIMessage，`msg.usage_metadata` 里就有
    prompt/completion token 数（比字符串多一层结构，代价是后续得多取一步 content）。
    """
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    prompt = build_chat_prompt()
    answer_step = prompt | llm | StrOutputParser()
    return build_prepare_chain(retriever, company, year) | RunnablePassthrough.assign(
        answer=answer_step
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 写法二：经典链 create_retrieval_chain
# ═══════════════════════════════════════════════════════════════════════════════

def build_classic_chain(retriever, llm):
    """
    LangChain 1.x 的经典 RAG 链（在 langchain_classic 包里）。

    分成两层，这是它的固定套路：

        combine_documents_chain  把检索到的文档按 DOCUMENT_PROMPT 逐条渲染，
                                 填进提示词的 {context}，再交给模型
        retrieval_chain          负责「先检索、再把结果给上面那个链」，
                                 输入约定为 {"input": 问题}

    它比 LCEL 短，代价是中间态是固定的：你只能拿到 context（文档列表）和 answer，
    想额外插一步（比如给上下文做排序、截断、加字段）就得绕开它自己写。
    """
    from langchain_classic.chains import create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain

    combine = create_stuff_documents_chain(
        llm,
        build_classic_prompt(),
        # 每篇文档怎么变成文字：默认只放正文，那样模型看不到页码、写不出引用
        document_prompt=DOCUMENT_PROMPT,
        document_separator="\n\n---\n\n",
    )
    return create_retrieval_chain(retriever, combine)


# ═══════════════════════════════════════════════════════════════════════════════
# 输出辅助
# ═══════════════════════════════════════════════════════════════════════════════

def print_citations(docs: list) -> None:
    """
    打印引用来源。

    「答案里写了页码」是模型的自述，「这里列的页码」是检索结果的客观记录，
    两者对照才能判断模型有没有编。投研场景里这一步不能省。
    """
    seen = set()
    rows = []
    for d in docs:
        m = d.metadata
        key = (m.get("company"), m.get("year"), m.get("page"))
        if key in seen:
            continue
        seen.add(key)
        section = (m.get("section") or "").strip()
        rows.append(
            f"  · {m.get('company', '')} {m.get('year', '')} 第{m.get('page', 0)}页"
            + (f"（{section}）" if section else "")
        )
    if rows:
        print("\n引用来源（检索结果的客观记录，可与答案里的页码对照）：")
        print("\n".join(rows))


def render_classic_context(docs: list) -> str:
    """
    按经典链的方式把文档渲染成文本（只为 --debug 展示，内容与真正发出去的一致）。

    经典链内部用 `document_prompt` 逐条渲染、再用分隔符连接。这里复刻一遍，
    是为了让「调试时看到的上下文」和「模型真正收到的」是同一份——
    两边各拼一份，是最容易产生「页面显示的和实际发的不一样」的做法。
    """
    parts = []
    for d in docs:
        m = d.metadata
        parts.append(
            DOCUMENT_PROMPT.format(
                company=m.get("company", ""),
                year=m.get("year", ""),
                page=m.get("page", 0),
                page_content=d.page_content,
            )
        )
    return "\n\n---\n\n".join(parts)


def print_debug(out: dict) -> None:
    """把中间态摊开：改写、候选、每篇文档的元数据、提示词长度。"""
    print("\n" + "-" * 78)
    print("中间态")
    print(f"  原问题：{out.get('question')}")
    print(f"  改写后：{out.get('query')!r}" + (f"  删掉 {out.get('removed')}" if out.get("removed") else ""))
    docs = out.get("docs") or []
    print(f"  检索到 {len(docs)} 篇：")
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        print(
            f"    {i}. chunk_id={m.get('chunk_id')}  {m.get('company')} {m.get('year')} "
            f"p{m.get('page')}  长度={len(d.page_content)}"
        )
    ctx = out.get("ctx") or ""
    print(f"  上下文长度：{len(ctx)} 字")
    print(f"  上下文开头：{ctx[:120].replace(chr(10), ' ')}...")


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RAG 问答（LangChain 版）")
    ap.add_argument("--q", default="2024年的营业收入是多少", help="用户问题")
    ap.add_argument("--company", default="萤石网络", help="公司过滤，留空不过滤")
    ap.add_argument("--year", default="2024", help="年份过滤，留空不过滤")
    ap.add_argument("--mode", default="hybrid", choices=("vector", "bm25", "hybrid"))
    ap.add_argument("--style", default="lcel", choices=("lcel", "classic"),
                    help="lcel=LCEL 链（默认）；classic=create_retrieval_chain")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--recall_k", type=int, default=20)
    ap.add_argument("--index", default="")
    ap.add_argument("--model-key", default=DEFAULT_MODEL_KEY, choices=("qwen3", "bge-small"))
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--device", default="")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--debug", action="store_true", help="打印每一步中间态")
    ap.add_argument("--dry-run", action="store_true", help="只拼提示词，不调用模型（不花钱）")
    return ap.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    company = args.company or None
    year = args.year or None
    index_dir = Path(args.index) if args.index else index_dir_for(args.model_key)

    # ── 1. 检索侧 ────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    embeddings = LocalEmbeddings(
        args.model_key, model_dir=args.model_dir or None, device=args.device or None
    )
    vectorstore = load_vectorstore(index_dir, embeddings)
    all_docs = load_index_documents(vectorstore)
    retriever, info = build_retriever(
        args.mode, vectorstore, all_docs,
        top_k=args.top_k, recall_k=args.recall_k, company=company, year=year,
    )
    if retriever is None:
        # 语料里没有这家公司/这一年：正常业务结果，原样告诉用户
        print(f"\n{info.get('reason')}\n换个公司名或年份再试（可用值见 data/manifest.json）。")
        return 0
    logger.info("检索器就绪（%s，候选 %d/%d，耗时 %.1fs）",
                args.mode, info["allowed"], info["total"], time.perf_counter() - t0)

    # 预热一次编码：第一次调用会顺带加载模型（几秒到十几秒）。
    # 不预热的话，下面打印的「用时」里混着模型加载时间，看起来像检索很慢。
    embeddings.embed_query("预热")

    # ── 2. 模型侧 ────────────────────────────────────────────────────────────
    settings = llm_settings()
    dry_run = args.dry_run or not settings["api_key"]
    if not settings["api_key"] and not args.dry_run:
        print(
            "\n[提示] 没有检测到 LLM_API_KEY / DEEPSEEK_API_KEY，自动转入 dry-run："
            "只拼提示词，不调用模型。\n"
            "       配好 Key 后再跑一次即可得到真正的答案。"
        )

    # ── 3. dry-run：把要发出去的提示词打出来 ─────────────────────────────────
    if dry_run:
        prepare = build_prepare_chain(retriever, company, year)
        out = prepare.invoke(args.q)
        messages = build_chat_prompt().format_messages(ctx=out["ctx"], question=out["question"])
        if args.debug:
            print_debug(out)
        print("\n" + "=" * 78)
        print("将要发送给模型的消息（dry-run，未调用模型）：")
        if args.style == "classic":
            print("（这里展示的是 LCEL 版的提示词；classic 版只是把文档交给 stuff 链按 DOCUMENT_PROMPT 渲染，内容等价）")
        for m in messages:
            print(f"\n[{m.type}]\n{m.content}")
        print("\n" + "=" * 78)
        print_citations(out["docs"])
        return 0

    # ── 4. 真实调用 ──────────────────────────────────────────────────────────
    llm = build_llm(settings, temperature=args.temperature)

    if args.style == "classic":
        # 经典链的输入是 {"input": ...}。查询改写在链外做：
        # create_retrieval_chain 直接拿 retriever 检索，不会帮你改写问题。
        rw = rewrite_query_detail(args.q, company, year)
        chain = build_classic_chain(retriever, llm)
        chain_input = {"input": rw["rewritten"]}
    else:
        chain = build_lcel_chain(retriever, llm, company, year)
        chain_input = args.q

    t0 = time.perf_counter()
    try:
        result = chain.invoke(chain_input)
    except Exception as e:  # noqa: BLE001 - 网络/鉴权/超时都在这里兜住
        _print_llm_error(e)
        return 1
    elapsed = time.perf_counter() - t0

    if args.style == "classic":
        answer = (result.get("answer") or "").strip()
        docs = result.get("context") or []
        out = {
            "question": args.q,
            "query": chain_input["input"],
            "docs": docs,
            "ctx": render_classic_context(docs) if docs else "",
        }
    else:
        answer = (result.get("answer") or "").strip()
        docs = result.get("docs") or []
        out = result

    if not answer:
        # 空正文多半是「思考 token 吃完额度」或上游抖动，不是「这题答不了」。
        # 给个明确提示，比输出一片空白强。
        print("\n[警告] 模型返回了空正文。常见原因：max_tokens 被思考 token 吃光、"
              "上游限流、网关返回异常。可试：设 LLM_DISABLE_THINKING=1 或换个模型。")
        return 1

    if args.debug:
        print_debug({**out, "answer": answer})

    print("\n" + "=" * 78)
    print(f"问题：{args.q}")
    print(f"模式：{args.mode}   写法：{args.style}   用时：{elapsed:.1f}s")
    print("-" * 78)
    print(answer)
    print_citations(docs)
    return 0


def _print_llm_error(e: Exception) -> None:
    """把常见的几类调用失败翻译成人话。堆栈对使用者没有信息量。"""
    name = type(e).__name__
    msg = str(e)
    print(f"\n[调用失败] {name}: {msg[:300]}")
    low = msg.lower()
    if "401" in msg or "authentication" in low or "api key" in low:
        print("  → Key 无效或没配：检查 LLM_API_KEY / DEEPSEEK_API_KEY。")
    elif "timeout" in low or "timed out" in low:
        print("  → 超时：网络不稳或模型太慢；重试一次，或换更快的模型。")
    elif "connect" in low or "ssl" in low or "network" in low:
        print("  → 连不上：检查 LLM_BASE_URL 与网络（公司内网常会拦截外网 API 域名）。")
    elif "429" in msg or "rate" in low:
        print("  → 被限流：稍等再试，或降低并发。")
    print("  提示：先用 --dry-run 确认提示词和检索没问题，再排查网络与鉴权。")


if __name__ == "__main__":
    sys.exit(main())
