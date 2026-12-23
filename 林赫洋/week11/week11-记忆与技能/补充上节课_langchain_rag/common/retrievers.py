"""
检索层：向量 / BM25 / 混合（RRF），外加元数据过滤与查询改写。

## 这一层在框架里长什么样

| 手写版（课上那个项目）                        | LangChain 版（本包）                     |
|----------------------------------------------|------------------------------------------|
| `faiss.IndexFlatIP` + `faiss.read_index`      | `FAISS` 向量库（内部就是 faiss）          |
| `rank_bm25.BM25Okapi` + jieba 分词             | `BM25Retriever`（内部就是 rank_bm25）     |
| 自己写 20 行 `rrf_fuse`                        | `EnsembleRetriever`（加权 RRF，含 c=60）   |
| `faiss.IDSelectorBatch` 做前置过滤             | `as_retriever(search_kwargs={"filter": …})` |
| 手写 `rewrite_query` 删公司名与年份            | 没有现成件，还是得自己写 —— 见下面          |
| 结果自己截 `hits[:top_k]`                      | 向量/BM25 有 k；**混合检索要自己截**        |

一句话总结这一层：**框架把三件成熟的机械活儿封装好了（向量库、BM25、RRF），
但「过滤能不能用、结果截不截」这些边界条件仍然是你的责任。**

## 两条必须记住的边界

1. **BM25Retriever 没有元数据过滤**。向量库有 `filter=`，BM25 没有。
   它是在「传进去的那批文档」上现场建索引的，所以过滤的办法是：
   先把候选文档筛成子集，再在子集上建 BM25。这也顺带解释了为什么 BM25 换个条件
   就要重建索引——它本来就只是「当前这批文档上的统计」。

2. **EnsembleRetriever 不管 top_k**。它把两路结果的并集全部返回（按加权 RRF 排好序），
   要几条得自己切。这是最容易踩的一个：不切的话，你会把几十条文档全塞进上下文。

依赖：langchain-community、faiss-cpu、rank-bm25、jieba
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

logger = logging.getLogger(__name__)

# RRF 的平滑常数。60 是原论文给的常用值：
# 名次差 1 带来的分数差是 1/61 - 1/62 ≈ 0.00027，两路排名都靠前的块会稳定胜出，
# 又不会因为一路排第 1、另一路没出现就一边倒。
RRF_K = 60


# ═══════════════════════════════════════════════════════════════════════════════
# 中文分词：BM25 的命门
# ═══════════════════════════════════════════════════════════════════════════════

def jieba_preprocess(text: str) -> list[str]:
    """
    BM25 的分词函数。

    为什么必须自己传：`BM25Retriever` 默认按空格切词（英文习惯）。
    中文没有空格，整个问题会变成「一个巨大的词」，在索引里永远匹配不上——
    检索结果不是错，是**空**。而它不会报错，你会以为是「资料里没有」。

    这里用 jieba 精确模式，和课上项目建 BM25 时分词方式保持一致：
    两边分词不一致，同一句话算出来的 BM25 分数就不可比。
    """
    import jieba

    # jieba 首次加载词典会往日志里打一行 "Prefix dict has been built"，
    # 对命令行演示是纯噪音，压到 WARNING。
    jieba.setLogLevel(logging.WARNING)
    return [t.strip() for t in jieba.lcut(text) if t.strip()]


# ═══════════════════════════════════════════════════════════════════════════════
# 向量库：加载已建好的 FAISS
# ═══════════════════════════════════════════════════════════════════════════════

def load_index_documents(vectorstore: FAISS) -> list[Document]:
    """
    取出索引里的全部文档（语料全集）。

    为什么不重新读一遍 data/chunks_target500.json：
      建索引时可能有 --limit、可能换过数据源（PDF 路线）。如果 BM25 读 JSON、
      向量库读索引，两边就会是**两份不同的语料**：向量那路永远召回到的块，
      BM25 那路可能根本没有；RRF 融合时看起来一切正常，实际是错的。
      所以查询阶段的文档集合只认索引里的文档仓库（docstore）这一份。

    docstore 是 `InMemoryDocstore`，`_dict` 是 chunk_id → Document 的字典。
    这里取 values 就够——BM25 不关心顺序（它自己统计词频）。
    """
    store = getattr(vectorstore, "docstore", None)
    raw = getattr(store, "_dict", None)
    if not raw:
        raise RuntimeError(
            "索引里没有文档仓库（docstore 为空）。请重新建索引：python build_index.py"
        )
    docs = [d for d in raw.values() if isinstance(d, Document)]
    if len(docs) != len(raw):
        # 文档被存成字符串的情况（某些老版本/自定义写法）在这里拦一下，
        # 否则后面 metadata 全空，会看到「过滤后没有候选」这种莫名其妙的现象。
        raise RuntimeError(
            f"索引里有 {len(raw) - len(docs)} 条不是 Document 对象，索引格式不对，请重建。"
        )
    return docs


def load_vectorstore(index_dir: str | Any, embeddings) -> FAISS:
    """
    从磁盘加载 FAISS 向量库。

    两个参数都是有讲究的：

    `embeddings` 必须是**建索引时用的同一个模型**。
      FAISS 只存向量，查询时要用同一个模型把问题也编码成同维度的向量。
      换模型不换索引 → 维度不符（1024 vs 512）会直接报错，这算运气好的；
      同维度换模型则**不报错**，只是分数全乱——那才是真的坑。

    `allow_dangerous_deserialization=True` 是必须显式打开的。
      向量库的文档仓库存成 pickle（`index.pkl`），反序列化等于执行任意代码。
      LangChain 从 0.1 起默认禁止，需要你明确表示「这个索引是我自己建的、可信」。
      所以：**只加载自己建的索引**，别人给的一个 `.pkl` 不要随手 load。
    """
    from pathlib import Path

    index_dir = Path(index_dir)
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(
            f"索引不存在：{index_dir}\n先跑一次建索引：\n  python build_index.py"
        )
    return FAISS.load_local(
        str(index_dir), embeddings, allow_dangerous_deserialization=True
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 元数据过滤
# ═══════════════════════════════════════════════════════════════════════════════

def filter_documents(docs: list[Document], company: str | None, year: str | None) -> list[Document]:
    """
    按公司名 / 年份筛出候选文档。

    为什么非要过滤：同一句「营业收入是多少」在 5 家公司 3 个年份的年报里都会出现。
    不过滤的话，问「萤石网络 2024 年营收」很可能把海康威视 2023 年的表格捞上来——
    数字对不上，格式却一模一样，人眼一眼看不出来。

    这里筛的是「元数据在 Python 里能直接比较」的字段，所以可以整份筛；
    向量库那边对应的是 `filter=` 参数，两者条件必须一致，否则两路召回的口径就不一样了。
    """
    out = []
    for d in docs:
        m = d.metadata
        if company and m.get("company") != company:
            continue
        # 年份统一按字符串比：metadata 里存的是 str，命令行传进来的也可能是 int
        if year and str(m.get("year")) != str(year):
            continue
        out.append(d)
    return out


def build_filter_dict(company: str | None, year: str | None) -> dict | None:
    """
    转成 FAISS 的 `filter=` 参数（等值匹配的字典）。

    没有条件时必须返回 None，不能返回空字典 `{}`：
    空字典在 FAISS 里表示「按空条件过滤」，结果是一条都不返回（实测踩过），
    而 `None` 才表示「不过滤」。
    """
    f: dict[str, str] = {}
    if company:
        f["company"] = company
    if year:
        f["year"] = str(year)
    return f or None


# ═══════════════════════════════════════════════════════════════════════════════
# 查询改写
# ═══════════════════════════════════════════════════════════════════════════════

def rewrite_query_detail(question: str, company: str | None, year: str | None) -> dict:
    """
    查询改写：把「已经用于元数据过滤」的公司名与年份从问题里删掉。

    为什么必须删：这两个信息已经通过 filter 施加在检索上了，再留在查询文本里
    只会稀释语义信号。实测（萤石网络 2024 年营业收入）：

      原句「萤石网络2024年的营业收入是多少」→ 向量检索 top-10 全是封面页和公司简介，
      目标页根本没进候选；去掉公司名和年份后，目标页直接排到第 1。

    原因很直白：封面页通篇都是「XX公司」「2024 年年度报告」，与查询的字面/语义都最接近。
    这一点和「换个 embedding 模型」无关，是检索目标被查询本身带偏了。

    两个容易忽略的细节（都是实测踩出来的）：

    1. **删完要清理悬空虚词。**
       「萤石网络2024年的营业收入是多少」删掉公司名与年份后剩「的营业收入是多少」——
       原文一个字没少，但句首那个「的」失去了主人，看着像 bug，
       而且会让查询向量轻微偏向「的」这类高频噪声词。所以删完再把悬空的「的」收掉。

    2. **年份只删「N 年 / N 年度」这种带年的写法，不裸删数字。**
       早先的实现是 `q.replace(year, " ")`，会把问句里任何位置的 2024 都删掉：
       「2024 年的营收比 2025 年高多少」这种对比题会被删成一个空壳。
       只匹配「年份 + 年」，既够用，也不会误伤正文里的数字。

    返回 dict：rewritten / removed（删了哪些串）/ changed / fallback。
    `removed` 是给调试页展示用的——不然学生看到「的营业收入是多少」会以为句子被截断了。
    """
    q = question or ""
    removed: list[str] = []

    if company:
        # 常见简称变体一并去掉，避免漏网（「太极股份」→「太极」）
        variants = [company]
        for short in ("公司", "股份"):
            if company.endswith(short) and len(company) > len(short):
                variants.append(company[: -len(short)])
        # 长的先删，否则「太极」会先把「太极股份」吃掉一半，留下「股份」
        for v in sorted(set(variants), key=len, reverse=True):
            if v and v in q:
                q = q.replace(v, " ")
                removed.append(v)

    if year:
        # 只认「2024 年 / 2024年度 / 2024年」，不裸删数字（理由见 docstring 第 2 条）
        pat = re.compile(rf"(?<!\d){re.escape(str(year))}\s*年(?:度)?")
        m = pat.search(q)
        if m:
            removed.append(m.group(0).strip())
            q = pat.sub(" ", q)

    # 收尾：删掉悬空虚词。只处理「前面是空白（说明刚删过东西）+ 的」与首尾，
    # 不会碰「公司的研发投入」这种正常用法（那里的「的」前面是汉字）。
    q = re.sub(r"\s+的(?=\S)", " ", q)
    q = " ".join(q.split()).strip("的地得，,。.、 ")

    if not q:
        # 整句只剩公司名和年份（如「萤石网络2024年」），删完就没内容了。
        # 这时候退回原句：发一个空查询去检索，结果必然是垃圾。
        return {"rewritten": question, "removed": removed, "changed": False, "fallback": True}

    return {
        "rewritten": q,
        "removed": removed,
        "changed": q != question,
        "fallback": False,
    }


def rewrite_query(question: str, company: str | None, year: str | None) -> str:
    """只要改写后的字符串时用它。逻辑与 rewrite_query_detail 同一处，不重复实现。"""
    return rewrite_query_detail(question, company, year)["rewritten"]


# ═══════════════════════════════════════════════════════════════════════════════
# 把「top_k」补回来：EnsembleRetriever 不截断
# ═══════════════════════════════════════════════════════════════════════════════

class TopKRetriever(BaseRetriever):
    """
    把任意 retriever 的结果截到前 k 条。

    LangChain 里「检索器」的约定是实现 `_get_relevant_documents(query)` 返回
    `list[Document]`。继承 `BaseRetriever` 只要写这一个方法，它就会自动获得
    `invoke` / `batch` / 异步版 / 回调追踪 —— 这也是「实现一个 retriever 只要继承一个类」
    这句话的具体含义。

    存在的理由很实际：`EnsembleRetriever` 返回两路并集的全部结果（几十条），
    它自己不认 top_k。不包一层的话，上下文会超长、还会把无关块排在答案前面。
    """

    # BaseRetriever 是 pydantic 模型，字段要声明成类属性
    base_retriever: Any
    k: int = 5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        return list(self.base_retriever.invoke(query))[: self.k]


# BM25 是按「当前这批文档」现场建索引的，同一进程里同一种过滤条件复用一次即可。
# 全量 10997 块分词约 1 分钟，复用能把「同一题跑三种模式」的等待砍掉两次。
_BM25_CACHE: dict[tuple, BM25Retriever] = {}


def build_bm25_retriever(
    docs: list[Document], *, k: int = 20, company: str | None = None, year: str | None = None
) -> BM25Retriever:
    """在（已过滤的）文档子集上建 BM25。子集变了就要重建，所以过滤条件进缓存键。"""
    # 缓存键带上首条文档的 chunk_id：同为 500 条，来自不同语料/不同分块的子集不能混用。
    first_id = docs[0].metadata.get("chunk_id", "") if docs else ""
    key = (len(docs), first_id, company or "", str(year or ""), k)
    if key in _BM25_CACHE:
        return _BM25_CACHE[key]

    if len(docs) > 5000:
        logger.warning(
            "BM25 要在 %d 块上分词，首次约需 1 分钟（之后同一条件会复用）。"
            "想快一点就加 --company / --year 把范围缩小。",
            len(docs),
        )
    retriever = BM25Retriever.from_documents(
        docs, k=k, preprocess_func=jieba_preprocess
    )
    _BM25_CACHE[key] = retriever
    return retriever


# ═══════════════════════════════════════════════════════════════════════════════
# 组装检索器：vector / bm25 / hybrid
# ═══════════════════════════════════════════════════════════════════════════════

def build_retriever(
    mode: str,
    vectorstore: FAISS,
    docs: list[Document],
    *,
    top_k: int = 5,
    recall_k: int = 20,
    company: str | None = None,
    year: str | None = None,
    weights: tuple[float, float] = (0.5, 0.5),
    c: int = RRF_K,
) -> tuple[BaseRetriever | None, dict]:
    """
    按模式组装检索器，返回 (retriever, 调试信息)。

    mode:
      vector  只要向量检索（语义）
      bm25    只要关键词检索（数字、专有名词更准）
      hybrid  两路召回 + 加权 RRF 融合（默认）

    recall_k 是「召回候选数」，top_k 是「最终给模型几条」。
    两者分开是因为召回求全、精排求准：混检需要两路各捞一批才谈得上融合，
    但最终塞进上下文的不能太多（上下文越长，模型越容易被无关内容带偏）。

    公司/年份组合在语料里不存在时返回 (None, 信息)：
    这不是异常，是正常业务结果（「这份语料里没有这家公司」），
    上层应该原样告诉用户，而不是抛栈。
    """
    filter_dict = build_filter_dict(company, year)
    allowed = filter_documents(docs, company, year) if filter_dict else docs

    info: dict[str, Any] = {
        "mode": mode,
        "filter": filter_dict or {},
        "allowed": len(allowed),
        "total": len(docs),
    }
    if filter_dict and not allowed:
        info["reason"] = f"过滤后没有可检索的块（company={company} year={year}）"
        return None, info

    # ── 向量检索：过滤在 FAISS 内部做（多捞 fetch_k 条，再按元数据筛）─────────
    vector_kwargs: dict[str, Any] = {"k": recall_k}
    if filter_dict:
        vector_kwargs["filter"] = filter_dict
        # fetch_k 是「先捞多少条候选再去筛元数据」。
        # 默认 20 太小：某公司某年只占全语料的一小部分，前 20 条可能一条都不属于它，
        # 筛完就空了。放大到 200 后基本都能凑够 k 条（代价是每次多算一点距离）。
        vector_kwargs["fetch_k"] = 200
    vector_retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs=vector_kwargs
    )

    if mode == "vector":
        return TopKRetriever(base_retriever=vector_retriever, k=top_k), info

    # ── BM25：只能在子集上建（它没有 filter 参数）────────────────────────────
    bm25_retriever = build_bm25_retriever(
        allowed, k=recall_k, company=company, year=year
    )
    if mode == "bm25":
        return TopKRetriever(base_retriever=bm25_retriever, k=top_k), info

    # ── 混合：加权 RRF ───────────────────────────────────────────────────────
    # 权重相等（各 0.5）是默认值。调整权重就是「更信字面还是更信语义」，
    # 这也是课上做消融的一个旋钮。
    #
    # id_key 很关键：RRF 要判断「两路返回的是不是同一个块」才能合并。
    # 不指定时 EnsembleRetriever 拿 page_content（整段正文）当身份，
    # 只要两路的文本有一点差别（比如空格归一化不同）就会被当成两个块，
    # 于是重复进上下文。用 chunk_id 这种稳定主键去重最可靠。
    ensemble = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=list(weights),
        c=c,
        id_key="chunk_id",
    )
    info["weights"] = list(weights)
    info["c"] = c
    # 注意这里必须再包一层 TopK：EnsembleRetriever 返回的是两路并集（最多 2×recall_k 条）
    return TopKRetriever(base_retriever=ensemble, k=top_k), info


# ═══════════════════════════════════════════════════════════════════════════════
# 手写 RRF：和 EnsembleRetriever 对照用
# ═══════════════════════════════════════════════════════════════════════════════

def rrf_fuse_manual(rank_lists: list[list[str]], k: int = RRF_K, weights: list[float] | None = None,
                    ) -> list[tuple[str, float, list[int | None]]]:
    """
    Reciprocal Rank Fusion 的原味实现：score = Σ w / (k + rank)。

    输入是「若干路排名」（每路是 chunk_id 的列表），输出是合并后的 (id, 总分, 各路名次)。

    读 `EnsembleRetriever` 的源码会发现它就是这段逻辑加了一点工程包装——
    所以「混合检索」这件事本身并不神秘：**只用了名次，没有用分数**。

    为什么只用名次：余弦相似度在 0~1，BM25 分数几到几十，量纲完全不同。
    直接加权相加要先把两路分数归一化，而归一化方式又会影响谁占主导，
    调参成本高且不稳定。RRF 用名次天然对齐，是「不用调参也能用」的折中。

    返回里带上「各路名次」，是为了在调试输出里说清楚
    「这个块是靠向量召回的，还是靠 BM25 召回的，还是两路都命中」。
    """
    weights = weights or [1.0] * len(rank_lists)
    scores: dict[str, float] = {}
    ranks: dict[str, list[int | None]] = {}

    for list_idx, (weight, ids) in enumerate(zip(weights, rank_lists)):
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
            ranks.setdefault(cid, [None] * len(rank_lists))[list_idx] = rank

    return sorted(
        ((cid, score, ranks[cid]) for cid, score in scores.items()),
        key=lambda x: -x[1],
    )
