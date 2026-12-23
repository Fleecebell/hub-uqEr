"""
检索演示：同一道题，分别用向量 / BM25 / 混合三路去查，看它们捞出来的东西有什么不同。

这个脚本不调用大模型，只做「检索」这一段。**RAG 里真正决定答案对错的往往就是这一段**：
检索没把对的块捞上来，后面的提示词写得再漂亮也只能是编。

## 怎么用

    # 默认示例题（萤石网络 2024 年营收），一次跑三路对比
    python retrieve_demo.py

    # 换成自己的问题与过滤条件
    python retrieve_demo.py --q "研发投入占营业收入的比例是多少" --company 萤石网络 --year 2024

    # 只看一路
    python retrieve_demo.py --q "营业收入" --company 海康威视 --year 2023 --mode bm25

    # 扫描件式的「数字题」，看 BM25 为什么强
    python retrieve_demo.py --q "经营活动产生的现金流量净额是多少" --company 四创电子 --year 2025 --mode all

## 输出里值得盯的几个地方

1. **改写后的问题**：公司名和年份被删掉了（它们已经用于过滤，留在查询里会稀释语义）。
2. **候选块数**：过滤前 10997，过滤后只剩几百——这就是元数据过滤的价值。
3. **三路的排序差异**：数字题 BM25 往往更靠前，描述类问题向量更靠前。
   这不是玄学，是两种检索的机制不同（字面命中 vs 语义相近）。
4. **`--manual-rrf`**：手写的 20 行 RRF 与 `EnsembleRetriever` 并排，看它们排出来是不是一样。
   一样就说明「框架里的 RRF 就是你理解的 RRF」，不用把它当黑盒。

## 一个反直觉但重要的点

混合检索**不是简单相加**。余弦相似度在 0~1，BM25 分数几到几十，
直接加权重需要先归一化，而归一化方式会改变谁占主导。
RRF 只用名次，所以「不用调参」——代价是它丢掉了「差多少」的信息。
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from common.config import DEFAULT_MODEL_KEY, index_dir_for
from common.documents import brief
from common.embeddings import LocalEmbeddings
from common.retrievers import (
    RRF_K,
    build_retriever,
    filter_documents,
    load_index_documents,
    load_vectorstore,
    rewrite_query_detail,
    rrf_fuse_manual,
)

logger = logging.getLogger("retrieve_demo")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="三路检索对比（不调用大模型）")
    ap.add_argument("--q", default="2024年的营业收入是多少", help="检索问题")
    ap.add_argument("--company", default="萤石网络", help="公司名过滤，留空表示不过滤")
    ap.add_argument("--year", default="2024", help="年份过滤，留空表示不过滤")
    ap.add_argument("--mode", default="all", choices=("all", "vector", "bm25", "hybrid"))
    ap.add_argument("--top_k", type=int, default=5, help="最终给模型几条")
    ap.add_argument("--recall_k", type=int, default=20, help="每路召回多少条候选")
    ap.add_argument("--index", default="", help="索引目录，默认 outputs/index_<模型名>")
    ap.add_argument("--model-key", default=DEFAULT_MODEL_KEY, choices=("qwen3", "bge-small"))
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--device", default="")
    ap.add_argument("--manual-rrf", action="store_true",
                    help="额外交付一份手写 RRF 的融合结果，与 EnsembleRetriever 对照")
    ap.add_argument("--no-rewrite", action="store_true", help="关闭查询改写（用来看改写到底起了什么作用）")
    return ap.parse_args()


def show_docs(title: str, docs: list, elapsed: float) -> None:
    """按统一格式打印一路检索结果。"""
    print(f"\n【{title}】{len(docs)} 条，耗时 {elapsed * 1000:.0f} ms")
    if not docs:
        print("  （没有命中）")
        return
    for rank, d in enumerate(docs, start=1):
        print(f"  {rank}. {brief(d)}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    company = args.company or None
    year = args.year or None
    model_key = args.model_key
    index_dir = Path(args.index) if args.index else index_dir_for(model_key)

    # 1) 先加载本地模型（后面编码问题要用），再加载向量库
    embeddings = LocalEmbeddings(
        model_key, model_dir=args.model_dir or None, device=args.device or None
    )
    vectorstore = load_vectorstore(index_dir, embeddings)

    # 2) 文档列表：BM25 与「过滤后还剩多少块」都要用。
    #    直接从索引的文档仓库取，保证和向量库是同一批文档（见 load_index_documents 的注释）。
    all_docs = load_index_documents(vectorstore)

    # 3) 查询改写
    t0 = time.perf_counter()
    if args.no_rewrite:
        rw = {"rewritten": args.q, "removed": [], "changed": False, "fallback": False}
    else:
        rw = rewrite_query_detail(args.q, company, year)
    rewrite_ms = (time.perf_counter() - t0) * 1000

    print("=" * 78)
    print(f"问题：{args.q}")
    print(f"过滤：company={company or '（不限）'}  year={year or '（不限）'}")
    print(f"改写：{rw['rewritten']!r}" + (f"（删掉了 {rw['removed']}）" if rw["removed"] else "（无需改写）"))
    print(f"      改写耗时 {rewrite_ms:.0f} ms")
    if rw.get("fallback"):
        print("      注意：删完公司名与年份后问题为空，已回退到原句（否则会发出空查询）")

    # 过滤能砍掉多少候选：10997 块里某公司某一年通常只剩几百块。
    # 这一步是纯 Python 比较元数据，几毫秒；向量库那边对应的是 filter 参数。
    candidate_docs = filter_documents(all_docs, company, year) if (company or year) else all_docs
    print(f"候选块：{len(candidate_docs)}/{len(all_docs)}")

    modes = ("vector", "bm25", "hybrid") if args.mode == "all" else (args.mode,)
    raw_lists: dict[str, list] = {}

    # 预热：第一次编码会顺带加载模型（几秒到十几秒），
    # 不预热的话「第一次检索 7 秒、第二次 0.3 秒」的耗时会让人误以为是检索慢。
    embeddings.embed_query(rw["rewritten"])

    for mode in modes:
        retriever, info = build_retriever(
            mode, vectorstore, all_docs,
            top_k=args.top_k, recall_k=args.recall_k,
            company=company, year=year,
        )
        if retriever is None:
            # 过滤后没有候选：这是正常业务结果，不是异常
            print(f"\n【{mode}】{info.get('reason')}")
            continue
        t0 = time.perf_counter()
        docs = retriever.invoke(rw["rewritten"])
        elapsed = time.perf_counter() - t0
        show_docs(mode, docs, elapsed)
        raw_lists[mode] = docs

    # 4) 手写 RRF 对照
    if args.manual_rrf:
        print("\n" + "-" * 78)
        print(f"手写 RRF 融合（c={RRF_K}，两路等权 0.5/0.5，与 EnsembleRetriever 对照）")

        # 关键：融合要用「召回候选」而不是「最终 top_k」的那几条。
        # EnsembleRetriever 是拿 recall_k（默认 20）条去融合的；
        # 如果这里只拿 top_k=5 条去算，两边结果当然对不上——
        # 这是很容易写错、而且错得很像「框架实现不一样」的地方。
        recall_lists = {}
        for m in ("vector", "bm25"):
            r, _ = build_retriever(
                m, vectorstore, all_docs,
                top_k=args.recall_k, recall_k=args.recall_k,
                company=company, year=year,
            )
            if r is not None:
                recall_lists[m] = r.invoke(rw["rewritten"])

        vec_ids = [d.metadata["chunk_id"] for d in recall_lists.get("vector", [])]
        bm_ids = [d.metadata["chunk_id"] for d in recall_lists.get("bm25", [])]
        fused = rrf_fuse_manual([vec_ids, bm_ids], k=RRF_K, weights=[0.5, 0.5])

        by_id = {
            d.metadata["chunk_id"]: d
            for d in recall_lists.get("vector", []) + recall_lists.get("bm25", [])
        }
        for rank, (cid, score, ranks) in enumerate(fused[: args.top_k], start=1):
            rv, rb = ranks
            print(
                f"  {rank}. score={score:.6f}  向量#{rv if rv else '—'}  BM25#{rb if rb else '—'}"
                f"  | {brief(by_id[cid])}"
            )

        # 排序一致性：EnsembleRetriever 的最终结果应该和手写版一致。
        # 不一致的常见原因：权重或 c 不同；没设 id_key（去重靠整段正文，文本微差会被当两块）；
        # 或者像上面那样，两边拿去做融合的候选条数不一样。
        if "hybrid" in raw_lists:
            auto_ids = [d.metadata["chunk_id"] for d in raw_lists["hybrid"]]
            manual_ids = [cid for cid, _, _ in fused[: len(auto_ids)]]
            print(f"\n  一致性检查：{'一致 ✓' if auto_ids == manual_ids else '不一致 ✗'}")
            if auto_ids != manual_ids:
                print(f"    EnsembleRetriever: {auto_ids}")
                print(f"    手写 RRF          : {manual_ids}")

    print("\n" + "=" * 78)
    print("提示：数字类问题看 BM25 的排名，描述类问题看向量的排名，混合是两者的折中。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
