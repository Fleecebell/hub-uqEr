"""
建索引：文档 → 向量 → FAISS 落盘。

这是整条 RAG 链路里唯一「贵」的一步：10997 个块都要过一次 embedding 模型。
读的时候只编码一条问题，所以建完之后的每次查询都是几百毫秒级。

## 框架在这里做了什么、没做什么

`FAISS.from_documents(docs, embeddings)` 一行就能建完索引。本脚本没这么写，
而是自己分批算向量、再 `FAISS.from_embeddings(...)`。两个原因：

1. **进度可见**。10997 条算下来要几分钟，一行调用期间没有任何输出，
   在课堂上很容易被当成卡死。分批之后每批打一行进度和预计剩余时间。
2. **说明白一件事**：向量库只是个「向量 + 文档」的容器。
   向量是你自己算的，它负责存、负责查。理解了这点，就不会把 FAISS 当成黑盒。

## 用法

    python build_index.py                     # 全量建索引（GPU 约 2~4 分钟，CPU 十几分钟）
    python build_index.py --limit 500         # 只建前 500 块，先验证流程通不通
    python build_index.py --model-key bge-small
    python build_index.py --device cpu
    python build_index.py --source pdf        # 演示「PyPDFLoader + 文本切分」那条路线

产物目录（`--out` 可改，默认 outputs/index_<模型名>/）：

    index.faiss      向量索引（faiss 原生格式）
    index.pkl        文档仓库（chunk_id → Document，pickle）
    index_meta.json  建索引时的参数与模型信息（自查「索引和模型对不对得上」就靠它）
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from common.config import (
    DEFAULT_CHUNKS_FILE,
    DEFAULT_MODEL_KEY,
    PDF_DIR,
    index_dir_for,
)
from common.documents import load_chunks_as_documents, load_pdf_documents
from common.embeddings import LocalEmbeddings

logger = logging.getLogger("build_index")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="建 FAISS 向量索引")
    ap.add_argument("--source", choices=("chunks", "pdf"), default="chunks",
                    help="chunks=读项目已分好的块（推荐）；pdf=用 LangChain loader 现切")
    ap.add_argument("--chunks", default=str(DEFAULT_CHUNKS_FILE), help="分块文件路径")
    ap.add_argument("--pdf", default="", help="--source pdf 时指定单个 PDF；留空则用 data/pdf/ 下第一份")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（快速试跑用，0=全部）")
    ap.add_argument("--model-key", default=DEFAULT_MODEL_KEY, choices=("qwen3", "bge-small"))
    ap.add_argument("--model-dir", default="", help="本地模型目录；默认自动查找")
    ap.add_argument("--device", default="", help="cuda / cpu；默认自动（有 GPU 用 GPU）")
    ap.add_argument("--batch", type=int, default=32, help="embedding 批大小（显存紧张就调小）")
    ap.add_argument("--out", default="", help="索引输出目录，默认 outputs/index_<模型名>")
    ap.add_argument("--no-verify", action="store_true", help="建完不做一次抽查检索")
    return ap.parse_args()


def build(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()

    # ── 1. 读文档 ────────────────────────────────────────────────────────────
    if args.source == "pdf":
        pdf_path = Path(args.pdf) if args.pdf else next(iter(sorted(PDF_DIR.glob("*.pdf"))), None)
        if not pdf_path:
            logger.error("data/pdf/ 里没有 PDF，没法演示这条路线")
            return 1
        docs = load_pdf_documents(pdf_path, chunk_size=500, chunk_overlap=50)
        if args.limit:
            docs = docs[: args.limit]
    else:
        docs = load_chunks_as_documents(args.chunks, limit=args.limit or None)

    if not docs:
        logger.error("没有可建索引的文档，检查 --chunks / --pdf 路径")
        return 1

    out_dir = Path(args.out) if args.out else index_dir_for(args.model_key)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 2. 加载模型 ──────────────────────────────────────────────────────────
    embeddings = LocalEmbeddings(
        args.model_key,
        model_dir=args.model_dir or None,
        device=args.device or None,
        batch_size=args.batch,
    )
    logger.info("embedding 模型：%s", embeddings.describe())
    logger.info("待编码 %d 个块，批大小 %d", len(docs), args.batch)

    # ── 3. 分批编码 ──────────────────────────────────────────────────────────
    # 为什么按批而不是一次全给：
    #   · 显存/内存按批释放，10997 条一次性编码在 8 GB 卡上很容易 OOM；
    #   · 每批打一行日志，长任务才看得出「还在动」。
    texts = [d.page_content for d in docs]
    vectors: list[list[float]] = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), args.batch):
        part = texts[i : i + args.batch]
        vectors.extend(embeddings.embed_documents(part))
        done = min(i + args.batch, len(texts))
        if done % (args.batch * 10) == 0 or done == len(texts):
            elapsed = time.perf_counter() - t0
            speed = done / elapsed if elapsed > 0 else 0
            eta = (len(texts) - done) / speed if speed > 0 else 0
            logger.info(
                "已编码 %d/%d（%.1f%%）  已用 %.0fs  约剩 %.0fs",
                done, len(texts), done * 100 / len(texts), elapsed, eta,
            )

    # ── 4. 塞进向量库 ────────────────────────────────────────────────────────
    # from_embeddings 接收 (文本, 向量) 对，同时把 metadata 挂上去。
    # ids 用 chunk_id：之后两路检索合并时靠它判重（EnsembleRetriever 的 id_key）。
    from langchain_community.vectorstores import FAISS

    pairs = list(zip(texts, vectors))
    metadatas = [d.metadata for d in docs]
    ids = [d.metadata.get("chunk_id") or f"doc{i}" for i, d in enumerate(docs)]

    # 向量已经在 embed_documents 里做过 L2 归一化了。
    #
    # 一个容易误读的口径问题，这里先说清楚：
    #   LangChain 的 FAISS 包装**默认建的是 L2 距离索引**（IndexFlatL2），
    #   返回的分数是「距离」，越小越近；而课上那个手写版建的是内积索引（IndexFlatIP），
    #   分数是余弦相似度，越大越近。
    #   因为我们的向量长度都是 1，有 ||a-b||² = 2 - 2·cos(a,b)，
    #   所以两种索引的**排序完全一样**，只是分数刻度不同（距离 0~2，余弦 0~1）。
    #   想看和手写版同样的余弦分，就按 1 - d²/2 换算，或者改用内积索引。
    #   一句话：别拿两边的分数直接比大小，比排名。
    vectorstore = FAISS.from_embeddings(
        text_embeddings=pairs,
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids,
    )
    vectorstore.save_local(str(out_dir))
    logger.info("向量库已保存 → %s", out_dir)

    # ── 5. 元数据（自查用）───────────────────────────────────────────────────
    # 这份文件是为了判断「索引和当前模型对不对得上」。
    # 换模型后如果还读旧索引，维度不同会直接报错；同维度换模型则不报错但结果全乱，
    # 这时候就看这里的 model_key / dim 是否和本次运行一致。
    total_s = round(time.perf_counter() - t_start, 1)
    meta = {
        "source": args.source,
        "chunks_file": Path(args.chunks).name if args.source == "chunks" else "",
        "pdf": Path(args.pdf).name if args.pdf else "",
        "model_key": args.model_key,
        "dim": embeddings.dim,
        "max_seq_length": embeddings.max_seq_length,
        "batch": args.batch,
        "count": len(docs),
        "normalized": True,
        "metric": "L2 distance on unit vectors（排序等价于余弦）",
        "describe": embeddings.describe(),
        "elapsed_seconds": total_s,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "embedding 已 L2 归一化；FAISS 默认 L2 索引在单位向量上排序等价于余弦相似度",
    }
    (out_dir / "index_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── 6. 抽查 ──────────────────────────────────────────────────────────────
    # 建完马上用一句问题查一下：能查到、且页码公司对得上，才算真的建成功。
    # 只看「没报错」是不够的——索引建歪了也能查，只是查出来是垃圾。
    if not args.no_verify:
        question = "2024年的营业收入是多少"
        hits = vectorstore.similarity_search_with_score(question, k=3)
        logger.info("抽查：%s", question)
        for rank, (doc, score) in enumerate(hits, 1):
            m = doc.metadata
            logger.info(
                "  [%d] L2 距离 %.4f（越小越近；换算成余弦约 %.4f）  %s %s 第%s页  %s...",
                rank, score, 1 - (score ** 2) / 2, m.get("company", ""), m.get("year", ""),
                m.get("page", ""), doc.page_content[:60].replace("\n", " "),
            )

    logger.info(
        "完成：%d 条，%d 维，用时 %.1fs；索引目录 %s（约 %.0f MB）",
        len(docs), embeddings.dim, total_s, out_dir,
        sum(f.stat().st_size for f in out_dir.glob("*") if f.is_file()) / 1e6,
    )
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    try:
        return build(args)
    except FileNotFoundError as e:
        # 模型缺失、分块文件缺失都走这里：直接把「怎么修」打出来，不要甩调用栈
        logger.error("%s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
