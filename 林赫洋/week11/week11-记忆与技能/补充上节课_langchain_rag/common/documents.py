"""
原始材料 → LangChain 的 Document。

## 为什么这一步值得单独一个文件

LangChain 说到底只围绕一种数据结构转：`Document`。

    Document(page_content="正文……", metadata={"company": "萤石网络", "year": "2024", ...})

后面所有环节——向量化、元数据过滤、拼上下文、给出引用——读的都是这两样东西。
`metadata` 一旦没在入口定好，后面想过滤、想标注出处都补不回来（过滤只能对已有字段做）。
所以「元数据放什么」是 RAG 里最早要定、也最容易被糊弄过去的决定。

## 两条路线，都在这一个文件里

**路线 A：读已落盘的分块（推荐）**
    `data/chunks_target500.json` 是课上那个项目分好的 10997 个块。
    直接转成 Document，分块口径与手写版完全一致，两种实现的检索结果才有可比性。

**路线 B：从 PDF 现切（演示框架的默认能力，以及它的边界）**
    LangChain 自带的 `PyPDFLoader` + `RecursiveCharacterTextSplitter` 用起来只有几行，
    但拿年报一试就知道问题在哪：
      · 表格被拉平成一行行文字，行与列的关系全丢；
      · 数字跨行时被空格拆断（`282,653,067.3 6`），而「数字对账」正是年报问答的命门；
      · 章节标题、页码这些结构信息它不知道，元数据只剩「第几页」。
    课上那个项目为此自己写了 pdfplumber 解析 + 保表格的分块逻辑。
    这个对照本身就是结论：**loader 和 splitter 是最不该指望「现成可替换」的两步。**

依赖：langchain-core、langchain-text-splitters、pypdf
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 允许「按脚本直接运行」（python common/documents.py）：
# 直接运行时 Python 只把 common/ 放进 sys.path，`from common.xxx import` 会找不到包。
# 把项目根补进去，这样按脚本跑和按模块跑（python -m common.documents）都能用。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import DEFAULT_CHUNKS_FILE, PDF_DIR  # noqa: E402

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 路线 A：读项目里已经分好的块
# ═══════════════════════════════════════════════════════════════════════════════

def load_chunks_as_documents(chunks_path: str | Path, limit: int | None = None) -> list[Document]:
    """
    把 chunks_target500.json 转成 list[Document]。

    原始字段（一个 chunk 一条）：

        chunk_id / doc_id / stock_code / company_name / year
        page_num / page_end / section / block_types / content / char_len / is_short

    转成 Document 时做了三处**刻意的**取舍，每一处都对应一个会静默出错的地方：

    1. **字段名改成短名**（company_name → company，page_num → page）。
       过滤是用字典匹配的，字段名越长越容易打错；打错了不会报错，只会一条都查不到。
       所以宁可在这里改一次名，全包统一。

    2. **page 存 int，year 存 str**。
       FAISS 的 `filter={"year": "2024"}` 是**等值比较**，不做类型转换。
       索引里存成数字 2024、过滤时传字符串 "2024"，结果是一条都不返回——
       而且不报错、不警告，看起来就像「这题没有资料」。
       项目里的 year 本来就是字符串，转成 Document 时保持原样即可；
       反过来，年份不做运算，没必要转 int，转了反而给自己埋雷。

    3. **block_types 这种列表压成字符串**（"text" / "table"）。
       metadata 里放列表虽然能存，但过滤、打印、序列化时到处要特殊处理。
       压成逗号分隔的字符串，用途一样，麻烦少一半。

    limit 用于快速试跑（比如只取前 500 块建个小索引），不影响正式流程。
    """
    path = Path(chunks_path)
    if not path.exists():
        raise FileNotFoundError(
            f"分块文件不存在：{path}\n"
            f"它应该随作业包一起提供。若已删除，请从课程资料里复制回来。"
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    if limit:
        raw = raw[:limit]

    docs: list[Document] = []
    for c in raw:
        block_types = c.get("block_types") or []
        docs.append(
            Document(
                page_content=c.get("content", ""),
                metadata={
                    "chunk_id": c.get("chunk_id", ""),
                    "doc_id": c.get("doc_id", ""),
                    "stock_code": c.get("stock_code", ""),
                    "company": c.get("company_name", ""),
                    "year": str(c.get("year", "")),
                    "page": int(c.get("page_num") or 0),
                    "page_end": int(c.get("page_end") or c.get("page_num") or 0),
                    "section": (c.get("section") or "")[:80],
                    "block_types": ",".join(block_types),
                },
            )
        )

    logger.info("读入 %d 个分块（%s）", len(docs), path.name)
    return docs


# ═══════════════════════════════════════════════════════════════════════════════
# 路线 B：从 PDF 现切（演示用，不建议用于年报）
# ═══════════════════════════════════════════════════════════════════════════════

# 中文切分用的分隔符，按「语义断点由强到弱」排：
#   空行 → 换行 → 句号 → 分号 → 逗号 → 空格 → 单字
# 这是 `RecursiveCharacterTextSplitter` 的核心思路：先用强的断点切，切不动再降级。
# 不设中文标点的话，它会优先按空格切——中文没有空格，最后退化成按字硬切。
CHINESE_SEPARATORS = ["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""]


def load_pdf_documents(
    pdf_path: str | Path,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """
    PDF → 每一页一个 Document → 再按字符数切成小块。

    两步分别是谁负责的，要分清：

      PyPDFLoader       负责「读」：PDF 二进制 → 一页一段纯文本
      TextSplitter      负责「切」：长文本 → 若干块，块间留一点重叠

    参数是照着课上项目的分块口径取的：目标 500 字、重叠 50 字。
    重叠的意思是「后一块把前一块结尾再带上一段」，防止一句话正好被切在边界上，
    两边都读到半句、都答不对。

    为什么**不建议**用它处理年报（这里留着这段代码，是为了让你自己跑一次看差别）：
      · 表格：pypdf 抽出来是「表头 数字 数字 表头 数字」的流水，行列关系没了；
      · 数字：跨行数字会被空格拆断，且这种残缺是静默的——检索照跑，只是数字错了；
      · 结构：章节标题混在正文里，没有「出自哪一节」这种可引用的元数据。
    """
    from langchain_community.document_loaders import PyPDFLoader

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 不存在：{pdf_path}")

    pages = PyPDFLoader(str(pdf_path)).load()
    logger.info("PyPDFLoader 读出 %d 页：%s", len(pages), pdf_path.name)

    # 从文件名推公司和年份：本项目语料统一命名为 <股票代码>_<年份>_<公司名>.pdf
    m = re.match(r"(\d{6})_(\d{4})_(.+)", pdf_path.stem)
    stock_code, year, company = (m.group(1), m.group(2), m.group(3)) if m else ("", "", "")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=CHINESE_SEPARATORS,
        # 用字符数而不是 token 数：中文按字算已经足够准，还省掉一个分词器依赖。
        # 真按 token 切的话，要用模型自己的 tokenizer，否则 500 token 和 500 字对不上。
        length_function=len,
    )
    chunks = splitter.split_documents(pages)

    for i, doc in enumerate(chunks):
        # PyPDFLoader 的 page 从 0 开始，而年报引用习惯说「第 82 页」= 1-based。
        # 这里统一 +1，保证和路线 A（项目分块里的 page_num）口径一致。
        # 两种来源页码口径不一致是典型坑：混着用的时候引用会整体偏一页。
        page0 = int(doc.metadata.get("page", 0))
        doc.metadata.update(
            {
                "chunk_id": f"{pdf_path.stem}#{i}",
                "doc_id": pdf_path.stem,
                "stock_code": stock_code,
                "company": company,
                "year": year,
                "page": page0 + 1,
                "page_end": page0 + 1,
                "section": "",
                "block_types": "text",
            }
        )

    logger.info("切成 %d 块（chunk_size=%d, overlap=%d）", len(chunks), chunk_size, chunk_overlap)
    return chunks


# ═══════════════════════════════════════════════════════════════════════════════
# 拼上下文：检索结果 → 塞给大模型的那段文本
# ═══════════════════════════════════════════════════════════════════════════════

def format_docs(docs: list[Document], per_chunk: int = 800) -> str:
    """
    把检索到的若干块拼成「资料」段。

    三个细节都不是随手写的：

    1. **每块前面标 `[公司 年份 第N页]`**。
       这是模型唯一能用来写引用的依据；不标的话它只能含糊地说「根据资料」，
       而投研场景里「哪家公司哪一年第几页」就是可核验性的全部。

    2. **单块截到 per_chunk 字**。
       5 块 × 800 字 ≈ 4000 字，加上问题，输入长度可控。
       不截的话，表格块可能长到 2000+ 字，5 块就把上下文顶到上限。

    3. **块间用 `---` 分隔**。
       混在一起时模型容易把两块的内容读串（尤其数字），分隔线能明显减少串台。
    """
    parts = []
    for d in docs:
        m = d.metadata
        label = f"[{m.get('company', '')} {m.get('year', '')} 第{m.get('page', 0)}页]"
        parts.append(f"{label}\n{d.page_content[:per_chunk]}")
    return "资料：\n\n" + "\n\n---\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# 打印 / 调试用的小工具
# ═══════════════════════════════════════════════════════════════════════════════

def brief(doc: Document, preview: int = 140) -> str:
    """一行摘要：公司 年份 页码 章节 + 正文开头。给命令行看，不进模型上下文。"""
    m = doc.metadata
    body = " ".join(doc.page_content.split())
    section = (m.get("section") or "")[:28]
    return (
        f"{m.get('company', '')} {m.get('year', '')} p{m.get('page', 0)}"
        f"{' [' + section + ']' if section else ''} | {body[:preview]}"
    )


def main() -> int:
    """自检：两条路线各取一点数据，打印出来看看长什么样。"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    docs = load_chunks_as_documents(DEFAULT_CHUNKS_FILE, limit=5)
    print(f"\n路线 A：{len(docs)} 条 Document")
    print("元数据：", docs[0].metadata)
    print("正文开头：", docs[0].page_content[:80].replace("\n", " "), "...\n")

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if pdfs:
        pdf_docs = load_pdf_documents(pdfs[0], chunk_size=500, chunk_overlap=50)
        print(f"路线 B：{len(pdf_docs)} 条 Document（来自 {pdfs[0].name}）")
        print("元数据：", pdf_docs[0].metadata)
        print("正文开头：", pdf_docs[0].page_content[:120].replace("\n", " "), "...")
    else:
        print("（data/pdf/ 里没有 PDF，跳过路线 B）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
