"""临时知识库：把抓到的网页切片、建 BM25 索引，供检索。

为什么要有这一层：
  LLM 的上下文塞不下整页网页，必须先切片再检索（这就是 RAG 的核心动作）。
"""
from __future__ import annotations

from typing import Any

import config
from common.text import BM25, chunk_text


class KnowledgeBase:
    def __init__(self) -> None:
        self.docs: list[dict] = []       # {doc_id, url, title, text}
        self._bm25: BM25 | None = None
        self._dirty = True

    # ---------------- 写入 ----------------
    def add_page(self, url: str, title: str, text: str) -> int:
        chunks = chunk_text(text)
        if not chunks:
            return 0
        base = len(self.docs)
        for i, c in enumerate(chunks):
            self.docs.append({
                "doc_id": f"d{base + i + 1}",
                "url": url,
                "title": title,
                "chunk_index": i,
                "n_chunks": len(chunks),
                "text": c,
            })
        self._dirty = True
        return len(chunks)

    # ---------------- 检索 ----------------
    def _ensure_index(self) -> None:
        if self._dirty or self._bm25 is None:
            self._bm25 = BM25(self.docs)
            self._dirty = False

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        self._ensure_index()
        assert self._bm25 is not None
        return self._bm25.search(query, top_k or config.TOP_K)

    def stats(self) -> dict[str, Any]:
        urls = {d["url"] for d in self.docs}
        return {"pages": len(urls), "chunks": len(self.docs)}

    def has(self, url: str) -> bool:
        return any(d["url"] == url for d in self.docs)

    def render_hits(self, hits: list[dict], max_chars: int = 400) -> str:
        """把检索结果排成给 LLM 看的文本（带编号，便于引用）。"""
        if not hits:
            return "（知识库中未检索到相关内容）"
        lines = []
        for i, h in enumerate(hits, 1):
            body = h["text"][:max_chars]
            lines.append(f"[{i}] {h['title']}\n"
                         f"    来源：{h['url']}\n"
                         f"    片段：{body}")
        return "\n".join(lines)
