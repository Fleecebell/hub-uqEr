"""文本处理：清洗、分块、BM25 检索（纯标准库实现，无额外依赖）。"""
from __future__ import annotations

import math
import re
from collections import Counter

import config

# 中文按字 + 二元组切分，英文/数字按词
_TOK = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for m in _TOK.finditer(text.lower()):
        t = m.group(0)
        tokens.append(t)
    # 中文再加一层二元组，提升召回
    cjk = [c for c in text if "\u4e00" <= c <= "\u9fff"]
    for i in range(len(cjk) - 1):
        tokens.append(cjk[i] + cjk[i + 1])
    return tokens


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\n\s*){3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int | None = None,
               overlap: int | None = None) -> list[str]:
    """按句子边界切块，块间保留重叠，避免切断语义。"""
    size = size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP
    text = clean_text(text)
    if len(text) <= size:
        return [text] if text else []

    # 先按句号/换行切句，再拼到目标长度
    sentences = re.split(r"(?<=[。！？.!?\n])", text)
    chunks, buf = [], ""
    for s in sentences:
        if not s:
            continue
        if len(buf) + len(s) <= size:
            buf += s
        else:
            if buf:
                chunks.append(buf.strip())
            buf = (buf[-overlap:] if overlap and buf else "") + s
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if c]


class BM25:
    """Okapi BM25，够用且可解释。"""

    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs
        self.tok_docs = [tokenize(d["text"]) for d in docs]
        self.df: Counter = Counter()
        for toks in self.tok_docs:
            for t in set(toks):
                self.df[t] += 1
        self.n = len(docs)
        self.avgdl = (sum(len(t) for t in self.tok_docs) / self.n) if self.n else 0.0

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.docs:
            return []
        q_toks = tokenize(query)
        scores: list[float] = []
        for toks in self.tok_docs:
            tf = Counter(toks)
            dl = len(toks) or 1
            score = 0.0
            for t in q_toks:
                if t not in tf:
                    continue
                idf = math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                num = tf[t] * (config.BM25_K1 + 1)
                den = tf[t] + config.BM25_K1 * (1 - config.BM25_B + config.BM25_B * dl / self.avgdl)
                score += idf * num / den
            scores.append(score)

        ranked = sorted(range(len(self.docs)), key=lambda i: -scores[i])[:top_k]
        return [{**self.docs[i], "score": round(scores[i], 4)}
                for i in ranked if scores[i] > 0]
