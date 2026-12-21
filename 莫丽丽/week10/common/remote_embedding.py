"""OpenAI-compatible embeddings used by the online index."""

import os

import numpy as np
from openai import OpenAI


class RemoteEmbedder:
    def __init__(self):
        key = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("请配置 EMBEDDING_API_KEY，或使用 OPENAI_API_KEY。")
        self.base_url = os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model_key = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))
        if not 1 <= self.batch_size <= 128:
            raise ValueError("EMBEDDING_BATCH_SIZE 必须在 1 到 128 之间。")
        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=45, max_retries=1)

    def describe(self) -> str:
        return f"远程 Embedding {self.model_key}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            result = self.client.embeddings.create(model=self.model_key, input=batch)
            rows = sorted(result.data, key=lambda row: row.index)
            if [row.index for row in rows] != list(range(len(batch))):
                raise RuntimeError("Embedding API 返回的向量条数或顺序无效。")
            vectors.extend(row.embedding for row in rows)
        array = np.asarray(vectors, dtype=np.float32)
        lengths = np.linalg.norm(array, axis=1, keepdims=True)
        if not np.isfinite(lengths).all() or np.any(lengths == 0):
            raise RuntimeError("Embedding API 返回了非有限值或零向量。")
        return array / lengths

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])
