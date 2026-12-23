"""
把本地 sentence-transformers 模型接成 LangChain 的 Embeddings。

## LangChain 的「向量化」接口有多薄

整个 Embeddings 抽象类只有两个方法：

    embed_documents(list[str]) -> list[list[float]]   文档侧，一批一批算
    embed_query(str)           -> list[float]         查询侧，一条一条算

实现这两个方法，就能直接塞进 FAISS / Chroma / BM25 之外的任何向量检索链路。
换句话说：**框架没有替你做向量化，它只规定了一个函数签名**。
真正决定检索质量的是模型本身、以及下面这几个工程细节。

## 为什么不直接用 HuggingFaceEmbeddings（langchain_huggingface）

它是现成的，但有两个问题，正好是这一讲要讲的点：

1. **非对称编码**。Qwen3-Embedding 和 BGE-zh 这类中文检索模型，训练时查询侧
   带一句任务指令（"给定一个中文检索问题，找出能够回答该问题的文档段落"），
   文档侧不带。`HuggingFaceEmbeddings` 对查询和文档用同一套 encode，指令只能
   加给两边或者都不加，两种都不对。
   少掉这句指令，检索质量会下降；更要紧的是——课上那个项目的索引就是按
   「查询加指令」建的，这里必须逐字复刻，两种实现的结果才有可比性。

2. **工程细节要自己控制**。维度校验、显存不足时降级到 CPU、限制最大序列长度，
   这些都得自己写。`Embeddings` 子类只要几十行，比改造现成封装更省事。

## 一个容易忽略的坑：归一化

`sentence-transformers` 的 `normalize_embeddings=True` 会把向量缩放到长度为 1。
归一化之后「内积 == 余弦相似度」，FAISS 用内积索引（IndexFlatIP）就能拿到余弦分数。
忘了归一化不会报错，只会让分数变成无上界的点积：排序看着还行，但相似度阈值全部失效。

依赖：sentence-transformers、numpy
"""

from __future__ import annotations

import os

# Windows 上 torch 与 numpy 各自链了一份 OpenMP，同时加载会报 OMP: Error #15。
# 必须在 import numpy/torch 之前设好这个开关。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import logging  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

# 这里故意在模块顶层导入（虽然加载要几秒），而不是用到时再 import：
# 先加载 torch/transformers，再导入 langchain 那一串，避免某些 Windows 环境下
# 原生库（pyarrow / OpenMP）的加载顺序互相干扰。所有脚本都会用到 embedding，
# 这点启动时间省不掉。
import sentence_transformers  # noqa: E402,F401

from langchain_core.embeddings import Embeddings  # noqa: E402

# 允许「按脚本直接运行」（python common/embeddings.py）：
# 直接运行时 sys.path 里只有 common/，`from common.xxx import` 会找不到包。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (  # noqa: E402
    DEFAULT_MODEL_KEY,
    EMBEDDING_MODELS,
    find_model_dir,
)

logger = logging.getLogger(__name__)

# 512 足够：年报语义分块普遍不到 500 字，序列越长推理越慢，多出来的长度没收益。
DEFAULT_MAX_SEQ_LENGTH = 512


class LocalEmbeddings(Embeddings):
    """
    本地 embedding 模型，符合 LangChain 的 Embeddings 协议。

    典型用法：

        emb = LocalEmbeddings("qwen3")
        vecs = emb.embed_documents(["第一段", "第二段"])   # [[...], [...]]
        qv   = emb.embed_query("萤石网络 2024 年营业收入")  # [...]

    模型是懒加载的：构造对象时不占显存，第一次真正编码时才加载。
    这样「只想 import 一下看看参数」的脚本不会平白吃掉 1 GB 显存。
    """

    def __init__(
        self,
        model_key: str = DEFAULT_MODEL_KEY,
        *,
        model_dir: str | None = None,
        device: str | None = None,
        batch_size: int = 32,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    ):
        if model_key not in EMBEDDING_MODELS:
            raise ValueError(
                f"未知的 embedding 模型 '{model_key}'，可选：{list(EMBEDDING_MODELS)}"
            )

        cfg = EMBEDDING_MODELS[model_key]
        self.model_key = model_key
        self.dir_name = cfg["dir_name"]
        self.dim = cfg["dim"]
        self.query_instruction = cfg["query_instruction"]
        self.display_name = cfg["display_name"]

        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        # 显式传了 device 就用它，否则自动挑（有 GPU 用 GPU，没有就 CPU）
        self.device = device or self._auto_device()
        self.model_path = find_model_dir(cfg["dir_name"], model_dir)

        self._model = None

    # ── 内部实现 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _auto_device() -> str:
        """有 CUDA 就用 GPU。查不到就按 CPU 处理，不让探测本身把程序搞挂。"""
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001 - 设备探测失败不该影响主流程
            return "cpu"

    @property
    def model(self):
        """
        懒加载 + 显存不足时降级。

        8 GB 显存的笔记本上，很容易遇到「显卡被另一个训练/推理进程占着」：
        这时 SentenceTransformer(device="cuda") 会抛 OutOfMemoryError。
        直接崩掉的话，一个需要跑十分钟的建索引任务就白费了；
        退回 CPU 只是变慢，任务还能完成——这个取舍对课堂更友好。
        """
        if self._model is None:
            logger.info("加载本地 embedding 模型：%s（device=%s）", self.model_path, self.device)
            try:
                self._model = sentence_transformers.SentenceTransformer(
                    str(self.model_path), device=self.device
                )
            except Exception as e:  # noqa: BLE001
                if self.device != "cuda":
                    raise
                logger.warning(
                    "GPU 加载失败（%s: %s），自动降级到 CPU。"
                    "若显存被其它进程占着，可先释放显存，或加 --device cpu 显式指定。",
                    type(e).__name__,
                    e,
                )
                self.device = "cpu"
                self._model = sentence_transformers.SentenceTransformer(
                    str(self.model_path), device="cpu"
                )
            if self.max_seq_length:
                self._model.max_seq_length = self.max_seq_length
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        """统一的编码入口：文档侧和查询侧都走这里，只差要不要拼指令。"""
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,  # 归一化 → 内积即余弦
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vecs = np.asarray(vecs, dtype="float32")
        if vecs.ndim == 1:  # 只编码一条时模型会返回一维，补成 (1, dim)
            vecs = vecs.reshape(1, -1)

        # 维度校验：模型目录和注册表对不上时，宁可在这里就报错。
        # 否则错误会推迟到 FAISS 查询阶段，变成一句看不出原因的 «dimension mismatch»。
        if vecs.shape[1] != self.dim:
            raise ValueError(
                f"embedding 维度不符：注册表写 {self.dim} 维，模型实际输出 {vecs.shape[1]} 维。"
                f"请检查模型目录 {self.model_path}。"
            )
        return vecs

    # ── LangChain Embeddings 协议要求的两个方法 ───────────────────────────────

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """文档侧：不加指令。返回 list[list[float]]（LangChain 要的就是纯 Python 列表）。"""
        if not texts:
            return []
        return self._encode(list(texts)).tolist()

    def embed_query(self, text: str) -> list[float]:
        """查询侧：拼上任务指令，再做编码。"""
        if self.query_instruction:
            text = f"Instruct: {self.query_instruction}\nQuery: {text}"
        return self._encode([text])[0].tolist()

    # ── 辅助 ──────────────────────────────────────────────────────────────────

    def describe(self) -> str:
        """一行摘要，写进索引元数据用。只记模型名，不记本机绝对路径。"""
        return (
            f"{self.display_name} | dim={self.dim} | device={self.device} | "
            f"model={self.dir_name}"
        )


# ── 进程内复用同一个实例 ──────────────────────────────────────────────────────
# 加载一次模型要 1~5 秒、占一份显存。同一次运行里多个脚本/函数都要编码时，
# 每次 new 一个实例既慢又可能把显存吃光。
_EMBEDDER: LocalEmbeddings | None = None


def get_embeddings(model_key: str = DEFAULT_MODEL_KEY, **kwargs) -> LocalEmbeddings:
    """取当前进程的 embedding 实例（同模型复用，换模型才重新加载）。"""
    global _EMBEDDER
    if _EMBEDDER is None or _EMBEDDER.model_key != model_key:
        _EMBEDDER = LocalEmbeddings(model_key, **kwargs)
    return _EMBEDDER


# ── 离线自检（不需要 API Key、不需要索引）─────────────────────────────────────
# 用来确认「模型加载对了、相似度方向对了」。检索跑偏时，先跑这个：
# 如果这里排序就不对，问题在模型或编码，不在检索逻辑。

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    emb = LocalEmbeddings()
    print(f"\n模型：{emb.describe()}\n")

    query = "萤石网络2024年的营业收入是多少"
    docs = [
        "萤石网络2024年年度报告显示，公司实现营业收入54.30亿元，同比增长8.15%。",
        "海康威视2023年年度报告显示，公司实现营业收入893.39亿元。",
        "今天天气不错，适合出门走走。",
    ]
    qv = np.array(emb.embed_query(query), dtype="float32")
    dv = np.array(emb.embed_documents(docs), dtype="float32")

    print(f"查询：{query}")
    print(f"查询向量：shape={qv.shape}，L2 范数={np.linalg.norm(qv):.4f}（应接近 1.0）")
    print(f"文档向量：shape={dv.shape}\n")
    print("余弦相似度（应该递减：同公司同年 > 同行业其它公司 > 完全无关）：")
    sims = (dv @ qv.T).ravel()
    for doc, sim in zip(docs, sims):
        print(f"  {sim:+.4f}  {doc[:40]}...")

    assert sims[0] > sims[1] > sims[2], "相似度排序异常，模型可能没加载对"
    print("\n✓ 自检通过：相似度排序符合预期")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
