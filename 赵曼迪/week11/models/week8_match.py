"""week8 文本匹配模型的独立推理适配：BiEncoder / CrossEncoder / BM25 / 混合。"""
from __future__ import annotations

import json
import math
import threading
from collections import Counter
from functools import lru_cache

import torch
import torch.nn.functional as F

import config
from .week8_model import build_biencoder, build_crossencoder


def _tok(text: str) -> list[str]:
    text = text or ""
    return list(text) + [text[i:i + 2] for i in range(len(text) - 1)]


class BM25Pair:
    """按 week8 的“单字+双字”口径；IDF 仅来自原训练集（不改旧文件）。"""
    def __init__(self, train_path=config.W8_DATA / "train.jsonl"):
        sents = set()
        with open(train_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sents.add(r["sentence1"])
                sents.add(r["sentence2"])
        corpus = [_tok(s) for s in sents]
        self.k1, self.b = 1.5, 0.75
        self.N = len(corpus)
        self.avgdl = sum(len(x) for x in corpus) / max(self.N, 1)
        df = Counter()
        for toks in corpus:
            df.update(set(toks))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.unseen = math.log(1 + (self.N + 0.5) / 0.5)

    def score(self, a: str, b: str) -> float:
        qa = _tok(a)
        da = _tok(b)
        if not qa or not da:
            return 0.0
        tf = Counter(da)
        dl = len(da)
        norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
        s = 0.0
        for t in set(qa):
            f = tf.get(t, 0)
            if f:
                s += self.idf.get(t, self.unseen) * (f * (self.k1 + 1)) / (f + norm)
        return float(s)


class MatchRuntime:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(config.W8_BERT_DIR))
        # BiEncoder
        bi_ck = torch.load(str(config.W8_BI_CKPT), map_location="cpu", weights_only=False)
        bi_args = bi_ck.get("args", {})
        self.bi_model = build_biencoder(bert_path=str(config.W8_BERT_DIR),
                                        pool=bi_args.get("pool", "mean"),
                                        num_hidden_layers=bi_args.get("num_hidden_layers"))
        self.bi_model.load_state_dict(bi_ck["state_dict"])
        self.bi_model.eval()
        self.bi_threshold = float(bi_ck.get("threshold", 0.5))
        self.bi_meta = {"epoch": bi_ck.get("epoch"), "val_acc": bi_ck.get("val_acc"),
                        "val_f1": bi_ck.get("val_f1"), "threshold": self.bi_threshold}
        # CrossEncoder
        cross_ck = torch.load(str(config.W8_CROSS_CKPT), map_location="cpu", weights_only=False)
        c_args = cross_ck.get("args", {})
        self.cross_model = build_crossencoder(bert_path=str(config.W8_BERT_DIR),
                                              num_hidden_layers=c_args.get("num_hidden_layers"))
        self.cross_model.load_state_dict(cross_ck["state_dict"])
        self.cross_model.eval()
        self.cross_meta = {"epoch": cross_ck.get("epoch"), "val_acc": cross_ck.get("val_acc"),
                           "val_f1": cross_ck.get("val_f1")}
        self.bm25 = BM25Pair()
        self.lock = threading.Lock()

    def bi_score(self, a: str, b: str) -> float:
        enc_a = self.tok(a, max_length=64, truncation=True, padding="max_length", return_tensors="pt")
        enc_b = self.tok(b, max_length=64, truncation=True, padding="max_length", return_tensors="pt")
        def pack(e):
            return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"],
                    "token_type_ids": e.get("token_type_ids", torch.zeros_like(e["input_ids"]))}
        ea, eb = pack(enc_a), pack(enc_b)
        with torch.inference_mode():
            va = self.bi_model.encode(**ea)
            vb = self.bi_model.encode(**eb)
            return float((va * vb).sum(dim=-1).item())

    def cross_prob(self, a: str, b: str) -> float:
        enc = self.tok(a, b, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
        kw = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if "token_type_ids" in enc:
            kw["token_type_ids"] = enc["token_type_ids"]
        with torch.inference_mode():
            logits = self.cross_model(**kw)
            return float(torch.softmax(logits.float(), dim=-1)[0, 1].item())

    def bm25_score(self, a: str, b: str) -> float:
        return self.bm25.score(a, b)

    def score_pair(self, a: str, b: str) -> dict:
        with self.lock:
            bi = self.bi_score(a, b)
            ce = self.cross_prob(a, b)
            bm = self.bm25_score(a, b)
        return {"bi_score": round(bi, 6), "cross_prob": round(ce, 6), "bm25_score": round(bm, 6),
                "bi_match": bi >= self.bi_threshold, "cross_match": ce >= 0.5}

    def rank(self, query: str, candidates: list[str], top_k: int = 5, backend: str = "hybrid") -> dict:
        n = len(candidates)
        if n == 0:
            return {"ranking": [], "backend": backend}
        if backend == "cross":
            with self.lock:
                scores = [self.cross_prob(query, c) for c in candidates]
            order = sorted(range(n), key=lambda i: -scores[i])[:top_k]
            return {"ranking": [{"index": i, "text": candidates[i], "score": round(scores[i], 6),
                                  "cross_prob": round(scores[i], 6)} for i in order], "backend": "cross"}
        if backend == "bi":
            with self.lock:
                scores = [self.bi_score(query, c) for c in candidates]
            order = sorted(range(n), key=lambda i: -scores[i])[:top_k]
            return {"ranking": [{"index": i, "text": candidates[i], "score": round(scores[i], 6),
                                  "bi_score": round(scores[i], 6)} for i in order], "backend": "bi"}
        if backend == "bm25":
            with self.lock:
                scores = [self.bm25_score(query, c) for c in candidates]
            order = sorted(range(n), key=lambda i: -scores[i])[:top_k]
            return {"ranking": [{"index": i, "text": candidates[i], "score": round(scores[i], 6),
                                  "bm25_score": round(scores[i], 6)} for i in order], "backend": "bm25"}
        if backend != "hybrid":
            raise ValueError("backend 必须是 hybrid/cross/bi/bm25")
        with self.lock:
            bi_scores = [self.bi_score(query, c) for c in candidates]
            bm_scores = [self.bm25_score(query, c) for c in candidates]
        # 两路各取前若干候选；小候选池全进，大候选池最多各 20 条。
        r = min(20, n)
        bi_top = sorted(range(n), key=lambda i: -bi_scores[i])[:r]
        bm_top = sorted(range(n), key=lambda i: -bm_scores[i])[:r]
        rrf: dict[int, float] = {}
        for ranks in (bi_top, bm_top):
            for rank, idx in enumerate(ranks, start=1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        fused = sorted(rrf, key=lambda i: -rrf[i])
        with self.lock:
            ce_scores = {i: self.cross_prob(query, candidates[i]) for i in fused}
        order = sorted(fused, key=lambda i: -ce_scores[i])[:top_k]
        ranking = []
        for i in order:
            ranking.append({"index": i, "text": candidates[i], "score": round(ce_scores[i], 6),
                            "cross_prob": round(ce_scores[i], 6),
                            "bi_score": round(bi_scores[i], 6),
                            "bm25_score": round(bm_scores[i], 6),
                            "rrf_score": round(rrf.get(i, 0.0), 6)})
        return {"ranking": ranking, "backend": "hybrid"}


@lru_cache(maxsize=1)
def get_matcher() -> MatchRuntime:
    return MatchRuntime()
