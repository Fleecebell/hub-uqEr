"""week7 BERT-CRF / BERT-linear 事件抽取的独立推理入口。"""
from __future__ import annotations

import threading
from functools import lru_cache
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

import config
from .week7.models import build_model
from .week7.event_data import decode_bio_spans, spans_to_event


class EventExtractor:
    def __init__(self, backend: str = "crf"):
        self.backend = backend
        ckpt_path = config.W7_CKPT_CRF if backend == "crf" else config.W7_CKPT_LINEAR
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        args = dict(ck.get("args") or {})
        args["bert_path"] = str(config.W7_BERT_DIR)   # 忽略 checkpoint 里的旧 Linux 路径
        self.args = SimpleNamespace(**args)
        self.max_len = int(args.get("max_len", 256))
        self.scheme = ck["label_scheme"]
        self.id2label = {int(k): v for k, v in ck["id2label"].items()}
        self.tok = AutoTokenizer.from_pretrained(str(config.W7_BERT_DIR), use_fast=True)
        self.model = build_model(self.args, self.scheme)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.lock = threading.Lock()
        self.meta = {"backend": backend, "epoch": ck.get("epoch"),
                     "inner_val_span_f1": ck.get("inner_val_span_f1")}

    def extract(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {"events": [], "tags": [], "note": "空文本"}
        chars = list(text)
        enc = self.tok(chars, is_split_into_words=True, max_length=self.max_len,
                       truncation=True, padding=False, return_tensors=None)
        word_ids = enc.word_ids()
        ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
        mask = torch.tensor([enc["attention_mask"]], dtype=torch.long)
        tt = torch.tensor([enc.get("token_type_ids", [0] * len(enc["input_ids"]))], dtype=torch.long)
        with self.lock, torch.inference_mode():
            paths = self.model.predict(ids, mask, tt)
        path = paths[0]
        tags = ["O"] * len(chars)
        prev = None
        for j, wid in enumerate(word_ids):
            if wid is None or wid < 0 or wid >= len(chars):
                prev = wid
                continue
            if wid != prev and j < len(path):
                tags[wid] = self.id2label.get(int(path[j]), "O")
            prev = wid
        spans = decode_bio_spans(tags)
        ev = spans_to_event(spans, text, enums=None)
        events = [ev] if ev else []
        return {"events": events, "tags": tags, "truncated_chars": max(0, self.args.max_len - 1 - len(path)) if len(chars) >= self.args.max_len else 0}


@lru_cache(maxsize=2)
def get_extractor(backend: str) -> EventExtractor:
    if backend not in ("crf", "linear"):
        raise ValueError("backend 只能是 crf 或 linear")
    return EventExtractor(backend)


def extract_events(text: str, backend: str = "crf") -> dict:
    return get_extractor(backend).extract(text)
