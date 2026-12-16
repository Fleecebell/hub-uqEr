"""⑥ Evaluate：三种结构的统一评测 + 错误分析。"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataloader import build_eval_loader, build_pair_loader
from dataset import PairDataset
from device import Device
from model import KINDS, build_model

OUT = Path(__file__).resolve().parent / "outputs"
MAX_LEN = 64


# --------------------------------------------------------------------------- #
# 打分：按 batch 的字段自动判断结构
# --------------------------------------------------------------------------- #
@torch.no_grad()
def score_batch(model: Any, batch: dict[str, torch.Tensor], dev: Device,
                kind: str) -> torch.Tensor:
    moved = {k: dev.to(v) for k, v in batch.items()}
    with dev.autocast():
        if kind == "cross":
            return model(moved["input_ids"], moved["attention_mask"],
                         moved.get("token_type_ids"))
        if kind == "colbert":
            return model(moved["s1_ids"], moved["s1_mask"],
                         moved["s2_ids"], moved["s2_mask"])
        u = model.encode(moved["s1_ids"], moved["s1_mask"])
        v = model.encode(moved["s2_ids"], moved["s2_mask"])
        return (u * v).sum(-1)


@torch.no_grad()
def collect_scores(model: Any, loader, dev: Device, kind: str
                   ) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores, labels = [], []
    for batch in loader:
        scores.append(score_batch(model, batch, dev, kind).float().cpu())
        labels.append(batch["labels"].cpu())
    return torch.cat(scores).numpy(), torch.cat(labels).numpy()


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate_pairs(model: Any, loader, dev: Device, kind: str = "bi") -> dict[str, float]:
    s, y = collect_scores(model, loader, dev, kind)
    best_acc = max(float(((s > t) == (y == 1)).mean())
                   for t in np.linspace(s.min(), s.max(), 200))
    return {"auc": round(roc_auc(s, y), 4), "acc@best_thr": round(best_acc, 4)}


# --------------------------------------------------------------------------- #
# 检索（仅双塔可预计算）
# --------------------------------------------------------------------------- #
@torch.no_grad()
def embed_texts(model: Any, tok: Any, texts: list[str], dev: Device,
                batch_size: int = 64) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt")
        enc = {k: dev.to(v) for k, v in enc.items()}
        out.append(model.encode(enc["input_ids"], enc["attention_mask"]).cpu())
    return torch.cat(out)


def build_retrieval_set(ds: PairDataset) -> tuple[list[str], list[str], np.ndarray]:
    corpus: dict[str, int] = {}
    queries, targets = [], []
    for p in ds.items:
        if p.label != 1:
            continue
        if p.sentence2 not in corpus:
            corpus[p.sentence2] = len(corpus)
        queries.append(p.sentence1)
        targets.append(corpus[p.sentence2])
    return queries, list(corpus), np.array(targets)


@torch.no_grad()
def retrieval_report(model: Any, tok: Any, queries: list[str], corpus: list[str],
                     targets: np.ndarray, dev: Device, ks=(1, 5, 10),
                     chunk: int = 256) -> dict[str, float]:
    q_vec = embed_texts(model, tok, queries, dev)
    c_vec = embed_texts(model, tok, corpus, dev)
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    rr = 0.0
    for start in range(0, len(q_vec), chunk):
        sim = q_vec[start:start + chunk] @ c_vec.T
        top = sim.topk(max_k, dim=-1).indices.numpy()
        for row, idx in enumerate(top):
            gold = targets[start + row]
            if gold in idx:
                rank = int(np.where(idx == gold)[0][0]) + 1
                rr += 1.0 / rank
                for k in ks:
                    if rank <= k:
                        hits[k] += 1
    report = {f"recall@{k}": round(hits[k] / len(queries), 4) for k in ks}
    report["mrr"] = round(rr / len(queries), 4)
    return report


# --------------------------------------------------------------------------- #
# 错误分析
# --------------------------------------------------------------------------- #
def error_cases(model: Any, tok: Any, ds: PairDataset, dev: Device, kind: str = "bi",
                k: int = 5) -> dict[str, list[dict]]:
    loader = (build_pair_loader(ds, tok, 64, MAX_LEN) if kind == "cross"
              else build_eval_loader(ds, tok, 64, MAX_LEN))
    scores, labels = collect_scores(model, loader, dev, kind)

    def pack(idx: np.ndarray) -> list[dict]:
        return [{"score": round(float(scores[i]), 4), "label": int(labels[i]),
                 "sentence1": ds.items[i].sentence1,
                 "sentence2": ds.items[i].sentence2} for i in idx]

    neg_idx = np.where(labels == 0)[0]
    pos_idx = np.where(labels == 1)[0]
    return {
        "假阳性（不相似但分数最高）": pack(neg_idx[np.argsort(-scores[neg_idx])[:k]]),
        "假阴性（相似但分数最低）": pack(pos_idx[np.argsort(scores[pos_idx])[:k]]),
    }


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def load_encoder(kind: str, ckpt: Path, dev: Device | None = None):
    from transformers import AutoTokenizer

    from model import DEFAULT_MODEL

    dev = dev or Device.detect()
    tok = AutoTokenizer.from_pretrained(str(DEFAULT_MODEL), local_files_only=True)
    model = build_model(kind, device=dev.target)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=dev.target))
        print(f"[load] {ckpt}")
    else:
        print(f"[warn] 未找到 {ckpt}，使用未训练权重")
    model.eval()
    return model, tok, dev


def make_loader(kind: str, ds: PairDataset, tok: Any, batch_size: int):
    if kind == "cross":
        return build_pair_loader(ds, tok, batch_size, MAX_LEN)
    return build_eval_loader(ds, tok, batch_size, MAX_LEN)


def run(kind: str = "bi", split: str = "test", ckpt: Path | None = None,
        device_str: str | None = None) -> dict:
    dev = Device.detect(device_str)
    model, tok, dev = load_encoder(kind, ckpt or OUT / f"{kind}.pt", dev)
    ds = PairDataset(split)
    loader = make_loader(kind, ds, tok, 64)
    print(f"[data] {split}: {len(ds)} 条   {kind}   {dev}")

    pair = evaluate_pairs(model, loader, dev, kind)
    print(f"\n句对指标   AUC={pair['auc']:.4f}   "
          f"acc@best_thr={pair['acc@best_thr']:.4f}")

    result = {"kind": kind, "split": split, **pair}
    if kind == "bi":
        queries, corpus, targets = build_retrieval_set(ds)
        retr = retrieval_report(model, tok, queries, corpus, targets, dev)
        print(f"检索指标   recall@1={retr['recall@1']:.1%}  "
              f"recall@5={retr['recall@5']:.1%}  mrr={retr['mrr']:.3f}")
        result["retrieval"] = retr

    errors = error_cases(model, tok, ds, dev, kind)
    for title, cases in errors.items():
        print(f"\n{title}:")
        for c in cases[:3]:
            print(f"  {c['score']:+.3f}  {c['sentence1']}  ||  {c['sentence2']}")
    result["errors"] = errors
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="bi", choices=list(KINDS))
    ap.add_argument("--split", default="test", choices=["validation", "test", "train"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default=None)
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(a.kind, a.split, Path(a.ckpt) if a.ckpt else None, a.device)
