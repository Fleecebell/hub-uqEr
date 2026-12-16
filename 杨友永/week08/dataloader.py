"""③ DataLoader：分词、padding、组 batch。

训练 batch 的结构（双塔 + 批内负例 + 可选难负例）：

    anchor_ids / anchor_mask    [B, L]
    pos_ids    / pos_mask       [B, L]
    neg_ids    / neg_mask       [N, L]   N <= B，只包含真的带负例的样本
    neg_rows                    [N]      这些负例对应的 batch 行号

只有约 14% 的样本带难负例，所以负例单独打包成一组，
训练时用它去索引 anchor 的对应行，避免给其余 86% 造假负例。
"""
from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from dataset import MatchSample, Pair

Batch = dict[str, torch.Tensor]


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def make_train_collate(tok: Any, max_len: int):
    """(anchor, positive, negative?) → 三组张量 + 负例行号。"""
    def collate(batch: list[MatchSample]) -> Batch:
        anchor = tok([s.anchor for s in batch], padding=True, truncation=True,
                     max_length=max_len, return_tensors="pt")
        positive = tok([s.positive for s in batch], padding=True, truncation=True,
                       max_length=max_len, return_tensors="pt")
        out: Batch = {
            "anchor_ids": anchor["input_ids"],
            "anchor_mask": anchor["attention_mask"],
            "pos_ids": positive["input_ids"],
            "pos_mask": positive["attention_mask"],
        }

        rows = [i for i, s in enumerate(batch) if s.negative]
        if rows:
            neg = tok([batch[i].negative for i in rows], padding=True,
                      truncation=True, max_length=max_len, return_tensors="pt")
            out["neg_ids"] = neg["input_ids"]
            out["neg_mask"] = neg["attention_mask"]
            out["neg_rows"] = torch.tensor(rows, dtype=torch.long)
        else:                                   # 整个 batch 都没有难负例
            out["neg_ids"] = torch.zeros(0, 0, dtype=torch.long)
            out["neg_mask"] = torch.zeros(0, 0, dtype=torch.long)
            out["neg_rows"] = torch.zeros(0, dtype=torch.long)
        return out
    return collate


def build_train_loader(dataset: Dataset, tok: Any, batch_size: int,
                       max_len: int, shuffle: bool = True,
                       seed: int = 42) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)     # 打乱顺序可复现
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=make_train_collate(tok, max_len),
        num_workers=0, generator=generator, drop_last=shuffle,
    )


# --------------------------------------------------------------------------- #
# 评估
# --------------------------------------------------------------------------- #
def make_eval_collate(tok: Any, max_len: int):
    """原始句对 + label，用于计算 AUC / 阈值准确率。"""
    def collate(batch: list[Pair]) -> Batch:
        s1 = tok([p.sentence1 for p in batch], padding=True, truncation=True,
                 max_length=max_len, return_tensors="pt")
        s2 = tok([p.sentence2 for p in batch], padding=True, truncation=True,
                 max_length=max_len, return_tensors="pt")
        return {
            "s1_ids": s1["input_ids"], "s1_mask": s1["attention_mask"],
            "s2_ids": s2["input_ids"], "s2_mask": s2["attention_mask"],
            "labels": torch.tensor([p.label for p in batch], dtype=torch.long),
        }
    return collate


def build_eval_loader(dataset: Dataset, tok: Any, batch_size: int,
                      max_len: int, shuffle: bool = False,
                      seed: int = 42) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=make_eval_collate(tok, max_len), num_workers=0,
        generator=generator, drop_last=shuffle,
    )


def make_pair_collate(tok: Any, max_len: int):
    """交叉编码用：把 (s1, s2) 拼成 [CLS] s1 [SEP] s2 [SEP] 一起 tokenize。"""
    def collate(batch: list[Pair]) -> Batch:
        enc = tok([p.sentence1 for p in batch], [p.sentence2 for p in batch],
                  padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        out: Batch = {"input_ids": enc["input_ids"],
                      "attention_mask": enc["attention_mask"],
                      "labels": torch.tensor([p.label for p in batch], dtype=torch.long)}
        if "token_type_ids" in enc:
            out["token_type_ids"] = enc["token_type_ids"]
        return out
    return collate


def build_pair_loader(dataset: Dataset, tok: Any, batch_size: int,
                      max_len: int, shuffle: bool = False, seed: int = 42) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=make_pair_collate(tok, max_len),
        num_workers=0, generator=generator, drop_last=shuffle,
    )


# --------------------------------------------------------------------------- #
# 自测：python dataloader.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from transformers import AutoTokenizer

    from dataset import MatchDataset, PairDataset

    tok = AutoTokenizer.from_pretrained(
        "pretrain_models/bert-base-chinese", local_files_only=True)

    train_ds = MatchDataset("train", limit=400)
    loader = build_train_loader(train_ds, tok, batch_size=8, max_len=64)
    print(f"训练集 {len(train_ds)} 条，{len(loader)} 个 batch")
    for i, batch in enumerate(loader):
        shapes = {k: tuple(v.shape) for k, v in batch.items()}
        print(f"  batch {i}: {shapes}")
        if i == 1:
            break

    eval_ds = PairDataset("validation", limit=16)
    eval_loader = build_eval_loader(eval_ds, tok, batch_size=8, max_len=64)
    for batch in eval_loader:
        print("评估 batch:", {k: tuple(v.shape) for k, v in batch.items()})
        print("  labels:", batch["labels"].tolist())
        break
