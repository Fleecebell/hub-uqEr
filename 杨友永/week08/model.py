"""Model：三种文本匹配结构。

    BiEncoder    双塔：各自编码成句向量，点积打分（可预计算、可检索）
    CrossEncoder 交叉：拼成 [CLS] A [SEP] B [SEP] 一起编码，[CLS] 出一个分数
    ColBERT      延迟交互：各自编码但保留 token 向量，用 MaxSim 打分
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

DEFAULT_MODEL = Path(__file__).resolve().parent / "pretrain_models" / "bert-base-chinese"


def _load_encoder(model_name: str | Path) -> AutoModel:
    return AutoModel.from_pretrained(
        str(model_name), local_files_only=True, return_dict=True)


# --------------------------------------------------------------------------- #
# 双塔
# --------------------------------------------------------------------------- #
class BiEncoder(nn.Module):
    """句向量模型：任意文本 → 单位球面上的向量。"""

    def __init__(self, model_name: str | Path = DEFAULT_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = _load_encoder(model_name)
        self.dropout = nn.Dropout(dropout)

    @property
    def hidden_size(self) -> int:
        return int(self.encoder.config.hidden_size)

    def num_parameters(self) -> dict[str, float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable,
                "trainable_pct": round(100 * trainable / total, 2)}

    @staticmethod
    def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """带掩码的均值池化 + L2 归一化。"""
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(pooled, dim=-1)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pool(self.dropout(out.last_hidden_state), attention_mask)

    def forward(self, anchor_ids, anchor_mask, pos_ids, pos_mask):
        return self.encode(anchor_ids, anchor_mask), self.encode(pos_ids, pos_mask)

    @staticmethod
    def score(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return u @ v.T


# --------------------------------------------------------------------------- #
# 交叉编码
# --------------------------------------------------------------------------- #
class CrossEncoder(nn.Module):
    """句对拼在一起编码，[CLS] 过线性层输出一个 logit（越大越相似）。"""

    def __init__(self, model_name: str | Path = DEFAULT_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = _load_encoder(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(int(self.encoder.config.hidden_size), 1)

    def num_parameters(self) -> dict[str, float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable,
                "trainable_pct": round(100 * trainable / total, 2)}

    def forward(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        cls = self.dropout(out.last_hidden_state[:, 0])      # [B, H]
        return self.classifier(cls).squeeze(-1)              # [B]


# --------------------------------------------------------------------------- #
# 延迟交互
# --------------------------------------------------------------------------- #
class ColBERT(nn.Module):
    """token 级向量 + MaxSim：query 每个 token 在 doc 里找最相似的，再求和。"""

    def __init__(self, model_name: str | Path = DEFAULT_MODEL,
                 proj_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = _load_encoder(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.proj = nn.Linear(hidden, proj_dim)
        self.dropout = nn.Dropout(dropout)

    def num_parameters(self) -> dict[str, float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable,
                "trainable_pct": round(100 * trainable / total, 2)}

    def encode_tokens(self, input_ids, attention_mask) -> torch.Tensor:
        """[B, L, proj_dim]，每个 token 一个归一化向量。"""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(self.proj(self.dropout(out.last_hidden_state)), dim=-1)

    def maxsim(self, q_vec, q_mask, d_vec, d_mask) -> torch.Tensor:
        sim = q_vec @ d_vec.transpose(1, 2)                       # [B, Lq, Ld]
        sim = sim.masked_fill(~d_mask.bool().unsqueeze(1), -1e4)  # 屏蔽 doc 的 PAD
        per_q = sim.max(dim=-1).values                            # [B, Lq]
        per_q = per_q.masked_fill(~q_mask.bool(), 0.0)            # 屏蔽 query 的 PAD
        # 取平均而不是求和：求和会随句长线性增长（~15），BCE 直接饱和；
        # 平均后落在 [0, 1]，与 cross-encoder 的 logit 尺度可比。
        n_q = q_mask.sum(-1).clamp(min=1).to(per_q.dtype)
        return per_q.sum(-1) / n_q                                # [B]

    def forward(self, q_ids, q_mask, d_ids, d_mask) -> torch.Tensor:
        return self.maxsim(self.encode_tokens(q_ids, q_mask),
                           q_mask,
                           self.encode_tokens(d_ids, d_mask),
                           d_mask)


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
KINDS = ("bi", "cross", "colbert")


def build_model(kind: str = "bi", model_name: str | Path | None = None,
                device: torch.device | str | None = None,
                dropout: float = 0.1) -> nn.Module:
    if kind == "bi":
        model = BiEncoder(model_name or DEFAULT_MODEL, dropout=dropout)
    elif kind == "cross":
        model = CrossEncoder(model_name or DEFAULT_MODEL, dropout=dropout)
    elif kind == "colbert":
        model = ColBERT(model_name or DEFAULT_MODEL, dropout=dropout)
    else:
        raise ValueError(f"未知结构 {kind!r}，可选 {KINDS}")
    if device is not None:
        model = model.to(device)
    return model
