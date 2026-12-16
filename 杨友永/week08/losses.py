"""损失函数：三种训练目标。

    info_nce        批内负例 + 可选难负例（当前默认）
    cosine_embedding 正例拉近、负例推远，带 margin
    triplet          三元组，批内最难负例挖掘
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(u: torch.Tensor, v: torch.Tensor, tau: float = 0.05,
             u_hard: torch.Tensor | None = None,
             neg: torch.Tensor | None = None,
             neg_rows: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """批内负例 + 难负例，返回 (loss, 批内准确率)。"""
    batch_size = u.size(0)
    logits = u @ v.T / tau
    target = torch.arange(batch_size, device=u.device)

    if u_hard is not None and u_hard.numel() > 0:
        col = torch.full((batch_size, 1), -1e4, device=u.device, dtype=logits.dtype)
        col[neg_rows, 0] = ((u_hard * neg).sum(-1) / tau).to(col.dtype)
        logits = torch.cat([logits, col], dim=1)

    loss = F.cross_entropy(logits, target)
    acc = (logits[:, :batch_size].argmax(-1) == target).float().mean()
    return loss, acc


def cosine_embedding_loss(u: torch.Tensor, v: torch.Tensor, tau: float = 0.05,
                          u_hard: torch.Tensor | None = None,
                          neg: torch.Tensor | None = None,
                          neg_rows: torch.Tensor | None = None,
                          margin: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    """CosineEmbeddingLoss。

    正例目标 1：loss = 1 - cos(u, v)
    负例目标 0：loss = max(0, cos(u, v) - margin)
    """
    pos_loss = F.cosine_embedding_loss(
        u, v, torch.ones(u.size(0), device=u.device), margin=margin)
    total, count = pos_loss * u.size(0), u.size(0)

    if u_hard is not None and u_hard.numel() > 0:
        neg_loss = F.cosine_embedding_loss(
            u_hard, neg, torch.zeros(u_hard.size(0), device=u.device), margin=margin)
        total = total + neg_loss * u_hard.size(0)
        count += u_hard.size(0)

    sim = u @ v.T
    acc = (sim.argmax(-1) == torch.arange(u.size(0), device=u.device)).float().mean()
    return total / count, acc


def triplet_loss(u: torch.Tensor, v: torch.Tensor, tau: float = 0.05,
                 u_hard: torch.Tensor | None = None,
                 neg: torch.Tensor | None = None,
                 neg_rows: torch.Tensor | None = None,
                 margin: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    """批内最难负例的三元组损失。

    anchor = u[i]，positive = v[i]，negative = 与 u[i] 最相似的另一条 v[j]（j≠i）。

    三元组用**距离**：d = 1 - cos，loss = max(0, d_pos - d_neg + margin)
    展开后 d_pos - d_neg = (1-sim_pos) - (1-sim_neg) = sim_neg - sim_pos。
    所以写成相似度形式是 relu(sim_neg - sim_pos + margin)。
    """
    sim = u @ v.T
    batch_size = u.size(0)
    pos = sim.diag()
    eye = torch.eye(batch_size, dtype=torch.bool, device=sim.device)
    neg_sim = sim.masked_fill(eye, -2.0).max(dim=1).values       # 批内最难负例

    loss = F.relu(neg_sim - pos + margin).mean()
    if u_hard is not None and u_hard.numel() > 0:
        hard_sim = (u_hard * neg).sum(-1)
        loss = loss + F.relu(hard_sim - pos[neg_rows] + margin).mean()

    acc = (sim.argmax(-1) == torch.arange(batch_size, device=u.device)).float().mean()
    return loss, acc


LOSSES = {
    "infonce": info_nce,
    "cosine": cosine_embedding_loss,
    "triplet": triplet_loss,
}


def get_loss(name: str):
    if name not in LOSSES:
        raise ValueError(f"未知损失 {name!r}，可选 {list(LOSSES)}")
    return LOSSES[name]


def bce_pair_loss(scores: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """句对二分类：交叉熵（模型输出 logit，1=相似）。"""
    target = labels.float()
    loss = F.binary_cross_entropy_with_logits(scores, target)
    acc = ((scores > 0).long() == labels).float().mean()
    return loss, acc
