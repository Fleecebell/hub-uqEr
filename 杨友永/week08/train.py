"""⑤ Train：三种结构 × 三种损失。

    bi    : 双塔 + InfoNCE / CosineEmbedding / Triplet
    cross : 交叉编码 + BCE
    colbert: 延迟交互 + BCE
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from dataloader import (build_eval_loader, build_pair_loader, build_train_loader)
from dataset import MatchDataset, PairDataset
from device import Device
from evaluate import evaluate_pairs, make_loader
from losses import bce_pair_loss, get_loss
from model import KINDS, build_model

OUT = Path(__file__).resolve().parent / "outputs"
LOG_EVERY = 500


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 3
    batch_size: int = 32
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    tau: float = 0.05
    margin: float = 0.3
    max_len: int = 64
    seed: int = 42
    eval_batch_size: int = 64


# --------------------------------------------------------------------------- #
# 训练步
# --------------------------------------------------------------------------- #
def make_bi_step(loss_name: str) -> Callable:
    loss_fn = get_loss(loss_name)

    def step(model, batch, dev, cfg):
        moved = {k: dev.to(v) for k, v in batch.items()}
        with dev.autocast():
            u = model.encode(moved["anchor_ids"], moved["anchor_mask"])
            v = model.encode(moved["pos_ids"], moved["pos_mask"])
            u_hard = neg = None
            if moved["neg_rows"].numel():
                u_hard = u[moved["neg_rows"]]
                neg = model.encode(moved["neg_ids"], moved["neg_mask"])
            return loss_fn(u, v, cfg.tau, u_hard, neg, moved["neg_rows"])
    return step


def make_pair_step(kind: str) -> Callable:
    def step(model, batch, dev, cfg):
        moved = {k: dev.to(v) for k, v in batch.items()}
        with dev.autocast():
            if kind == "cross":
                scores = model(moved["input_ids"], moved["attention_mask"],
                               moved.get("token_type_ids"))
            else:
                scores = model(moved["s1_ids"], moved["s1_mask"],
                               moved["s2_ids"], moved["s2_mask"])
            return bce_pair_loss(scores.float(), moved["labels"])
    return step


# --------------------------------------------------------------------------- #
# 优化器
# --------------------------------------------------------------------------- #
def build_optimizer(model, cfg: TrainConfig, total_steps: int):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup = max(1, int(total_steps * cfg.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), params


# --------------------------------------------------------------------------- #
# 通用训练循环
# --------------------------------------------------------------------------- #
def fit(model, train_loader, val_loader, dev: Device, cfg: TrainConfig,
        kind: str, step: Callable, run_id: str, verbose: bool = True) -> dict:
    opt, sched, params = build_optimizer(model, cfg, max(1, len(train_loader) * cfg.epochs))
    history: list[dict] = []
    best_auc, best_epoch = -1.0, 0
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss, total_acc, n = 0.0, 0.0, 0
        for i, batch in enumerate(train_loader, 1):
            loss, acc = step(model, batch, dev, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            sched.step()
            total_loss += loss.item(); total_acc += acc.item(); n += 1
            if verbose and i % LOG_EVERY == 0:
                print(f"  ep{epoch} {i}/{len(train_loader)} "
                      f"loss={total_loss/n:.4f} acc={total_acc/n:.1%}")

        metrics = evaluate_pairs(model, val_loader, dev, kind)
        history.append({"epoch": epoch,
                        "train_loss": round(total_loss / max(1, n), 4),
                        "in_batch_acc": round(total_acc / max(1, n), 4), **metrics})
        tag = ""
        if metrics["auc"] > best_auc:
            best_auc, best_epoch = metrics["auc"], epoch
            torch.save(model.state_dict(), OUT / f"{run_id}.pt")
            tag = "  ← 保存"
        if verbose:
            print(f"[eval] {run_id} epoch {epoch}  auc={metrics['auc']:.4f}  "
                  f"acc@best_thr={metrics['acc@best_thr']:.4f}{tag}")

    return {"history": history, "best_epoch": best_epoch,
            "best_val_auc": round(best_auc, 4),
            "train_s": round(time.time() - started, 1)}


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def train(kind: str = "bi", loss_name: str = "infonce",
          cfg: TrainConfig = TrainConfig(), limit: int | None = None,
          device_str: str | None = None, tag: str = "",
          verbose: bool = True) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = Device.detect(device_str)

    from transformers import AutoTokenizer

    from model import DEFAULT_MODEL

    tok = AutoTokenizer.from_pretrained(str(DEFAULT_MODEL), local_files_only=True)
    model = build_model(kind, device=dev.target)

    if kind == "bi":
        train_ds = MatchDataset("train", limit=limit)
        train_loader = build_train_loader(train_ds, tok, cfg.batch_size, cfg.max_len)
        step = make_bi_step(loss_name)
        run_id = f"bi_{loss_name}"
    else:
        train_ds = PairDataset("train", limit=limit)
        if kind == "cross":
            train_loader = build_pair_loader(train_ds, tok, cfg.batch_size,
                                             cfg.max_len, shuffle=True)
        else:
            train_loader = build_eval_loader(train_ds, tok, cfg.batch_size,
                                             cfg.max_len, shuffle=True)
        step = make_pair_step(kind)
        run_id = f"{kind}_bce"
    if tag:
        run_id += f"_{tag}"

    val_ds = PairDataset("validation")
    val_loader = make_loader(kind, val_ds, tok, cfg.eval_batch_size)
    if verbose:
        print(f"[device] {dev}\n[model] {kind}  {model.num_parameters()}")
        print(f"[data] train={len(train_ds)}（{len(train_loader)} steps/epoch）"
              f" val={len(val_ds)}")

    before = evaluate_pairs(model, val_loader, dev, kind)
    if verbose:
        print(f"[eval] 训练前  auc={before['auc']:.4f}")

    result = fit(model, train_loader, val_loader, dev, cfg, kind, step, run_id, verbose)
    result.update({"run_id": run_id, "kind": kind, "loss": loss_name,
                   "config": asdict(cfg), "train_n": len(train_ds),
                   "before": before, "device": dev.describe()})
    (OUT / f"{run_id}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _record(result)
    if verbose:
        print(f"[done] {run_id}  {result['train_s']}s  "
              f"best val auc={result['best_val_auc']:.4f} → {OUT}/{run_id}.pt")
    return result


def _record(result: dict) -> None:
    path = OUT / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "kind", "loss", "train_n",
                                          "before_auc", "best_val_auc",
                                          "best_epoch", "train_s"])
        if not exists:
            w.writeheader()
        w.writerow({"run_id": result["run_id"], "kind": result["kind"],
                    "loss": result["loss"], "train_n": result["train_n"],
                    "before_auc": result["before"]["auc"],
                    "best_val_auc": result["best_val_auc"],
                    "best_epoch": result["best_epoch"],
                    "train_s": result["train_s"]})


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="bi", choices=list(KINDS))
    ap.add_argument("--loss", default="infonce",
                    choices=["infonce", "cosine", "triplet", "bce"])
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    train(a.kind, a.loss,
          TrainConfig(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr),
          limit=a.limit, device_str=a.device, tag=a.tag)
