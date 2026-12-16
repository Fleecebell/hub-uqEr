# -*- coding: utf-8 -*-
"""
交互型（CrossEncoder）的跨域实验：与 BiEncoder 三臂完全同口径

为什么单独一个文件而不是塞进 train_transfer.py：
  CrossEncoder 的输入组织、打分语义（P(相似) 而不是余弦）、训练目标（CE 而不是对比损失）
  都不一样，硬塞会让那个脚本变成一堆 if。这里只复用它的数据准备/评测/画图工具，
  训练与打分自己写，输出 JSON 结构保持完全一致 —— 这样 report.py 能直接把两条支线并进一张表。

与课程 crossencoder/train.py 的差别（都是为了「等预算 + 不泄漏」）：
  1. 动态 padding：课程版 padding="max_length"（128），而句对平均只有 ~28 token，
     动态补齐省 3~4 倍算力；因为 BERT 用 attention_mask 屏蔽 pad，数学上等价。
  2. 阈值口径：课程版直接 argmax（等价于阈值 0.5）。跨域实验里 0.5 是源域标定出来的切点，
     搬到目标域同样会漂，所以这里沿用 train_transfer.py 的三口径（A 源域 / B 目标域上界 / C 先验）。

使用方式（在 code/ 下执行）：
  python week08/train_transfer_ce.py --src lcqmc
  python week08/train_transfer_ce.py --src bq --limit_train 6000 --epochs 1

产物：
  outputs/checkpoints/homework_<src>_ce_best.pt
  outputs/logs/homework_<src>_ce_train.json / _steps.jsonl / _console.log
  outputs/logs/homework_<src>_ce_eval.json
  outputs/logs/homework_<src>_ce_target_scores.npz
  outputs/figures/homework_<src>_ce_target_sim_dist.png
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak
from common.model import build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path
from common.threshold import find_best_threshold
from week08.train_transfer import (SOURCES, TARGET, load_jsonl, metrics_at,
                                     plot_target_dist, stratified_sample)

ROOT = PROJECT_ROOT
CKPT_DIR = ROOT / "outputs" / "checkpoints"
LOG_DIR = ROOT / "outputs" / "logs"
FIG_DIR = ROOT / "outputs" / "figures"
BERT_PATH = resolve_model_path(BERT_MODEL_DIR)


class CrossRows(Dataset):
    """句对 → [CLS] A [SEP] B [SEP]；tokenize 一次，collate 时动态补齐。"""

    def __init__(self, rows, tokenizer, max_length: int, name: str = ""):
        self.enc = []
        for r in rows:
            e = tokenizer(r["sentence1"], r["sentence2"], truncation=True,
                          max_length=max_length)
            self.enc.append((e["input_ids"], e["token_type_ids"], int(r["label"])))
        if name:
            n_pos = sum(1 for _, _, y in self.enc if y == 1)
            lens = [len(ids) for ids, _, _ in self.enc]
            print(f"  {name:<24} {len(self.enc):>7,} 对  正例 {n_pos/len(self.enc)*100:>5.1f}%  "
                  f"拼接 token p50/p95 = {np.percentile(lens, 50):.0f}/{np.percentile(lens, 95):.0f}")

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, i):
        return self.enc[i]


def make_collate(pad_id: int):
    def collate(batch):
        max_len = max(len(ids) for ids, _, _ in batch)
        n = len(batch)
        ids = torch.full((n, max_len), pad_id, dtype=torch.long)
        ttype = torch.zeros((n, max_len), dtype=torch.long)
        mask = torch.zeros((n, max_len), dtype=torch.long)
        labels = torch.zeros(n, dtype=torch.long)
        for i, (seq, tt, y) in enumerate(batch):
            ids[i, :len(seq)] = torch.tensor(seq)
            ttype[i, :len(tt)] = torch.tensor(tt)
            mask[i, :len(seq)] = 1
            labels[i] = y
        return {"input_ids": ids, "attention_mask": mask,
                "token_type_ids": ttype, "label": labels}
    return collate


def build_loader(rows, tokenizer, max_length, batch_size, shuffle, name="", pad_id=0):
    ds = CrossRows(rows, tokenizer, max_length, name=name)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=make_collate(pad_id)), ds


@torch.no_grad()
def collect_probs(model, loader, device):
    """返回 P(相似) 与标签。CrossEncoder 的"分数"就是 softmax 后的正类概率。"""
    model.eval()
    probs, labels = [], []
    for batch in loader:
        logits = model(batch["input_ids"].to(device),
                       batch["attention_mask"].to(device),
                       batch["token_type_ids"].to(device))
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        labels.extend(batch["label"].tolist())
    return np.asarray(probs), np.asarray(labels)


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device,
                    epoch, total_epochs, grad_accum, logger=None):
    model.train()
    total_loss, total_n = 0.0, 0
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [CE]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        labels = batch["label"].to(device)
        logits = model(batch["input_ids"].to(device),
                       batch["attention_mask"].to(device),
                       batch["token_type_ids"].to(device))
        loss = criterion(logits, labels)
        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        total_loss += loss.item() * labels.size(0)
        total_n += labels.size(0)
        pbar.set_postfix(loss=f"{total_loss/total_n:.4f}")
        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])
    return total_loss / max(total_n, 1)


def parse_args():
    ap = argparse.ArgumentParser(description="CrossEncoder 跨域迁移（非 AFQMC 训练 → AFQMC 评测）")
    ap.add_argument("--src", default="lcqmc", choices=list(SOURCES))
    ap.add_argument("--bert_path", default=str(BERT_PATH), type=str)
    ap.add_argument("--num_hidden_layers", default=4, type=int)
    ap.add_argument("--epochs", default=1, type=int)
    ap.add_argument("--batch_size", default=32, type=int)
    ap.add_argument("--max_length", default=128, type=int)
    ap.add_argument("--lr", default=2e-5, type=float)
    ap.add_argument("--warmup_ratio", default=0.1, type=float)
    ap.add_argument("--grad_accum", default=1, type=int)
    ap.add_argument("--limit_train", default=6000, type=int)
    ap.add_argument("--dev_limit", default=2000, type=int)
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--log_every", default=25, type=int)
    ap.add_argument("--torch_threads", default=3, type=int)
    ap.add_argument("--tag", default="ce", type=str)
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    for d in (CKPT_DIR, LOG_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    src_cfg = SOURCES[args.src]
    method = f"homework_{args.src}_{args.tag}" if args.tag else f"homework_{args.src}"
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}  torch 线程 {torch.get_num_threads()}")
    print(f"实验臂: {args.src} (CrossEncoder) —— {src_cfg['desc']}")

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    pad_id = tokenizer.pad_token_id

    train_rows = load_jsonl(src_cfg["train"])
    if args.limit_train:
        train_rows = stratified_sample(train_rows, args.limit_train, args.seed)
    print(f"\n构建 DataLoader ...")
    train_loader, _ = build_loader(train_rows, tokenizer, args.max_length,
                                   args.batch_size, True, "train", pad_id)

    dev_rows = load_jsonl(src_cfg["dev"])
    if args.src == "afqmc":
        # 源域 dev 与目标同集 → 用训练集补集（与 eval_holdout.py 同法）
        used = {(r["sentence1"], r["sentence2"], r["label"]) for r in train_rows}
        all_rows = load_jsonl(src_cfg["train"])
        dev_rows = [r for r in all_rows
                    if (r["sentence1"], r["sentence2"], r["label"]) not in used]
    dev_rows = stratified_sample(dev_rows, args.dev_limit, args.seed)
    dev_loader, dev_ds = build_loader(dev_rows, tokenizer, args.max_length, 64, False,
                                      "source dev", pad_id)
    tgt_rows = load_jsonl(TARGET)
    tgt_loader, tgt_ds = build_loader(tgt_rows, tokenizer, args.max_length, 64, False,
                                      "target(AFQMC val)", pad_id)

    print("\n构建模型 ...")
    model = build_crossencoder(bert_path=args.bert_path,
                               num_hidden_layers=args.num_hidden_layers).to(device)
    logger.params = count_params(model)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(len(train_loader) * args.epochs // args.grad_accum, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps)
    criterion = nn.CrossEntropyLoss()
    print(f"总步数 {total_steps}（warmup {int(total_steps*args.warmup_ratio)}）  "
          f"batch {args.batch_size}  max_length {args.max_length}")

    ckpt_path = CKPT_DIR / f"{method}_best.pt"
    best_dev_f1, best_epoch, best_thr = -1.0, 0, 0.5
    curve = []
    t_all = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion,
                                     device, epoch, args.epochs, args.grad_accum, logger)
        train_s = time.time() - t0

        dev_probs, dev_labels = collect_probs(model, dev_loader, device)
        dev_thr = find_best_threshold(dev_probs, dev_labels)
        dev_m = metrics_at(dev_probs, dev_labels, dev_thr)

        print(f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f} | "
              f"源域 dev: Acc {dev_m['accuracy']:.4f} F1(w) {dev_m['f1']:.4f} "
              f"F1(pos) {dev_m['f1_pos']:.4f} AUC {dev_m['auc']:.4f} thr {dev_thr:.2f} | "
              f"{train_s:.0f}s")
        curve.append({"epoch": epoch, "train_loss": train_loss, "train_time_s": train_s,
                      "dev_thr": float(dev_thr), **{f"dev_{k}": v for k, v in dev_m.items()}})
        logger.log_epoch(epoch=epoch, train_loss=train_loss, epoch_time_s=train_s,
                         val_acc=dev_m["accuracy"], val_f1_weighted=dev_m["f1"],
                         val_f1_pos=dev_m["f1_pos"],
                         extra={"dev_threshold": round(float(dev_thr), 4),
                                "dev_auc": round(float(dev_m["auc"]), 4)})

        if dev_m["f1"] > best_dev_f1:
            best_dev_f1, best_epoch, best_thr = dev_m["f1"], epoch, dev_thr
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "threshold": float(dev_thr), "src": args.src,
                        "args": vars(args)}, ckpt_path)
            print(f"  ✓ 新最优 → {ckpt_path.name}  dev_f1={dev_m['f1']:.4f} thr={dev_thr:.2f}")

    train_total = time.time() - t_all

    # ── 目标域：三口径 ───────────────────────────────────────────────────
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    thr_src = float(ckpt["threshold"])

    tgt_probs, tgt_labels = collect_probs(model, tgt_loader, device)
    m_a = metrics_at(tgt_probs, tgt_labels, thr_src)
    thr_b = find_best_threshold(tgt_probs, tgt_labels)
    m_b = metrics_at(tgt_probs, tgt_labels, thr_b)
    prior = float((tgt_labels == 1).mean())
    thr_c = float(np.quantile(tgt_probs, 1.0 - prior))
    m_c = metrics_at(tgt_probs, tgt_labels, thr_c)
    neg_rate = float((tgt_labels == 0).mean())

    print(f"\n{'='*78}")
    print(f"跨域评测：{args.src} (CrossEncoder) → AFQMC validation")
    print(f"{'='*78}")
    print(f"[口径 A · 干净] 阈值 {thr_src:.2f}：Acc {m_a['accuracy']:.4f}  F1(w) {m_a['f1']:.4f}  "
          f"F1(pos) {m_a['f1_pos']:.4f}  AUC {m_a['auc']:.4f}")
    print(f"[口径 B · 上界] 阈值 {thr_b:.2f}：Acc {m_b['accuracy']:.4f}  F1(w) {m_b['f1']:.4f}  "
          f"F1(pos) {m_b['f1_pos']:.4f}")
    print(f"[口径 C · 先验] 阈值 {thr_c:.2f}：Acc {m_c['accuracy']:.4f}  F1(w) {m_c['f1']:.4f}  "
          f"F1(pos) {m_c['f1_pos']:.4f}")
    print(f"[参考] 全判不相似：Acc {neg_rate:.4f} / F1(w) {neg_rate:.4f}")
    print(f"[阈值漂移] 源域 {thr_src:.2f} → 目标域最优 {thr_b:.2f}（{thr_b-thr_src:+.2f}）")

    plot_target_dist(tgt_probs, tgt_labels, thr_src, thr_b,
                     FIG_DIR / f"{method}_target_sim_dist.png",
                     f"{args.src} CrossEncoder → AFQMC val（epoch {best_epoch}）")

    eval_doc = {
        "method": method,
        "experiment": "cross_domain_transfer",
        "arch": "crossencoder",
        "source": {
            "name": args.src, "desc": src_cfg["desc"],
            "train_file": str(src_cfg["train"].relative_to(ROOT)),
            "n_train": len(train_rows),
            "pos_rate_train": round(float(np.mean([r["label"] for r in train_rows])), 4),
            "dev_file": ("afqmc/train.jsonl(hold-out 补集)" if args.src == "afqmc"
                         else str(src_cfg["dev"].relative_to(ROOT))),
            "n_dev": len(dev_ds), "best_epoch": best_epoch,
            "best_dev_f1_weighted": round(float(best_dev_f1), 6),
            "threshold_from_dev": round(float(thr_src), 4),
        },
        "target": {"name": "afqmc/validation", "n": int(len(tgt_labels)),
                   "pos_rate": round(float((tgt_labels == 1).mean()), 4)},
        "recipe": {
            "model": f"CrossEncoder(bert-base-chinese, {args.num_hidden_layers} layers)",
            "loss": "CrossEntropyLoss",
            "epochs": args.epochs, "batch_size": args.batch_size,
            "max_length": args.max_length, "lr": args.lr,
            "warmup_ratio": args.warmup_ratio, "seed": args.seed,
        },
        "metrics_source_threshold": {k: round(float(v), 6) for k, v in m_a.items()},
        "metrics_target_tuned_threshold": {k: round(float(v), 6) for k, v in m_b.items()},
        "metrics_prior_threshold": {k: round(float(v), 6) for k, v in m_c.items()},
        "threshold_shift": round(float(thr_b - thr_src), 4),        "baseline_all_negative": {"accuracy": round(neg_rate, 6),
                                  "f1_weighted": round(neg_rate, 6), "f1_pos": 0.0},
        "curve": curve, "train_total_s": round(train_total, 1),
        "peak_gpu_mb": peak_gpu_mb(), "ckpt": str(ckpt_path.relative_to(ROOT)),
    }
    eval_path = LOG_DIR / f"{method}_eval.json"
    eval_path.write_text(json.dumps(eval_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(LOG_DIR / f"{method}_target_scores.npz",
                        sims=np.asarray(tgt_probs, dtype=np.float32),
                        labels=np.asarray(tgt_labels, dtype=np.int8))

    logger.finalize(train_elapsed_s=round(train_total, 1), best_epoch=best_epoch,
                    best_dev_f1=round(float(best_dev_f1), 4),
                    threshold_from_dev=round(float(thr_src), 4),
                    target_f1_weighted_at_dev_thr=round(float(m_a["f1"]), 4),
                    target_auc=round(float(m_a["auc"]), 4),
                    target_f1_weighted_tuned=round(float(m_b["f1"]), 4),
                    ckpt=str(ckpt_path), peak_gpu_mb=peak_gpu_mb())
    print(f"\n评测结果 → {eval_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
