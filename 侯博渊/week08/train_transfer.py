# -*- coding: utf-8 -*-
"""
作业：用「没被用过的数据集」训练，在 AFQMC 上评测 —— 跨域迁移实验

背景（对应 data/README.md 的作业说明）：
  交付包里的 AFQMC 已经被三路 BERT + 三个基线用过了；LCQMC（通用口语问句，30K 采样）
  和 BQ Corpus（银行金融问句，10K 采样）一条都没进过训练。本脚本就是把它们拉进训练，
  再回到 AFQMC validation 上评测，回答一个问题：
      「换个域训练，语义匹配能力还剩多少？」

三条实验臂（同一套训练配方，只换训练集）：
  afqmc  : data/afqmc/train.jsonl           34,334 对（域内基线，用来校准"满血"是多少）
  lcqmc  : data/lcqmc/train_sample_30k.jsonl 30,000 对（通用域，口语化）
  bq     : data/bq_corpus/train_sample_10k.jsonl 10,000 对（金融域，但银行/另一批标注）

为什么这样设计（三个关键点，报告里要写）：

1. **同配方、只换域**。层数/池化/lr/epoch/batch/seed/max_length 全部一致，
   唯一变量是"训练集来自哪个域"。否则比出来的差异说不清是域还是超参。

2. **checkpoint 按源域 dev 选，绝不碰目标域**。
   项目原配方是"在 AFQMC val 上每 epoch 选点 + 搜阈值 + 报指标"，三件事同一个集合，
   报告出来的数字是偏乐观的。跨域实验里如果还这么干，等于让模型提前看了 AFQMC 的标签，
   迁移能力就被高估了。所以这里：
     - 选 checkpoint：只看源域自己的 validation（lcqmc/validation 或 bq/validation）
     - 阈值 A（干净口径）：也在源域 dev 上搜，直接套到 AFQMC 上，**一个 AFQMC 标签都没用**
     - 阈值 B（乐观口径）：在 AFQMC val 上重搜，作为上界，用来和课程主表 0.6685 对齐
   两个口径都报，差值就是"阈值跨域漂移"的代价。

3. **AUC 是跨域对比的主指标**。
   Acc/F1 都依赖阈值，阈值一漂，数字就没法比。AUC 只依赖排序，不含阈值，
   能干净地回答"表示学得好不好、迁移过去还剩多少排序能力"。

工程上的两个 CPU 适配（不改数学结果）：
  - 句子只 tokenize 一次并缓存（PairRows），避免每个 epoch 重复分词；
  - 动态 padding（collate 时按 batch 内最长补齐）。因为 encode() 用的是
    **masked mean pooling**，pad 位不参与池化，所以结果与 padding="max_length" 完全一致，
    但 CPU 上少算 3~4 倍的无效 token。

使用方式（在 code/ 下执行）：
  python week08/train_transfer.py --src lcqmc
  python week08/train_transfer.py --src bq --epochs 3
  python week08/train_transfer.py --src afqmc --epochs 3          # 域内基线
  python week08/train_transfer.py --src lcqmc --target_curve       # 额外记目标域曲线

产物：
  outputs/checkpoints/homework_<src>_best.pt
  outputs/logs/homework_<src>_train.json / _steps.jsonl / _console.log
  outputs/logs/homework_<src>_eval.json         跨域评测（两套阈值口径）
  outputs/figures/homework_<src>_target_sim_dist.png
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak
from common.metrics import binary_metrics
from common.model import build_biencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path
from common.threshold import find_best_threshold

ROOT       = PROJECT_ROOT
DATA_DIR   = ROOT / "data"
CKPT_DIR   = ROOT / "outputs" / "checkpoints"
LOG_DIR    = ROOT / "outputs" / "logs"
FIG_DIR    = ROOT / "outputs" / "figures"
BERT_PATH  = resolve_model_path(BERT_MODEL_DIR)

# ── 三条实验臂：训练集 / 源域 dev / 说明 ──────────────────────────────────
SOURCES = {
    "afqmc": {
        "train": DATA_DIR / "afqmc" / "train.jsonl",
        "dev":   DATA_DIR / "afqmc" / "validation.jsonl",
        "desc":  "蚂蚁金融问句（域内基线；已被用过，仅作校准）",
    },
    "lcqmc": {
        "train": DATA_DIR / "lcqmc" / "train_sample_30k.jsonl",
        "dev":   DATA_DIR / "lcqmc" / "validation.jsonl",
        "desc":  "LCQMC 口语化通用问句（未使用过）",
    },
    "bq": {
        "train": DATA_DIR / "bq_corpus" / "train_sample_10k.jsonl",
        "dev":   DATA_DIR / "bq_corpus" / "validation.jsonl",
        "desc":  "BQ Corpus 银行金融问句（未使用过）",
    },
}

# 目标域固定为 AFQMC validation（课程统一评测集）
TARGET = DATA_DIR / "afqmc" / "validation.jsonl"


# ══════════════════════════════════════════════════════════════════════════
# 数据：一次性 tokenize + 动态 padding
# ══════════════════════════════════════════════════════════════════════════

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows, n: int, seed: int = 42) -> list[dict]:
    """按正负比分层抽样 n 条（不能直接取前 n 条：数据是按标签排序过的话会全是一个类）。"""
    if n <= 0 or len(rows) <= n:
        return rows
    rng = random.Random(seed)
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    ratio = len(pos) / len(rows)
    n_pos = min(int(n * ratio), len(pos))
    n_neg = min(n - n_pos, len(neg))
    picked = rng.sample(pos, n_pos) + rng.sample(neg, n_neg)
    rng.shuffle(picked)
    return picked


class PairRows(Dataset):
    """句对数据集：tokenize 只做一次，返回变长 list，交给 collate 动态补齐。"""

    def __init__(self, rows, tokenizer, max_length: int, name: str = ""):
        self.rows = rows
        self.enc = []
        for r in rows:
            a = tokenizer(r["sentence1"], truncation=True, max_length=max_length)["input_ids"]
            b = tokenizer(r["sentence2"], truncation=True, max_length=max_length)["input_ids"]
            self.enc.append((a, b, int(r["label"])))
        self.name = name
        if name:
            n_pos = sum(1 for _, _, y in self.enc if y == 1)
            lens = [len(a) + len(b) for a, b, _ in self.enc]
            print(f"  {name:<22} {len(self.enc):>7,} 对  正例 {n_pos/len(self.enc)*100:>5.1f}%  "
                  f"句对 token p50/p95 = {np.percentile(lens, 50):.0f}/{np.percentile(lens, 95):.0f}")

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, i):
        return self.enc[i]


def make_collate(pad_id: int):
    """把变长句对补齐成 batch；token_type_ids 恒 0（单句输入就是段 0）。"""
    def collate(batch):
        max_a = max(len(a) for a, _, _ in batch)
        max_b = max(len(b) for _, b, _ in batch)
        bs = len(batch)
        ids_a = torch.full((bs, max_a), pad_id, dtype=torch.long)
        ids_b = torch.full((bs, max_b), pad_id, dtype=torch.long)
        att_a = torch.zeros((bs, max_a), dtype=torch.long)
        att_b = torch.zeros((bs, max_b), dtype=torch.long)
        labels = torch.zeros(bs, dtype=torch.long)
        for i, (a, b, y) in enumerate(batch):
            ids_a[i, :len(a)] = torch.tensor(a)
            ids_b[i, :len(b)] = torch.tensor(b)
            att_a[i, :len(a)] = 1
            att_b[i, :len(b)] = 1
            labels[i] = y
        zeros_a = torch.zeros_like(ids_a)
        zeros_b = torch.zeros_like(ids_b)
        return {
            "a": {"input_ids": ids_a, "attention_mask": att_a, "token_type_ids": zeros_a},
            "b": {"input_ids": ids_b, "attention_mask": att_b, "token_type_ids": zeros_b},
            "label": labels,
        }
    return collate


def build_loader(rows, tokenizer, max_length, batch_size, shuffle, name="", pad_id=0):
    ds = PairRows(rows, tokenizer, max_length, name=name)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=make_collate(pad_id)), ds


# ── 三元组：为 TripletLoss 臂准备等预算的数据 ────────────────────────────

class TripletRows(Dataset):
    """
    (anchor, positive, negative) 数据集，tokenize 一次 + 动态 padding。

    与 common/data.py 的 TripletDataset 的差别（为了「等预算」）：
      课程版是「每个正例对生成一条三元组」，条数 = 正例数（6,000 采样里只有 ~1,848 条），
      于是 Triplet 臂的步数只有 Cosine 臂的 1/3，两条臂比出来的差异说不清是 loss 还是预算。
      这里改成「循环采样正例 + 每条重新采一个负例」，凑满与 Cosine 臂相同的条数，
      顺带拿到更丰富的负例覆盖（负例优先取同一 anchor 的 label=0 对，否则从全局负例池抽）。
    """

    def __init__(self, rows, tokenizer, max_length, n_total, seed=42):
        rng = random.Random(seed)
        pos_pairs = [(r["sentence1"], r["sentence2"]) for r in rows if r["label"] == 1]
        neg_pool = [s for r in rows if r["label"] == 0 for s in (r["sentence1"], r["sentence2"])]
        neg_by_anchor = defaultdict(list)
        for r in rows:
            if r["label"] == 0:
                neg_by_anchor[r["sentence1"]].append(r["sentence2"])
                neg_by_anchor[r["sentence2"]].append(r["sentence1"])
        if not pos_pairs or not neg_pool:
            raise ValueError(f"无法构造三元组：正例 {len(pos_pairs)}，负例句 {len(neg_pool)}")

        self.tokenizer = tokenizer
        self.max_length = max_length
        self._enc = []
        for i in range(n_total):
            a, p = pos_pairs[i % len(pos_pairs)]
            cand = neg_by_anchor.get(a)
            if cand and rng.random() < 0.5:
                n = rng.choice(cand)
            else:
                n = rng.choice(neg_pool)
                guard = 0
                while n in (a, p) and guard < 20:
                    n = rng.choice(neg_pool)
                    guard += 1
            self._enc.append(tuple(
                tokenizer(x, truncation=True, max_length=max_length)["input_ids"]
                for x in (a, p, n)))

    def __len__(self):
        return len(self._enc)

    def __getitem__(self, i):
        return self._enc[i]


def make_tri_collate(pad_id: int):
    """三路（anchor/positive/negative）动态补齐。"""
    def collate(batch):
        seqs = list(zip(*batch))                    # 3 组，每组一个 batch 的 id 列表
        out = {}
        for key, group in zip(("a", "p", "n"), seqs):
            max_len = max(len(x) for x in group)
            ids = torch.full((len(group), max_len), pad_id, dtype=torch.long)
            mask = torch.zeros((len(group), max_len), dtype=torch.long)
            for i, x in enumerate(group):
                ids[i, :len(x)] = torch.tensor(x)
                mask[i, :len(x)] = 1
            out[key] = {"input_ids": ids, "attention_mask": mask,
                        "token_type_ids": torch.zeros_like(ids)}
        return out
    return collate


def build_triplet_loader(rows, tokenizer, max_length, batch_size, n_total, seed=42):
    ds = TripletRows(rows, tokenizer, max_length, n_total, seed=seed)
    print(f"  triplet                   {len(ds):>7,} 三元组"
          f"（等预算：与 Cosine 臂同条数；正例循环 + 每条重采负例）")
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0,
                      collate_fn=make_tri_collate(tokenizer.pad_token_id)), ds


# ══════════════════════════════════════════════════════════════════════════
# 评分 / 指标
# ══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_sims(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """跑一遍数据集，收集每对的余弦相似度与标签（不搜阈值，阈值由调用方决定）。"""
    model.eval()
    sims, labels = [], []
    for batch in loader:
        ea = model.encode(**{k: v.to(device) for k, v in batch["a"].items()})
        eb = model.encode(**{k: v.to(device) for k, v in batch["b"].items()})
        sims.extend(F.cosine_similarity(ea, eb, dim=-1).cpu().tolist())
        labels.extend(batch["label"].tolist())
    return np.asarray(sims), np.asarray(labels)


def metrics_at(sims, labels, thr: float) -> dict:
    """固定阈值下的三件套 + AUC。"""
    preds = (np.asarray(sims) >= thr).astype(int)
    m = binary_metrics(labels, preds)
    try:
        m["auc"] = float(roc_auc_score(labels, sims))
    except ValueError:
        m["auc"] = float("nan")
    m["threshold"] = float(thr)
    return m


def _fmt(m: dict) -> str:
    return (f"Acc {m['accuracy']:.4f}  F1(w) {m['f1']:.4f}  "
            f"F1(pos) {m['f1_pos']:.4f}  AUC {m['auc']:.4f}  thr {m['threshold']:.2f}")


# ══════════════════════════════════════════════════════════════════════════
# 可视化（中文字体：直接找系统字体，避免 common/metrics.py 里那种方框）
# ══════════════════════════════════════════════════════════════════════════

def get_cn_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc"):
        p = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / name
        if p.exists():
            try:
                return fm.FontProperties(fname=str(p))
            except Exception:
                pass
    from matplotlib.font_manager import FontProperties
    return FontProperties()


def plot_target_dist(sims, labels, thr_src, thr_tgt, save_path: Path, title: str):
    import matplotlib.pyplot as plt
    fp = get_cn_font()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.asarray(sims)[np.asarray(labels) == 1], bins=50, alpha=0.6,
            label=f"正样本 (n={int((np.asarray(labels)==1).sum())})", color="#2196F3", density=True)
    ax.hist(np.asarray(sims)[np.asarray(labels) == 0], bins=50, alpha=0.6,
            label=f"负样本 (n={int((np.asarray(labels)==0).sum())})", color="#F44336", density=True)
    ax.axvline(thr_src, color="black", linestyle="--", linewidth=1.5,
               label=f"源域阈值 = {thr_src:.2f}")
    ax.axvline(thr_tgt, color="green", linestyle=":", linewidth=1.5,
               label=f"目标域最优阈值 = {thr_tgt:.2f}")
    ax.set_xlabel("余弦相似度", fontproperties=fp)
    ax.set_ylabel("密度", fontproperties=fp)
    ax.set_title(title, fontproperties=fp)
    ax.legend(prop=fp, fontsize=8)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  图表 → {save_path}")


# ══════════════════════════════════════════════════════════════════════════
# 训练
# ══════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, scheduler, device, epoch, total_epochs,
                    margin, grad_accum, logger=None, loss_kind="cosine"):
    model.train()
    total_loss, total_n = 0.0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [{model.tag}]",
                leave=False, disable=None)
    for step, batch in enumerate(pbar):
        if loss_kind == "triplet":
            ea = model.encode(**{k: v.to(device) for k, v in batch["a"].items()})
            ep = model.encode(**{k: v.to(device) for k, v in batch["p"].items()})
            en = model.encode(**{k: v.to(device) for k, v in batch["n"].items()})
            # encode() 已 L2 归一化，欧氏距离与余弦距离单调相关（与课程主实验一致）
            loss = F.triplet_margin_loss(ea, ep, en, margin=margin)
            bs = ea.size(0)
        else:
            ba = {k: v.to(device) for k, v in batch["a"].items()}
            bb = {k: v.to(device) for k, v in batch["b"].items()}
            labels = batch["label"].to(device)
            ea, eb = model(ba, bb)
            cos_target = labels.float() * 2 - 1          # 0/1 → -1/+1
            loss = F.cosine_embedding_loss(ea, eb, cos_target, margin=margin)
            bs = labels.size(0)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * bs
        total_n += bs
        pbar.set_postfix(loss=f"{total_loss/total_n:.4f}")

        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])
    return total_loss / max(total_n, 1)


def parse_args():
    ap = argparse.ArgumentParser(description="跨域迁移：非 AFQMC 数据集训练 + AFQMC 评测")
    ap.add_argument("--src", default="lcqmc", choices=list(SOURCES),
                    help="训练集来自哪个域（afqmc=域内基线，lcqmc/bq=未使用过的数据集）")
    ap.add_argument("--loss", default="cosine", choices=["cosine", "triplet"],
                    help="CosineEmbeddingLoss 或 TripletLoss（triplet 会自动构造等预算三元组）")
    ap.add_argument("--bert_path", default=str(BERT_PATH), type=str)
    ap.add_argument("--num_hidden_layers", default=4, type=int)
    ap.add_argument("--pool", default="mean", choices=["cls", "mean", "max"])
    ap.add_argument("--epochs", default=3, type=int)
    ap.add_argument("--batch_size", default=32, type=int,
                    help="CPU 上 64 往往更快（线程利用率更高）")
    ap.add_argument("--max_length", default=64, type=int)
    ap.add_argument("--lr", default=2e-5, type=float)
    ap.add_argument("--warmup_ratio", default=0.1, type=float)
    ap.add_argument("--grad_accum", default=1, type=int)
    ap.add_argument("--margin", default=0.3, type=float)
    ap.add_argument("--limit_train", default=0, type=int,
                    help="只取源域训练集 N 条（0=全量，分层采样）。跨域对照实验要求三臂同预算")
    ap.add_argument("--dev_limit", default=2000, type=int,
                    help="源域 dev 只取 N 条做选点/定阈值（0=全量）；默认 2,000，省下的时间给训练")
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--log_every", default=50, type=int)
    ap.add_argument("--torch_threads", default=0, type=int,
                    help="CPU 线程数（0=用 torch 默认；8 核机器可试 8）")
    ap.add_argument("--target_curve", action="store_true",
                    help="每个 epoch 也在目标域上算一遍（多花时间，换迁移曲线）")
    ap.add_argument("--tag", default="", type=str, help="输出后缀，避免覆盖")
    return ap.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    src_cfg = SOURCES[args.src]
    suffix = f"_{args.tag}" if args.tag else ""
    method = f"homework_{args.src}{suffix}"

    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    reset_gpu_peak()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}  torch 线程 {torch.get_num_threads()}")
    print(f"实验臂: {args.src} —— {src_cfg['desc']}")
    print(f"训练集: {src_cfg['train']}")
    print(f"源域 dev: {src_cfg['dev']}")
    print(f"目标域 : {TARGET}（AFQMC validation，只用于最终评测）")

    # ── 数据 ─────────────────────────────────────────────────────────────
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    pad_id = tokenizer.pad_token_id

    train_rows = load_jsonl(src_cfg["train"])
    if args.limit_train:
        n0 = len(train_rows)
        train_rows = stratified_sample(train_rows, args.limit_train, args.seed)
        print(f"  [limit_train] 分层采样 {n0:,} → {len(train_rows):,} 条"
              f"（正例占比 {np.mean([r['label'] for r in train_rows])*100:.1f}%，与原集一致）")

    print("\n构建 DataLoader ...")
    if args.loss == "triplet":
        train_loader, train_ds = build_triplet_loader(
            train_rows, tokenizer, args.max_length, args.batch_size,
            n_total=len(train_rows), seed=args.seed)
    else:
        train_loader, train_ds = build_loader(train_rows, tokenizer, args.max_length,
                                              args.batch_size, True, name="train",
                                              pad_id=pad_id)
    dev_rows = load_jsonl(src_cfg["dev"])
    if args.dev_limit and len(dev_rows) > args.dev_limit:
        n0 = len(dev_rows)
        dev_rows = stratified_sample(dev_rows, args.dev_limit, args.seed)
        print(f"  [dev_limit] 源域 dev 分层采样 {n0:,} → {len(dev_rows):,} 条"
              f"（只为选点/定阈值，省时间）")
    dev_loader, dev_ds = build_loader(dev_rows, tokenizer, args.max_length,
                                      64, False, name="source dev", pad_id=pad_id)
    tgt_rows = load_jsonl(TARGET)
    tgt_loader, tgt_ds = build_loader(tgt_rows, tokenizer, args.max_length, 64, False,
                                      name="target(AFQMC val)", pad_id=pad_id)

    # ── 模型 / 优化器 ────────────────────────────────────────────────────
    print("\n构建模型 ...")
    model = build_biencoder(bert_path=args.bert_path, pool=args.pool,
                            num_hidden_layers=args.num_hidden_layers).to(device)
    model.tag = args.src
    logger.params = count_params(model)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(len(train_loader) * args.epochs // args.grad_accum, 1)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"总步数 {total_steps}（warmup {warmup_steps}）  batch {args.batch_size}  "
          f"max_length {args.max_length}")

    ckpt_path = CKPT_DIR / f"homework_{args.src}{suffix}_best.pt"
    best_dev_f1, best_epoch, best_thr = -1.0, 0, 0.5
    curve = []

    t_all = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device,
                                     epoch, args.epochs, args.margin, args.grad_accum, logger,
                                     loss_kind=args.loss)
        train_s = time.time() - t0

        # 源域 dev：选 checkpoint 与阈值的唯一依据（不碰目标域）
        dev_sims, dev_labels = collect_sims(model, dev_loader, device)
        dev_thr = find_best_threshold(dev_sims, dev_labels)
        dev_m = metrics_at(dev_sims, dev_labels, dev_thr)

        row = {"epoch": epoch, "train_loss": train_loss, "train_time_s": train_s,
               "dev_thr": dev_thr, **{f"dev_{k}": v for k, v in dev_m.items()}}
        msg = (f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f} | "
               f"源域 dev: {_fmt(dev_m)} | {train_s:.0f}s")

        # 可选：目标域曲线（用源域阈值套，保持"不用目标标签"的干净口径）
        if args.target_curve:
            tgt_sims, tgt_labels = collect_sims(model, tgt_loader, device)
            tgt_m = metrics_at(tgt_sims, tgt_labels, dev_thr)
            row.update({f"tgt_at_dev_thr_{k}": v for k, v in tgt_m.items()})
            msg += f"\n           目标域(AFQMC)@{dev_thr:.2f}: {_fmt(tgt_m)}"

        print(msg)
        curve.append(row)
        logger.log_epoch(epoch=epoch, train_loss=train_loss, epoch_time_s=train_s,
                         val_acc=dev_m["accuracy"], val_f1_weighted=dev_m["f1"],
                         val_f1_pos=dev_m["f1_pos"],
                         extra={"dev_threshold": round(float(dev_thr), 4),
                                "dev_auc": round(float(dev_m["auc"]), 4)})

        if dev_m["f1"] > best_dev_f1:
            best_dev_f1, best_epoch, best_thr = dev_m["f1"], epoch, dev_thr
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "threshold": float(dev_thr),          # 源域阈值
                "dev_acc": dev_m["accuracy"], "dev_f1": dev_m["f1"],
                "dev_f1_pos": dev_m["f1_pos"], "dev_auc": dev_m["auc"],
                "src": args.src, "args": vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优（按源域 F1(w)）→ {ckpt_path.parent.name}/{ckpt_path.name}"
                  f"  dev_f1={dev_m['f1']:.4f} thr={dev_thr:.2f}")

    train_total = time.time() - t_all

    # ── 最终：目标域两套阈值口径 ─────────────────────────────────────────
    print(f"\n{'='*78}")
    print(f"跨域评测：{args.src} 训练 → AFQMC validation 评测")
    print(f"{'='*78}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    thr_src = float(ckpt["threshold"])

    tgt_sims, tgt_labels = collect_sims(model, tgt_loader, device)
    m_src_thr = metrics_at(tgt_sims, tgt_labels, thr_src)      # 干净口径：不用目标标签
    thr_tgt = find_best_threshold(tgt_sims, tgt_labels)        # 上界：在目标域上搜
    m_tuned = metrics_at(tgt_sims, tgt_labels, thr_tgt)

    # 口径 C：先验对齐 —— 只知道"目标域正例占比"，不用任何逐条标签。
    # 做法是把源域分数的分位点切成与目标域正例率一致的切点（domain adaptation 里常见的 prior shift 修正）。
    # 为什么值得单独算：它比"照搬源域阈值"稳得多，又不像口径 B 那样偷看答案。
    tgt_prior = float((tgt_labels == 1).mean())
    thr_prior = float(np.quantile(tgt_sims, 1.0 - tgt_prior))
    m_prior = metrics_at(tgt_sims, tgt_labels, thr_prior)

    # 基线参照：全判负例（AFQMC 负例 69%）
    neg_rate = float((tgt_labels == 0).mean())

    print(f"最优 epoch {best_epoch}（按源域 dev F1(w) 选）")
    print(f"\n[口径 A · 干净] 阈值 {thr_src:.2f} 来自源域 dev，AFQMC 标签一个没用：")
    print(f"    Acc {m_src_thr['accuracy']:.4f}  F1(w) {m_src_thr['f1']:.4f}  "
          f"F1(pos) {m_src_thr['f1_pos']:.4f}  AUC {m_src_thr['auc']:.4f}")
    print(f"[口径 B · 上界] 在 AFQMC val 上重搜阈值 {thr_tgt:.2f}（偏乐观，仅作上界/对齐课程数字）：")
    print(f"    Acc {m_tuned['accuracy']:.4f}  F1(w) {m_tuned['f1']:.4f}  "
          f"F1(pos) {m_tuned['f1_pos']:.4f}  AUC {m_tuned['auc']:.4f}")
    print(f"[口径 C · 先验] 只对齐目标域正例率 {tgt_prior*100:.1f}% → 阈值 {thr_prior:.2f}"
          f"（不用逐条标签，工程上最常用）：")
    print(f"    Acc {m_prior['accuracy']:.4f}  F1(w) {m_prior['f1']:.4f}  "
          f"F1(pos) {m_prior['f1_pos']:.4f}  AUC {m_prior['auc']:.4f}")
    print(f"[参考] 全判不相似：Acc {neg_rate:.4f} / F1(w) {neg_rate:.4f} / F1(pos) 0.0000")
    print(f"[阈值漂移] 源域 {thr_src:.2f} → 目标域最优 {thr_tgt:.2f}（差 {thr_tgt-thr_src:+.2f}）")

    plot_target_dist(tgt_sims, tgt_labels, thr_src, thr_tgt,
                     FIG_DIR / f"homework_{args.src}{suffix}_target_sim_dist.png",
                     f"{args.src} 训练 → AFQMC val 相似度分布（epoch {best_epoch}）")

    # ── 落盘 ─────────────────────────────────────────────────────────────
    eval_doc = {
        "method": method,
        "experiment": "cross_domain_transfer",
        "source": {
            "name": args.src,
            "desc": src_cfg["desc"],
            "train_file": str(src_cfg["train"].relative_to(ROOT)),
            "n_train": len(train_rows),
            "pos_rate_train": round(float(np.mean([r["label"] for r in train_rows])), 4),
            "dev_file": str(src_cfg["dev"].relative_to(ROOT)),
            "n_dev": len(dev_ds),
            "best_epoch": best_epoch,
            "best_dev_f1_weighted": round(float(best_dev_f1), 6),
            "threshold_from_dev": round(float(thr_src), 4),
        },
        "target": {
            "name": "afqmc/validation",
            "n": int(len(tgt_labels)),
            "pos_rate": round(float((tgt_labels == 1).mean()), 4),
        },
        "recipe": {
            "model": f"BiEncoder(bert-base-chinese, {args.num_hidden_layers} layers, pool={args.pool})",
            "loss": (f"TripletLoss(margin={args.margin})" if args.loss == "triplet"
                     else f"CosineEmbeddingLoss(margin={args.margin})"),
            "epochs": args.epochs, "batch_size": args.batch_size,
            "max_length": args.max_length, "lr": args.lr,
            "warmup_ratio": args.warmup_ratio, "seed": args.seed,
        },
        "metrics_source_threshold": {k: round(float(v), 6) for k, v in m_src_thr.items()},
        "metrics_target_tuned_threshold": {k: round(float(v), 6) for k, v in m_tuned.items()},
        "metrics_prior_threshold": {k: round(float(v), 6) for k, v in m_prior.items()},
        "threshold_shift": round(float(thr_tgt - thr_src), 4),
        "baseline_all_negative": {"accuracy": round(neg_rate, 6),
                                  "f1_weighted": round(neg_rate, 6), "f1_pos": 0.0},
        "curve": curve,
        "train_total_s": round(train_total, 1),
        "peak_gpu_mb": peak_gpu_mb(),
        "ckpt": str(ckpt_path.relative_to(ROOT)),
    }
    eval_path = LOG_DIR / f"{method}_eval.json"
    eval_path.write_text(json.dumps(eval_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # 目标域逐对分数留给报告画图（4,316 条，约 40 KB）
    np.savez_compressed(LOG_DIR / f"{method}_target_scores.npz",
                        sims=np.asarray(tgt_sims, dtype=np.float32),
                        labels=np.asarray(tgt_labels, dtype=np.int8))

    logger.finalize(
        train_elapsed_s=round(train_total, 1),
        best_epoch=best_epoch,
        best_dev_f1=round(float(best_dev_f1), 4),
        threshold_from_dev=round(float(thr_src), 4),
        target_f1_weighted_at_dev_thr=round(float(m_src_thr["f1"]), 4),
        target_f1_pos_at_dev_thr=round(float(m_src_thr["f1_pos"]), 4),
        target_auc=round(float(m_src_thr["auc"]), 4),
        target_f1_weighted_tuned=round(float(m_tuned["f1"]), 4),
        ckpt=str(ckpt_path),
        peak_gpu_mb=peak_gpu_mb(),
    )
    print(f"\n评测结果 → {eval_path.relative_to(ROOT)}")
    print(f"checkpoint → {ckpt_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
