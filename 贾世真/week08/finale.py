# -*- coding: utf-8 -*-
"""补跑第6组(BQ CrossEncoder) + 汇总全部6组结果 + 出图"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys, json, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

COURSE_CODE = Path("/Users/really/Downloads/八斗学院资料/week8-文本匹配/code")
sys.path.insert(0, str(COURSE_CODE))
from common.data import load_jsonl
from common.model import CrossEncoder, BiEncoder

DATA_ROOT = COURSE_CODE / "data"
import glob
_rbt3_dirs = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--hfl--rbt3/snapshots/*"))
RBT3_PATH = _rbt3_dirs[0] if _rbt3_dirs else "hfl/rbt3"
EVAL_PATH = DATA_ROOT / "afqmc" / "validation.jsonl"
OUTPUT_DIR = Path("/Users/really/WorkBuddy/2026-10-11-16-38-08/week08作业结果")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 2
BATCH_SIZE = 64
MAX_LENGTH_BI = 32
MAX_LENGTH_CROSS = 64
LR = 2e-5
WARMUP_RATIO = 0.1
NUM_HIDDEN_LAYERS = 3
DEVICE = torch.device("cpu")

import random; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def preprocess_bi(tokenizer, rows, max_length):
    enc_a = tokenizer([r["sentence1"] for r in rows], max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    enc_b = tokenizer([r["sentence2"] for r in rows], max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    from torch.utils.data import TensorDataset
    return TensorDataset(enc_a["input_ids"], enc_a["attention_mask"], enc_a["token_type_ids"],
                         enc_b["input_ids"], enc_b["attention_mask"], enc_b["token_type_ids"], labels)

def preprocess_cross(tokenizer, rows, max_length):
    from torch.utils.data import TensorDataset
    enc = tokenizer([r["sentence1"] for r in rows], [r["sentence2"] for r in rows],
                    max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    return TensorDataset(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"], labels)

def eval_biencoder(model, loader, n_thresholds=101):
    model.eval()
    all_sims, all_labels = [], []
    with torch.no_grad():
        for ids_a, mask_a, ttids_a, ids_b, mask_b, ttids_b, labels in loader:
            emb_a = model.encode(input_ids=ids_a, attention_mask=mask_a, token_type_ids=ttids_a)
            emb_b = model.encode(input_ids=ids_b, attention_mask=mask_b, token_type_ids=ttids_b)
            sims = (emb_a * emb_b).sum(dim=-1).numpy()
            all_sims.extend(sims); all_labels.extend(labels.numpy())
    all_sims = np.array(all_sims); all_labels = np.array(all_labels)
    best_f1, best_thr, best_acc, best_f1w, best_f1p = 0, 0.5, 0, 0, 0
    for thr in np.linspace(0, 1, n_thresholds):
        preds = (all_sims >= thr).astype(int)
        f1p = f1_score(all_labels, preds, pos_label=1, zero_division=0)
        if f1p > best_f1:
            best_f1 = f1p; best_thr = float(thr)
            best_acc = accuracy_score(all_labels, preds)
            best_f1w = f1_score(all_labels, preds, average="weighted", zero_division=0)
            best_f1p = f1p
    return {"accuracy": best_acc, "f1_weighted": best_f1w, "f1_pos": best_f1p, "threshold": best_thr}

def eval_crossencoder(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for ids, mask, ttids, labels in loader:
            logits = model(ids, mask, ttids)
            all_preds.extend(logits.argmax(dim=-1).numpy()); all_labels.extend(labels.numpy())
    all_preds = np.array(all_preds); all_labels = np.array(all_labels)
    return {"accuracy": accuracy_score(all_labels, all_preds),
            "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
            "f1_pos": f1_score(all_labels, all_preds, pos_label=1, zero_division=0),
            "threshold": None}

def train_cross(bert_path, train_rows, eval_ds, tokenizer, tag):
    print(f"\n{'='*60}\n训练 CrossEncoder | {tag}\n{'='*60}", flush=True)
    train_rows = train_rows[:1500]
    train_ds = preprocess_cross(tokenizer, train_rows, MAX_LENGTH_CROSS)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = CrossEncoder(bert_path, dropout=0.1, num_hidden_layers=NUM_HIDDEN_LAYERS).to(DEVICE)
    print(f"参数量: {sum(p.numel() for p in model.parameters())/1e6:.1f}M | train: {len(train_ds)} | eval: 4316", flush=True)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * WARMUP_RATIO), total_steps)
    criterion = nn.CrossEntropyLoss()
    best_f1, best_epoch, best_metrics = 0, 0, None
    for epoch in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); total_loss, n = 0.0, 0; n_steps = len(train_loader)
        for step, (ids, mask, ttids, labels) in enumerate(train_loader, 1):
            logits = model(ids, mask, ttids)
            loss = criterion(logits, labels)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            total_loss += loss.item() * labels.size(0); n += labels.size(0)
            if step % 10 == 0 or step == n_steps:
                print(f"  [Cross E{epoch}] step {step}/{n_steps} loss={total_loss/n:.4f} {time.time()-t0:.0f}s", flush=True)
        metrics = eval_crossencoder(model, eval_loader)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{EPOCHS} | loss={total_loss/n:.4f} | Acc={metrics['accuracy']:.4f} F1w={metrics['f1_weighted']:.4f} F1正例={metrics['f1_pos']:.4f} | {elapsed:.0f}s", flush=True)
        if metrics["f1_pos"] > best_f1:
            best_f1 = metrics["f1_pos"]; best_epoch = epoch; best_metrics = metrics
    print(f"-> 最优 epoch={best_epoch} F1正例={best_f1:.4f}", flush=True)
    best_metrics["best_epoch"] = best_epoch; best_metrics["train_loss"] = total_loss / n; best_metrics["train_time_s"] = elapsed
    return best_metrics

def plot_results(results, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("W8 作业：数据集 x 模型对比（AFQMC val 4316 条同口径评测）", fontsize=14, fontweight="bold")
    metrics_list = ["accuracy", "f1_weighted", "f1_pos"]
    titles = ["Accuracy", "F1 (weighted)", "F1 (正例)"]
    colors_bi = ["#4E7D9E", "#7BA7C4", "#A8C8DE"]
    colors_cross = ["#D96C87", "#E89AB0", "#F0C0CC"]
    for ax, metric, title in zip(axes, metrics_list, titles):
        labels = [f"{r['dataset_short']}\n{r['model_short']}" for r in results]
        vals = [r[metric] for r in results]
        colors = [colors_bi[i % 3] if r["model_type"] == "biencoder" else colors_cross[i % 3]
                   for i, r in enumerate(results)]
        bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="#333", linewidth=0.5)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=12); ax.set_ylim(0, max(vals) * 1.15 + 0.01)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.4f}", ha="center", va="bottom", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(output_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"\n对比图已保存 -> {output_path}")

# ── 前5组结果（从日志提取） ──
results = [
    {"dataset": "afqmc", "dataset_short": "AFQMC", "model_type": "biencoder", "model_short": "Bi",
     "tag": "AFQMC金融域 + biencoder", "accuracy": 0.5199, "f1_weighted": 0.5250, "f1_pos": 0.5050,
     "threshold": 0.51, "best_epoch": 2, "train_loss": 0.2792, "train_time_s": 48},
    {"dataset": "afqmc", "dataset_short": "AFQMC", "model_type": "crossencoder", "model_short": "Cross",
     "tag": "AFQMC金融域 + crossencoder", "accuracy": 0.6763, "f1_weighted": 0.6079, "f1_pos": 0.1845,
     "threshold": None, "best_epoch": 2, "train_loss": 0.6266, "train_time_s": 49},
    {"dataset": "lcqmc", "dataset_short": "LCQMC", "model_type": "biencoder", "model_short": "Bi",
     "tag": "LCQMC通用域 + biencoder", "accuracy": 0.4245, "f1_weighted": 0.3920, "f1_pos": 0.4829,
     "threshold": 0.75, "best_epoch": 1, "train_loss": 0.2878, "train_time_s": 52},
    {"dataset": "lcqmc", "dataset_short": "LCQMC", "model_type": "crossencoder", "model_short": "Cross",
     "tag": "LCQMC通用域 + crossencoder", "accuracy": 0.5697, "f1_weighted": 0.5850, "f1_pos": 0.4319,
     "threshold": None, "best_epoch": 1, "train_loss": 0.6291, "train_time_s": 55},
    {"dataset": "bq", "dataset_short": "BQ", "model_type": "biencoder", "model_short": "Bi",
     "tag": "BQ通用域小样本 + biencoder", "accuracy": 0.4407, "f1_weighted": 0.4135, "f1_pos": 0.4916,
     "threshold": 0.68, "best_epoch": 2, "train_loss": 0.2907, "train_time_s": 66},
]

def main():
    print("补跑第6组：BQ + CrossEncoder", flush=True)
    tokenizer = BertTokenizer.from_pretrained(RBT3_PATH)
    eval_rows = load_jsonl(EVAL_PATH)
    eval_cross_ds = preprocess_cross(tokenizer, eval_rows, MAX_LENGTH_CROSS)
    bq_rows = load_jsonl(DATA_ROOT / "bq_corpus" / "train_sample_10k.jsonl")
    metrics = train_cross(RBT3_PATH, bq_rows, eval_cross_ds, tokenizer, "BQ通用域小样本 + crossencoder")
    metrics["dataset"] = "bq"; metrics["dataset_short"] = "BQ"
    metrics["model_type"] = "crossencoder"; metrics["model_short"] = "Cross"
    metrics["tag"] = "BQ通用域小样本 + crossencoder"
    results.append(metrics)

    print(f"\n{'='*60}\n全部6组实验完成\n{'='*60}", flush=True)

    # 汇总表
    print(f"\n{'数据集':<8} {'模型':<6} {'Acc':>8} {'F1(w)':>8} {'F1正例':>8} {'阈值':>6} {'epoch':>6}")
    print("-" * 60)
    for r in results:
        thr_str = f"{r['threshold']:.2f}" if r["threshold"] else "N/A"
        print(f"{r['dataset_short']:<8} {r['model_short']:<6} {r['accuracy']:>8.4f} {r['f1_weighted']:>8.4f} {r['f1_pos']:>8.4f} {thr_str:>6} {r['best_epoch']:>6}")

    # JSON
    results_path = OUTPUT_DIR / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存 -> {results_path}")

    # 出图
    plot_path = OUTPUT_DIR / "w8_compare.png"
    plot_results(results, plot_path)

    # 关键结论
    print(f"\n{'='*60}\n关键结论\n{'='*60}")
    afqmc_bi = next(r for r in results if r["dataset"] == "afqmc" and r["model_type"] == "biencoder")
    lcqmc_bi = next(r for r in results if r["dataset"] == "lcqmc" and r["model_type"] == "biencoder")
    bq_bi = next(r for r in results if r["dataset"] == "bq" and r["model_type"] == "biencoder")
    afqmc_cross = next(r for r in results if r["dataset"] == "afqmc" and r["model_type"] == "crossencoder")
    lcqmc_cross = next(r for r in results if r["dataset"] == "lcqmc" and r["model_type"] == "crossencoder")
    bq_cross = next(r for r in results if r["dataset"] == "bq" and r["model_type"] == "crossencoder")

    print(f"1. 域迁移损失（BiEncoder F1正例）:")
    print(f"   AFQMC(金融域基线): {afqmc_bi['f1_pos']:.4f}")
    print(f"   LCQMC(通用域->金融): {lcqmc_bi['f1_pos']:.4f} (delta={lcqmc_bi['f1_pos']-afqmc_bi['f1_pos']:+.4f})")
    print(f"   BQ(通用域小样本->金融): {bq_bi['f1_pos']:.4f} (delta={bq_bi['f1_pos']-afqmc_bi['f1_pos']:+.4f})")
    print(f"\n2. Bi vs Cross（AFQMC 基线）:")
    print(f"   Bi  Acc={afqmc_bi['accuracy']:.4f} F1正例={afqmc_bi['f1_pos']:.4f} 阈值={afqmc_bi['threshold']:.2f}")
    print(f"   Cross Acc={afqmc_cross['accuracy']:.4f} F1正例={afqmc_cross['f1_pos']:.4f}")
    print(f"\n3. 阈值漂移（BiEncoder）:")
    print(f"   AFQMC 阈值={afqmc_bi['threshold']:.2f} | LCQMC 阈值={lcqmc_bi['threshold']:.2f} | BQ 阈值={bq_bi['threshold']:.2f}")
    print(f"   -> 换训练数据必须重新搜阈值，不能套用")
    print(f"\n4. 不均衡陷阱:")
    neg_ratio = 1 - sum(r["label"] for r in eval_rows) / len(eval_rows)
    print(f"   AFQMC val 负例占比={neg_ratio:.1%}，全判负也有 Acc={neg_ratio:.4f}")
    print(f"   -> 只看 Acc 会被骗，必须看 F1(正例)")

if __name__ == "__main__":
    main()
