# -*- coding: utf-8 -*-
"""
统一评测脚本（第八周作业）：给任意 checkpoint 在任意数据集上出同一套指标

和课程里的 biencoder/evaluate.py、crossencoder/evaluate.py 有什么不同：
  1. 两个范式共用同一个入口 —— 表格里每一行都走同一个函数，口径不会漂；
  2. 同时记录「checkpoint 里存的阈值」和「在本集重搜的阈值」——
     两者之差就是**阈值漂移**，这是本作业要量化的核心现象之一；
  3. 顺带测推理吞吐（句/秒、对/秒），用来说明 Bi vs Cross 的效率差；
  4. 结果落成独立 JSON（每次评测一个文件），方便后面 collect 汇总。

用法（在 code/ 目录下）：
  python exp/evaluate.py --kind biencoder --ckpt outputs/checkpoints/biencoder_cosine_lcqmc_bert_best.pt \
      --bert_path models/bert-base-chinese --data_dir data/lcqmc --split test \
      --out outputs/exp/eval/bi_cosine__lcqmc_bert__test.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import BertTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import CrossEncoderDataset, PairDataset
from common.metrics import binary_metrics
from common.model import build_biencoder, build_crossencoder
from common.threshold import find_best_threshold


def load_rows(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def paired_loader(ds, bs=64):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)


@torch.no_grad()
def score_biencoder(model, loader, device):
    """返回 (sims, labels, seconds, n_sentences)"""
    model.eval()
    sims, labels = [], []
    t0 = time.time()
    n_sent = 0
    for batch in loader:
        a = {k: batch[f"{k}_a"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        b = {k: batch[f"{k}_b"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        ea, eb = model(a, b)
        sims.extend(F.cosine_similarity(ea, eb, dim=-1).cpu().tolist())
        labels.extend(batch["label"].tolist())
        n_sent += 2 * ea.size(0)
    return np.array(sims), np.array(labels), time.time() - t0, n_sent


@torch.no_grad()
def score_crossencoder(model, loader, device):
    model.eval()
    probs, labels = [], []
    t0 = time.time()
    n_pairs = 0
    for batch in loader:
        logits = model(batch["input_ids"].to(device),
                       batch["attention_mask"].to(device),
                       batch["token_type_ids"].to(device)).float()
        probs.extend(F.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        labels.extend(batch["label"].tolist())
        n_pairs += logits.size(0)
    return np.array(probs), np.array(labels), time.time() - t0, n_pairs


def auc_safe(labels, scores):
    from sklearn.metrics import roc_auc_score
    try:
        return float(roc_auc_score(labels, scores))
    except ValueError:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["biencoder", "crossencoder"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bert_path", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_scores", action="store_true",
                    help="把逐对分数存成 .npz（画分布图 / 做阈值漂移分析用）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)

    data_path = Path(args.data_dir) / f"{args.split}.jsonl"
    if args.kind == "biencoder":
        model = build_biencoder(args.bert_path, pool=saved.get("pool", "mean"),
                                num_hidden_layers=saved.get("num_hidden_layers")).to(device)
        model.load_state_dict(ckpt["state_dict"])
        ds = PairDataset(data_path, tokenizer, saved.get("max_length", 64))
        sims, labels, sec, n_sent = score_biencoder(model, paired_loader(ds, args.batch_size), device)
        ckpt_thr = float(ckpt.get("threshold", 0.5))
        best_thr = find_best_threshold(sims, labels)
        preds_ckpt = (sims >= ckpt_thr).astype(int)
        preds_best = (sims >= best_thr).astype(int)
        m_ckpt = binary_metrics(labels, preds_ckpt)
        m_best = binary_metrics(labels, preds_best)
        scores_for_auc = sims
        extra = {
            "threshold_ckpt": round(ckpt_thr, 4),
            "threshold_researched": round(float(best_thr), 4),
            "threshold_shift": round(float(best_thr) - ckpt_thr, 4),
            "metrics_at_ckpt_threshold": {k: round(v, 6) for k, v in m_ckpt.items()},
            "metrics_at_researched_threshold": {k: round(v, 6) for k, v in m_best.items()},
            "sentences_per_s": round(n_sent / max(sec, 1e-9), 1),
        }
        # 主口径：用 checkpoint 阈值（不许在评测集上偷看答案）
        metrics = {k: round(v, 6) for k, v in m_ckpt.items()}
        metrics["threshold"] = round(ckpt_thr, 4)
        n_samples = len(ds)
    else:
        model = build_crossencoder(args.bert_path,
                                   num_hidden_layers=saved.get("num_hidden_layers")).to(device)
        model.load_state_dict(ckpt["state_dict"])
        ds = CrossEncoderDataset(data_path, tokenizer, saved.get("max_length", 128))
        probs, labels, sec, n_pairs = score_crossencoder(model, paired_loader(ds, args.batch_size), device)
        preds = (probs >= 0.5).astype(int)
        m = binary_metrics(labels, preds)
        metrics = {k: round(v, 6) for k, v in m.items()}
        metrics["threshold"] = 0.5
        scores_for_auc = probs
        extra = {"pairs_per_s": round(n_pairs / max(sec, 1e-9), 1)}
        n_samples = len(ds)

    metrics["auc"] = round(auc_safe(labels, scores_for_auc), 6)
    metrics["n_samples"] = n_samples
    metrics["pos_ratio"] = round(float(labels.mean()), 4) if len(labels) else 0.0
    metrics["pred_pos_ratio"] = round(float(preds.mean() if args.kind == "crossencoder" else preds_ckpt.mean()), 4)

    out = {
        "kind": args.kind,
        "ckpt": str(Path(args.ckpt).resolve()),
        "ckpt_args": {k: saved.get(k) for k in
                      ("loss", "pool", "max_length", "num_hidden_layers", "epochs",
                       "batch_size", "lr", "seed", "tag", "select_metric")},
        "data_dir": str(Path(args.data_dir).resolve()),
        "split": args.split,
        "metrics": metrics,
        **extra,
        "env": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
    }

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_scores:
        np.savez_compressed(outp.with_suffix(".npz"),
                            scores=scores_for_auc.astype(np.float32),
                            labels=labels.astype(np.int8))

    print(f"[{args.kind}] {Path(args.data_dir).name}/{args.split}  n={n_samples:,}  "
          f"Acc={metrics['accuracy']:.4f}  F1w={metrics['f1']:.4f}  "
          f"F1pos={metrics['f1_pos']:.4f}  AUC={metrics['auc']:.4f}  "
          f"thr={metrics['threshold']:.2f}")
    if args.kind == "biencoder":
        print(f"          阈值漂移: checkpoint {extra['threshold_ckpt']:.2f} → 本集重搜 "
              f"{extra['threshold_researched']:.2f} ({extra['threshold_shift']:+.2f})")
    try:
        shown = outp.resolve().relative_to(ROOT.resolve())
    except ValueError:
        shown = outp
    print(f"          → {shown}")


if __name__ == "__main__":
    main()
