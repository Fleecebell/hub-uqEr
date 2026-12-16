# -*- coding: utf-8 -*-
"""
给 AFQMC 臂补一个「真正干净」的阈值：从训练集补集里搜，而不是用 AFQMC val

问题（这是读完代码才发现的坑）：
  train_transfer.py 的"干净口径"要求阈值来自**源域 dev**。对 lcqmc / bq 这没问题
  （它们的 dev 是各自的 validation）。但 afqmc 臂的源域 dev 就是 afqmc/validation —
  也就是**目标评测集本身**，于是它那一行的 Acc/F1 其实是在目标域上调过阈值的，不可比。

补法（不用重训）：
  AFQMC 训练集 34,334 条里只抽了 10,000 条（stratified, seed=42）参与训练，
  **剩下 24,334 条一条都没见过**。从补集里再分层抽 2,000 条当 hold-out dev，
  在它上面搜阈值 → 这个阈值与目标域完全无关，三臂才真正同口径。

用法（在 code/ 下执行，训练结束后）：
  python week08/eval_holdout.py --src afqmc

产物：
  把结果合并进 outputs/logs/homework_afqmc_eval.json 的 "metrics_holdout_threshold" 字段，
  并把 holdout 分数存成 npz（报告画图用）。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.model import build_biencoder
from common.metrics import binary_metrics
from common.model_paths import BERT_MODEL_DIR, resolve_model_path
from common.threshold import find_best_threshold
from sklearn.metrics import roc_auc_score
from transformers import BertTokenizer

from week08.train_transfer import (SOURCES, build_loader, collect_sims,
                                     load_jsonl, stratified_sample)

ROOT = PROJECT_ROOT
LOG_DIR = ROOT / "outputs" / "logs"
CKPT_DIR = ROOT / "outputs" / "checkpoints"


def metrics_at(sims, labels, thr):
    preds = (np.asarray(sims) >= thr).astype(int)
    m = binary_metrics(labels, preds)
    try:
        m["auc"] = float(roc_auc_score(labels, sims))
    except ValueError:
        m["auc"] = float("nan")
    m["threshold"] = float(thr)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description="用训练集补集重算 AFQMC 臂的干净阈值")
    ap.add_argument("--src", default="afqmc", choices=list(SOURCES))
    ap.add_argument("--tag", default="", type=str,
                    help="与训练时的 --tag 一致（例如 triplet / ce），用于定位产物文件名")
    ap.add_argument("--limit_train", default=10000, type=int,
                    help="必须与训练时一致，才能算出'哪些没被训过'")
    ap.add_argument("--holdout", default=2000, type=int, help="补集里抽多少条搜阈值")
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--bert_path", default=str(resolve_model_path(BERT_MODEL_DIR)), type=str)
    args = ap.parse_args()

    method = f"homework_{args.src}" + (f"_{args.tag}" if args.tag else "")
    eval_path = LOG_DIR / f"{method}_eval.json"
    ckpt_path = CKPT_DIR / f"{method}_best.pt"
    if not eval_path.exists() or not ckpt_path.exists():
        print(f"缺产物：{eval_path.name} / {ckpt_path.name}，先跑训练")
        return 1

    doc = json.loads(eval_path.read_text(encoding="utf-8"))

    # ── 还原"哪些训练样本被用过"，取补集 ────────────────────────────────
    all_rows = load_jsonl(SOURCES[args.src]["train"])
    used = stratified_sample(all_rows, args.limit_train, args.seed)
    used_keys = {(r["sentence1"], r["sentence2"], r["label"]) for r in used}
    holdout_pool = [r for r in all_rows
                    if (r["sentence1"], r["sentence2"], r["label"]) not in used_keys]
    print(f"训练集 {len(all_rows):,} 条 → 已用 {len(used):,} 条，补集 {len(holdout_pool):,} 条")
    if len(holdout_pool) < args.holdout:
        print("补集太小，改用全部补集")
    holdout_rows = stratified_sample(holdout_pool, min(args.holdout, len(holdout_pool)),
                                     seed=args.seed + 1)
    print(f"hold-out dev: {len(holdout_rows):,} 条"
          f"（正例 {np.mean([r['label'] for r in holdout_rows])*100:.1f}%）")

    # ── 用 checkpoint 的原始配方重建模型 ────────────────────────────────
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved = ckpt.get("args", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    model = build_biencoder(bert_path=args.bert_path,
                            pool=saved.get("pool", "mean"),
                            num_hidden_layers=saved.get("num_hidden_layers", 4)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    loader, ds = build_loader(holdout_rows, tokenizer, saved.get("max_length", 32),
                              64, False, name="holdout", pad_id=tokenizer.pad_token_id)
    sims, labels = collect_sims(model, loader, device)

    thr_holdout = find_best_threshold(sims, labels)
    m_holdout_dev = metrics_at(sims, labels, thr_holdout)

    # ── 把这个阈值套到目标域上（目标分数训练时已存好）────────────────────
    npz = LOG_DIR / f"{method}_target_scores.npz"
    z = np.load(npz)
    tgt_sims, tgt_labels = z["sims"], z["labels"]
    m_on_target = metrics_at(tgt_sims, tgt_labels, thr_holdout)

    print(f"\nhold-out dev 上的最优阈值 = {thr_holdout:.2f}"
          f"（dev 自身 Acc {m_holdout_dev['accuracy']:.4f} / F1(w) {m_holdout_dev['f1']:.4f}）")
    print(f"套到 AFQMC val：Acc {m_on_target['accuracy']:.4f}  F1(w) {m_on_target['f1']:.4f}  "
          f"F1(pos) {m_on_target['f1_pos']:.4f}  AUC {m_on_target['auc']:.4f}")

    np.savez_compressed(LOG_DIR / f"{method}_holdout_scores.npz",
                        sims=np.asarray(sims, dtype=np.float32),
                        labels=np.asarray(labels, dtype=np.int8))

    doc["metrics_holdout_threshold"] = {k: round(float(v), 6) for k, v in m_on_target.items()}
    doc["holdout_dev"] = {
        "n": len(holdout_rows),
        "pos_rate": round(float(np.mean([r["label"] for r in holdout_rows])), 4),
        "threshold": round(float(thr_holdout), 4),
        "dev_accuracy": round(float(m_holdout_dev["accuracy"]), 6),
        "dev_f1_weighted": round(float(m_holdout_dev["f1"]), 6),
        "note": "AFQMC 臂的源域 dev 与目标同集，故口径 A 改用训练集补集搜阈值；"
                "其余两臂 lcqmc/bq 的源域 dev 本来就是独立验证集，无需此步。",
    }
    eval_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已合并进 {eval_path.relative_to(ROOT)}（字段 metrics_holdout_threshold）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
