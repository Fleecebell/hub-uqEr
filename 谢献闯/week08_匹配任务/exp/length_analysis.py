# -*- coding: utf-8 -*-
"""
补充分析：按「句子长度」分桶看错误率（解释超短句上的失败）

背景（来自错误分析的实测）：LCQMC 上 BiEncoder 对「这是什么蜥蜴吃什么」vs「这是什么蜥蜴？」
这类超短、几乎同形的句子会给出 -0.14 的相似度——完全判反。
这不是个别噪声：4 层截断 + mean-pooling 的句向量对长度很敏感，
而 mean-pooling 又把 [CLS]/[SEP] 与每个 token 一起平均，
句子越短，多/少一个实词对向量方向的影响越大。

这个脚本把 LCQMC 测试集按「两句话中较短那句的字符数」分桶，
统计每桶的样本数、正例比例、BiEncoder 与 CrossEncoder 的 F1/准确率，
用来说明：双塔的短板集中在短句上，而交互型模型在短句上依然稳。

用法（在 code/ 目录下，评测之后）：
  python exp/length_analysis.py
产物：
  outputs/exp/length_buckets.json
"""

import json
import os
import sys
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

BUCKETS = [(0, 6), (6, 9), (9, 12), (12, 16), (16, 999)]


@torch.no_grad()
def bi_scores(model, tok, rows, device, max_length=64, bs=64):
    loader = DataLoader(PairDataset(None, tok, max_length, rows=rows), batch_size=bs, shuffle=False)
    out = []
    for b in loader:
        a = {k: b[f"{k}_a"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        c = {k: b[f"{k}_b"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        ea, eb = model(a, c)
        out.extend(F.cosine_similarity(ea, eb, dim=-1).cpu().tolist())
    return np.array(out)


@torch.no_grad()
def ce_scores(model, tok, rows, device, max_length=128, bs=64):
    loader = DataLoader(CrossEncoderDataset(None, tok, max_length, rows=rows), batch_size=bs, shuffle=False)
    out = []
    for b in loader:
        logits = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                       b["token_type_ids"].to(device)).float()
        out.extend(F.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return np.array(out)


def main():
    data_dir = ROOT / "data" / "lcqmc"
    rows = [json.loads(l) for l in open(data_dir / "test.jsonl", encoding="utf-8") if l.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BertTokenizer.from_pretrained("models/bert-base-chinese")

    ck = torch.load(ROOT / "outputs/checkpoints/biencoder_cosine_lcqmc_bert_best.pt",
                    map_location=device, weights_only=False)
    bi = build_biencoder("models/bert-base-chinese", pool=ck["args"]["pool"],
                         num_hidden_layers=ck["args"]["num_hidden_layers"]).to(device)
    bi.load_state_dict(ck["state_dict"])
    sims = bi_scores(bi, tok, rows, device, ck["args"]["max_length"])
    thr = float(ck.get("threshold", 0.5))

    ce_ck = torch.load(ROOT / "outputs/checkpoints/crossencoder_lcqmc_bert_best.pt",
                       map_location=device, weights_only=False)
    ce = build_crossencoder("models/bert-base-chinese",
                            num_hidden_layers=ce_ck["args"]["num_hidden_layers"]).to(device)
    ce.load_state_dict(ce_ck["state_dict"])
    probs = ce_scores(ce, tok, rows, device, ce_ck["args"]["max_length"])

    labels = np.array([r["label"] for r in rows])
    short_len = np.array([min(len(r["sentence1"]), len(r["sentence2"])) for r in rows])

    out = []
    for lo, hi in BUCKETS:
        m = (short_len >= lo) & (short_len < hi)
        if m.sum() == 0:
            continue
        bi_m = binary_metrics(labels[m], (sims[m] >= thr).astype(int))
        ce_m = binary_metrics(labels[m], (probs[m] >= 0.5).astype(int))
        # 正例被拉开的程度：正/负样本相似度均值差
        pos = sims[m][labels[m] == 1]
        neg = sims[m][labels[m] == 0]
        out.append({
            "bucket": f"{lo}~{hi if hi < 999 else '+'}",
            "n": int(m.sum()),
            "pos_ratio": round(float(labels[m].mean()), 4),
            "bi_f1_pos": round(bi_m["f1_pos"], 4),
            "bi_acc": round(bi_m["accuracy"], 4),
            "bi_sim_gap": round(float(pos.mean() - neg.mean()), 4) if len(pos) and len(neg) else None,
            "ce_f1_pos": round(ce_m["f1_pos"], 4),
            "ce_acc": round(ce_m["accuracy"], 4),
        })

    payload = {"dataset": "lcqmc", "split": "test", "threshold_bi": round(thr, 4), "buckets": out}
    p = ROOT / "outputs" / "exp" / "length_buckets.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"阈值 = {thr:.2f}\n")
    print(f"{'长度桶(字)':<12}{'样本':>8}{'正例比':>8}{'Bi F1':>8}{'Bi Acc':>8}{'相似度差':>10}{'CE F1':>8}{'CE Acc':>8}")
    for r in out:
        print(f"{r['bucket']:<12}{r['n']:>8,}{r['pos_ratio']:>8.2f}{r['bi_f1_pos']:>8.3f}"
              f"{r['bi_acc']:>8.3f}{(r['bi_sim_gap'] if r['bi_sim_gap'] is not None else float('nan')):>10.3f}"
              f"{r['ce_f1_pos']:>8.3f}{r['ce_acc']:>8.3f}")
    print(f"\n→ {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
