# -*- coding: utf-8 -*-
"""
错误分析（第八周作业）：把 FP / FN 捞出来看，并做一个粗分类

为什么单独写：报告里"错误分析"一节最容易被写成空话（"模型还有提升空间"）。
这里直接给出**可复核的样本与分数**，并按可自动判定的规则打标签：

  FP（判相似、其实不相似）：多数是"关键词高度重叠但语义不同"
  FN（判不相似、其实相似）：多数是"同义改写、换词不换意"

规则标签（都不是"模型内部原因"，只是便于人读的归类）：
  · 高重叠      两句话字符 Jaccard ≥ 0.5
  · 低重叠      字符 Jaccard ≤ 0.2
  · 含否定词    出现 不 / 没 / 别 / 未 / 非
  · 含数字      出现阿拉伯数字
  · 长度悬殊    两句话字符数差 ≥ 6

用法（在 code/ 目录下，评测之后）：
  python exp/badcases.py --bi_ckpt outputs/checkpoints/biencoder_cosine_lcqmc_bert_best.pt \
      --ce_ckpt outputs/checkpoints/crossencoder_lcqmc_bert_best.pt \
      --bert_path models/bert-base-chinese --data_dir data/lcqmc --split test
产物：
  outputs/exp/badcases_<dataset>.json
"""

import argparse
import json
import os
import re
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

from baseline.edit_distance import char_jaccard
from common.data import CrossEncoderDataset, PairDataset
from common.model import build_biencoder, build_crossencoder

NEG_RE = re.compile(r"[不没别未非]")


def tag_case(r, sim=None):
    tags = []
    j = char_jaccard(r["sentence1"], r["sentence2"])
    if j >= 0.5:
        tags.append("高字符重叠")
    elif j <= 0.2:
        tags.append("低字符重叠")
    if NEG_RE.search(r["sentence1"] + r["sentence2"]):
        tags.append("含否定词")
    if re.search(r"\d", r["sentence1"] + r["sentence2"]):
        tags.append("含数字")
    if abs(len(r["sentence1"]) - len(r["sentence2"])) >= 6:
        tags.append("长度悬殊")
    return tags


@torch.no_grad()
def bi_scores(model, tokenizer, rows, device, max_length=64, bs=64):
    ds = PairDataset(None, tokenizer, max_length, rows=rows)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    sims = []
    for batch in loader:
        a = {k: batch[f"{k}_a"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        b = {k: batch[f"{k}_b"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        ea, eb = model(a, b)
        sims.extend(F.cosine_similarity(ea, eb, dim=-1).cpu().tolist())
    return np.array(sims)


@torch.no_grad()
def ce_scores(model, tokenizer, rows, device, max_length=128, bs=64):
    ds = CrossEncoderDataset(None, tokenizer, max_length, rows=rows)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    probs = []
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                       batch["token_type_ids"].to(device)).float()
        probs.extend(F.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return np.array(probs)


def pack(rows, scores, idx, kind):
    out = []
    for i in idx:
        r = rows[int(i)]
        out.append({
            "s1": r["sentence1"], "s2": r["sentence2"], "label": r["label"],
            "score": round(float(scores[int(i)]), 4),
            "chars": [len(r["sentence1"]), len(r["sentence2"])],
            "tags": tag_case(r),
            "type": kind,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bi_ckpt", required=True)
    ap.add_argument("--ce_ckpt", default="")
    ap.add_argument("--bert_path", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_each", type=int, default=60)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    rows = []
    with open(Path(args.data_dir) / f"{args.split}.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if r["label"] in (0, 1):
                    rows.append(r)

    result = {"dataset": Path(args.data_dir).name, "split": args.split, "n": len(rows)}

    # ── BiEncoder 的 FP / FN ──────────────────────────────────────────────
    ck = torch.load(args.bi_ckpt, map_location=device, weights_only=False)
    bi = build_biencoder(args.bert_path, pool=ck["args"].get("pool", "mean"),
                         num_hidden_layers=ck["args"].get("num_hidden_layers")).to(device)
    bi.load_state_dict(ck["state_dict"])
    sims = bi_scores(bi, tokenizer, rows, device, ck["args"].get("max_length", 64))
    labels = np.array([r["label"] for r in rows])
    thr = float(ck.get("threshold", 0.5))
    pred = (sims >= thr).astype(int)

    fp_idx = np.where((labels == 0) & (pred == 1))[0]
    fn_idx = np.where((labels == 1) & (pred == 0))[0]
    tp = int(((labels == 1) & (pred == 1)).sum())
    tn = int(((labels == 0) & (pred == 0)).sum())
    result["biencoder"] = {
        "threshold": round(thr, 4),
        "confusion": {"TP": tp, "FP": int(len(fp_idx)), "FN": int(len(fn_idx)), "TN": tn},
        # 最"自信"的错误：FP 取相似度最高，FN 取相似度最低
        "fp_top": pack(rows, sims, fp_idx[np.argsort(-sims[fp_idx])][: args.n_each], "FP") if len(fp_idx) else [],
        "fn_top": pack(rows, sims, fn_idx[np.argsort(sims[fn_idx])][: args.n_each], "FN") if len(fn_idx) else [],
        "fp_tags": {},
        "fn_tags": {},
    }
    from collections import Counter
    if len(fp_idx):
        c = Counter(t for i in fp_idx for t in tag_case(rows[int(i)]))
        result["biencoder"]["fp_tags"] = dict(c.most_common())
    if len(fn_idx):
        c = Counter(t for i in fn_idx for t in tag_case(rows[int(i)]))
        result["biencoder"]["fn_tags"] = dict(c.most_common())

    # ── CrossEncoder 的 FP / FN ───────────────────────────────────────────
    if args.ce_ckpt:
        ck2 = torch.load(args.ce_ckpt, map_location=device, weights_only=False)
        ce = build_crossencoder(args.bert_path,
                                num_hidden_layers=ck2["args"].get("num_hidden_layers")).to(device)
        ce.load_state_dict(ck2["state_dict"])
        probs = ce_scores(ce, tokenizer, rows, device, ck2["args"].get("max_length", 128))
        pred2 = (probs >= 0.5).astype(int)
        fp2 = np.where((labels == 0) & (pred2 == 1))[0]
        fn2 = np.where((labels == 1) & (pred2 == 0))[0]
        result["crossencoder"] = {
            "confusion": {"TP": int(((labels == 1) & (pred2 == 1)).sum()),
                          "FP": int(len(fp2)), "FN": int(len(fn2)),
                          "TN": int(((labels == 0) & (pred2 == 0)).sum())},
            "fp_top": pack(rows, probs, fp2[np.argsort(-probs[fp2])][: args.n_each], "FP") if len(fp2) else [],
            "fn_top": pack(rows, probs, fn2[np.argsort(probs[fn2])][: args.n_each], "FN") if len(fn2) else [],
        }
        # Bi 与 Cross 的一致性：Bi 漏掉但 Cross 救回来的
        rescued = np.where((labels == 1) & (pred == 0) & (pred2 == 1))[0]
        result["rescued_by_crossencoder"] = {
            "n": int(len(rescued)),
            "examples": pack(rows, probs, rescued[np.argsort(-probs[rescued])][:20], "RESCUED") if len(rescued) else [],
        }

    out = ROOT / "outputs" / "exp" / f"badcases_{result['dataset']}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    b = result["biencoder"]
    print(f"[{result['dataset']}/{args.split}] Bi 混淆: {b['confusion']}  thr={b['threshold']}")
    print(f"  FP 标签分布: {b['fp_tags']}")
    print(f"  FN 标签分布: {b['fn_tags']}")
    if "crossencoder" in result:
        print(f"  Cross 混淆: {result['crossencoder']['confusion']}")
        print(f"  Cross 救回（Bi 漏判的正例）: {result['rescued_by_crossencoder']['n']}")
    print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
