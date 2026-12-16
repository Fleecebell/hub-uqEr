# -*- coding: utf-8 -*-
"""
两阶段级联：BiEncoder 召回 + CrossEncoder 精排（第八周作业的"系统组合"实验）

课程 §07 的结论是「一个底座，三种用法」：Bi 召回、Cross 精排、阈值切分。
这个脚本把它在**新数据集**上真的跑一遍，回答三个问题：

  1. 召回：只靠 BiEncoder 的向量，能把正确的句子排到第几（Recall@K / MRR）；
  2. 精排：把 CrossEncoder 架在 Bi 召回的 Top-K 上，Top-1 命中率能涨多少；
  3. 成本：CrossEncoder 全库精排要算 N 次前向，级联只算 K 次 —— 差几个数量级。

评测口径（与课程一致，避免自欺）：
  - 只在**正例句对**上做检索（负例对本来就没有"正确答案"）；
  - 候选池 = 测试集里出现过的所有句子（s1 与 s2 合并去重），这才是"全库"；
  - 正确答案 = 该句对的 sentence2 在池中的位置；
  - 池里若有多句一模一样，用字符串去重，rank 取该字符串第一次出现的位置。

用法（在 code/ 目录下）：
  python exp/cascade.py --bi_ckpt outputs/checkpoints/biencoder_cosine_lcqmc_bert_best.pt \
                        --ce_ckpt outputs/checkpoints/crossencoder_lcqmc_bert_best.pt \
                        --bert_path models/bert-base-chinese --data_dir data/lcqmc \
                        --n_queries 2000 --topk 10
产物：
  outputs/exp/cascade_<dataset>.json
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
from transformers import BertTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import load_jsonl
from common.model import build_biencoder, build_crossencoder


def encode_texts(model, tokenizer, texts, device, max_length=64, bs=128):
    """批量编码成 L2 归一化句向量"""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            chunk = texts[i:i + bs]
            enc = tokenizer(chunk, max_length=max_length, truncation=True,
                            padding=True, return_tensors="pt")
            vec = model.encode(enc["input_ids"].to(device),
                               enc["attention_mask"].to(device),
                               enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])).to(device))
            out.append(vec.cpu())
    return torch.cat(out, dim=0)


def score_pairs_ce(model, tokenizer, pairs, device, max_length=128, bs=128):
    """CrossEncoder 给句对打分（正类概率）"""
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(pairs), bs):
            chunk = pairs[i:i + bs]
            enc = tokenizer([a for a, _ in chunk], [b for _, b in chunk],
                            max_length=max_length, truncation=True,
                            padding=True, return_tensors="pt")
            logits = model(enc["input_ids"].to(device),
                           enc["attention_mask"].to(device),
                           enc["token_type_ids"].to(device)).float()
            probs.extend(F.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return np.array(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bi_ckpt", required=True)
    ap.add_argument("--ce_ckpt", required=True)
    ap.add_argument("--bert_path", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_queries", type=int, default=2000, help="0=全部正例")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--pool_limit", type=int, default=0, help="候选池上限（0=全库）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)

    rows = load_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
    pos_rows = [r for r in rows if r["label"] == 1]
    rng = np.random.default_rng(args.seed)
    if args.n_queries and args.n_queries < len(pos_rows):
        idx = rng.choice(len(pos_rows), args.n_queries, replace=False)
        pos_rows = [pos_rows[i] for i in idx]

    # 候选池：测试集里所有出现过的句子（去重），模拟"全库"
    pool = sorted({r["sentence1"] for r in rows} | {r["sentence2"] for r in rows})
    if args.pool_limit:
        pool = pool[: args.pool_limit]
    pool_index = {s: i for i, s in enumerate(pool)}

    queries = [r["sentence1"] for r in pos_rows]
    golds = np.array([pool_index[r["sentence2"]] for r in pos_rows])
    print(f"数据集 {Path(args.data_dir).name}/{args.split}：正例查询 {len(queries):,} 条，"
          f"候选池 {len(pool):,} 句")

    # ── 模型 ──────────────────────────────────────────────────────────────
    bi_ckpt = torch.load(args.bi_ckpt, map_location=device, weights_only=False)
    bi = build_biencoder(args.bert_path, pool=bi_ckpt["args"].get("pool", "mean"),
                         num_hidden_layers=bi_ckpt["args"].get("num_hidden_layers")).to(device)
    bi.load_state_dict(bi_ckpt["state_dict"])

    ce_ckpt = torch.load(args.ce_ckpt, map_location=device, weights_only=False)
    ce = build_crossencoder(args.bert_path,
                            num_hidden_layers=ce_ckpt["args"].get("num_hidden_layers")).to(device)
    ce.load_state_dict(ce_ckpt["state_dict"])

    # ── 1) BiEncoder 编码 + 全库相似度 ────────────────────────────────────
    t0 = time.time()
    P = encode_texts(bi, tokenizer, pool, device)
    enc_pool_s = time.time() - t0

    t0 = time.time()
    Q = encode_texts(bi, tokenizer, queries, device)
    enc_query_s = time.time() - t0

    t0 = time.time()
    sim = Q @ P.T                          # 归一化后点积 == 余弦
    # 关键一步：把 query 自己从候选池里剔除。
    # 候选池是「测试集里出现过的所有句子」，必然包含 query 本身（相似度=1.0），
    # 不排除的话 R@1 恒为 0、P@1 恒为「自己」，指标全废。
    # 例外：若该句对的 s1 与 s2 是同一句话（gold 就是自己），保留它并记 rank=1。
    self_idx = np.array([pool_index[q] for q in queries])
    exclude = self_idx != golds
    sim[torch.from_numpy(np.where(exclude)[0]), torch.from_numpy(self_idx[exclude])] = -1e9
    dot_s = time.time() - t0
    gold_sim = sim[torch.arange(len(queries)), torch.from_numpy(golds)]
    ranks = (sim > gold_sim.unsqueeze(1)).sum(dim=1).cpu().numpy()
    gold_rank = ranks + 1                  # 1-based

    ks = [1, 5, 10, 50, 100]
    recall_at_k = {f"recall@{k}": round(float((gold_rank <= k).mean()), 4) for k in ks}
    mrr = float((1.0 / gold_rank).mean())

    # ── 2) CrossEncoder 精排 Top-K ────────────────────────────────────────
    K = args.topk
    topk_idx = torch.topk(sim, K, dim=1).indices.cpu().numpy()
    pairs = []
    for qi in range(len(queries)):
        for j in topk_idx[qi]:
            pairs.append((queries[qi], pool[j]))
    t0 = time.time()
    ce_probs = score_pairs_ce(ce, tokenizer, pairs, device)
    ce_s = time.time() - t0

    # 级联后的 rank：Top-K 内按 CE 概率重排；K 之外视为排在第 K+1 位以后
    rerank_ranks = []
    ce_probs = ce_probs.reshape(len(queries), K)
    for qi in range(len(queries)):
        cand = topk_idx[qi]
        order = np.argsort(-ce_probs[qi])
        ranked = cand[order]
        hit = np.where(ranked == golds[qi])[0]
        gold_in_topk = np.where(cand == golds[qi])[0]
        if len(hit):
            rerank_ranks.append(hit[0] + 1)
        else:
            # 召回阶段就没进 Top-K：用原来的全库排名（比 K 大）
            rerank_ranks.append(int(gold_rank[qi]) if not len(gold_in_topk) else K + 1)
    rerank_ranks = np.array(rerank_ranks, dtype=float)

    cascade = {
        "recall@1_p1": round(float((rerank_ranks <= 1).mean()), 4),
        "recall@5_cascade": round(float((rerank_ranks <= 5).mean()), 4),
        "mrr@10_cascade": round(float((1.0 / np.minimum(rerank_ranks, K + 1)).mean()), 4),
    }

    # ── 3) 成本 ──────────────────────────────────────────────────────────
    n_pool = len(pool)
    cost = {
        "encode_pool_s": round(enc_pool_s, 1),
        "encode_query_s": round(enc_query_s, 1),
        "enc_sentences_per_s": round(n_pool / max(enc_pool_s, 1e-9), 1),
        "full_dot_s_for_pool": round(dot_s, 3),
        "ce_pairs_scored_cascade": len(pairs),
        "ce_cascade_s": round(ce_s, 1),
        "ce_pairs_per_s": round(len(pairs) / max(ce_s, 1e-9), 1),
        # 全库精排的等价成本：每个 query 都要和全库每一句算一次
        "ce_full_pairs": int(len(queries) * n_pool),
        "ce_full_est_s": round(len(queries) * n_pool / max(len(pairs) / max(ce_s, 1e-9), 1e-9), 1),
        "speedup_vs_full_cross": round((len(queries) * n_pool) / max(len(pairs), 1), 1),
    }

    out = {
        "dataset": Path(args.data_dir).name,
        "split": args.split,
        "n_queries": len(queries),
        "pool_size": n_pool,
        "bi_ckpt": str(Path(args.bi_ckpt).name),
        "ce_ckpt": str(Path(args.ce_ckpt).name),
        "stage1_biencoder": {**recall_at_k, "mrr": round(mrr, 4)},
        "stage2_cascade": cascade,
        "cost": cost,
    }
    outp = ROOT / "outputs" / "exp" / f"cascade_{out['dataset']}.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n阶段一 BiEncoder 召回（池 {n_pool:,}）：")
    for k, v in recall_at_k.items():
        print(f"  {k:<12} {v:.4f}")
    print(f"  MRR          {mrr:.4f}")
    print(f"\n阶段二 CrossEncoder 精排 Top-{K}：")
    print(f"  P@1          {cascade['recall@1_p1']:.4f}  (Bi 阶段 R@1={recall_at_k['recall@1']:.4f})")
    print(f"  MRR@10       {cascade['mrr@10_cascade']:.4f}")
    print(f"\n成本：全库精排需 {cost['ce_full_pairs']:,} 对，级联只用 "
          f"{cost['ce_pairs_scored_cascade']:,} 对（{cost['speedup_vs_full_cross']}× 省）")
    print(f"→ {outp.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
