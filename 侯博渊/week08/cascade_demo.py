# -*- coding: utf-8 -*-
"""
L5 系统组合：Bi 召回 → Cross 精排（跨域版级联演示）

为什么单做一个小规模的级联：
  课堂主表把 L5「级联」列为一种方法（BM25 + Bi + Cross + 阈值），但它是**组合**而不是新模型。
  本作业前面已经把 Bi 与 Cross 两条臂都训出来了（都来自 LCQMC），正好可以拼成一次真实的两阶段：
      文档池（AFQMC val 的全部 sentence2，去重后 ~3.9K 条）
      query（AFQMC val 里正例的 sentence1，抽 100 条）
      Bi 召回 Top-K → Cross 对这 K 条重新打分 → 看 Hit@1 / Hit@5 / MRR 的变化

  规模压在 100 query × Top-10 是为了在 CPU 上几分钟跑完（1,000 次 Cross 前向），
  结论只用于说明「精排确实能把召回的排序往上推」，不代表线上吞吐。

使用方式（在 code/ 下执行，需先跑完 Bi 与 CE 的 LCQMC 臂）：
  python week08/cascade_demo.py
  python week08/cascade_demo.py --n_queries 200 --topk 20

产物：
  outputs/logs/homework_cascade_eval.json
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.model import build_biencoder, build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

ROOT = PROJECT_ROOT
LOG_DIR = ROOT / "outputs" / "logs"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
DATA = ROOT / "data" / "afqmc" / "validation.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, max_length=32, batch_size=64):
    """BiEncoder 批量编码，返回 L2 归一化向量 [N, H]。"""
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tokenizer(chunk, max_length=max_length, truncation=True,
                        padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()
               if k in ("input_ids", "attention_mask", "token_type_ids")}
        out.append(model.encode(**enc).cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def cross_scores(model, tokenizer, pairs, device, max_length=128, batch_size=64):
    """CrossEncoder 给 (query, doc) 对打 P(相似)。"""
    probs = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tokenizer([a for a, _ in chunk], [b for _, b in chunk],
                        max_length=max_length, truncation=True, padding=True,
                        return_tensors="pt")
        logits = model(enc["input_ids"].to(device),
                       enc["attention_mask"].to(device),
                       enc["token_type_ids"].to(device))
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return probs


def hit_at_k(ranked_ids, gold_id, k):
    return 1.0 if gold_id in ranked_ids[:k] else 0.0


def reciprocal_rank(ranked_ids, gold_id):
    for i, d in enumerate(ranked_ids, 1):
        if d == gold_id:
            return 1.0 / i
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="L5 级联：Bi 召回 + Cross 精排")
    ap.add_argument("--n_queries", default=100, type=int)
    ap.add_argument("--topk", default=10, type=int, help="Bi 召回给 Cross 的候选数")
    ap.add_argument("--bi_ckpt", default=str(CKPT_DIR / "homework_lcqmc_best.pt"))
    ap.add_argument("--ce_ckpt", default=str(CKPT_DIR / "homework_lcqmc_ce_best.pt"))
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    bi_path, ce_path = Path(args.bi_ckpt), Path(args.ce_ckpt)
    for p in (bi_path, ce_path):
        if not p.exists():
            print(f"缺 checkpoint：{p}\n先跑 week08/train_transfer.py --src lcqmc 与 "
                  f"week08/train_transfer_ce.py --src lcqmc")
            return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    # ── 数据：query = 正例的 sentence1；文档池 = 全部 sentence2（去重）──────
    rows = load_jsonl(DATA)
    pos = [r for r in rows if r["label"] == 1]
    rng = random.Random(args.seed)
    pos = rng.sample(pos, min(args.n_queries, len(pos)))

    doc_texts, seen = [], set()
    for r in rows:
        if r["sentence2"] not in seen:
            seen.add(r["sentence2"])
            doc_texts.append(r["sentence2"])
    doc_index = {t: i for i, t in enumerate(doc_texts)}

    queries = [(r["sentence1"], r["sentence2"]) for r in pos if r["sentence2"] in doc_index]
    print(f"查询 {len(queries)} 条 | 文档池 {len(doc_texts):,} 条（AFQMC val 去重 sentence2）")

    tokenizer = BertTokenizer.from_pretrained(resolve_model_path(BERT_MODEL_DIR))

    # ── Bi 召回 ──────────────────────────────────────────────────────────
    bi_ckpt = torch.load(bi_path, map_location=device, weights_only=False)
    bi_args = bi_ckpt.get("args", {})
    bi = build_biencoder(bert_path=str(resolve_model_path(BERT_MODEL_DIR)),
                         pool=bi_args.get("pool", "mean"),
                         num_hidden_layers=bi_args.get("num_hidden_layers", 4)).to(device)
    bi.load_state_dict(bi_ckpt["state_dict"])
    bi.eval()

    t1 = time.time()
    doc_emb = encode_texts(bi, tokenizer, doc_texts, device,
                           max_length=bi_args.get("max_length", 32))
    q_emb = encode_texts(bi, tokenizer, [q for q, _ in queries], device,
                         max_length=bi_args.get("max_length", 32))
    sims = (q_emb @ doc_emb.T).numpy()
    print(f"  Bi 编码完成：{time.time()-t1:.0f}s，相似度矩阵 {sims.shape}")

    recall_ids = np.argsort(-sims, axis=1)[:, :args.topk]

    # ── Cross 精排 ───────────────────────────────────────────────────────
    ce_ckpt = torch.load(ce_path, map_location=device, weights_only=False)
    ce_args = ce_ckpt.get("args", {})
    ce = build_crossencoder(bert_path=str(resolve_model_path(BERT_MODEL_DIR)),
                            num_hidden_layers=ce_args.get("num_hidden_layers", 4)).to(device)
    ce.load_state_dict(ce_ckpt["state_dict"])
    ce.eval()

    t2 = time.time()
    n_pairs = 0
    ce_ranked = []
    for qi, (q, gold) in enumerate(queries):
        cand_ids = recall_ids[qi]
        pairs = [(q, doc_texts[c]) for c in cand_ids]
        probs = cross_scores(ce, tokenizer, pairs, device,
                             max_length=ce_args.get("max_length", 128))
        n_pairs += len(pairs)
        order = np.argsort(-np.asarray(probs))
        ce_ranked.append([int(cand_ids[i]) for i in order])
    print(f"  Cross 精排完成：{n_pairs:,} 次前向，{time.time()-t2:.0f}s")

    # ── 指标：召回阶段 vs 精排后 ────────────────────────────────────────
    def evaluate(ranking_lists, k_hit=5):
        h1 = h5 = rr = rec = 0.0
        for qi, (q, gold) in enumerate(queries):
            gold_idx = doc_index[gold]
            ranked = ranking_lists[qi]
            h1 += hit_at_k(ranked, gold_idx, 1)
            h5 += hit_at_k(ranked, gold_idx, k_hit)
            rr += reciprocal_rank(ranked, gold_idx)
            rec += hit_at_k(ranked, gold_idx, args.topk)
        n = len(queries)
        return {"hit@1": h1 / n, "hit@5": h5 / n, "mrr": rr / n,
                f"recall@{args.topk}": rec / n}

    bi_only = [list(map(int, recall_ids[i])) for i in range(len(queries))]
    stage1 = evaluate(bi_only)
    stage2 = evaluate(ce_ranked)

    print(f"\n{'='*74}")
    print(f"L5 级联（Bi 召回 Top-{args.topk} → Cross 精排），{len(queries)} 条 query")
    print(f"{'='*74}")
    print(f"{'阶段':<22}{'Hit@1':>10}{'Hit@5':>10}{'MRR':>10}{'Recall@K':>12}")
    print(f"{'① Bi 召回（余弦排序）':<22}{stage1['hit@1']:>10.4f}{stage1['hit@5']:>10.4f}"
          f"{stage1['mrr']:>10.4f}{stage1[f'recall@{args.topk}']:>12.4f}")
    print(f"{'② + Cross 精排':<22}{stage2['hit@1']:>10.4f}{stage2['hit@5']:>10.4f}"
          f"{stage2['mrr']:>10.4f}{stage2[f'recall@{args.topk}']:>12.4f}")
    print(f"\n★ Hit@1 {stage1['hit@1']:.4f} → {stage2['hit@1']:.4f}"
          f"（{stage2['hit@1']-stage1['hit@1']:+.4f}）"
          f" | MRR {stage1['mrr']:.4f} → {stage2['mrr']:.4f}"
          f"（{stage2['mrr']-stage1['mrr']:+.4f}）")
    print("注：Recall@K 是精排的天花板 —— Cross 只能重排召回出来的这 K 条，召回漏了就救不回来。")

    out = {
        "experiment": "cascade_L5_cross_domain",
        "bi_ckpt": str(bi_path.relative_to(ROOT)),
        "ce_ckpt": str(ce_path.relative_to(ROOT)),
        "n_queries": len(queries), "n_docs": len(doc_texts), "topk": args.topk,
        "stage1_bi_recall": stage1, "stage2_bi_plus_ce_rerank": stage2,
        "elapsed_s": round(time.time() - t0, 1),
        "note": "query=sentence1, gold=sentence2（正例对），文档池=val 全部去重 sentence2；"
                "规模为 CPU 演示，非线上吞吐。",
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    p = LOG_DIR / "homework_cascade_eval.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 → {p.relative_to(ROOT)}（总耗时 {out['elapsed_s']}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
