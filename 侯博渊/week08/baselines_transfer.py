# -*- coding: utf-8 -*-
"""
跨域版的词面基线：BM25 / 编辑距离+Jaccard / TF-IDF+LinearSVC

为什么需要这个脚本：
  作业的 BERT 三臂只覆盖了"表示型"这一支。课上方法清单里的 L0/L1 三个词面模型
  （BM25、编辑距离、TF-IDF+线性分类器）一直没进跨域实验。补上之后才能回答：
      「换域训练，BERT 相对词面方法的优势是变大还是变小？」
  如果只报 BERT，看的人会以为词面方法在跨域下也一样能用；实际词面方法**根本不训练**，
  它没有"域"这个变量 —— 这本身就是最有说服力的对照。

口径与 BERT 三臂完全一致（这样报告里能并进同一张表）：
  训练集：与 BERT 臂相同的 6,000 条分层采样（seed=42）
  源域 dev：lcqmc/bq 用自己的 validation；afqmc 用训练集补集 hold-out（与 eval_holdout.py 同法）
  三种阈值：A 源域 dev / B 目标域重搜（上界）/ C 先验对齐（只用目标正例率 31%）
  指标：Acc / F1(weighted) / F1(正例) / AUC

使用方式（在 code/ 下执行）：
  python week08/baselines_transfer.py
  python week08/baselines_transfer.py --sources lcqmc bq      # 只跑指定源域

产物：
  outputs/logs/homework_baselines_eval.json   三源 × 三方法 × 三口径
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
TARGET = DATA_DIR / "afqmc" / "validation.jsonl"

SOURCES = {
    "afqmc": {"train": DATA_DIR / "afqmc" / "train.jsonl",
              "dev": DATA_DIR / "afqmc" / "validation.jsonl"},
    "lcqmc": {"train": DATA_DIR / "lcqmc" / "train_sample_30k.jsonl",
              "dev": DATA_DIR / "lcqmc" / "validation.jsonl"},
    "bq":    {"train": DATA_DIR / "bq_corpus" / "train_sample_10k.jsonl",
              "dev": DATA_DIR / "bq_corpus" / "validation.jsonl"},
}


# ── 与 BERT 臂完全一致的数据准备 ──────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows, n: int, seed: int = 42) -> list[dict]:
    import random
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


def source_dev_rows(src: str, used_rows: list[dict], n_dev: int = 2000, seed: int = 42):
    """
    lcqmc/bq：用各自的 validation。
    afqmc：dev 与目标同集，必须用「训练集补集」当 hold-out，否则口径 A 不干净。
    """
    if src != "afqmc":
        return stratified_sample(load_jsonl(SOURCES[src]["dev"]), n_dev, seed)
    all_rows = load_jsonl(SOURCES[src]["train"])
    used = {(r["sentence1"], r["sentence2"], r["label"]) for r in used_rows}
    pool = [r for r in all_rows if (r["sentence1"], r["sentence2"], r["label"]) not in used]
    return stratified_sample(pool, n_dev, seed + 1)


# ── 三个词面方法（直接复用课程 baseline/ 里的实现，保证与主实验同一套代码）──

def build_bm25(train_rows):
    from baseline.bm25 import BM25, tokenize
    sents = set()
    for r in train_rows:
        sents.add(r["sentence1"])
        sents.add(r["sentence2"])
    corpus = [tokenize(s) for s in sents]
    return BM25(corpus, k1=1.5, b=0.75), tokenize


def score_bm25(bm25, tokenize, rows):
    return [bm25.score(tokenize(r["sentence1"]), tokenize(r["sentence2"])) for r in rows]


def score_edit(rows):
    from baseline.edit_distance import char_jaccard, levenshtein_ratio
    lev = [levenshtein_ratio(r["sentence1"], r["sentence2"]) for r in rows]
    jac = [char_jaccard(r["sentence1"], r["sentence2"]) for r in rows]
    return lev, jac


def fit_tfidf_svm(train_rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                          max_features=300000, sublinear_tf=True)
    X = vec.fit_transform([r["sentence1"] + " " + r["sentence2"] for r in train_rows])
    y = [r["label"] for r in train_rows]
    clf = LinearSVC(C=1.0, max_iter=5000, dual="auto").fit(X, y)
    return vec, clf


def score_svm(vec, clf, rows):
    X = vec.transform([r["sentence1"] + " " + r["sentence2"] for r in rows])
    return clf.decision_function(X).tolist()


# ── 三口径评测（与 train_transfer.py 同定义）────────────────────────────

def binary_metrics(labels, preds):
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, preds, average="binary", pos_label=1, zero_division=0)),
    }


def search_threshold(scores, labels, n_candidates: int = 101):
    """自适应区间搜 weighted F1 最优阈值（BM25 分数无界，必须用它）。"""
    scores = np.asarray(scores, dtype=float)
    lo, hi = float(scores.min()), float(scores.max())
    if hi <= lo:
        hi = lo + 1e-6
    best_f1, best_thr = -1.0, lo
    for t in np.linspace(lo, hi, n_candidates):
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(t)
    return best_thr


def three_protocols(dev_scores, dev_labels, tgt_scores, tgt_labels):
    thr_a = search_threshold(dev_scores, dev_labels)
    preds = (np.asarray(tgt_scores) >= thr_a).astype(int)
    m_a = binary_metrics(tgt_labels, preds)

    prior = float(np.mean(np.asarray(tgt_labels) == 1))
    thr_c = float(np.quantile(np.asarray(tgt_scores), 1.0 - prior))
    m_c = binary_metrics(tgt_labels, (np.asarray(tgt_scores) >= thr_c).astype(int))

    thr_b = search_threshold(tgt_scores, tgt_labels)
    m_b = binary_metrics(tgt_labels, (np.asarray(tgt_scores) >= thr_b).astype(int))

    try:
        auc = float(roc_auc_score(tgt_labels, tgt_scores))
    except ValueError:
        auc = float("nan")
    for m in (m_a, m_b, m_c):
        m["auc"] = auc
        m["threshold"] = round(float(m.get("threshold", 0.0)), 4)

    return {
        "threshold_A": round(float(thr_a), 4),
        "threshold_C": round(float(thr_c), 4),
        "threshold_B": round(float(thr_b), 4),
        "drift": round(float(thr_b - thr_a), 4),
        "metrics_A": {**{k: round(v, 6) for k, v in m_a.items() if k != "threshold"},
                      "threshold": round(float(thr_a), 4)},
        "metrics_C": {**{k: round(v, 6) for k, v in m_c.items() if k != "threshold"},
                      "threshold": round(thr_c, 4)},
        "metrics_B": {**{k: round(v, 6) for k, v in m_b.items() if k != "threshold"},
                      "threshold": round(float(thr_b), 4)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="跨域版词面基线")
    ap.add_argument("--sources", nargs="*", default=["afqmc", "lcqmc", "bq"])
    ap.add_argument("--limit_train", default=6000, type=int)
    ap.add_argument("--dev_limit", default=2000, type=int)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    t_all = time.time()
    tgt_rows = load_jsonl(TARGET)
    tgt_labels = [r["label"] for r in tgt_rows]
    print(f"目标域 AFQMC validation: {len(tgt_rows):,} 条，正例 {np.mean(tgt_labels)*100:.1f}%")

    out = {"target": "afqmc/validation", "n_target": len(tgt_rows),
           "n_train_per_source": args.limit_train, "methods": {}}

    for src in args.sources:
        t0 = time.time()
        train_rows = stratified_sample(load_jsonl(SOURCES[src]["train"]), args.limit_train, args.seed)
        dev_rows = source_dev_rows(src, train_rows, args.dev_limit, args.seed)
        dev_labels = [r["label"] for r in dev_rows]
        print(f"\n=== 源域 {src}：训练 {len(train_rows):,} 条 | dev {len(dev_rows):,} 条"
              f"（正例 {np.mean(dev_labels)*100:.1f}%）===")

        # 1) BM25（IDF 只来自本域训练集）
        bm25, tokenize = build_bm25(train_rows)
        dev_bm = score_bm25(bm25, tokenize, dev_rows)
        tgt_bm = score_bm25(bm25, tokenize, tgt_rows)
        out["methods"].setdefault("bm25", {})[src] = three_protocols(dev_bm, dev_labels, tgt_bm, tgt_labels)
        print(f"  BM25          : 阈值A {out['methods']['bm25'][src]['threshold_A']:.3f}  "
              f"AUC {out['methods']['bm25'][src]['metrics_A']['auc']:.4f}")

        # 2) 编辑距离 + 字符 Jaccard（完全不用训练）
        dev_lev, dev_jac = score_edit(dev_rows)
        tgt_lev, tgt_jac = score_edit(tgt_rows)
        out["methods"].setdefault("levenshtein", {})[src] = three_protocols(
            dev_lev, dev_labels, tgt_lev, tgt_labels)
        out["methods"].setdefault("char_jaccard", {})[src] = three_protocols(
            dev_jac, dev_labels, tgt_jac, tgt_labels)
        print(f"  编辑距离      : AUC {out['methods']['levenshtein'][src]['metrics_A']['auc']:.4f}  "
              f"| 字符 Jaccard: AUC {out['methods']['char_jaccard'][src]['metrics_A']['auc']:.4f}")

        # 3) TF-IDF + LinearSVC（弱训练）
        vec, clf = fit_tfidf_svm(train_rows)
        dev_svm = score_svm(vec, clf, dev_rows)
        tgt_svm = score_svm(vec, clf, tgt_rows)
        out["methods"].setdefault("tfidf_svm", {})[src] = three_protocols(
            dev_svm, dev_labels, tgt_svm, tgt_labels)
        print(f"  TF-IDF+SVM    : 阈值A {out['methods']['tfidf_svm'][src]['threshold_A']:.3f}  "
              f"AUC {out['methods']['tfidf_svm'][src]['metrics_A']['auc']:.4f}"
              f"  ({time.time()-t0:.0f}s)")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / "homework_baselines_eval.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'='*86}")
    print("跨域词面基线汇总（口径 A：阈值来自源域 dev；AUC 不含阈值）")
    print(f"{'方法':<14}{'源域':<8}{'阈值A':>8}{'Acc':>9}{'F1(w)':>9}{'F1(正)':>9}{'AUC':>8}")
    print("-" * 86)
    for method, per_src in out["methods"].items():
        for src, d in per_src.items():
            m = d["metrics_A"]
            print(f"{method:<14}{src:<8}{d['threshold_A']:>8.3f}{m['accuracy']:>9.4f}"
                  f"{m['f1']:>9.4f}{m['f1_pos']:>9.4f}{m['auc']:>8.4f}")
    print(f"\n总耗时 {time.time()-t_all:.1f}s → {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
