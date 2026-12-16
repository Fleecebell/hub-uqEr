# -*- coding: utf-8 -*-
"""
词面/浅层基线在三份数据上的统一复评（第八周作业）

课程 original 的 baseline/*.py 一次只处理一个 data_dir，且三个基线共用一份
outputs/logs/baseline_eval.json（换数据集会互相覆盖）。这里复用它们打分函数，
把「3 数据集 × 3 基线」一次性算完，并严格遵守同一套口径：

  **阈值只在 validation 上搜，search 到的阈值原封不动套到 test 上。**

这条口径和 BERT 那三路一致（BiEncoder 的阈值也来自训练时的 validation），
所以表里的 F1 可以直接横向比。

用法（在 code/ 目录下）：
  python exp/run_baselines.py
产物：
  outputs/exp/baselines.json
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import load_jsonl
from common.metrics import binary_metrics
from common.threshold import find_best_threshold, search_threshold
from baseline.bm25 import BM25, tokenize
from baseline.edit_distance import char_jaccard, levenshtein_ratio

OUT = ROOT / "outputs" / "exp"
DATASETS = ["afqmc", "lcqmc", "bq_corpus"]


def score_bm25(train_rows, rows, k1=1.5, b=0.75):
    sents = set()
    for r in train_rows:
        sents.add(r["sentence1"])
        sents.add(r["sentence2"])
    bm = BM25([tokenize(s) for s in sents], k1=k1, b=b)
    return [bm.score(tokenize(r["sentence1"]), tokenize(r["sentence2"])) for r in rows]


def score_edit(rows):
    return [levenshtein_ratio(r["sentence1"], r["sentence2"]) for r in rows]


def score_jaccard(rows):
    return [char_jaccard(r["sentence1"], r["sentence2"]) for r in rows]


def score_tfidf_svm(train_rows, rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    def pair_text(r):
        return r["sentence1"] + " " + r["sentence2"]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                          max_features=300000, sublinear_tf=True)
    Xtr = vec.fit_transform([pair_text(r) for r in train_rows])
    clf = LinearSVC(C=1.0, max_iter=5000, dual="auto")
    t0 = time.time()
    clf.fit(Xtr, [r["label"] for r in train_rows])
    fit_s = time.time() - t0
    return clf.decision_function(vec.transform([pair_text(r) for r in rows])).tolist(), fit_s


def eval_split(scores, labels, thr):
    m = binary_metrics(labels, [int(s >= thr) for s in scores])
    return {k: round(float(v), 6) for k, v in m.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}

    for ds in DATASETS:
        data_dir = ROOT / "data" / ds
        print(f"\n{'='*70}\n数据集 {ds}")
        train_rows = load_jsonl(data_dir / "train.jsonl")
        val_rows = load_jsonl(data_dir / "validation.jsonl")
        test_rows = load_jsonl(data_dir / "test.jsonl")
        # AFQMC 的 test 没有标签（label=-1），不能进评测
        test_labelled = all(r["label"] in (0, 1) for r in test_rows)
        print(f"  train={len(train_rows):,}  val={len(val_rows):,}  "
              f"test={len(test_rows):,} ({'有标签' if test_labelled else '无标签,跳过'})")

        y_val = [r["label"] for r in val_rows]
        y_test = [r["label"] for r in test_rows]

        entry = {"n_train": len(train_rows), "n_val": len(val_rows),
                 "n_test": len(test_rows), "test_labelled": test_labelled, "methods": {}}

        # ---- BM25 ----
        t0 = time.time()
        s_val = score_bm25(train_rows, val_rows)
        s_test = score_bm25(train_rows, test_rows) if test_labelled else []
        bm25_s = time.time() - t0
        thr = search_threshold(s_val, y_val)
        entry["methods"]["bm25"] = {
            "threshold": round(float(thr), 4),
            "val": eval_split(s_val, y_val, thr),
            "test": eval_split(s_test, y_test, thr) if test_labelled else None,
            "score_s": round(bm25_s, 1),
        }
        print(f"  BM25        thr={thr:.3f}  val F1pos={entry['methods']['bm25']['val']['f1_pos']:.4f}"
              + (f"  test F1pos={entry['methods']['bm25']['test']['f1_pos']:.4f}" if test_labelled else ""))

        # ---- 编辑距离 ----
        s_val = score_edit(val_rows)
        s_test = score_edit(test_rows) if test_labelled else []
        thr = find_best_threshold(s_val, y_val)
        entry["methods"]["edit_distance"] = {
            "threshold": round(float(thr), 4),
            "val": eval_split(s_val, y_val, thr),
            "test": eval_split(s_test, y_test, thr) if test_labelled else None,
        }
        print(f"  EditDist    thr={thr:.2f}  val F1pos={entry['methods']['edit_distance']['val']['f1_pos']:.4f}"
              + (f"  test F1pos={entry['methods']['edit_distance']['test']['f1_pos']:.4f}" if test_labelled else ""))

        # ---- 字符 Jaccard ----
        s_val = score_jaccard(val_rows)
        s_test = score_jaccard(test_rows) if test_labelled else []
        thr = find_best_threshold(s_val, y_val)
        entry["methods"]["char_jaccard"] = {
            "threshold": round(float(thr), 4),
            "val": eval_split(s_val, y_val, thr),
            "test": eval_split(s_test, y_test, thr) if test_labelled else None,
        }
        print(f"  Jaccard     thr={thr:.2f}  val F1pos={entry['methods']['char_jaccard']['val']['f1_pos']:.4f}"
              + (f"  test F1pos={entry['methods']['char_jaccard']['test']['f1_pos']:.4f}" if test_labelled else ""))

        # ---- TF-IDF + LinearSVC ----
        t0 = time.time()
        s_val, fit_s = score_tfidf_svm(train_rows, val_rows)
        s_test = score_tfidf_svm(train_rows, test_rows)[0] if test_labelled else []
        thr = search_threshold(s_val, y_val)
        entry["methods"]["tfidf_svm"] = {
            "threshold": round(float(thr), 4),
            "val": eval_split(s_val, y_val, thr),
            "test": eval_split(s_test, y_test, thr) if test_labelled else None,
            "fit_s": round(fit_s, 1),
            "total_s": round(time.time() - t0, 1),
        }
        print(f"  TFIDF+SVM   thr={thr:.3f}  val F1pos={entry['methods']['tfidf_svm']['val']['f1_pos']:.4f}"
              + (f"  test F1pos={entry['methods']['tfidf_svm']['test']['f1_pos']:.4f}" if test_labelled else ""))

        report[ds] = entry

    (OUT / "baselines.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 → outputs/exp/baselines.json")


if __name__ == "__main__":
    main()
