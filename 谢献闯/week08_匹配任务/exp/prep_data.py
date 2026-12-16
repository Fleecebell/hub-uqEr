# -*- coding: utf-8 -*-
"""
数据准备与体检（第八周作业：更换数据集）

课程原始数据只有 AFQMC 一条主线；本次作业把 LCQMC / BQ Corpus 也整理成
**同一套 (train/validation/test).jsonl + 同一套字段 {"sentence1","sentence2","label"}**，
这样 `baseline/`、`biencoder/`、`crossencoder/`、`eval/` 里的脚本一行都不用改就能换数据集跑。

同时做三件"换数据集必须先做的事"（第六周踩过的坑，这里正面复现）：
  1. 正负比 —— 决定评测能不能只看 Acc（AFQMC 负例 69%，全判不相似就是 0.69 Acc）；
  2. 长度分布 —— 决定 max_length 选 64 还是 128（截断会把长句的匹配信号切掉）；
  3. 训练/验证/测试的**完全重复句对** —— 重复即泄漏，会把 F1 抬高一两个点。

用法（在 code/ 目录下）：
  python exp/prep_data.py
产物：
  code/data/lcqmc/{train,validation,test}.jsonl
  code/data/bq_corpus/{train,validation,test}.jsonl
  code/data/afqmc/{train,validation,test}.jsonl        （课程原文件，只做字段校验）
  outputs/exp/data_stats.json                          供报告引用
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "exp"


def load_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dump_jsonl(rows, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(r):
    """字段统一 + 去掉首尾空白；label 强转 int"""
    return {
        "sentence1": str(r["sentence1"]).strip(),
        "sentence2": str(r["sentence2"]).strip(),
        "label": int(r["label"]),
    }


def pair_key(r):
    """无序句对指纹：相同两句不同顺序视为同一对（避免顺序造成的伪泄漏）"""
    a, b = r["sentence1"], r["sentence2"]
    return (a, b) if a <= b else (b, a)


def pct(v, q):
    if not v:
        return 0
    v = sorted(v)
    i = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
    return v[i]


def describe(name, splits):
    """统计正负比 / 长度 / 重复"""
    info = {"dataset": name, "splits": {}}
    for split, rows in splits.items():
        labels = [r["label"] for r in rows]
        c = Counter(labels)
        lens = [len(r["sentence1"]) for r in rows] + [len(r["sentence2"]) for r in rows]
        info["splits"][split] = {
            "n": len(rows),
            "pos": c.get(1, 0),
            "neg": c.get(0, 0),
            "unlabeled": c.get(-1, 0),
            "pos_ratio": round(c.get(1, 0) / max(1, len(rows)), 4),
            "char_len_p50": pct(lens, 0.50),
            "char_len_p95": pct(lens, 0.95),
            "char_len_max": max(lens) if lens else 0,
            "char_len_mean": round(sum(lens) / max(1, len(lens)), 2),
        }

    # 泄漏/重复分析（只在有标签的 split 之间做）
    train = splits.get("train", [])
    tr_keys = Counter(pair_key(r) for r in train)
    info["duplicates"] = {
        "train_internal_dup_pairs": sum(v - 1 for v in tr_keys.values() if v > 1),
        "train_unique_pairs": len(tr_keys),
    }
    for split in ("validation", "test"):
        rows = splits.get(split, [])
        if not rows:
            continue
        hit = sum(1 for r in rows if pair_key(r) in tr_keys)
        info["duplicates"][f"{split}_overlap_train"] = hit
        info["duplicates"][f"{split}_overlap_train_ratio"] = round(hit / len(rows), 4)
    return info


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ── LCQMC：通用域（开放域问答式口语），训练集课程只给了 30k 采样 ──────────
    lc_train = [norm(r) for r in load_jsonl(DATA / "lcqmc" / "train_sample_30k.jsonl")]
    lc_val = [norm(r) for r in load_jsonl(DATA / "lcqmc" / "validation.jsonl")]
    lc_test = [norm(r) for r in load_jsonl(DATA / "lcqmc" / "test.jsonl")]
    # 课程原文件叫 train_sample_30k.jsonl，这里落成统一名字 train.jsonl（不删原文件）
    dump_jsonl(lc_train, DATA / "lcqmc" / "train.jsonl")
    dump_jsonl(lc_val, DATA / "lcqmc" / "validation.jsonl")
    dump_jsonl(lc_test, DATA / "lcqmc" / "test.jsonl")

    # ── BQ Corpus：银行客服域（与 AFQMC 同为金融，但只有 10k 训练采样）────────
    bq_train = [norm(r) for r in load_jsonl(DATA / "bq_corpus" / "train_sample_10k.jsonl")]
    bq_val = [norm(r) for r in load_jsonl(DATA / "bq_corpus" / "validation.jsonl")]
    bq_test = [norm(r) for r in load_jsonl(DATA / "bq_corpus" / "test.jsonl")]
    dump_jsonl(bq_train, DATA / "bq_corpus" / "train.jsonl")
    dump_jsonl(bq_val, DATA / "bq_corpus" / "validation.jsonl")
    dump_jsonl(bq_test, DATA / "bq_corpus" / "test.jsonl")

    # ── AFQMC：金融域（课程主线，原样使用）─────────────────────────────────
    af_train = [norm(r) for r in load_jsonl(DATA / "afqmc" / "train.jsonl")]
    af_val = [norm(r) for r in load_jsonl(DATA / "afqmc" / "validation.jsonl")]
    af_test = [norm(r) for r in load_jsonl(DATA / "afqmc" / "test.jsonl")]
    dump_jsonl(af_train, DATA / "afqmc" / "train.jsonl")
    dump_jsonl(af_val, DATA / "afqmc" / "validation.jsonl")
    dump_jsonl(af_test, DATA / "afqmc" / "test.jsonl")

    stats = [
        describe("afqmc", {"train": af_train, "validation": af_val, "test": af_test}),
        describe("lcqmc", {"train": lc_train, "validation": lc_val, "test": lc_test}),
        describe("bq_corpus", {"train": bq_train, "validation": bq_val, "test": bq_test}),
    ]

    with open(OUT / "data_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    for s in stats:
        print(f"\n=== {s['dataset']} ===")
        for split, d in s["splits"].items():
            print(f"  {split:<11} n={d['n']:>6,}  正={d['pos']:>5,} ({d['pos_ratio']:.1%})  "
                  f"负={d['neg']:>5,}  未标注={d['unlabeled']:>4}  "
                  f"字符长度 p50={d['char_len_p50']} p95={d['char_len_p95']} max={d['char_len_max']}")
        print(f"  重复: {s['duplicates']}")

    print(f"\n统计已写入 → {OUT / 'data_stats.json'}")


if __name__ == "__main__":
    main()
