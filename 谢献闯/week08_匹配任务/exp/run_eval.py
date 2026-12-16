# -*- coding: utf-8 -*-
"""
批量评测（第八周作业）：把训练好的 checkpoint 在「本域 + 跨域」上统一评一遍

三组评测：
  A. 本域：每个 checkpoint 在它训练用的数据集上评 validation 与 test（主表 + 阈值漂移）
  B. 跨域迁移：3 个训练集 × 3 个测试集 的矩阵（同域那一格就是 A 的结果）。
     只评目标域的主 split（test；AFQMC 用 validation），够画矩阵即可
  C. 阈值漂移：跨域时沿用源域阈值 vs 在目标域重搜阈值，两个数都记录

评测本身是「加载模型 + 跑一遍推理」，彼此独立，所以支持并发（--workers）。

用法（在 code/ 目录下，训练全部完成后跑）：
  python exp/run_eval.py                # A + B
  python exp/run_eval.py --only_own     # 只跑 A
  python exp/run_eval.py --workers 2
产物：
  outputs/exp/eval/<method>__trained-<ds>__eval-<ds>__<split>.json
  outputs/exp/eval/summary.json
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "outputs" / "checkpoints"
EVAL_DIR = ROOT / "outputs" / "exp" / "eval"
DATA = ROOT / "data"

MODELS = {
    "bert": "models/bert-base-chinese",
    "roberta": "models/chinese-roberta-wwm-ext",
    "macbert": "models/chinese-macbert-base",
}
DATASETS = ["afqmc", "lcqmc", "bq_corpus"]

METHODS = {
    "bi_cosine":  ("biencoder", "biencoder_cosine_{tag}_best.pt"),
    "bi_triplet": ("biencoder", "biencoder_triplet_{tag}_best.pt"),
    "ce":         ("crossencoder", "crossencoder_{tag}_best.pt"),
}


def primary_split(ds):
    """AFQMC 的 test 无标签（label=-1），主口径用 validation"""
    return "validation" if ds == "afqmc" else "test"


def all_splits(ds):
    return ["validation"] if ds == "afqmc" else ["validation", "test"]


def run_eval(kind, ckpt, bert_path, data_dir, split, out, save_scores=False):
    cmd = [sys.executable, "exp/evaluate.py",
           "--kind", kind, "--ckpt", str(ckpt), "--bert_path", bert_path,
           "--data_dir", str(data_dir), "--split", split, "--out", str(out)]
    if save_scores:
        cmd.append("--save_scores")
    log = out.with_suffix(".log")
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, text=True)
    return (p.returncode == 0 and out.exists()), out.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only_own", action="store_true", help="只评本域，跳过跨域矩阵")
    ap.add_argument("--only", default="", help="只评 method 名里含该子串的")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []

    # ── A. 本域（validation + test）───────────────────────────────────────
    for ds in DATASETS:
        for mname, (kind, tpl) in METHODS.items():
            if args.only and args.only not in mname:
                continue
            ckpt = CKPT_DIR / tpl.format(tag=f"{ds}_bert")
            if not ckpt.exists():
                print(f"  [skip] {ckpt.name} 不存在")
                continue
            for split in all_splits(ds):
                out = EVAL_DIR / f"{mname}__trained-{ds}__eval-{ds}__{split}.json"
                if out.exists():
                    continue
                jobs.append((kind, ckpt, MODELS["bert"], DATA / ds, split, out,
                             split == primary_split(ds) and mname != "ce"))

    # ── A2. 基模对比（LCQMC）────────────────────────────────────────────
    for m in ("roberta", "macbert"):
        for mname, (kind, tpl) in METHODS.items():
            if args.only and args.only not in mname:
                continue
            ckpt = CKPT_DIR / tpl.format(tag=f"lcqmc_{m}")
            if not ckpt.exists():
                print(f"  [skip] {ckpt.name} 不存在")
                continue
            for split in all_splits("lcqmc"):
                out = EVAL_DIR / f"{mname}__trained-lcqmc_{m}__eval-lcqmc__{split}.json"
                if out.exists():
                    continue
                jobs.append((kind, ckpt, MODELS[m], DATA / "lcqmc", split, out,
                             split == "test" and mname != "ce"))

    # ── B. 跨域矩阵（只评目标域主 split）────────────────────────────────
    if not args.only_own:
        for mname, (kind, tpl) in METHODS.items():
            if args.only and args.only not in mname:
                continue
            for src in DATASETS:
                ckpt = CKPT_DIR / tpl.format(tag=f"{src}_bert")
                if not ckpt.exists():
                    continue
                for tgt in DATASETS:
                    if tgt == src:
                        continue
                    split = primary_split(tgt)
                    out = EVAL_DIR / f"{mname}__trained-{src}__eval-{tgt}__{split}.json"
                    if out.exists():
                        continue
                    jobs.append((kind, ckpt, MODELS["bert"], DATA / tgt, split, out, False))

    print(f"待评测 {len(jobs)} 个（并发 {args.workers}）")
    t_all = time.time()
    done, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_eval, *j): j for j in jobs}
        for fut in as_completed(futs):
            ok, name = fut.result()
            (done if ok else failed).append(name)
            print(f"  [{'ok' if ok else 'FAIL'}] {name}")

    elapsed = time.time() - t_all
    payload = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
               "elapsed_s": round(elapsed, 1), "ok": done, "failed": failed}
    (EVAL_DIR / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成 {len(done)} 个评测，失败 {len(failed)}，耗时 {elapsed / 60:.1f} 分钟")
    if failed:
        print("失败列表:", failed)


if __name__ == "__main__":
    main()
