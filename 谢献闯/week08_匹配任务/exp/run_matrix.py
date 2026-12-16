# -*- coding: utf-8 -*-
"""
实验矩阵调度器（第八周作业）

为什么不用课程里的 run_all_rerun.ps1：
  课程脚本是"串行跑一遍课程默认配置"。本次作业要跑 15 组配置（3 数据集 × 3 方法 +
  2 个额外基模 × 3 方法），串行要两个多小时；而且中途断了要能续跑、每组的 stdout
  要能单独翻。所以这里用一个小调度器：
    - 并发 N 个进程（单卡 3060，4 层 BERT 显存很小，2~3 并发能压满 GPU）
    - 每个 run 有自己的 console 日志 + 状态记录
    - checkpoint 已存在则跳过（断点续跑，不会白烧一小时）

用法（在 code/ 目录下）：
  python exp/run_matrix.py                 # 跑全部未完成的 run
  python exp/run_matrix.py --only lcqmc    # 只跑 tag 里含 lcqmc 的
  python exp/run_matrix.py --workers 3     # 并发度
  python exp/run_matrix.py --dry_run       # 只打印命令
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LOG_DIR = ROOT / "outputs" / "logs"
RUN_LOG_DIR = ROOT / "outputs" / "exp" / "run_logs"
CKPT_DIR = ROOT / "outputs" / "checkpoints"

MODELS = {
    "bert":    "models/bert-base-chinese",
    "roberta": "models/chinese-roberta-wwm-ext",
    "macbert": "models/chinese-macbert-base",
}

DATASETS = ["afqmc", "lcqmc", "bq_corpus"]

# 课程标准配方：4 层 BERT / 3 epoch / batch 32 / lr 2e-5 / seed 42
# （保持和课件数字同一口径；基模对比也沿用同一配方，只换权重）
COMMON = ["--epochs", "3", "--num_hidden_layers", "4",
          "--batch_size", "32", "--lr", "2e-5", "--seed", "42"]


def build_runs():
    runs = []

    # ── 实验一：换数据集（固定基模 bert-base-chinese）──────────────────────
    for ds in DATASETS:
        tag = f"{ds}_bert"
        for loss in ("cosine", "triplet"):
            runs.append({
                "id": f"bi_{loss}__{tag}",
                "group": "dataset",
                "kind": "biencoder",
                "tag": tag,
                "dataset": ds,
                "model": "bert",
                "cmd": [sys.executable, "biencoder/train.py",
                        "--data_dir", f"data/{ds}",
                        "--bert_path", MODELS["bert"],
                        "--loss", loss, "--tag", tag] + COMMON,
                "ckpt": CKPT_DIR / f"biencoder_{loss}_{tag}_best.pt",
            })
        runs.append({
            "id": f"ce__{tag}",
            "group": "dataset",
            "kind": "crossencoder",
            "tag": tag,
            "dataset": ds,
            "model": "bert",
            "cmd": [sys.executable, "crossencoder/train.py",
                    "--data_dir", f"data/{ds}",
                    "--bert_path", MODELS["bert"],
                    "--tag", tag] + COMMON,
            "ckpt": CKPT_DIR / f"crossencoder_{tag}_best.pt",
        })

    # ── 实验二：换基模（固定数据集 LCQMC，通用域、最大、正负最平衡）────────
    for m in ("roberta", "macbert"):
        tag = f"lcqmc_{m}"
        for loss in ("cosine", "triplet"):
            runs.append({
                "id": f"bi_{loss}__{tag}",
                "group": "backbone",
                "kind": "biencoder",
                "tag": tag,
                "dataset": "lcqmc",
                "model": m,
                "cmd": [sys.executable, "biencoder/train.py",
                        "--data_dir", "data/lcqmc",
                        "--bert_path", MODELS[m],
                        "--loss", loss, "--tag", tag] + COMMON,
                "ckpt": CKPT_DIR / f"biencoder_{loss}_{tag}_best.pt",
            })
        runs.append({
            "id": f"ce__{tag}",
            "group": "backbone",
            "kind": "crossencoder",
            "tag": tag,
            "dataset": "lcqmc",
            "model": m,
            "cmd": [sys.executable, "crossencoder/train.py",
                    "--data_dir", "data/lcqmc",
                    "--bert_path", MODELS[m],
                    "--tag", tag] + COMMON,
            "ckpt": CKPT_DIR / f"crossencoder_{tag}_best.pt",
        })

    return runs


def run_one(run, dry_run=False):
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUN_LOG_DIR / f"{run['id']}.log"
    if run["ckpt"].exists():
        return {**run, "status": "skipped", "seconds": 0.0}

    if dry_run:
        return {**run, "status": "dry", "seconds": 0.0}

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(" ".join(run["cmd"]) + "\n\n")
        f.flush()
        p = subprocess.run(run["cmd"], cwd=str(ROOT), stdout=f,
                           stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    status = "ok" if (p.returncode == 0 and run["ckpt"].exists()) else "fail"
    return {**run, "status": status, "seconds": round(dt, 1),
            "returncode": p.returncode}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    runs = [r for r in build_runs() if args.only in r["id"]]
    print(f"共 {len(runs)} 个 run，并发 {args.workers}\n")
    for r in runs:
        print(f"  - {r['id']:<28} ckpt={'存在' if r['ckpt'].exists() else '待训练'}")

    t_all = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, r, args.dry_run): r for r in runs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append({k: (str(v) if isinstance(v, Path) else v)
                            for k, v in res.items()})
            print(f"[{res['status']:<8}] {res['id']:<28} {res.get('seconds', 0):>7.1f}s")

    # 汇总
    out = ROOT / "outputs" / "exp" / "run_matrix_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
               "total_seconds": round(time.time() - t_all, 1),
               "results": sorted(results, key=lambda r: r["id"])}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    n_ok = sum(1 for r in results if r["status"] in ("ok", "skipped"))
    print(f"\n完成 {n_ok}/{len(results)}，总耗时 {(time.time()-t_all)/60:.1f} 分钟")
    print(f"状态 → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
