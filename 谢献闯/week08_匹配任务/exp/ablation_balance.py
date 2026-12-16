# -*- coding: utf-8 -*-
"""
补充实验 D：AFQMC 上的「类别配比」消融（解释 CrossEncoder 为什么退化）

背景：实验一发现 AFQMC 上 CrossEncoder 的 F1(正例) 明显低于 BiEncoder，
训练日志显示它第 1 个 epoch 直接退化成「全判不相似」。原因是训练集正例只占 30.8%，
不加权的交叉熵前期被多数类吃掉。

这个脚本把课程 train.py 里自带的 --balance_train 打开（正负各半，共 20,000 条），
看「同一份数据、只改训练集配比」能不能把这个退化治住。两个细节必须一起改对：

  1. CrossEncoder 要加 --select_metric pos_f1。默认按 weighted F1 选 checkpoint，
     平衡采样训出来的模型在第 1 个 epoch（还没学出来）就可能 because 多数类仍占
     验证集 69% 而拿到较高 weighted F1，从而被误选。
  2. 阈值仍然只在验证集上搜，评测集不参与任何选择。

用法（在 code/ 目录下）：
  python exp/ablation_balance.py
产物：
  outputs/checkpoints/{biencoder_cosine,crossencoder}_afqmc_bal_best.pt
  outputs/exp/eval/*afqmc_bal*.json
  outputs/exp/balance_ablation.json
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "outputs" / "checkpoints"
EVAL = ROOT / "outputs" / "exp" / "eval"
EXP = ROOT / "outputs" / "exp"
BAL = 20000          # 正负各 10,000 条


def run(cmd, log_name):
    log = ROOT / "outputs" / "exp" / "run_logs" / log_name
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        print("  $ " + " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, text=True)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--only", default="both", choices=["both", "bi", "ce"],
                    help="只跑某一个范式（时间紧时先跑 CrossEncoder，它才是退化的那个）")
    args = ap.parse_args()

    exp = [sys.executable, "biencoder/train.py", "--data_dir", "data/afqmc",
           "--bert_path", "models/bert-base-chinese",
           "--loss", "cosine", "--balance_train", str(BAL), "--tag", "afqmc_bal",
           "--epochs", "3", "--num_hidden_layers", "4", "--batch_size", "32",
           "--lr", "2e-5", "--seed", "42"]
    ce = [sys.executable, "crossencoder/train.py", "--data_dir", "data/afqmc",
          "--bert_path", "models/bert-base-chinese",
          "--balance_train", str(BAL), "--select_metric", "pos_f1", "--tag", "afqmc_bal",
          "--epochs", "3", "--num_hidden_layers", "4", "--batch_size", "32",
          "--lr", "2e-5", "--seed", "42"]

    t0 = time.time()
    if not args.skip_train:
        if args.only in ("both", "bi"):
            print("[训练] 平衡采样：BiEncoder-Cosine …")
            ok1 = run(exp, "bi_cosine__afqmc_bal.log")
            print(f"  {'ok' if ok1 else 'FAIL'}")
        if args.only in ("both", "ce"):
            print("[训练] 平衡采样：CrossEncoder（按 pos_f1 选 checkpoint）…")
            ok2 = run(ce, "ce__afqmc_bal.log")
            print(f"  {'ok' if ok2 else 'FAIL'}")

    # 评测：两种范式在 AFQMC validation 上（阈值来自 checkpoint）
    out = {}
    for kind, name in (("biencoder", "bi_cosine"), ("crossencoder", "ce")):
        ckpt = CKPT / f"{'biencoder_cosine' if kind == 'biencoder' else 'crossencoder'}_afqmc_bal_best.pt"
        if not ckpt.exists():
            print(f"  [skip] {ckpt.name} 不存在")
            continue
        dst = EVAL / f"{name}__trained-afqmc_bal__eval-afqmc__validation.json"
        cmd = [sys.executable, "exp/evaluate.py", "--kind", kind,
               "--ckpt", str(ckpt), "--bert_path", "models/bert-base-chinese",
               "--data_dir", "data/afqmc", "--split", "validation", "--out", str(dst)]
        ok = run(cmd, f"eval__{name}__afqmc_bal.log")
        if ok:
            out[name] = json.loads(dst.read_text(encoding="utf-8"))

    # 对照：未平衡的原始结果（来自实验一）
    base = {}
    for name in ("bi_cosine", "ce"):
        p = EVAL / f"{name}__trained-afqmc__eval-afqmc__validation.json"
        if p.exists():
            base[name] = json.loads(p.read_text(encoding="utf-8"))

    payload = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "balance_train_pairs": BAL,
        "elapsed_s": round(time.time() - t0, 1),
        "unbalanced": {k: v["metrics"] for k, v in base.items()},
        "balanced": {k: v["metrics"] for k, v in out.items()},
        "balanced_extra": {k: {"threshold_researched": v.get("threshold_researched"),
                               "threshold_shift": v.get("threshold_shift")}
                           for k, v in out.items()},
    }
    (EXP / "balance_ablation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 平衡采样消融（AFQMC validation，F1 正例）===")
    for name, cn in (("bi_cosine", "BiEncoder-Cosine"), ("ce", "CrossEncoder")):
        a = payload["unbalanced"].get(name, {}).get("f1_pos")
        b = payload["balanced"].get(name, {}).get("f1_pos")
        if a is not None and b is not None:
            print(f"  {cn:<18} 不均衡 {a:.4f} → 平衡 {b:.4f}  ({(b - a) * 100:+.1f} 个点)")
    print(f"→ {(EXP / 'balance_ablation.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
