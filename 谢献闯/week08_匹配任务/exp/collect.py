# -*- coding: utf-8 -*-
"""
结果汇总（第八周作业）：把散落的 JSON 日志收成一张可比的表

输入（都是前面脚本的产物）：
  outputs/logs/*_train.json          训练曲线 / 耗时 / 参数量 / 峰值显存
  outputs/exp/eval/*.json            每次评测的指标
  outputs/exp/baselines.json         词面基线
  outputs/exp/cascade_*.json         两阶段级联
  outputs/exp/data_stats.json        数据体检

输出：
  outputs/exp/results_own.csv        本域主表（一行 = 一组配置 × 一个 split）
  outputs/exp/results_transfer.csv   跨域矩阵
  outputs/exp/train_stats.csv        训练成本表
  outputs/exp/pivot_*.csv            报告用的透视表
  outputs/exp/tables.md              markdown 表（便于贴进报告）

用法（在 code/ 目录下）：
  python exp/collect.py
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs" / "logs"
EXP = ROOT / "outputs" / "exp"
EVAL = EXP / "eval"

METHOD_CN = {
    "bi_cosine": "BiEncoder-Cosine",
    "bi_triplet": "BiEncoder-Triplet",
    "ce": "CrossEncoder",
}
MODEL_CN = {"bert": "BERT-base", "roberta": "RoBERTa-wwm-ext", "macbert": "MacBERT-base"}
METHOD_ORDER = ["BiEncoder-Cosine", "BiEncoder-Triplet", "CrossEncoder"]


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def parse_eval_rows():
    rows = []
    pat = re.compile(r"(?P<method>[a-z_]+)__trained-(?P<train>[^_]+(?:_[a-z]+)?)__eval-(?P<eval>\w+)__(?P<split>\w+)")
    for p in sorted(EVAL.glob("*.json")):
        if p.name in ("summary.json",):
            continue
        d = load_json(p)
        m = pat.match(p.stem)
        if not m:
            print(f"  [warn] 文件名解析失败: {p.name}")
            continue
        g = m.groupdict()
        train = g["train"]
        if train.startswith("bq"):
            base_ds, model = "bq_corpus", "bert"
        elif "_" in train:
            base_ds, model = train.split("_", 1)
        else:
            base_ds, model = train, "bert"
        met = d["metrics"]
        rows.append({
            "method": g["method"],
            "method_cn": METHOD_CN.get(g["method"], g["method"]),
            "model": model,
            "model_cn": MODEL_CN.get(model, model),
            "train_ds": base_ds,
            "eval_ds": g["eval"],
            "split": g["split"],
            "acc": met["accuracy"],
            "f1_weighted": met["f1"],
            "f1_pos": met["f1_pos"],
            "auc": met.get("auc"),
            "threshold": met.get("threshold"),
            "threshold_researched": d.get("threshold_researched"),
            "threshold_shift": d.get("threshold_shift"),
            "n_samples": met.get("n_samples"),
        })
    return pd.DataFrame(rows)


def parse_train_stats():
    rows = []
    for p in sorted(LOGS.glob("*_train.json")):
        d = load_json(p)
        args = d.get("args", {})
        # 跳过课程随包提供的参考日志（tag 为空、跑在老师机器上）：
        # 它们是"参照物"，不是本次实验的成本记录，混进来会把总耗时算重
        if not args.get("tag"):
            continue
        rows.append({
            "run": d.get("method", p.stem.replace("_train", "")),
            "tag": args.get("tag", ""),
            "dataset": Path(args.get("data_dir", "")).name,
            "loss": args.get("loss"),
            "layers": args.get("num_hidden_layers"),
            "epochs": args.get("epochs"),
            "batch_size": args.get("batch_size"),
            "lr": args.get("lr"),
            "params_M": round(d.get("params", 0) / 1e6, 1) if d.get("params") else None,
            "train_elapsed_s": d.get("train_elapsed_s"),
            "best_epoch": d.get("best_epoch"),
            "best_val_f1": d.get("best_val_f1"),
            "threshold": d.get("threshold"),
            "peak_gpu_mb": d.get("peak_gpu_mb"),
        })
    return pd.DataFrame(rows)


def md_table(df, floatfmt=".4f"):
    try:
        return df.round(4).to_markdown(floatfmt=floatfmt)
    except Exception:
        return df.round(4).to_string()


def main():
    EXP.mkdir(parents=True, exist_ok=True)

    ev = parse_eval_rows()
    ev["is_own"] = ev["train_ds"] == ev["eval_ds"]
    own = ev[ev["is_own"]].copy()
    transfer = ev[~ev["is_own"]].copy()

    own.to_csv(EXP / "results_own.csv", index=False, encoding="utf-8-sig")
    transfer.to_csv(EXP / "results_transfer.csv", index=False, encoding="utf-8-sig")

    ts = parse_train_stats()
    ts.to_csv(EXP / "train_stats.csv", index=False, encoding="utf-8-sig")

    # 主表口径：test（AFQMC test 无标签，用 validation）
    def pick(r):
        return r["split"] == ("validation" if r["eval_ds"] == "afqmc" else "test")

    main_rows = own[own.apply(pick, axis=1)].copy()

    pivot = main_rows.pivot_table(index="eval_ds", columns="method_cn", values="f1_pos")
    pivot = pivot.reindex(columns=METHOD_ORDER)
    pivot.loc["mean"] = pivot.mean()
    pivot.to_csv(EXP / "pivot_f1pos.csv", encoding="utf-8-sig")

    piv_b = main_rows[main_rows["eval_ds"] == "lcqmc"].pivot_table(
        index="model_cn", columns="method_cn", values="f1_pos").reindex(columns=METHOD_ORDER)
    piv_b.to_csv(EXP / "pivot_backbone.csv", encoding="utf-8-sig")

    lines = ["# 报告用表（自动生成，勿手改）\n"]
    lines.append("## 表 A：换数据集（基模 BERT-base，F1 正例）\n")
    lines.append(md_table(pivot))
    lines.append("\n## 表 B：换基模（数据集 LCQMC，F1 正例）\n")
    lines.append(md_table(piv_b))
    lines.append("\n## 表 C：完整指标（本域）\n")
    cols = ["eval_ds", "model_cn", "method_cn", "split", "acc", "f1_weighted",
            "f1_pos", "auc", "threshold", "n_samples"]
    lines.append(md_table(main_rows[cols].sort_values(["eval_ds", "method_cn", "model_cn"])))
    lines.append("\n## 表 D：训练成本\n")
    lines.append(md_table(ts))
    (EXP / "tables.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"本域 {len(own)} 行 / 跨域 {len(transfer)} 行 / 训练记录 {len(ts)} 条")
    print("\n表 A（F1 正例）")
    print(pivot.round(4).to_string())
    print("\n表 B（F1 正例）")
    print(piv_b.round(4).to_string())
    print("\n→ outputs/exp/{results_*.csv, train_stats.csv, pivot_*.csv, tables.md}")


if __name__ == "__main__":
    main()
