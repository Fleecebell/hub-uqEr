# -*- coding: utf-8 -*-
"""
画图（第八周作业）：报告里所有图都由这个脚本生成，保证「数字 → 图」可复现

产出（outputs/figures_exp/）：
  1. loss_curves.png          Bi/Triplet/Cross 的训练 loss 曲线（AFQMC vs LCQMC）
  2. dataset_methods.png      三个数据集 × 三种方法的 F1(正例)
  3. backbone.png             三个基模 × 三种方法（LCQMC）
  4. transfer_heatmap.png     跨域迁移矩阵（3×3）
  5. threshold_drift.png      阈值漂移（checkpoint 阈值 vs 目标域重搜阈值）
  6. sim_distributions.png    最优 BiEncoder 的正/负样本相似度分布
  7. cascade_recall.png       两阶段：BiEncoder Recall@K 与加入 CrossEncoder 之后
  8. cost_scatter.png         精度 vs 训练/推理成本

用法（在 code/ 目录下，collect.py 之后）：
  python exp/analysis.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "outputs" / "exp"
LOGS = ROOT / "outputs" / "logs"
FIG = ROOT / "outputs" / "figures_exp"
EVAL = EXP / "eval"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

COLORS = {"BiEncoder-Cosine": "#1f77b4", "BiEncoder-Triplet": "#2ca02c", "CrossEncoder": "#d62728"}
METHOD_ORDER = ["BiEncoder-Cosine", "BiEncoder-Triplet", "CrossEncoder"]
DS_CN = {"afqmc": "AFQMC(金融)", "lcqmc": "LCQMC(通用)", "bq_corpus": "BQ(银行客服)"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / name
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    try:
        shown = p.relative_to(ROOT)
    except ValueError:                     # 自检时 FIG 可能在项目外
        shown = p
    print(f"  → {shown}")


def read_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ── 1. loss 曲线 ──────────────────────────────────────────────────────────
def fig_loss_curves():
    # 只画 AFQMC / LCQMC 两个主数据集，避免 6 条线糊在一起
    combos = [
        ("biencoder_cosine_afqmc_bert", "Bi-余弦 · AFQMC", "#1f77b4", "-"),
        ("biencoder_cosine_lcqmc_bert", "Bi-余弦 · LCQMC", "#1f77b4", "--"),
        ("biencoder_triplet_afqmc_bert", "Bi-Triplet · AFQMC", "#2ca02c", "-"),
        ("biencoder_triplet_lcqmc_bert", "Bi-Triplet · LCQMC", "#2ca02c", "--"),
        ("crossencoder_afqmc_bert", "Cross · AFQMC", "#d62728", "-"),
        ("crossencoder_lcqmc_bert", "Cross · LCQMC", "#d62728", "--"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plotted = 0
    for ax, kind in zip(axes, ["biencoder", "crossencoder"]):
        for stem, label, color, ls in combos:
            if not stem.startswith(kind):
                continue
            p = LOGS / f"{stem}_steps.jsonl"
            if not p.exists():
                continue
            df = pd.DataFrame(read_jsonl(p))
            if df.empty:
                continue
            # 横轴：全局步数（epoch 累加）
            df["global_step"] = (df["epoch"] - 1) * df.groupby("epoch")["step"].transform("max").max() + df["step"]
            ax.plot(df["global_step"], df["loss"], label=label, color=color, ls=ls, lw=1.2, alpha=0.85)
            plotted += 1
        ax.set_xlabel("训练步数")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title("BiEncoder 训练 loss（CosineEmbedding / Triplet）")
    axes[1].set_title("CrossEncoder 训练 loss（交叉熵）")
    if plotted:
        save(fig, "loss_curves.png")
    else:
        plt.close(fig)


# ── 2. 数据集 × 方法 ─────────────────────────────────────────────────────
def fig_dataset_methods():
    own = pd.read_csv(EXP / "results_own.csv")
    own = own[own["model"] == "bert"]
    own = own[own.apply(lambda r: r["split"] == ("validation" if r["eval_ds"] == "afqmc" else "test"), axis=1)]
    if own.empty:
        return
    piv = own.pivot_table(index="eval_ds", columns="method_cn", values="f1_pos").reindex(columns=METHOD_ORDER)
    order = [d for d in ["lcqmc", "bq_corpus", "afqmc"] if d in piv.index]

    x = np.arange(len(order))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, m in enumerate(METHOD_ORDER):
        vals = piv.loc[order, m].values
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=COLORS[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_CN.get(d, d) for d in order])
    ax.set_ylabel("F1（正例）")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.set_title("换数据集：同一套配方（BERT-base / 4 层 / 3 epoch）下三种方法的 F1(正例)")
    save(fig, "dataset_methods.png")


# ── 3. 基模对比 ──────────────────────────────────────────────────────────
def fig_backbone():
    own = pd.read_csv(EXP / "results_own.csv")
    own = own[(own["eval_ds"] == "lcqmc") & (own["split"] == "test")]
    if own.empty:
        return
    piv = own.pivot_table(index="model_cn", columns="method_cn", values="f1_pos").reindex(columns=METHOD_ORDER)
    order = [m for m in ["BERT-base", "RoBERTa-wwm-ext", "MacBERT-base"] if m in piv.index]
    x = np.arange(len(order))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, m in enumerate(METHOD_ORDER):
        vals = piv.loc[order, m].values
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=COLORS[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("F1（正例）")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.set_title("换基模：LCQMC 测试集，三种方法 × 三个预训练权重")
    save(fig, "backbone.png")


# ── 4. 跨域热力图 ────────────────────────────────────────────────────────
def fig_transfer_heatmap():
    tr = pd.read_csv(EXP / "results_transfer.csv")
    own = pd.read_csv(EXP / "results_own.csv")
    df = pd.concat([tr, own])
    df = df[(df["model"] == "bert") & (df["method"] == "bi_cosine")]
    df = df[df.apply(lambda r: r["split"] == ("validation" if r["eval_ds"] == "afqmc" else "test"), axis=1)]
    if df.empty:
        return
    order = ["lcqmc", "bq_corpus", "afqmc"]
    mat = df.pivot_table(index="train_ds", columns="eval_ds", values="f1_pos").reindex(index=order, columns=order)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    data = mat.values.astype(float)
    im = ax.imshow(data, cmap="YlOrRd", vmin=0.3, vmax=0.9)
    ax.set_xticks(range(len(order)))
    ax.set_yticks(range(len(order)))
    ax.set_xticklabels([DS_CN[d] for d in order], fontsize=9)
    ax.set_yticklabels([DS_CN[d] for d in order], fontsize=9)
    ax.set_xlabel("评测域（test）")
    ax.set_ylabel("训练域（train）")
    for i in range(len(order)):
        for j in range(len(order)):
            v = data[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color="white" if v > 0.72 else "black", fontsize=11)
    fig.colorbar(im, ax=ax, label="F1（正例）")
    ax.set_title("跨域迁移（BiEncoder-Cosine，沿用源域阈值）")
    save(fig, "transfer_heatmap.png")


# ── 5. 阈值漂移 ──────────────────────────────────────────────────────────
def fig_threshold_drift():
    own = pd.read_csv(EXP / "results_own.csv")
    own = own[(own["model"] == "bert") & own["method"].str.startswith("bi_")]
    own = own[own["threshold_researched"].notna()]
    own = own[own.apply(lambda r: r["split"] == ("validation" if r["eval_ds"] == "afqmc" else "test"), axis=1)]
    if own.empty:
        return
    own = own.sort_values(["eval_ds", "method"])
    labels = [f"{DS_CN.get(r.eval_ds, r.eval_ds)}\n{r.method_cn.replace('BiEncoder-', '')}"
              for r in own.itertuples()]
    x = np.arange(len(own))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w / 2, own["threshold"], w, label="checkpoint 阈值（源域 val 搜出）", color="#888888")
    ax.bar(x + w / 2, own["threshold_researched"], w, label="目标集重搜阈值", color="#e377c2")
    for i, (a, b) in enumerate(zip(own["threshold"], own["threshold_researched"])):
        ax.annotate("", xy=(i + w / 2, b), xytext=(i - w / 2, a),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=0.8, alpha=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("余弦相似度阈值")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("阈值漂移：同一个 checkpoint，换数据集就要重标阈值")
    save(fig, "threshold_drift.png")


# ── 6. 相似度分布 ────────────────────────────────────────────────────────
def fig_sim_distributions():
    cands = sorted(EVAL.glob("bi_cosine__trained-lcqmc__eval-lcqmc__test.npz"))
    if not cands:
        return
    z = np.load(cands[0])
    scores, labels = z["scores"], z["labels"]
    own = pd.read_csv(EXP / "results_own.csv")
    row = own[(own["method"] == "bi_cosine") & (own["eval_ds"] == "lcqmc") &
              (own["split"] == "test") & (own["model"] == "bert")]
    thr = float(row["threshold"].iloc[0]) if len(row) else 0.5

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores[labels == 1], bins=60, alpha=0.6, density=True, color="#2196F3",
            label=f"正例 (n={int((labels == 1).sum()):,})")
    ax.hist(scores[labels == 0], bins=60, alpha=0.6, density=True, color="#F44336",
            label=f"负例 (n={int((labels == 0).sum()):,})")
    ax.axvline(thr, color="black", ls="--", lw=1.4, label=f"阈值 {thr:.2f}")
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("密度")
    ax.set_title("BiEncoder-Cosine（LCQMC）在测试集上的相似度分布")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, "sim_distributions.png")


# ── 7. 级联召回曲线 ──────────────────────────────────────────────────────
def fig_cascade():
    files = sorted(EXP.glob("cascade_*.json"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        s1 = d["stage1_biencoder"]
        ks = [1, 5, 10, 50, 100]
        vals = [s1[f"recall@{k}"] for k in ks]
        ax.plot(ks, vals, marker="o", label=f"Bi 召回（{d['dataset']}，池 {d['pool_size']:,}）")
        if d["dataset"] == "lcqmc":
            c = d["stage2_cascade"]
            ax.scatter([1], [c["recall@1_p1"]], marker="*", s=180, color="#d62728", zorder=5,
                       label=f"Bi+Cross 级联 P@1={c['recall@1_p1']:.3f}")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 50, 100])
    ax.set_xticklabels(["1", "5", "10", "50", "100"])
    ax.set_xlabel("K（取回候选数）")
    ax.set_ylabel("Recall@K")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("两阶段检索：BiEncoder 召回率随 K 的变化，以及 CrossEncoder 精排后的 P@1")
    save(fig, "cascade_recall.png")


# ── 8. 精度-成本 ─────────────────────────────────────────────────────────
def fig_cost():
    own = pd.read_csv(EXP / "results_own.csv")
    ts = pd.read_csv(EXP / "train_stats.csv")
    if own.empty or ts.empty:
        return
    m = own[(own["eval_ds"] == "lcqmc") & (own["split"] == "test") & (own["model"] == "bert")]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for r in m.itertuples():
        run = {"BiEncoder-Cosine": "biencoder_cosine_lcqmc_bert",
               "BiEncoder-Triplet": "biencoder_triplet_lcqmc_bert",
               "CrossEncoder": "crossencoder_lcqmc_bert"}[r.method_cn]
        t = ts[ts["run"] == run]
        if t.empty or pd.isna(t["train_elapsed_s"].iloc[0]):
            continue
        sec = float(t["train_elapsed_s"].iloc[0])
        ax.scatter(sec / 60, r.f1_pos, s=120, color=COLORS[r.method_cn], label=r.method_cn)
        ax.annotate(f"{r.f1_pos:.3f}", (sec / 60, r.f1_pos), textcoords="offset points",
                    xytext=(6, 6), fontsize=8)
    ax.set_xlabel("训练耗时（分钟，单卡 3060）")
    ax.set_ylabel("F1（正例）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("LCQMC：精度 vs 训练成本（4 层 BERT，3 epoch）")
    save(fig, "cost_scatter.png")


def main():
    print("生成图表：")
    fig_loss_curves()
    fig_dataset_methods()
    fig_backbone()
    fig_transfer_heatmap()
    fig_threshold_drift()
    fig_sim_distributions()
    fig_cascade()
    fig_cost()
    print("完成。")


if __name__ == "__main__":
    main()
