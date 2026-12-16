# -*- coding: utf-8 -*-
"""
作业汇总：把「多方法 × 多源域」的所有结果读成两张表 + 两张图

覆盖的方法（全部在 LCQMC / BQ 上训练或拟合，统一在 AFQMC validation 上评测）：
  BERT 组：BiEncoder-Cosine / BiEncoder-Triplet / CrossEncoder
  词面组：BM25 / 编辑距离 / 字符 Jaccard / TF-IDF+LinearSVC

三种阈值口径（与各训练脚本一致）：
  A 干净：源域 dev 搜阈值（afqmc 源域用训练集补集 hold-out）
  B 上界：AFQMC val 上重搜（偏乐观）
  C 先验：只按目标正例率 31% 切分位点

产物：
  outputs/logs/homework_summary.json
  outputs/figures/homework_auc_f1pos.png      方法 × 源域的 AUC / F1(正例)
  outputs/figures/homework_threshold_shift.png 余弦臂在 AFQMC 上的分数分布与阈值
  outputs/logs/homework_badcases.json          典型错例（余弦臂 + CE 臂）

使用方式（在 code/ 下执行）：
  python week08/report.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "outputs" / "logs"
FIG_DIR = ROOT / "outputs" / "figures"
TARGET_FILE = ROOT / "data" / "afqmc" / "validation.jsonl"

SRC_ORDER = ["afqmc", "lcqmc", "bq"]
SRC_LABEL = {
    "afqmc": "AFQMC（域内·34K）",
    "lcqmc": "LCQMC（通用·30K）",
    "bq":    "BQ（银行·10K）",
}

# (方法显示名, eval 文件名后缀)  —— 后缀为空即 homework_<src>_eval.json
BERT_VARIANTS = [
    ("BiEncoder-Cosine",  ""),
    ("BiEncoder-Triplet", "triplet"),
    ("CrossEncoder",      "ce"),
]
LEXICAL_ORDER = ["bm25", "levenshtein", "char_jaccard", "tfidf_svm"]
LEXICAL_LABEL = {
    "bm25": "BM25",
    "levenshtein": "编辑距离",
    "char_jaccard": "字符Jaccard",
    "tfidf_svm": "TF-IDF+SVM",
}
COLORS = {
    "BiEncoder-Cosine": "#1E88E5",
    "BiEncoder-Triplet": "#43A047",
    "CrossEncoder": "#FB8C00",
    "BM25": "#8E24AA",
    "编辑距离": "#00897B",
    "字符Jaccard": "#00ACC1",
    "TF-IDF+SVM": "#6D4C41",
}


def get_cn_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    from matplotlib.font_manager import FontProperties
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc"):
        p = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / name
        if p.exists():
            try:
                return fm.FontProperties(fname=str(p))
            except Exception:
                pass
    return FontProperties()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ── 读取结果 ──────────────────────────────────────────────────────────────

def load_bert_records() -> list[dict]:
    out = []
    for label, tag in BERT_VARIANTS:
        for src in SRC_ORDER:
            fname = f"homework_{src}_{tag}_eval.json" if tag else f"homework_{src}_eval.json"
            p = LOG_DIR / fname
            if not p.exists():
                print(f"  [SKIP] 缺 {fname}")
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            m_a = d.get("metrics_holdout_threshold") or d["metrics_source_threshold"]
            out.append({
                "family": "bert", "method": label, "src": src, "doc": d,
                "thrA": float(m_a["threshold"]),
                "from_holdout": ("metrics_holdout_threshold" in d)
                                or ("hold-out" in str(d.get("source", {}).get("dev_file", ""))),
                "A": m_a,
                "B": d["metrics_target_tuned_threshold"],
                "C": d.get("metrics_prior_threshold", {}),
            })
    return out


def load_lexical_records() -> list[dict]:
    p = LOG_DIR / "homework_baselines_eval.json"
    if not p.exists():
        print("  [SKIP] 缺 homework_baselines_eval.json（先跑 baselines_transfer.py）")
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for method in LEXICAL_ORDER:
        per_src = data.get("methods", {}).get(method, {})
        for src in SRC_ORDER:
            if src not in per_src:
                continue
            d = per_src[src]
            out.append({
                "family": "lexical", "method": LEXICAL_LABEL[method], "src": src, "doc": None,
                "thrA": float(d["threshold_A"]), "from_holdout": (src == "afqmc"),
                "A": d["metrics_A"], "B": d["metrics_B"], "C": d.get("metrics_C", {}),
            })
    return out


# ── 表格 ──────────────────────────────────────────────────────────────────

def print_family(records: list[dict], title: str) -> None:
    if not records:
        return
    print(f"\n{title}")
    hdr = (f"{'方法':<20}{'源域':<7}{'阈值A':>8}{'Acc':>8}{'F1(w)':>8}{'F1(正)':>8}"
           f"{'AUC':>8}{'F1w先验':>9}{'F1w上界':>9}{'漂移':>7}")
    print(hdr)
    print("-" * 100)
    methods = []
    for r in records:
        if r["method"] not in methods:
            methods.append(r["method"])
    for method in methods:
        for src in SRC_ORDER:
            r = next((x for x in records if x["method"] == method and x["src"] == src), None)
            if r is None:
                continue
            drift = float(r["B"]["threshold"]) - r["thrA"]
            mark = "*" if r["from_holdout"] else ""
            print(f"{method:<20}{src + mark:<7}{r['thrA']:>8.2f}"
                  f"{r['A']['accuracy']:>8.4f}{r['A']['f1']:>8.4f}{r['A']['f1_pos']:>8.4f}"
                  f"{r['A']['auc']:>8.4f}"
                  f"{r['C'].get('f1', float('nan')):>9.4f}{r['B']['f1']:>9.4f}{drift:>+7.2f}")
    print("  * = 源域 dev 与目标同集，口径 A 的阈值改用训练集补集(hold-out)")


# ── 图：方法 × 源域 ───────────────────────────────────────────────────────

def plot_auc_f1(records: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt
    fp = get_cn_font()

    methods = []
    for r in records:
        if r["method"] not in methods:
            methods.append(r["method"])

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    x = np.arange(len(SRC_ORDER))
    width = 0.8 / max(len(methods), 1)

    for ax, key, ylabel, title in (
        (axes[0], "auc", "AUC（不含阈值）", "排序能力：方法 × 源域"),
        (axes[1], "f1_pos", "F1(正例)（口径 A 阈值）", "少数类能力：方法 × 源域"),
    ):
        for i, method in enumerate(methods):
            vals = []
            for src in SRC_ORDER:
                r = next((x for x in records if x["method"] == method and x["src"] == src), None)
                vals.append(r["A"][key] if r else 0.0)
            bars = ax.bar(x + (i - (len(methods) - 1) / 2) * width, vals, width,
                          label=method, color=COLORS.get(method, "#888888"))
            for b, v in zip(bars, vals):
                if v:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                            ha="center", va="bottom", fontsize=6, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([SRC_LABEL[s] for s in SRC_ORDER], fontproperties=fp, fontsize=9)
        ax.set_ylabel(ylabel, fontproperties=fp)
        ax.set_title(title, fontproperties=fp, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, 0.95)
        ax.legend(prop=fp, fontsize=7, ncol=2)

    fig.suptitle("跨域迁移：先在哪个域训练/拟合，再回到 AFQMC 评测", fontproperties=fp, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  图 → {path.relative_to(ROOT)}")


def plot_threshold_shift(records: list[dict], path: Path) -> None:
    """余弦臂在目标域上的分数分布 + 两个阈值（原图保留，用于讲阈值漂移）。"""
    import matplotlib.pyplot as plt
    fp = get_cn_font()
    cos = [r for r in records if r["method"] == "BiEncoder-Cosine"]
    if not cos:
        return
    fig, axes = plt.subplots(1, len(cos), figsize=(4.6 * len(cos), 3.8), sharey=True)
    if len(cos) == 1:
        axes = [axes]
    for ax, r in zip(axes, cos):
        npz = LOG_DIR / f"homework_{r['src']}_target_scores.npz"
        if npz.exists():
            z = np.load(npz)
            sims, labels = z["sims"], z["labels"]
            ax.hist(sims[labels == 1], bins=40, alpha=0.6, color="#2196F3", density=True, label="正样本")
            ax.hist(sims[labels == 0], bins=40, alpha=0.6, color="#F44336", density=True, label="负样本")
        ax.axvline(r["thrA"], color="black", linestyle="--", label=f"口径A {r['thrA']:.2f}")
        ax.axvline(r["B"]["threshold"], color="green", linestyle=":",
                   label=f"目标最优 {r['B']['threshold']:.2f}")
        ax.set_title(SRC_LABEL.get(r["src"], r["src"]), fontproperties=fp, fontsize=10)
        ax.set_xlabel("目标域打分（余弦）", fontproperties=fp)
        ax.legend(prop=fp, fontsize=7)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("密度", fontproperties=fp)
    fig.suptitle("阈值跨域漂移：同一个模型换域，最优切点跟着动", fontproperties=fp, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  图 → {path.relative_to(ROOT)}")


# ── 错例 ──────────────────────────────────────────────────────────────────

def dump_badcases(records: list[dict], n: int = 3) -> dict:
    tgt_rows = load_jsonl(TARGET_FILE)
    out = {}
    for r in records:
        tag = {"BiEncoder-Cosine": "", "BiEncoder-Triplet": "_triplet", "CrossEncoder": "_ce"}.get(r["method"])
        if tag is None:
            continue
        npz = LOG_DIR / (f"homework_{r['src']}{tag}_target_scores.npz")
        if not npz.exists():
            continue
        z = np.load(npz)
        sims, labels = z["sims"], z["labels"]
        if len(sims) != len(tgt_rows):
            continue
        pred = (sims >= r["thrA"]).astype(int)
        fp = [i for i in range(len(pred)) if pred[i] == 1 and labels[i] == 0]
        fn = [i for i in range(len(pred)) if pred[i] == 0 and labels[i] == 1]
        fp.sort(key=lambda i: -float(sims[i]))
        fn.sort(key=lambda i: float(sims[i]))

        def pack(idx):
            return [{"sentence1": tgt_rows[i]["sentence1"],
                     "sentence2": tgt_rows[i]["sentence2"],
                     "label": int(labels[i]), "score": round(float(sims[i]), 4)}
                    for i in idx[:n]]

        out[f"{r['method']}|{r['src']}"] = {"threshold_A": round(r["thrA"], 4),
                                            "n_fp": len(fp), "n_fn": len(fn),
                                            "fp_top": pack(fp), "fn_top": pack(fn)}
    return out


def print_badcases(bc: dict) -> None:
    for key, info in bc.items():
        print(f"\n【{key}】阈值 {info['threshold_A']:.2f} → FP {info['n_fp']} / FN {info['n_fn']}")
        for tag, label in (("fp_top", "FP"), ("fn_top", "FN")):
            for r in info[tag][:1]:
                print(f"  {label} {r['score']:.3f}: {r['sentence1']!r} || {r['sentence2']!r}")


def main() -> int:
    print(f"{'='*104}")
    print("跨域迁移汇总（训练/拟合在源域，评测固定 AFQMC validation 全量 4,316 条）")
    print(f"{'='*104}")

    bert = load_bert_records()
    lexical = load_lexical_records()
    if not bert and not lexical:
        print("没有任何结果文件，先跑训练/基线。")
        return 1

    print_family(bert, "【BERT 组】")
    print_family(lexical, "【词面基线组】（不训练或弱训练，没有真正的「域」变量）")
    print("\n口径 A 的三列（Acc / F1 / AUC）用的阈值不来自目标域；先验 = 只对齐 AFQMC 正例率 31%；"
          "\n上界 = 在 AFQMC val 上重搜阈值（偏乐观）。参考：全判不相似 Acc = 0.6900。")

    summary = {
        "experiment": "cross_domain_transfer_full_methods",
        "target": "afqmc/validation (4,316 条, 正例 31.0%)",
        "protocol": {"threshold_A": "源域 dev（afqmc 用训练集补集 hold-out）",
                     "threshold_B": "目标域重搜（上界）",
                     "threshold_C": "按目标正例率先验切分位点"},
        "records": [{"family": r["family"], "method": r["method"], "src": r["src"],
                     "thrA": r["thrA"], "metrics_A": r["A"], "metrics_B": r["B"],
                     "metrics_C": r["C"]} for r in (bert + lexical)],
    }
    out = LOG_DIR / "homework_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总 JSON → {out.relative_to(ROOT)}")

    bc = dump_badcases(bert)
    if bc:
        p = LOG_DIR / "homework_badcases.json"
        p.write_text(json.dumps(bc, ensure_ascii=False, indent=2), encoding="utf-8")
        print_badcases(bc)
        print(f"\n错例 → {p.relative_to(ROOT)}")

    plot_auc_f1(bert + lexical, FIG_DIR / "homework_auc_f1pos.png")
    plot_threshold_shift(bert, FIG_DIR / "homework_threshold_shift.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
