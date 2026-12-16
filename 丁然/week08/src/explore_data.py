#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
explore_data.py -- 文本匹配(LCQMC 问句对)数据探索 EDA

用法:
    /opt/homebrew/anaconda3/envs/py312/bin/python explore_data.py

    # 自定义路径
    python explore_data.py --data_dir data --out_dir outputs/eda

产出(全部落在 out_dir 下, 按类型分目录):
    outputs/eda/logs/     data_report.md(分析报告) + run_meta.json(复现信息)
    outputs/eda/figures/  图 (PNG, 同时是报告的插图)
    outputs/eda/tables/   统计表 (CSV, 同时充当每张图的 table view)

设计说明:
  - 中文按"字"建模是当前主流(bert-base-chinese 就是字级词表), 因此字面统计走
    字符级 + 字符 bigram(隐含词序), 不依赖分词器。
  - 相似度信号用三个互补指标: 字符 unigram Jaccard(字面重合)、字符 bigram
    Jaccard(对词序敏感)、SequenceMatcher ratio(序列相似度, 类似归一化编辑距离)。
  - 环境依赖: pandas / numpy / matplotlib / sklearn; py312 环境已具备, 无需安装。
"""

import argparse
import hashlib
import json
import logging
import platform
import re
import sys
import time
import unicodedata
import warnings
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")  # 无界面后端, 服务器/终端下也能出图
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# 配色: 取自 dataviz 参考色板的 1/2/3 号槽位, 已通过 CVD 校验
# (light 模式, surface #fcfcfb, all-pairs: CVD ΔE 9.2 / 常视 ΔE 24.0 全通过;
#  aqua 对比度 2.74 < 3:1, 按 relief 规则配可见标签 + CSV 表格兜底)
# --------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

BLUE = "#2a78d6"    # 槽位1
ORANGE = "#eb6834"  # 槽位2
AQUA = "#1baf7a"    # 槽位3

# 颜色跟随实体, 不跟排名: 相似(label=1) 恒为蓝, 不相似(label=0) 恒为橙
COLOR_LABEL = {1: BLUE, 0: ORANGE}
NAME_LABEL = {1: "相似 (label=1)", 0: "不相似 (label=0)"}

DEFAULT_SPLITS = ["train", "validation", "test"]
CJK_FONT_CANDIDATES = [
    "PingFang SC", "Hiragino Sans GB", "Heiti TC", "Songti SC",
    "Arial Unicode MS", "Noto Sans CJK SC", "SimHei",
]

log = logging.getLogger("explore_data")


# --------------------------------------------------------------------------
# 基础设施
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="文本匹配数据集 EDA(以 LCQMC 格式的 jsonl 为例)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_dir", default="data", help="数据目录, 内含 {split}.jsonl")
    p.add_argument("--out_dir", default="outputs/eda", help="产出根目录")
    p.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS, help="拆分名(对应文件名)")
    p.add_argument("--top_k", type=int, default=30, help="高频字符 Top-K")
    p.add_argument("--sweep_step", type=float, default=0.01, help="阈值扫描步长")
    return p.parse_args(argv)


def setup_logging():
    """只打到控制台; 结果落盘靠 data_report.md 和 tables/figures, 不额外存运行日志。

    想把运行过程留档, 自己重定向即可: python explore_data.py > run.log 2>&1
    """
    logger = logging.getLogger("explore_data")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(sh)
    return logger


def apply_style():
    """matplotlib 全局样式: 复用表面色/墨色, 细网格, 去掉上右框线。"""
    available = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    picked = [f for f in CJK_FONT_CANDIDATES if f in available]
    if not picked:
        log.warning("未找到中文字体, 图中中文可能显示为方块; 候选: %s", CJK_FONT_CANDIDATES)
    else:
        log.info("使用中文字体: %s", picked[0])
    plt.rcParams.update({
        "font.sans-serif": picked + ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.labelsize": 11,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def strip_spines(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def save_fig(fig, path: Path):
    fig.savefig(path)
    plt.close(fig)
    log.info("图已保存: %s", path)


def pct_fmt(x, _pos=None):
    return f"{x:.0f}%"


# --------------------------------------------------------------------------
# 1. 数据加载与完整性
# --------------------------------------------------------------------------
def split_lines(sent: str):
    """把句子切成字 + 字 bigram(保留词序信息)。"""
    chars = list(sent)
    bigrams = [sent[i:i + 2] for i in range(len(sent) - 1)]
    return chars, bigrams


def load_split(path: Path, split: str):
    """逐行解析 jsonl, 顺带收集解析失败/字段异常的行。"""
    rows, bad = [], []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                bad.append({"split": split, "lineno": lineno, "issue": "json解析失败", "detail": str(e)})
                continue
            if not isinstance(obj, dict):
                bad.append({"split": split, "lineno": lineno, "issue": "非对象", "detail": str(obj)[:120]})
                continue
            rows.append({**obj, "__lineno__": lineno})
    df = pd.DataFrame(rows)
    log.info("[%s] 解析 %d 行, 失败 %d 行", split, len(df), len(bad))
    return df, bad


def normalize(s) -> str:
    """去所有空白, 用于重复/泄漏判定(全角空格等一并处理)。"""
    return "".join(str(s).split())


def pair_key(s1: str, s2: str):
    """句对的无序 key: 两句互换视为同一对。"""
    a, b = normalize(s1), normalize(s2)
    return (a, b) if a <= b else (b, a)


def check_quality(dfs: dict):
    """完整性 / 空值 / 类型 / 重复 / 标签矛盾。"""
    log.info("-" * 72)
    log.info("1) 完整性与脏数据")
    overview, issues, samples = [], [], []

    for split, df in dfs.items():
        rec = {"split": split, "行数": len(df)}
        rec["字段"] = ",".join([c for c in df.columns if not c.startswith("__")])
        rec["label取值"] = ",".join(sorted(str(v) for v in df["label"].dropna().unique()))
        for col in ("sentence1", "sentence2"):
            s = df[col]
            rec[f"{col}_缺失"] = int(s.isna().sum())
            rec[f"{col}_非字符串"] = int(s.notna().sum() - s.map(lambda v: isinstance(v, str)).sum())
            rec[f"{col}_空串"] = int(s.map(lambda v: isinstance(v, str) and normalize(v) == "").sum())
        rec["label缺失"] = int(df["label"].isna().sum())
        rec["label非0/1"] = int((~df["label"].isin([0, 1])).sum())
        rec["正例(label=1)"] = int((df["label"] == 1).sum())
        rec["正例占比"] = round(float((df["label"] == 1).mean()), 4)
        overview.append(rec)

        # 空串 / 超短 / 自反样本
        for col in ("sentence1", "sentence2"):
            for _, r in df[df[col].map(lambda v: isinstance(v, str) and normalize(v) == "")].head(10).iterrows():
                issues.append({"split": split, "问题": f"{col}为空串", "值1": r.get("sentence1"), "值2": r.get("sentence2"), "label": r.get("label")})
        selfsame = df[(df["sentence1"].map(normalize) == df["sentence2"].map(normalize))]
        if len(selfsame):
            n0 = int((selfsame["label"] == 0).sum())
            issues.append({"split": split, "问题": "两句完全相同", "值1": f"共 {len(selfsame)} 条, 其中 label=0 有 {n0} 条(疑似错标)", "值2": "", "label": ""})

    over = pd.DataFrame(overview)

    # 重复与标签矛盾
    dup_rows = []
    for split, df in dfs.items():
        for name, cols in (("完全重复行", ["sentence1", "sentence2", "label"]),):
            d = int(df.duplicated(subset=cols).sum())
            dup_rows.append({"split": split, "类型": name, "条数": d})
        keys = [pair_key(a, b) for a, b in zip(df["sentence1"], df["sentence2"])]
        df = df.assign(__key__=keys)
        d = int(df.duplicated(subset=["__key__"]).sum())
        dup_rows.append({"split": split, "类型": "重复句对(无视顺序)", "条数": d})
        conflict = df.groupby("__key__")["label"].nunique()
        n_conflict = int((conflict > 1).sum())
        dup_rows.append({"split": split, "类型": "同句对不同label(矛盾/噪声)", "条数": n_conflict})
        dfs[split] = df  # 回写 key 供后续复用
        if n_conflict:
            bad_keys = set(conflict[conflict > 1].index)
            # 拆方向: 同序重复 vs 正反序都出现(判定口径: 去空白 + 两句不分先后)
            sub = df[df["__key__"].isin(bad_keys)]
            only_same = has_rev = 0
            for k, grp in sub.groupby("__key__"):
                dirs = {normalize(a) == k[0] for a in grp["sentence1"]}
                if len(dirs) > 1:
                    has_rev += 1
                else:
                    only_same += 1
            dup_rows.append({"split": split, "类型": "矛盾组: 只同序", "条数": only_same})
            dup_rows.append({"split": split, "类型": "矛盾组: 含正反序", "条数": has_rev})
            for _, r in sub.head(10).iterrows():
                samples.append({"split": split, "问题": "同句对不同label", "sentence1": r["sentence1"], "sentence2": r["sentence2"], "label": r["label"]})
        selfwrong = df[(df["__key__"].map(lambda k: k[0] == k[1])) & (df["label"] == 0)]
        for _, r in selfwrong.head(10).iterrows():
            samples.append({"split": split, "问题": "两句相同但label=0", "sentence1": r["sentence1"], "sentence2": r["sentence2"], "label": r["label"]})

    dups = pd.DataFrame(dup_rows)
    log.info("字段与规模概览:\n%s", over[["split", "行数", "字段", "label取值", "正例占比"]].to_string(index=False))
    log.info("重复/矛盾统计:\n%s", dups.pivot(index="split", columns="类型", values="条数").to_string())
    return over, dups, pd.DataFrame(issues), pd.DataFrame(samples)


# --------------------------------------------------------------------------
# 1b/1c. 文本层面的异常 + 换去重口径
# --------------------------------------------------------------------------
_RE_HTML = re.compile(r"<[a-zA-Z/]|&[a-z]{2,};|&#\d+;")


def _strip_punct(s) -> str:
    """去空白 + 去所有 unicode 标点(P*), 用于"只差标点"的重复判定。

    若一串字符全是标点(如 "。。。"), 就退回去空白后的原串, 避免把一堆标点句混成同一个 key。
    """
    out = "".join(c for c in str(s) if not unicodedata.category(c).startswith("P") and not c.isspace())
    return out if out else normalize(s)


def _has_cjk(s: str) -> bool:
    return any("一" <= c <= "鿿" for c in s)


def _has_emoji(s: str) -> bool:
    return any("\U0001F300" <= c <= "\U0001FAFF" or "☀" <= c <= "➿" for c in s)


def _has_invisible(s: str) -> bool:
    """零宽/BOM/私用区/控制字符(排除 \\t\\n\\r)。"""
    return any(unicodedata.category(c) in ("Cf", "Co", "Cc") and c not in "\t\n\r" for c in s)


def check_text_anomalies(dfs: dict):
    """句子层面的异常(无汉字/超短/URL/HTML/不可见字符...)与句子复用频次。"""
    log.info("-" * 72)
    log.info("1b) 句子层面的异常与高频句(句子按两列合并计数)")

    checks = {
        "无汉字": lambda s: not _has_cjk(s),
        "去标点后<=2字": lambda s: len(_strip_punct(s)) <= 2,
        "首尾空白": lambda s: s != s.strip(),
        "含URL": lambda s: ("http://" in s) or ("https://" in s) or ("www." in s),
        "含HTML标签/实体": lambda s: bool(_RE_HTML.search(s)),
        "含emoji/图形符号": _has_emoji,
        "含不可见字符(零宽/BOM/私用区)": _has_invisible,
    }

    rows = []
    for split, df in dfs.items():
        sents = pd.concat([df["sentence1"], df["sentence2"]], ignore_index=True)
        for name, fn in checks.items():
            hit = sents[sents.map(fn)]
            if not len(hit):
                continue
            rows.append({"split": split, "异常类型": name, "条数": int(len(hit)),
                         "样例": " | ".join(repr(s[:30]) for s in hit.head(2))})
    anomalies = pd.DataFrame(rows)

    # 句子复用: 同一个句子被配进多少个句对(负样本从池子里随机配, 套话句会被反复用到)
    freq_sum, freq_top = [], []
    for split, df in dfs.items():
        cnt, pos = Counter(), Counter()
        for a, b, y in zip(df["sentence1"], df["sentence2"], df["label"]):
            for s in (normalize(a), normalize(b)):
                if not s:
                    continue
                cnt[s] += 1
                if y == 1:
                    pos[s] += 1
        top = cnt.most_common(1)
        freq_sum.append({
            "split": split, "句子实例数": int(sum(cnt.values())), "去重句子数": len(cnt),
            "出现>=5次的句子数": int(sum(1 for v in cnt.values() if v >= 5)),
            "最高出现次数": int(top[0][1]) if top else 0,
            "最高频样例句": top[0][0] if top else "",
        })
        for s, v in cnt.most_common():
            if v < 5:
                break
            freq_top.append({"split": split, "句子": s, "出现次数": v,
                             "其中正例配对": int(pos[s]), "其中负例配对": int(v - pos[s])})

    freq_sum = pd.DataFrame(freq_sum)
    log.info("句子异常:\n%s",
             anomalies[["split", "异常类型", "条数"]].to_string(index=False) if len(anomalies) else "(未发现)")
    log.info("句子复用:\n%s", freq_sum.to_string(index=False))
    return anomalies, freq_sum, pd.DataFrame(freq_top)


def check_punct_variants(dfs: dict):
    """换去重口径: 连标点一起忽略, 看重复与标签矛盾涨多少(标点差异会掩盖大量重复)。"""
    log.info("-" * 72)
    log.info("1c) 去重口径对比: 忽略空白 vs 连标点一起忽略")

    recs, samples = [], []
    for split, df in dfs.items():
        k2 = []
        for a, b in zip(df["sentence1"], df["sentence2"]):
            ka, kb = _strip_punct(a), _strip_punct(b)
            k2.append("\x01".join((ka, kb) if ka <= kb else (kb, ka)))
        df2 = df.assign(__key2__=k2)
        dup1 = int(df["__key__"].duplicated().sum())
        dup2 = int(df2["__key2__"].duplicated().sum())
        conf1 = int((df.groupby("__key__")["label"].nunique() > 1).sum())
        bad = df2.groupby("__key2__")["label"].nunique()
        conf2 = int((bad > 1).sum())

        rec = {"split": split,
               "句对去重数(忽略空白)": int(df["__key__"].nunique()),
               "句对去重数(忽略标点)": int(df2["__key2__"].nunique()),
               "重复行(忽略空白)": dup1, "重复行(忽略标点)": dup2,
               "因标点而多出的重复行": dup2 - dup1,
               "矛盾组(忽略空白)": conf1, "矛盾组(忽略标点)": conf2,
               "新暴露矛盾组": 0, "样例": ""}
        if conf2 > conf1:
            sub = df2[df2["__key2__"].isin(set(bad[bad > 1].index))]
            n_new = 0
            for _, grp in sub.groupby("__key2__"):
                if grp["__key__"].nunique() < 2:
                    continue  # 忽略空白口径下本来就是同一对(老矛盾), 跳过
                n_new += 1
                if n_new == 1:
                    r1 = grp.iloc[0]
                    r2 = (grp[grp["label"] != r1["label"]].iloc[0]
                          if (grp["label"] != r1["label"]).any() else grp.iloc[1])
                    rec["样例"] = (f"「{str(r1['sentence1'])[:20]}」||「{str(r1['sentence2'])[:20]}」"
                                   f"(label={int(r1['label'])}) / "
                                   f"「{str(r2['sentence1'])[:20]}」||「{str(r2['sentence2'])[:20]}」"
                                   f"(label={int(r2['label'])})")
                if n_new <= 6:
                    samples.append({"split": split, "问题": "去标点后同句对不同label",
                                    "sentence1": grp.iloc[0]["sentence1"],
                                    "sentence2": grp.iloc[0]["sentence2"],
                                    "label": grp.iloc[0]["label"]})
            rec["新暴露矛盾组"] = n_new
        recs.append(rec)

    punct_var = pd.DataFrame(recs)
    cols = ["split", "句对去重数(忽略空白)", "句对去重数(忽略标点)", "重复行(忽略空白)",
            "重复行(忽略标点)", "因标点而多出的重复行", "矛盾组(忽略空白)", "矛盾组(忽略标点)", "新暴露矛盾组"]
    log.info("口径对比:\n%s", punct_var[cols].to_string(index=False))
    return punct_var, pd.DataFrame(samples)


# --------------------------------------------------------------------------
# 2. 跨 split 泄漏
# --------------------------------------------------------------------------
def check_leakage(dfs: dict):
    log.info("-" * 72)
    log.info("2) 跨 split 泄漏(句对级 + 单句级)")

    pair_sets = {s: set(df["__key__"]) for s, df in dfs.items()}
    sent_sets = {}
    for s, df in dfs.items():
        sent_sets[s] = set(df["sentence1"].map(normalize)) | set(df["sentence2"].map(normalize))

    recs = []
    names = list(dfs)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            a, b = names[i], names[j]
            inter_p = len(pair_sets[a] & pair_sets[b])
            inter_s = len(sent_sets[a] & sent_sets[b])
            recs.append({
                "A": a, "B": b,
                "A句对去重数": len(pair_sets[a]), "A单句去重数": len(sent_sets[a]),
                "句对重合数": inter_p, "句对重合率": round(inter_p / max(1, len(pair_sets[a])), 6),
                "单句重合数": inter_s, "单句重合率": round(inter_s / max(1, len(sent_sets[a])), 6),
            })
    leak = pd.DataFrame(recs)
    # 只报有意义的方向: "被评估集自己的句子/句对有多少在 train 里出现过"
    log.info("方向说明: X→Y 的分母是 X 自身; 判断泄漏看被评估集那一行")
    for a, b in (("validation", "train"), ("test", "train"), ("test", "validation")):
        r = leak[(leak["A"] == a) & (leak["B"] == b)]
        if len(r):
            r = r.iloc[0]
            log.info("%s -> %s: 句对重合 %d (%.4f%%), 单句重合 %d (%.2f%%)",
                     a, b, r["句对重合数"], r["句对重合率"] * 100, r["单句重合数"], r["单句重合率"] * 100)
    return leak


# --------------------------------------------------------------------------
# 3. 长度分布(决定 max_length)
# --------------------------------------------------------------------------
def analyze_lengths(dfs: dict):
    log.info("-" * 72)
    log.info("3) 长度分布")

    recs = []
    for split, df in dfs.items():
        L1 = df["sentence1"].map(len)
        L2 = df["sentence2"].map(len)
        tot = L1 + L2
        for name, series in (("sentence1", L1), ("sentence2", L2), ("句对总长", tot)):
            q = series.quantile([0.5, 0.9, 0.95, 0.99, 0.999]).to_dict()
            recs.append({
                "split": split, "指标": name,
                "均值": round(float(series.mean()), 2),
                "p50": int(q[0.5]), "p90": int(q[0.9]), "p95": int(q[0.95]),
                "p99": int(q[0.99]), "p99.9": int(q[0.999]), "max": int(series.max()),
            })
    length_report = pd.DataFrame(recs)

    # 全量合并的总长覆盖率 -> 推荐 max_length
    all_tot = np.concatenate([(df["sentence1"].map(len) + df["sentence2"].map(len)).values for df in dfs.values()])
    cover = {}
    for ml in (16, 24, 32, 40, 48, 64, 96, 128, 256):
        cover[ml] = float((all_tot <= ml).mean())
    p99 = int(np.quantile(all_tot, 0.99))
    p999 = int(np.quantile(all_tot, 0.999))
    log.info("句对总长(字符)分位: p50=%d p95=%d p99=%d p99.9=%d max=%d",
             np.median(all_tot), np.quantile(all_tot, 0.95), p99, p999, all_tot.max())
    log.info("覆盖率: " + ", ".join(f"{k}={v * 100:.2f}%" for k, v in cover.items()))
    for _, r in length_report[length_report["指标"] == "sentence1"].iterrows():
        log.info("[%s] sentence1 长度 p50=%d p95=%d p99=%d max=%d", r["split"], r["p50"], r["p95"], r["p99"], r["max"])

    recommend = int(np.ceil(np.quantile(all_tot, 0.995)))
    return length_report, pd.DataFrame([{"max_length": k, "覆盖率": round(v, 6)} for k, v in cover.items()]), recommend, all_tot


# --------------------------------------------------------------------------
# 4. 字面重叠信号(文本匹配特有: 判断有无"字面捷径"和难负样本)
# --------------------------------------------------------------------------
def _overlap_metrics(s1: str, s2: str):
    c1, b1 = split_lines(s1)
    c2, b2 = split_lines(s2)
    s_c1, s_c2 = set(c1), set(c2)
    jac1 = len(s_c1 & s_c2) / max(1, len(s_c1 | s_c2))
    sb1, sb2 = set(b1), set(b2)
    jac2 = len(sb1 & sb2) / max(1, len(sb1 | sb2)) if (sb1 or sb2) else 0.0
    seq = SequenceMatcher(None, s1, s2, autojunk=False).ratio()
    return jac1, jac2, seq


def analyze_overlap(dfs: dict):
    log.info("-" * 72)
    log.info("4) 字面重叠信号(每条句对算 3 个指标, 全量)")

    recs, dists, hard_recs = [], {}, []
    for split, df in dfs.items():
        t0 = time.perf_counter()
        vals = [_overlap_metrics(a, b) for a, b in zip(df["sentence1"], df["sentence2"])]
        arr = np.asarray(vals, dtype=float)
        df[["jac_char", "jac_bigram", "seq_ratio"]] = arr
        dfs[split] = df
        dists[split] = df
        for label in (1, 0):
            m = df["label"] == label
            for metric in ("jac_char", "jac_bigram", "seq_ratio"):
                s = df.loc[m, metric]
                recs.append({
                    "split": split, "label": label, "指标": metric, "条数": int(m.sum()),
                    "均值": round(float(s.mean()), 4), "中位数": round(float(s.median()), 4),
                    "p25": round(float(s.quantile(0.25)), 4), "p75": round(float(s.quantile(0.75)), 4),
                })
        # 单指标区分度
        y = df["label"].values
        auc = roc_auc_score(y, arr[:, 2])
        log.info("[%s] 耗时 %.1fs | seq_ratio 单指标 AUC = %.4f", split, time.perf_counter() - t0, auc)
        recs.append({"split": split, "label": -1, "指标": "seq_ratio_AUC", "条数": len(df),
                     "均值": round(float(auc), 4), "中位数": "", "p25": "", "p75": ""})

    overlap = pd.DataFrame(recs)

    # 关键诊断: 两类各自的"死角"
    for split, df in dists.items():
        pos_hard = float((df.loc[df["label"] == 1, "seq_ratio"] < 0.5).mean())
        neg_hard = float((df.loc[df["label"] == 0, "seq_ratio"] < 0.5).mean())
        neg_near = float((df.loc[df["label"] == 0, "seq_ratio"] >= 0.8).mean())
        hard_recs.append({
            "split": split,
            "正样本字面差异大(<0.5)": round(pos_hard, 4),
            "负样本字面差异大(<0.5)": round(neg_hard, 4),
            "负样本高度重合(>=0.8)": round(neg_near, 4),
        })
        log.info("[%s] 正样本中字面差异大(seq_ratio<0.5): %.1f%% | 负样本中字面差异大: %.1f%% | "
                 "负样本却高度重合(seq_ratio>=0.8): %.1f%%",
                 split, pos_hard * 100, neg_hard * 100, neg_near * 100)
    return overlap, dists, pd.DataFrame(hard_recs)


# --------------------------------------------------------------------------
# 5. 字面基线(阈值扫描): 给后续模型一条"必须超过"的底线
# --------------------------------------------------------------------------
def threshold_baseline(df: pd.DataFrame, step: float):
    log.info("-" * 72)
    log.info("5) 字面基线(只用 seq_ratio 扫阈值)")

    y = df["label"].values
    score = df["seq_ratio"].values
    thr = np.round(np.arange(0.0, 1.0 + step / 2, step), 4)
    recs = []
    for t in thr:
        pred = (score >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / max(1, tp + fp)
        rec_ = tp / max(1, tp + fn)
        f1 = 2 * prec * rec_ / max(1e-9, prec + rec_)
        recs.append({"threshold": t, "precision": round(prec, 4), "recall": round(rec_, 4),
                     "f1": round(f1, 4), "accuracy": round((tp + tn) / len(y), 4),
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    sweep = pd.DataFrame(recs)
    best = sweep.loc[sweep["f1"].idxmax()]
    log.info("验证集最佳: F1=%.4f @ threshold=%.2f (P=%.4f R=%.4f) | AUC=%.4f",
             best["f1"], best["threshold"], best["precision"], best["recall"], roc_auc_score(y, score))
    return sweep, best


# --------------------------------------------------------------------------
# 6. 字符表统计
# --------------------------------------------------------------------------
def char_stats(dfs: dict, top_k: int):
    log.info("-" * 72)
    log.info("6) 字符/标点统计")

    cnt = Counter()
    punct = Counter()
    lens = Counter()
    for df in dfs.values():
        for col in ("sentence1", "sentence2"):
            for s in df[col]:
                lens[len(s)] += 1
                for ch in s:
                    cnt[ch] += 1
                    if unicodedata.category(ch).startswith("P") or ch.isspace():
                        punct[ch] += 1
    total = sum(cnt.values())
    top = pd.DataFrame(
        [{"rank": i + 1, "字符": ch, "频次": c, "占比": round(c / total, 6)} for i, (ch, c) in enumerate(cnt.most_common(top_k))]
    )
    log.info("字符集大小(去重) = %d, 总字符数 = %d", len(cnt), total)
    log.info("Top-%d 高频字: %s", top_k, " ".join(top["字符"].head(top_k).tolist()))
    if punct:
        log.info("标点/空白 Top-10: %s", " ".join(f"{c!r}:{n}" for c, n in punct.most_common(10)))
    hapax = sum(1 for c in cnt.values() if c == 1)
    log.info("只出现 1 次的字: %d (%.2f%% 的字表)", hapax, hapax / max(1, len(cnt)) * 100)
    return top, pd.DataFrame([{"字符": c, "频次": n} for c, n in punct.most_common(30)])


# --------------------------------------------------------------------------
# 7. 图
# --------------------------------------------------------------------------
def fig_label_distribution(dfs: dict, fig_dir: Path, over: pd.DataFrame):
    ratios = {r["split"]: r["正例占比"] for _, r in over.iterrows()}
    splits = [s for s in dfs if s in set(over["split"])]
    x = np.arange(len(splits))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, label in enumerate((1, 0)):
        vals = [float((dfs[s]["label"] == label).mean() * 100) for s in splits]
        bars = ax.bar(x + (k - 0.5) * width, vals, width * 0.92,
                      color=COLOR_LABEL[label], label=NAME_LABEL[label],
                      edgecolor=SURFACE, linewidth=2)  # 2px 表面色缝隙, 非描边
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("占比")
    ax.set_ylim(0, max(60, ax.get_ylim()[1] * 1.15))
    ax.yaxis.set_major_formatter(FuncFormatter(pct_fmt))
    ax.yaxis.grid(True, linewidth=0.8)
    ax.set_axisbelow(True)
    strip_spines(ax)
    ax.legend(loc="upper right", ncols=2)
    detail = " · ".join(f"{s} 正例 {ratios[s] * 100:.1f}%" for s in splits)
    ax.set_title(f"各 split 正负样本占比 · {detail}")
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig01_label_distribution.png")


def fig_length_distribution(dfs: dict, all_tot: np.ndarray, recommend: int, fig_dir: Path):
    train = dfs.get("train", next(iter(dfs.values())))
    l1 = train["sentence1"].map(len).values
    l2 = train["sentence2"].map(len).values

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax = axes[0]
    hi = int(np.quantile(np.concatenate([l1, l2]), 0.995))
    bins = np.arange(0, hi + 2) - 0.5
    for arr, color, name in ((l1, BLUE, "sentence1"), (l2, ORANGE, "sentence2")):
        ax.hist(arr, bins=bins, weights=np.full(len(arr), 100 / len(arr)),
                histtype="step", linewidth=2, color=color, label=name)
    ax.set_xlim(-0.5, hi)
    ax.set_xlabel("字符长度")
    ax.set_ylabel("占比")
    ax.yaxis.set_major_formatter(FuncFormatter(pct_fmt))
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    strip_spines(ax)
    ax.legend(loc="upper right")
    ax.set_title("单句字符长度分布(训练集)")

    ax = axes[1]
    xs = np.arange(1, int(np.quantile(all_tot, 0.9995)) + 1)
    srt = np.sort(all_tot)  # 排序一次 + 二分, 避免每个 x 都全量比较
    cov = np.searchsorted(srt, xs, side="right") / len(srt) * 100
    ax.plot(xs, cov, color=BLUE, linewidth=2)
    for q, color in ((0.95, ORANGE), (0.99, AQUA)):
        xq = int(np.quantile(all_tot, q))
        yq = float((all_tot <= xq).mean() * 100)
        ax.plot([xq], [yq], "o", ms=8, color=color, mec=SURFACE, mew=2, zorder=5)
        ax.annotate(f"{int(q * 100)}% @ {xq} 字符", (xq, yq),
                    textcoords="offset points", xytext=(10, -14 if q == 0.99 else 6),
                    fontsize=9, color=INK2)
    ax.axvline(recommend, color=MUTED, linewidth=1, linestyle="--")  # 阈值线用虚线(网格线保持实线)
    ax.annotate(f"建议 max_length={recommend}", (recommend, 12),
                textcoords="offset points", xytext=(6, 0), fontsize=9, color=INK2, rotation=90, va="bottom")
    ax.set_xlabel("句对总长 (len1 + len2, 字符)")
    ax.set_ylabel("累计覆盖")
    ax.set_ylim(0, 104)
    ax.yaxis.set_major_formatter(FuncFormatter(pct_fmt))
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    strip_spines(ax)
    ax.set_title("句对总长的累计覆盖率 · 决定截断长度")

    fig.tight_layout()
    save_fig(fig, fig_dir / "fig02_length_distribution.png")


BUCKET_LABELS = ["0.0~0.2", "0.2~0.4", "0.4~0.6", "0.6~0.8", "0.8~1.0"]


def bucket_table(df: pd.DataFrame) -> pd.DataFrame:
    """按字面相似度分档统计正负样本分布(图 fig03 的数据源)。"""
    b = pd.cut(df["seq_ratio"], bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
               labels=BUCKET_LABELS, include_lowest=True)
    tab = pd.crosstab(b, df["label"]).reindex(BUCKET_LABELS, fill_value=0)
    n1, n0 = int(tab[1].sum()), int(tab[0].sum())
    out = pd.DataFrame({
        "字面相似度档位": BUCKET_LABELS,
        "正例数(label=1)": tab[1].to_numpy(),
        "负例数(label=0)": tab[0].to_numpy(),
    })
    out["占全部正例"] = (out["正例数(label=1)"] / n1).round(4)
    out["占全部负例"] = (out["负例数(label=0)"] / n0).round(4)
    out["该档内正例占比"] = (out["正例数(label=1)"] /
                        (out["正例数(label=1)"] + out["负例数(label=0)"])).round(4)
    return out


def fig_similarity_buckets(tab: pd.DataFrame, split: str, fig_dir: Path):
    """fig03: 把句对按字面相似度分档, 看正/负样本各落在哪档。

    比"两条直方图叠在一起"好读: 每档两个柱子, 高低直接就是占比。
    """
    x = np.arange(len(tab))
    w = 0.36
    cols = {1: "正例数(label=1)", 0: "负例数(label=0)"}
    shares = {lab: tab[c].to_numpy(dtype=float) / tab[c].sum() * 100 for lab, c in cols.items()}

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for k, label in enumerate((1, 0)):
        s = shares[label]
        bars = ax.bar(x + (k - 0.5) * w, s, w * 0.9, color=COLOR_LABEL[label],
                      label=NAME_LABEL[label], edgecolor=SURFACE, linewidth=2)
        for b, val, raw in zip(bars, s, tab[cols[label]].to_numpy()):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.7, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=9, color=INK2)
            ax.text(b.get_x() + b.get_width() / 2, val + 3.4, f"{int(raw):,}",
                    ha="center", va="bottom", fontsize=8, color=MUTED)

    ymax = max(s.max() for s in shares.values())
    ax.set_xticks(x)
    ax.set_xticklabels(tab["字面相似度档位"])
    ax.set_xlabel("两句的字面相似度 (seq_ratio) 落在哪一档")
    ax.set_ylabel("占本类样本的比例")
    ax.set_ylim(0, ymax * 1.62)
    ax.yaxis.set_major_formatter(FuncFormatter(pct_fmt))
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    strip_spines(ax)

    # 图例即结论: 每个色块的说明就是这张图要传达的两句话, 省掉横穿图面的引线
    p_pos_last = shares[1][-1]
    n_neg_last = int(tab["负例数(label=0)"].iloc[-1])
    p_neg_last = n_neg_last / int(tab["负例数(label=0)"].sum()) * 100
    handles = [
        Patch(facecolor=BLUE,
              label=f"相似 (label=1): {p_pos_last:.1f}% 挤在 0.8~1.0 这档 —— 字面几乎一样, 不懂语义也能判对(「字面捷径」)"),
        Patch(facecolor=ORANGE,
              label=f"不相似 (label=0): 也有 {n_neg_last:,} 条({p_neg_last:.1f}%)落在 0.8~1.0 这档 —— 字面像、语义不同(难负样本)"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=9, handlelength=1.1,
              handleheight=0.9, labelspacing=0.6, borderaxespad=0.6)

    ax.set_title(f"训练集句对按「字面相似度」分档 · 正负样本各落在哪")
    fig.text(0.5, -0.02, "怎么读: 横轴按字面相似度分档, 纵轴是该档样本占「本类」的比例(蓝=相似, 橙=不相似)。"
                         "柱子越高表示该类样本越集中在这一档。",
             ha="center", fontsize=9, color=INK2)
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig03_similarity_buckets.png")


def fig_threshold_baseline(sweep: pd.DataFrame, best: pd.Series, fig_dir: Path):
    """fig04: 只用一条规则——"字面相似度 >= 阈值 就判相似"——逐格调阈值, 最好能拿多少分。

    主角只有一个数(F1), 所以查准/查全灰化作解释背景, 不再三条彩线并列抢注意力。
    """
    x_all = sweep["threshold"].to_numpy()
    keep = x_all <= 0.92  # 阈值再高就没有样本能通过(tp→0), 曲线是噪声, 裁掉
    x = x_all[keep]
    t_best = float(best["threshold"])
    f1_best = float(best["f1"])

    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for col, name, dy in (("precision", "查准率: 判为相似的对里, 有多少确实相似", 8),
                          ("recall", "查全率: 真正相似的对里, 有多少被找了出来", -16)):
        y = sweep[col].to_numpy()[keep]
        ax.plot(x, y, color=MUTED, linewidth=1.4, zorder=2)
        ax.annotate(name, (x[1], y[1]), textcoords="offset points", xytext=(6, dy),
                    fontsize=8.5, color=MUTED)

    ax.plot(x, sweep["f1"].to_numpy()[keep], color=BLUE, linewidth=2.6, zorder=5)
    ax.plot([t_best], [f1_best], "o", ms=9, color=BLUE, mec=SURFACE, mew=2, zorder=6)
    ax.axvline(t_best, color=AXIS, linewidth=1, linestyle="--", zorder=1)
    ax.annotate(f"最高分 F1 = {f1_best:.3f}\n(阈值 t = {t_best:.2f})",
                (t_best + 0.02, f1_best + 0.14), fontsize=10, color=INK, va="bottom", ha="left")
    ax.annotate("F1: 查准率与查全率的综合分", (x[10], sweep["f1"].to_numpy()[keep][10]),
                textcoords="offset points", xytext=(8, -16), fontsize=9, color=BLUE)

    ax.set_xlabel("判定阈值 t  (两句相似度 >= t 就判为「相似」)")
    ax.set_ylabel("得分")
    ax.set_ylim(0, 1.04)
    ax.set_xlim(0, 0.93)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    strip_spines(ax)
    ax.set_title(f"字面基线: 不训练任何模型, 只用「字面相似度 >= 阈值」这一条规则\n"
                 f"在验证集上最好只能到 F1 = {f1_best:.3f}", loc="left")
    fig.text(0.5, -0.03,
             "怎么读: 阈值调低(t→0)会把所有对都判成相似 —— 一个不漏(查全率100%), 但一半判错(查准率50%);\n"
             "阈值调高则判得少而准、漏得多。蓝线是两条的平衡点 F1, 它的最高处就是这条规则的天花板。",
             ha="center", fontsize=9, color=INK2)
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig04_threshold_baseline.png")


def fig_top_chars(top: pd.DataFrame, fig_dir: Path):
    d = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, max(4.0, 0.22 * len(d))))
    ax.barh(np.arange(len(d)), d["频次"], height=0.82, color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d["字符"])
    ax.set_xlabel("出现次数")
    ax.set_xlim(0, max(d["频次"]) * 1.14)  # 给直接标注留位置
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    strip_spines(ax, keep=("bottom",))
    # 只标前 3 名(选择性直接标注), 其余靠坐标轴 + CSV 表格
    for i, (c, n) in enumerate(zip(top["字符"].head(3), top["频次"].head(3))):
        ax.text(n + max(d["频次"]) * 0.012, len(d) - 1 - i, f"{n:,}", va="center", fontsize=9, color=INK2)
    ax.set_title(f"高频字符 Top-{len(d)}(出现越多越靠上) · 口语化虚词占榜")
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig05_top_chars.png")


# --------------------------------------------------------------------------
# 8. 报告
# --------------------------------------------------------------------------
def write_report(path: Path, over, dups, quality_issues, quality_samples, leak, length_report,
                 coverage, recommend, all_tot, overlap, hard_rate, buckets_all,
                 sweep, best, top, punct, dfs, args,
                 punct_var=None, freq_sum=None, anomalies=None):
    n = {s: len(df) for s, df in dfs.items()}
    auc = {r["split"]: r["均值"] for _, r in overlap[overlap["指标"] == "seq_ratio_AUC"].iterrows()}
    auc = {k: float(v) for k, v in auc.items()}

    def med(split, label, metric="seq_ratio"):
        r = overlap[(overlap["split"] == split) & (overlap["label"] == label) & (overlap["指标"] == metric)]
        return float(r["中位数"].iloc[0]) if len(r) else float("nan")

    def hard(split, col):
        r = hard_rate[hard_rate["split"] == split]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    def bucket_pos_share(split, bucket="0.8~1.0"):
        """该档内正例占比 = 在这个档位上直接判"相似"的准确率上限。"""
        r = buckets_all[(buckets_all["split"] == split) & (buckets_all["字面相似度档位"] == bucket)]
        return float(r["该档内正例占比"].iloc[0]) if len(r) else float("nan")

    def _cell(tab, split, col):
        if tab is None or not len(tab):
            return None
        r = tab[tab["split"] == split]
        v = r[col].iloc[0] if len(r) and col in r else None
        return v if v is not None and pd.notna(v) else None

    def pnum(split, col):
        """punct_var 表取值(转 int)。"""
        v = _cell(punct_var, split, col)
        return int(v) if v is not None else 0

    def fnum(split, col):
        """freq_sum 表取值(转 int)。"""
        v = _cell(freq_sum, split, col)
        return int(v) if v is not None else 0

    def ftxt(split, col):
        v = _cell(freq_sum, split, col)
        return str(v) if v is not None else ""

    def dnum(split, typ):
        """dups 长表取值。"""
        r = dups[(dups["split"] == split) & (dups["类型"] == typ)]
        return int(r["条数"].iloc[0]) if len(r) else 0

    punct_cols = ["split", "句对去重数(忽略空白)", "句对去重数(忽略标点)", "重复行(忽略空白)",
                  "重复行(忽略标点)", "因标点而多出的重复行", "矛盾组(忽略空白)",
                  "矛盾组(忽略标点)", "新暴露矛盾组"]

    def md_table(df: pd.DataFrame, cols=None, floatfmt="{:.4f}"):
        d = df[cols] if cols else df
        head = "| " + " | ".join(str(c) for c in d.columns) + " |"
        sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
        rows = []
        # 用 itertuples 而非 iterrows: iterrows 会把整行升成同一 dtype, 整数会被写成 16.0000
        for tup in d.itertuples(index=False):
            cells = []
            for v in tup:
                if isinstance(v, (float, np.floating)):
                    cells.append(floatfmt.format(float(v)))
                elif isinstance(v, (int, np.integer)):
                    cells.append(str(int(v)))
                else:
                    cells.append(str(v))
            rows.append("| " + " | ".join(cells) + " |")
        return "\n".join([head, sep] + rows)

    punct_tab = (md_table(punct_var[punct_cols]) if punct_var is not None and len(punct_var)
                 else "(未统计)")
    if anomalies is not None and len(anomalies):
        pv = (anomalies.pivot_table(index="split", columns="异常类型", values="条数",
                                    aggfunc="sum", fill_value=0).astype(int).reset_index())
        anom_tab = md_table(pv)
    else:
        anom_tab = "(未发现句子层面的异常字符)"

    ov = overlap[overlap["label"] >= 0]
    over_disp = over.copy()
    over_disp["正例占比"] = (over_disp["正例占比"] * 100).round(2).astype(str) + "%"

    # 泄漏要按"被评估集自身的句子有多少出现在 train 里"来看: train→x 的分母是 train 的句子,
    # 数值天然很小, 会让人误以为"很干净"
    def _leak(a, b):
        r = leak[(leak["A"] == a) & (leak["B"] == b)]
        return r.iloc[0] if len(r) else None

    def sent_rate(a, b):
        r = _leak(a, b)
        return float(r["单句重合率"]) if r is not None else float("nan")

    def pair_rate(a, b):
        r = _leak(a, b)
        return float(r["句对重合率"]) if r is not None else float("nan")

    val_seen, test_seen = sent_rate("validation", "train"), sent_rate("test", "train")
    test_pair = pair_rate("test", "train")
    _tt = _leak("test", "train")
    tr_line = (f"test→train 句对重合 {int(_tt['句对重合数'])} 条 ({test_pair:.2%}), "
               f"单句重合率 {test_seen:.2%}") if _tt is not None else "N/A"
    va_line = (f"validation→train 单句重合率 {val_seen:.2%}"
               if _leak("validation", "train") is not None else "N/A")
    auc_line = " / ".join(f"{s} {auc.get(s, float('nan')):.3f}" for s in n)
    ratio_line = " / ".join(f"{s} {over.loc[over['split'] == s, '正例占比'].iloc[0] * 100:.1f}%" for s in n)
    txt = f"""# 数据探索报告 (EDA)

> 由 `explore_data.py` 自动生成 · 数据目录 `{args.data_dir}` · 产出目录 `{args.out_dir}`
> 配套明细见 `tables/*.csv`(同时是各图的 table view); 复现信息见 `logs/run_meta.json`
> 图怎么读: 每张图的标题/图例本身就是结论; 对应数据在 `tables/` 下同名 CSV 里

## 0. 结论速览

| # | 结论 | 对建模的影响 |
|---|---|---|
| 1 | 规模: {' / '.join(f'{s} {n[s]:,}' for s in n)} | 单卡可全量微调, 无需采样 |
| 2 | 正例占比: {ratio_line} | train 轻微偏正例、valid/test 严格 1:1; 评测报 F1, 不必重采样 |
| 3 | 句对总长(字符) p50={int(np.median(all_tot))} / p99={int(np.quantile(all_tot, 0.99))} / max={int(all_tot.max())}, 建议 `max_length={recommend}` | 覆盖 ~99.5% 样本, 再长收益极小 |
| 4 | 字面捷径强弱(seq_ratio 单指标 AUC): {auc_line} | 训练集里捷径明显更强(train 有 {pnum('train', '重复行(忽略标点)'):,} 行重复句对/矛盾样本): 训练指标会明显高于验证, **别用 train 指标判断模型好坏** |
| 5 | 难负样本(负样本中 seq_ratio>=0.8 的占比): train {hard('train', '负样本高度重合(>=0.8)') * 100:.1f}% / validation {hard('validation', '负样本高度重合(>=0.8)') * 100:.1f}% / test {hard('test', '负样本高度重合(>=0.8)') * 100:.1f}% | **validation 是难度最高的一档**, train 与它不同分布; 训练时按 validation 早停, 别按 train |
| 6 | 泄漏(被评估集自身的句子在 train 中出现过的比例): validation {val_seen:.1%} / test {test_seen:.1%}; 句对重合 test→train 仅 {test_pair:.2%} | 句对都是新的, 但**句子大部分见过**(test 也有 {test_seen:.0%}), 因此 valid/test 指标都偏乐观, 不等于域外泛化能力 |
| 7 | 字面基线(验证集) F1={best['f1']:.3f} @ t={best['threshold']:.2f} | 语义模型 F1 必须显著超过这个数, 否则等于没学到语义 |

## 1. 规模与完整性

{md_table(over_disp)}

- 重复/矛盾统计(口径: 忽略空白, 两句不分先后):

{md_table(dups.pivot(index='split', columns='类型', values='条数').fillna(0).astype(int).reset_index()) if len(dups) else '(无重复)'}

- train 的 {pnum('train', '矛盾组(忽略空白)')} 组"同句对不同 label"里,
  **{dnum('train', '矛盾组: 只同序')} 组只在同一顺序下重复**(如「求这张权志龙的原图」和「求这张权志龙的原图！急！」都出现在别的行里, 一次 label=1 一次 label=0),
  **{dnum('train', '矛盾组: 含正反序')} 组同时出现了 (s1,s2) 和 (s2,s1) 两种顺序** —— 判定口径是"去空白 + 两句不分先后", 两种都算。
  validation/test 均为 0。样例见 `tables/10_quality_samples.csv`。

**换一个去重口径(连标点一起忽略), 重复会涨一个量级**:

{punct_tab}

- "只差标点"长这样: {(_cell(punct_var, 'train', '样例') or '—')}。忽略空白时它们是两条不同样本, 连标点忽略后其实是一对。
  train 因此多出 **{pnum('train', '因标点而多出的重复行'):,} 行重复**, 矛盾组从 {pnum('train', '矛盾组(忽略空白)')} 涨到 **{pnum('train', '矛盾组(忽略标点)')}**
  (其中 {pnum('train', '新暴露矛盾组')} 组的成员在"忽略空白"口径下本来还不是同一对 —— 纯属标点差异掩盖的重复)。
- **所以清洗要按"去标点"口径去重**(见 §7), 否则这些重复会原样进模型、变相放大同一样本的权重。

句子层面的杂质(句子 = 两列合并计数):

{anom_tab}

- **train 的句子被复用得多**: {fnum('train', '去重句子数'):,} 个句子撑起 {fnum('train', '句子实例数'):,} 次出现,
  其中 {fnum('train', '出现>=5次的句子数'):,} 句出现 >=5 次, 最高 {fnum('train', '最高出现次数')} 次(样例句「{ftxt('train', '最高频样例句')}」);
  validation/test 最高只出现 {fnum('validation', '最高出现次数')}/{fnum('test', '最高出现次数')} 次。
  这不是错标(负样本从池子里随机配, 套话句自然被反复用到), 但说明 train 里含模板句, 模型容易对它们过拟合。

## 2. 跨 split 泄漏

{md_table(leak, floatfmt='{:.6f}')}

> 读表注意方向: `A→B 句对重合率` 的分母是 A 自己的句对。判断泄漏要看**被评估集**这一行,
> 例如 `test→train`, 而不是 `train→test`(后者的分母是 24 万句 train, 数值天然极小, 会误判成"很干净")。

- {tr_line}
- {va_line}

**判断**:
- **句对层面几乎不泄漏**: test 与 train 的重合句对只有 {test_pair:.2%}, 说明 test 的"配对"是全新的。
- **但句子层面并不干净**: **{test_seen:.1%} 的 test 句子**曾在 train 里出现过(多为"什么牌子""多少钱"这类高频套话);
  validation 更严重, 达到 {val_seen:.1%}。
- 结论: valid/test 衡量的是"见过的问句、没见过的配对", 指标会偏乐观, **不能当作域外泛化能力**。
  另外 test 的句子更短(p99 长度 34 < train 的 60), 两个集合并非同分布。
  若要汇报有说服力的泛化结论, 建议按"单句不重叠"重建切分(见 §7)。

## 3. 长度分布 -> max_length

{md_table(length_report, floatfmt='{:.2f}')}

覆盖率(全量合并, 句对总长 <= max_length 的样本占比):

{md_table(coverage, floatfmt='{:.2%}')}

**建议 max_length = {recommend}**(字符级)。中文 BERT 按字切, token 数 ≈ 字符数 + 3 个特殊符号,
即实际 `max_length` 取 {recommend + 3} 左右即可覆盖 99.5% 样本。

## 4. 字面重叠信号(文本匹配核心诊断)

{md_table(ov[ov['指标'] != 'seq_ratio_AUC'])}

难例占比(按 split):

{md_table(hard_rate, floatfmt='{:.1%}')}

seq_ratio 单指标 AUC: {" / ".join(f"{s} {auc.get(s, float('nan')):.4f}" for s in n)}

**怎么读**:
- 正样本的 seq_ratio 中位数在 train 高达 {med('train', 1):.2f}、验证集 {med('validation', 1):.2f} —— 大量正样本"改几个字"就能判对,
  这就是**字面捷径**; 也是为什么 train 的 seq_ratio AUC({auc.get('train', float('nan')):.3f})明显高于验证集({auc.get('validation', float('nan')):.3f})。
- 负样本主体在低位, 但有一档**高度重合的难负样本**(seq_ratio>=0.8): validation 占 {hard('validation', '负样本高度重合(>=0.8)') * 100:.1f}%,
  是 train({hard('train', '负样本高度重合(>=0.8)') * 100:.1f}%)的 {hard('validation', '负样本高度重合(>=0.8)') / max(1e-9, hard('train', '负样本高度重合(>=0.8)')):.1f} 倍 —— 它们是"同话题、不同意图"的边界样本
  (如"什么牌子的空调最好" vs "什么牌子的空调扇最好"), 正是模型真正要学的东西。
- **同样"字面像", 含金量却不同**: 都是 0.8~1.0 这一档, train 里 {bucket_pos_share('train'):.1%} 是正例,
  validation 里只有 {bucket_pos_share('validation'):.1%} —— 光看字面就判"相似", 在 train 上十拿九稳,
  在 validation 上约 {1 - bucket_pos_share('validation'):.0%} 会判错。这也是字面方法的天花板。
  分档明细见 `figures/fig03_similarity_buckets.png` 与 `tables/03c_similarity_buckets.csv`。
- **不能只看总体 accuracy**: 建议按 seq_ratio 分桶分别报指标(高重合桶才是真本事),
  否则捷径会把分数撑得很漂亮。

## 5. 字面基线(必须超过的底线)

验证集上单用 `seq_ratio` 扫阈值:

- 最佳 **F1 = {best['f1']:.4f}** @ threshold = {best['threshold']:.2f}
  (Precision {best['precision']:.4f} / Recall {best['recall']:.4f})
- 完整扫描见 `tables/04_threshold_sweep.csv`

任何语义模型如果 F1 不超过这个数, 就说明它没学到比"数重叠字"更多的东西。

## 6. 字符表

Top-{len(top)} 高频字: {' '.join(top['字符'].tolist())}

标点/空白 Top-10: {' '.join(f"{c!r}({n_})" for c, n_ in punct.head(10).itertuples(index=False)) if len(punct) else '(无)'}

**含义**: 高频区被"的/么/什/怎/吗"这类口语虚词占据 —— 它们是句式信号(疑问句式)而非内容信号,
字面统计天然被它们主导; 这也是纯字面方法(n-gram/BM25)在这类任务上触顶的原因。

## 7. 下一步建议

1. **基线与模型对比**: 先跑一个 BiEncoder(如 `bert-base-chinese` + mean-pool + cosine),
   与 §5 的字面基线对比, 差距就是"语义"的增量; 再上 CrossEncoder 比交互式的增益。
2. **难度分层评测**: 按 `seq_ratio` 分桶(如 0-0.3 / 0.3-0.6 / 0.6-0.8 / 0.8-1.0)分别报指标,
   重点看高重叠桶(难例)是否真的做对了 —— 这才是文本匹配的真本事。
3. **难负样本挖掘**: 数据里已有天然的难负样本(§4 尾部), 训练时可提高其权重;
   线上则用 BM25/向量检索挑"像但不对"的做负样本。
4. **截断与批大小**: 字符侧 `max_length={recommend}` 覆盖 99.5%, 对应 BERT 侧 {recommend + 3}; 短文本任务 batch 可以开大。
5. **数据清洗(按 §1 的新口径)**: 去重时"忽略空白 + 连标点一起忽略", 否则 train 的
   {pnum('train', '因标点而多出的重复行'):,} 行"只差标点"的重复会原样进模型; 再剔除
   {pnum('train', '矛盾组(忽略标点)')} 组标签矛盾样本与自反错标。清洗脚本可直接复用本文件的 `_strip_punct()`。
6. **重建严格切分(可选)**: 若汇报需要"泛化"结论, 建议按单句去重重建切分
   (保证 test 的句子不出现在 train), 否则现有 test 的 {test_seen:.0%} 句子级重合会被人质疑。

---
"""
    path.write_text(txt, encoding="utf-8")
    log.info("报告已写出: %s", path)


# --------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    t_start = time.perf_counter()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    log_dir, fig_dir, tab_dir = out_dir / "logs", out_dir / "figures", out_dir / "tables"
    for d in (log_dir, fig_dir, tab_dir):
        d.mkdir(parents=True, exist_ok=True)

    global log
    log = setup_logging()
    log.info("=" * 72)
    log.info("文本匹配数据 EDA 开始 | 数据=%s | 产出=%s", data_dir.resolve(), out_dir.resolve())
    log.info("python=%s pandas=%s numpy=%s matplotlib=%s", platform.python_version(),
             pd.__version__, np.__version__, matplotlib.__version__)
    apply_style()

    dfs, bad_rows = {}, []
    for split in args.splits:
        p = data_dir / f"{split}.jsonl"
        if not p.exists():
            log.warning("跳过不存在的文件: %s", p)
            continue
        df, bad = load_split(p, split)
        if not len(df):
            bad_rows += bad
            continue
        # 必需列兜底 + label 数值化(脏数据不应让整个脚本崩掉)
        for col in ("sentence1", "sentence2", "label"):
            if col not in df.columns:
                log.warning("[%s] 缺少字段 %s, 已补空列", split, col)
                df[col] = np.nan
        df["sentence1"] = df["sentence1"].map(lambda v: v if isinstance(v, str) else "")
        df["sentence2"] = df["sentence2"].map(lambda v: v if isinstance(v, str) else "")
        raw_label = df["label"]
        df["label"] = pd.to_numeric(raw_label, errors="coerce")
        n_bad_label = int(df["label"].isna().sum())
        if n_bad_label:
            log.warning("[%s] 有 %d 行 label 无法转成数值, 相关统计将忽略这些行", split, n_bad_label)
        dfs[split] = df
        bad_rows += bad
    if not dfs:
        log.error("没有读到任何数据, 退出。")
        return 1

    if bad_rows:
        pd.DataFrame(bad_rows).to_csv(tab_dir / "00_parse_errors.csv", index=False)

    over, dups, q_issues, q_samples = check_quality(dfs)
    anomalies, freq_sum, freq_top = check_text_anomalies(dfs)
    punct_var, punct_samples = check_punct_variants(dfs)
    if len(punct_samples):
        q_samples = (pd.concat([q_samples, punct_samples], ignore_index=True)
                     if len(q_samples) else punct_samples)
    leak = check_leakage(dfs)
    length_report, coverage, recommend, all_tot = analyze_lengths(dfs)
    overlap, _, hard_rate = analyze_overlap(dfs)
    sweep, best = threshold_baseline(dfs.get("validation", next(iter(dfs.values()))), args.sweep_step)
    top, punct = char_stats(dfs, args.top_k)

    log.info("-" * 72)
    log.info("7) 出图")
    main_split = "train" if "train" in dfs else next(iter(dfs))
    buckets_all = pd.concat([bucket_table(df).assign(split=s) for s, df in dfs.items()], ignore_index=True)
    fig_label_distribution(dfs, fig_dir, over)
    fig_length_distribution(dfs, all_tot, recommend, fig_dir)
    fig_similarity_buckets(buckets_all[buckets_all["split"] == main_split].reset_index(drop=True),
                           main_split, fig_dir)
    fig_threshold_baseline(sweep, best, fig_dir)
    fig_top_chars(top, fig_dir)

    log.info("-" * 72)
    log.info("8) 落盘 tables/ 与报告")
    over.to_csv(tab_dir / "01_split_overview.csv", index=False)
    length_report.to_csv(tab_dir / "02_length_percentiles.csv", index=False)
    overlap.to_csv(tab_dir / "03_overlap_by_label.csv", index=False)
    hard_rate.to_csv(tab_dir / "03b_hard_case_rates.csv", index=False)
    buckets_all.to_csv(tab_dir / "03c_similarity_buckets.csv", index=False)
    sweep.to_csv(tab_dir / "04_threshold_sweep.csv", index=False)
    top.to_csv(tab_dir / "05_top_chars.csv", index=False)
    coverage.to_csv(tab_dir / "06_coverage_by_maxlength.csv", index=False)
    dups.to_csv(tab_dir / "07_duplicates.csv", index=False)
    leak.to_csv(tab_dir / "08_split_leakage.csv", index=False)
    if len(q_issues):
        q_issues.to_csv(tab_dir / "09_quality_issues.csv", index=False)
    if len(q_samples):
        q_samples.to_csv(tab_dir / "10_quality_samples.csv", index=False)
    if len(anomalies):
        anomalies.to_csv(tab_dir / "11_text_anomalies.csv", index=False)
    punct_var.to_csv(tab_dir / "12_punct_dedup.csv", index=False)
    if len(freq_top):
        freq_top.to_csv(tab_dir / "13_freq_sentences.csv", index=False)

    write_report(log_dir / "data_report.md", over, dups, q_issues, q_samples, leak,
                 length_report, coverage, recommend, all_tot, overlap, hard_rate, buckets_all,
                 sweep, best, top, punct, dfs, args,
                 punct_var=punct_var, freq_sum=freq_sum, anomalies=anomalies)

    meta = {
        "args": vars(args),
        "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "files": {p.name: {"size": p.stat().st_size,
                           "md5": hashlib.md5(p.read_bytes()).hexdigest()}
                  for p in sorted(data_dir.glob("*.jsonl"))},
    }
    (log_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("=" * 72)
    log.info("完成, 总耗时 %.1fs", time.perf_counter() - t_start)
    log.info("报告:       %s", log_dir)
    log.info("图:         %s", fig_dir)
    log.info("表:         %s", tab_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
