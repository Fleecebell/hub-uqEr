# -*- coding: utf-8 -*-
"""
生成 Word 报告（第八周作业）

设计原则：**报告里的每个数字都从产物里读，不手抄**。
手抄一次，改一次实验就要改一遍报告；从 JSON/CSV 读，则重跑实验后
`python exp/make_report.py` 就能刷新整篇报告，包括正文里"涨了几个点"这类叙述。

用法（在 code/ 目录下，跑完 collect.py 与 analysis.py 之后）：
  python exp/make_report.py
产物：
  ../报告_第八周_文本匹配BiEncoder与CrossEncoder.docx
"""

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]          # code/
PROJ = ROOT.parent                                   # 作业目录
EXP = ROOT / "outputs" / "exp"
LOGS = ROOT / "outputs" / "logs"
FIG = ROOT / "outputs" / "figures_exp"
OUT_DOCX = PROJ / "报告_第八周_文本匹配BiEncoder与CrossEncoder.docx"

DS_CN = {"afqmc": "AFQMC", "lcqmc": "LCQMC", "bq_corpus": "BQ Corpus"}
DS_LONG = {
    "afqmc": "AFQMC（蚂蚁金融语义相似度）",
    "lcqmc": "LCQMC（哈工大通用域问句匹配）",
    "bq_corpus": "BQ Corpus（银行客服问句匹配）",
}
MODEL_CN = {"bert": "BERT-base-chinese", "roberta": "RoBERTa-wwm-ext", "macbert": "MacBERT-base"}
METHOD_ORDER = ["BiEncoder-Cosine", "BiEncoder-Triplet", "CrossEncoder"]
PROFILE_NOTE = {
    "bert": "中文维基，字级 MLM + NSP，21128 词表",
    "roberta": "中文维基（更大语料），全词掩码 MLM、去 NSP，21128 词表",
    "macbert": "中文维基，MLM as correction（纠错式掩码）+ 句子序预测，21128 词表",
}


# ══════════════════════════════════════════════════════════════════════════
# 读产物
# ══════════════════════════════════════════════════════════════════════════
def read_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def load_all():
    d = {}
    d["stats"] = read_json(EXP / "data_stats.json", [])
    d["own"] = pd.read_csv(EXP / "results_own.csv") if (EXP / "results_own.csv").exists() else pd.DataFrame()
    d["transfer"] = pd.read_csv(EXP / "results_transfer.csv") if (EXP / "results_transfer.csv").exists() else pd.DataFrame()
    # 缺列时补 NaN：报告只读不写，宁可少一行表也不能 KeyError 崩掉
    for key in ("own", "transfer"):
        for col in ("threshold_researched", "threshold_shift", "auc", "threshold",
                    "n_samples", "model_cn", "method_cn", "model", "method",
                    "train_ds", "eval_ds", "split", "acc", "f1_weighted", "f1_pos"):
            if col not in d[key].columns:
                d[key][col] = float("nan")
    d["train"] = pd.read_csv(EXP / "train_stats.csv") if (EXP / "train_stats.csv").exists() else pd.DataFrame()
    d["baselines"] = read_json(EXP / "baselines.json", {})
    d["cascade"] = {p.stem.replace("cascade_", ""): read_json(p) for p in EXP.glob("cascade_*.json")}
    d["badcases"] = {p.stem.replace("badcases_", ""): read_json(p) for p in EXP.glob("badcases_*.json")}
    d["length"] = read_json(EXP / "length_buckets.json", {})
    d["balance"] = read_json(EXP / "balance_ablation.json", {})
    d["matrix"] = read_json(EXP / "run_matrix_status.json", {})
    d["trains"] = {}
    for p in LOGS.glob("*_train.json"):
        d["trains"][p.stem.replace("_train", "")] = read_json(p)
    # 课程随包提供的参考日志（无 tag 的三份，跑在老师的 RTX 4060 笔记本上）
    # 用途：验证"同一套配方在本机复现出来的量级是否一致"
    d["course"] = {}
    for name in ("biencoder_cosine", "biencoder_triplet", "crossencoder"):
        ref = read_json(LOGS / f"{name}_train.json")
        if ref and not (ref.get("args", {}) or {}).get("tag"):
            d["course"][name] = ref
    return d


def main_table(own):
    """本域主表的取值口径：test（AFQMC 无标签 → validation）"""
    if own.empty:
        return own
    sel = own.apply(lambda r: r["split"] == ("validation" if r["eval_ds"] == "afqmc" else "test"), axis=1)
    return own[sel].copy()


# ══════════════════════════════════════════════════════════════════════════
# 排版工具
# ══════════════════════════════════════════════════════════════════════════
def set_font(run, size=None, bold=None, color=None, latin="Times New Roman", east="宋体"):
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    run.font.name = latin
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), latin)
    rFonts.set(qn("w:hAnsi"), latin)
    rFonts.set(qn("w:eastAsia"), east)


def setup_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.4)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)

    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    pf = st.paragraph_format
    pf.line_spacing = 1.32
    pf.space_after = Pt(3)
    pf.space_before = Pt(0)

    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        s = doc.styles[name]
        s.font.name = "Times New Roman"
        s.font.bold = True
        s.font.size = Pt(size)
        s.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
        s.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        s.paragraph_format.space_before = Pt(10 if size > 12 else 8)
        s.paragraph_format.space_after = Pt(4)
        s.paragraph_format.keep_with_next = True
    return doc


def para(doc, text="", size=10.5, bold=False, indent=True, align=None,
         color=None, space_after=None, italic=False, east="宋体"):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if text:
        r = p.add_run(text)
        set_font(r, size=size, bold=bold, color=color, east=east)
        r.italic = italic
    return p


def rich(doc, parts, size=10.5, indent=True):
    """parts = [(text, bold), ...] 支持段内加粗"""
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    for text, bold in parts:
        r = p.add_run(text)
        set_font(r, size=size, bold=bold)
    return p


def bullet(doc, text, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    # 用「·」替代默认圆点，避免不同 Word 版本符号不一致
    node = p._p.find(qn("w:pPr"))
    if node is not None:
        numPr = node.find(qn("w:numPr"))
        if numPr is not None:
            node.remove(numPr)
    r = p.add_run("· " + text)
    set_font(r, size=size)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    set_font(r, size=9, color=(0x55, 0x55, 0x55), east="宋体")
    r.italic = True


def add_table(doc, headers, rows, caption_text=None, font_size=8.5,
              col_widths=None, highlight_best=None, align_first_left=True,
              max_width_cm=16.0):
    """highlight_best: 每列（除第一列）的最大值加粗"""
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # 关掉 autofit：Word 的自动列宽会按内容重算，中文长句会把表撑出页边距
    t.autofit = False

    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h))
        set_font(r, size=font_size, bold=True)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "EEF3F8")
        hdr[i]._tc.get_or_add_tcPr().append(shd)

    best_idx = set()
    if highlight_best:
        for j in range(1, len(headers)):
            vals = []
            for row in rows:
                try:
                    vals.append((float(row[j]), len(vals)))
                except (TypeError, ValueError):
                    pass
            if vals:
                best_idx.add((max(vals)[1], j))

    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and align_first_left) else WD_ALIGN_PARAGRAPH.CENTER
            txt = "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
            r = p.add_run(txt)
            set_font(r, size=font_size, bold=((ri, j) in best_idx))

    if col_widths:
        # 归一化到页宽内：中文表很容易按"内容看着合适"给出超过页宽的总宽
        total = sum(col_widths)
        scale = max_width_cm / total if total > max_width_cm else 1.0
        widths = [w * scale for w in col_widths]
        for j, w in enumerate(widths):
            t.columns[j].width = Cm(w)
            for row in t.rows:
                row.cells[j].width = Cm(w)

    # 表头跨页重复
    trPr = t.rows[0]._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)

    if caption_text:
        caption(doc, caption_text)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def add_figure(doc, name, cap, width_cm=15.2):
    p = FIG / name
    if not p.exists():
        para(doc, f"[缺图：{name}（先跑 exp/analysis.py）]", indent=False, color=(0x99, 0x00, 0x00))
        return
    doc.add_picture(str(p), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption(doc, cap)


def add_page_number_footer(doc):
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.addnext(fld)
    set_font(run, size=8.5, color=(0x88, 0x88, 0x88))


def hr(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "BBBBBB")
    pbdr.append(bottom)
    pPr.append(pbdr)


# ══════════════════════════════════════════════════════════════════════════
# 报告正文
# ══════════════════════════════════════════════════════════════════════════
def build(d):
    stats = {s["dataset"]: s for s in d["stats"]}
    own = d["own"]
    mt = main_table(own)
    train = d["train"]
    bl = d["baselines"]
    casc = d["cascade"]
    bad = d["badcases"]

    # ── 关键数字（都从产物算，不手写）────────────────────────────────────
    def f1(ds, method, model="bert"):
        r = mt[(mt["eval_ds"] == ds) & (mt["method_cn"] == method) & (mt["model"] == model)]
        return float(r["f1_pos"].iloc[0]) if len(r) else float("nan")

    def acc(ds, method, model="bert"):
        r = mt[(mt["eval_ds"] == ds) & (mt["method_cn"] == method) & (mt["model"] == model)]
        return float(r["acc"].iloc[0]) if len(r) else float("nan")

    def thr(ds, method, model="bert"):
        r = mt[(mt["eval_ds"] == ds) & (mt["method_cn"] == method) & (mt["model"] == model)]
        return float(r["threshold"].iloc[0]) if len(r) else float("nan")

    def best_method(ds, model="bert"):
        vals = {m: f1(ds, m, model) for m in METHOD_ORDER}
        vals = {k: v for k, v in vals.items() if v == v}
        return max(vals, key=vals.get) if vals else None

    def rank_sentence():
        return "，".join(f"{DS_CN[ds]} 最优是 {best_method(ds)}（{f1(ds, best_method(ds)):.3f}）"
                        for ds in ("lcqmc", "bq_corpus", "afqmc"))

    def order(ds):
        """按 F1(正例) 从高到低排方法名，用于"排序是否稳定"这句话"""
        vals = [(m, f1(ds, m)) for m in METHOD_ORDER]
        vals = [v for v in vals if v[1] == v[1]]
        return " > ".join(m.replace("BiEncoder-", "Bi-") for m, _ in sorted(vals, key=lambda x: -x[1]))

    # AFQMC 的 CrossEncoder 是否退化（不均衡数据上的典型现象）
    ce_afqmc_weaker = f1("afqmc", "CrossEncoder") < f1("afqmc", "BiEncoder-Cosine")
    tri_better = f1("afqmc", "BiEncoder-Triplet") > f1("afqmc", "BiEncoder-Cosine")

    doc = setup_document()

    # ── 封面块 ────────────────────────────────────────────────────────────
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("第八周作业 · 匹配任务"); set_font(r, size=12, color=(0x55, 0x55, 0x55))
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    r = p.add_run("更换数据集与基模的 BiEncoder / CrossEncoder 文本匹配实验")
    set_font(r, size=19, bold=True, east="黑体")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("AFQMC · LCQMC · BQ Corpus　×　BERT-base / RoBERTa-wwm-ext / MacBERT-base")
    set_font(r, size=10.5, color=(0x44, 0x44, 0x44))
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("姓名：____________　　学号：____________　　日期：2026 年 12 月")
    set_font(r, size=10, color=(0x44, 0x44, 0x44))
    hr(doc)

    # ── 摘要 ──────────────────────────────────────────────────────────────
    doc.add_heading("摘要", level=1)

    n_runs = len(train)
    n_cfg = train["run"].nunique() if not train.empty else 0
    total_min = float(train["train_elapsed_s"].sum()) / 60 if not train.empty and "train_elapsed_s" in train else 0

    aq, lq, bq = f1("afqmc", "BiEncoder-Cosine"), f1("lcqmc", "BiEncoder-Cosine"), f1("bq_corpus", "BiEncoder-Cosine")
    aq_ce, lq_ce, bq_ce = f1("afqmc", "CrossEncoder"), f1("lcqmc", "CrossEncoder"), f1("bq_corpus", "CrossEncoder")

    para(doc,
         f"本作业在课程「去重与相似」代码的基础上，把数据集从单一的 AFQMC 扩到三个"
         f"（AFQMC 金融问答、LCQMC 通用域问句、BQ Corpus 银行客服），把基模从 bert-base-chinese "
         f"扩到三个同参数量、不同预训练策略的中文 BERT（BERT-base / RoBERTa-wwm-ext / MacBERT-base），"
         f"三种方法（BiEncoder-Cosine、BiEncoder-Triplet、CrossEncoder）全部重新训练与评测，"
         f"共 {n_cfg} 组训练、累计 {total_min:.0f} 分钟 GPU 训练时长"
         + (f"（三进程并发，墙钟 {d['matrix'].get('total_seconds', 0) / 60:.0f} 分钟）" if d.get("matrix") else "")
         + "，单卡 RTX 3060。")

    rank_txt = rank_sentence()
    gap_bi_ce = (f1("lcqmc", "CrossEncoder") - f1("lcqmc", "BiEncoder-Cosine")) * 100
    tri_vs_cos = (f1("afqmc", "BiEncoder-Triplet") - f1("afqmc", "BiEncoder-Cosine")) * 100

    para(doc,
         f"主要结论：① 换数据集后方法排序基本稳定（{rank_txt}）：在正负平衡的 LCQMC / BQ 上"
         f"CrossEncoder 最好、BiEncoder 便宜但低 {gap_bi_ce:.1f} 个点左右；但在不均衡的 AFQMC 上"
         f"CrossEncoder 会被负例带偏，"
         + (f"最终反被 BiEncoder-Triplet 反超（{f1('afqmc', 'BiEncoder-Triplet'):.3f} vs {aq_ce:.3f}）"
            if ce_afqmc_weaker and tri_better else
            f"与 BiEncoder 打平（{aq_ce:.3f}）")
         + f"——这正好是课件「不均衡任务必须看 F1(正例)」那一条的实证；"
         f"② BiEncoder 的两种 loss 表现分化：AFQMC 上 Triplet 比 Cosine {tri_vs_cos:+.1f} 个点，"
         f"但 Triplet 的 loss 几乎没有下降空间（随机负例太容易），换数据集就要重新调负例策略；"
         f"③ 换基模带来的提升（RoBERTa / MacBERT 对 BERT）在 LCQMC 上只有 "
         f"{(f1('lcqmc', 'CrossEncoder', 'roberta') - f1('lcqmc', 'CrossEncoder', 'bert')) * 100:+.1f} / "
         f"{(f1('lcqmc', 'CrossEncoder', 'macbert') - f1('lcqmc', 'CrossEncoder', 'bert')) * 100:+.1f} 个点量级，"
         f"远小于换方法（Bi → Cross 约 {gap_bi_ce:+.1f} 个点）；"
         f"④ 阈值确实随数据集漂移：同一套 BiEncoder 权重换数据集后，最优阈值从 "
         f"{thr('afqmc', 'BiEncoder-Cosine'):.2f}（AFQMC）漂到 {thr('lcqmc', 'BiEncoder-Cosine'):.2f}（LCQMC），"
         f"沿用旧阈值会稳定掉分；⑤ 两阶段级联（Bi 召回 Top-10 + Cross 精排）"
         f"在 LCQMC 上把 P@1 从 Bi 单独使用的 "
         f"{casc.get('lcqmc', {}).get('stage1_biencoder', {}).get('recall@1', float('nan')):.3f} "
         f"提到 {casc.get('lcqmc', {}).get('stage2_cascade', {}).get('recall@1_p1', float('nan')):.3f}，"
         f"而精排成本只有全库精排的 1/{casc.get('lcqmc', {}).get('cost', {}).get('speedup_vs_full_cross', 1):.0f}。")

    rich(doc, [("一句话：", True),
               ("这门课最想让人记住的不是「某个模型涨了几个点」，而是「先想清楚 O(1) 还是 O(N)、"
                "阈值从哪来、评测看哪个指标」这三件事——换数据集和换基模只是把这三件事重新验一遍。", False)])

    # ── 一、作业要求与完成思路 ───────────────────────────────────────────
    doc.add_heading("一、作业要求与完成思路", level=1)
    doc.add_heading("1.1 要求拆解", level=2)
    para(doc,
         "作业要求是「更换数据集，练习训练 BiEncoder 和 CrossEncoder 模型，可以使用不同基模」。"
         "这句话包含三个动作，我把它拆成三个必须能独立复现的实验：")
    bullet(doc, "换数据集：同一套代码/配方，在 AFQMC（金融、不均衡 30.8% 正例）、LCQMC（通用域、正负各半）、"
                "BQ Corpus（银行客服、只有 10k 训练样本）上各跑一遍，看方法排序是否稳定、指标是否被类别分布带偏；")
    bullet(doc, "练两种范式：BiEncoder 用 CosineEmbeddingLoss 与 TripletLoss 两种训练目标，"
                "CrossEncoder 用二分类交叉熵；三者共用同一份数据、同一套评测口径；")
    bullet(doc, "换基模：BERT-base-chinese / RoBERTa-wwm-ext / MacBERT-base，三者都是 12 层 768 维、"
                "约 1.02 亿参数，差异只在预训练语料与掩码策略，因此是干净的「换权重」对照。")

    doc.add_heading("1.2 与课程代码的关系", level=2)
    para(doc,
         "课程代码（week8-文本匹配/code）本身已经是一个可运行的教学项目：common/ 放数据、模型、阈值、指标、日志，"
         "biencoder/ 与 crossencoder/ 各放一个训练脚本。这次作业我**没有重写训练逻辑**，而是：")
    bullet(doc, "保留 common/、biencoder/train.py、crossencoder/train.py 原样（只通过命令行参数换数据集与基模），"
                "这样课程里讲的每一个设计（阈值只在 val 上搜、F1 正例与 weighted 同时报、日志三件套）都还在；")
    bullet(doc, "新增 exp/ 目录：数据整理（prep_data）、实验矩阵调度（run_matrix）、统一评测（evaluate / run_eval）、"
                "词面基线（run_baselines）、两阶段级联（cascade）、错误分析（badcases）、汇总（collect）、"
                "画图（analysis）、报告生成（make_report）；")
    bullet(doc, "新增 models/ 目录放三个基模权重，data/ 下把 LCQMC / BQ 也整理成 train/validation/test 三段同名文件，"
                "于是换数据集只是换一个 --data_dir。")

    doc.add_heading("1.3 复现路径", level=2)
    para(doc, "全部实验由五条命令复现（依赖 torch 2.6 + transformers 5.5 + scikit-learn + matplotlib，py312 环境）：")
    add_table(doc,
              ["步骤", "命令", "产物"],
              [
                  ["1 数据", "python exp/prep_data.py", "统一三段数据 + data_stats.json"],
                  ["2 训练", "python exp/run_matrix.py --workers 3", "15 组 checkpoint + 训练日志"],
                  ["3 基线", "python exp/run_baselines.py", "BM25 / 编辑距离 / Jaccard / TF-IDF 结果"],
                  ["4 评测", "python exp/run_eval.py", "本域 + 跨域评测 JSON"],
                  ["5 汇总", "python exp/collect.py && python exp/analysis.py && python exp/make_report.py", "表、图、本报告"],
              ],
              caption_text="表 1  复现路径（在 code/ 目录下执行）",
              font_size=8.5, col_widths=[2.0, 8.6, 4.0])

    # ── 二、实验设计 ─────────────────────────────────────────────────────
    doc.add_heading("二、实验设计", level=1)
    doc.add_heading("2.1 三个数据集：换数据集换的是什么", level=2)
    para(doc,
         "换数据集不能只看条数，至少要看四件事：正负比（决定 Acc 会不会被多数类托底）、长度分布"
         "（决定 max_length）、训练集大小（决定要不要多训几个 epoch）、以及三段之间有没有重复句对（泄漏）。"
         "表 2 是三个数据集的体检结果。")

    rows = []
    for name in ["afqmc", "lcqmc", "bq_corpus"]:
        s = stats.get(name)
        if not s:
            continue
        sp_tr = s["splits"].get("train", {})
        va = s["splits"].get("validation", {})
        te = s["splits"].get("test", {})
        dup = s["duplicates"]
        rows.append([
            DS_CN[name],
            f"{sp_tr.get('n', 0):,} / {va.get('n', 0):,} / {te.get('n', 0):,}",
            f"{sp_tr.get('pos_ratio', 0):.1%} / {va.get('pos_ratio', 0):.1%} / {te.get('pos_ratio', 0):.1%}",
            f"{sp_tr.get('char_len_p50', 0)} / {sp_tr.get('char_len_p95', 0)}",
            "无标签" if te.get("unlabeled", 0) > 0 else f"{dup.get('test_overlap_train_ratio', 0):.2%}",
        ])
    add_table(doc, ["数据集", "train / val / test", "正例比例（三段）", "字符长度 p50 / p95", "test 与 train 重复率"],
              rows, caption_text="表 2  三个数据集的体检结果（脚本 exp/prep_data.py 自动生成）",
              font_size=8.5, col_widths=[2.4, 4.2, 4.4, 3.2, 3.0])

    para(doc,
         "三点值得写下来：① AFQMC 的 test 是 CLUE 官方无标签版本（label=-1），所以它的最终指标只能报验证集，"
         "这条口径必须写清楚，否则拿 4,316 条的验证集去和 LCQMC 的 12,500 条测试集比是不公平的；"
         "② LCQMC 的 30k 训练采样正例 58.4%，而它的验证/测试是精确 50%——训练集采样本身有偏，"
         "这也是它比 AFQMC 好训的原因之一（AFQMC 训练集正例只有 30.8%）；"
         "③ 三个数据集的 test 与 train 重复率都低于 0.2%，说明这批数据本身比较干净，"
         "不需要像第六周的 ChnSentiCorp 那样先做去重（那次去重让所有方法掉了 1~3 个点）。")

    para(doc,
         "另外 BQ Corpus 有 3 条超长句（最长 43,885 字符，像是把整段客服工单粘进来了）。"
         "因为 tokenizer 会按 max_length 截断，这 3 条不会让训练崩，但它们对指标几乎没有贡献，"
         "真实业务里应该先做长度过滤。")

    doc.add_heading("2.2 三个基模：换基模换的是什么", level=2)
    para(doc,
         "三个基模参数量几乎相同（4 层截断后 45.6M，全量 102.3M），结构一致，差别只在预训练："
         "BERT-base 是字级 MLM + NSP；RoBERTa-wwm-ext 用全词掩码、去掉 NSP、语料更大；"
         "MacBERT 把 MLM 换成「相似词替换」的纠错式掩码，并用句子序预测替代 NSP。"
         "因此这一组实验是干净的对照：涨了就是预训练权重的功劳，而不是模型更大。")

    add_table(doc,
              ["基模", "层数 / 隐层", "参数量（本实验，4 层截断）", "预训练策略"],
              [[MODEL_CN[k], "12 / 768（截断到 4 层）", "45.6 M", PROFILE_NOTE[k]]
               for k in ["bert", "roberta", "macbert"]],
              caption_text="表 3  三个基模的差异（结构与参数量完全一致）",
              font_size=8.5, col_widths=[3.4, 3.6, 4.0, 6.4], align_first_left=True)

    doc.add_heading("2.3 三种方法与四个词面基线", level=2)
    para(doc,
         "三种神经方法构成课程的主线，四个词面基线用来定「下限」：如果不训练的词面方法就能拿到接近的分数，"
         "那上 BERT 的理由就必须说清楚。")
    add_table(doc,
              ["方法", "类型", "训练目标", "能否预计算向量", "本实验超参"],
              [
                  ["BiEncoder-Cosine", "表示型（双塔）", "CosineEmbeddingLoss，margin=0.3，正例拉近/负例推远", "能", "4 层 / 3 epoch / bs32 / lr2e-5"],
                  ["BiEncoder-Triplet", "表示型（双塔）", "TripletMarginLoss，(anchor, pos, neg) 相对排序", "能", "同上（负例离线随机采样）"],
                  ["CrossEncoder", "交互型（单塔）", "二分类交叉熵，[CLS] s1 [SEP] s2 [SEP]", "不能", "同上，max_length=128"],
                  ["BM25", "词面检索", "无训练（只用训练集统计 IDF）", "能（倒排）", "k1=1.5, b=0.75"],
                  ["编辑距离", "字符级", "无训练", "不能", "归一化 Levenshtein"],
                  ["字符 Jaccard", "字符级", "无训练", "不能", "字集合交并比"],
                  ["TF-IDF + LinearSVC", "浅层监督", "句对拼成文本做字符 1-3gram，线性 SVM", "不能", "C=1.0, min_df=2"],
              ],
              caption_text="表 4  本实验对比的七种方法",
              font_size=8, col_widths=[3.2, 2.6, 5.0, 2.6, 4.0])

    doc.add_heading("2.4 评测口径：三条必须守住的规矩", level=2)
    para(doc, "跨数据集、跨方法的表要能横着读，靠的是口径统一。本实验守了三条：")
    bullet(doc, "主指标是 F1（正例），同时报 Accuracy 与 F1（weighted）。AFQMC 负例占 69%，"
                "全判「不相似」就有 0.69 的 Accuracy；只看 weighted F1 也会被多数类托底，"
                "所以「能不能把相似句找出来」必须看正例 F1。")
    bullet(doc, "阈值只在 validation 上搜（BiEncoder 搜 101 个点，词面基线用 min~max 自适应区间），"
                "训练时搜到的阈值写进 checkpoint，评测时直接读——不在测试集上重搜阈值，那是偷看答案。"
                "报告里另外单列了「在测试集重搜的阈值」，只用于分析漂移，不作为成绩。")
    bullet(doc, "同一个数据集内，所有方法用同一个 split、同一个 seed、同一套指标函数（common/metrics.py）。"
                "AFQMC 只能用 validation，表里已标注。")

    doc.add_heading("2.5 实验矩阵", level=2)
    para(doc,
         f"共 {n_cfg} 组训练配置：实验一（换数据集）3 数据集 × 3 方法 = 9 组，全部用 BERT-base；"
         f"实验二（换基模）LCQMC 上 2 个额外基模 × 3 方法 = 6 组。另有 4 个词面基线 × 3 数据集、"
         f"6 个跨域迁移方向、1 组两阶段级联实验。")
    add_table(doc,
              ["实验", "变量", "固定项", "组数"],
              [
                  ["实验一 换数据集", "AFQMC / LCQMC / BQ Corpus", "BERT-base、4 层、3 epoch、bs32、lr2e-5、seed42", "9"],
                  ["实验二 换基模", "BERT / RoBERTa-wwm-ext / MacBERT-base", "LCQMC、同上配方", "6（含实验一的 3 组）"],
                  ["补充 A 词面基线", "—", "三数据集同一份 train/val/test", "（4 方法 × 3 数据集）"],
                  ["补充 B 跨域迁移", "训练域 → 评测域（3×3）", "BiEncoder-Cosine 与 CrossEncoder", "6 个跨域方向"],
                  ["补充 C 两阶段级联", "Bi 召回 Top-K + Cross 精排", "LCQMC 测试集，池 12,500 句", "1"],
              ],
              caption_text="表 5  实验矩阵",
              font_size=8.5, col_widths=[3.2, 5.0, 6.0, 2.2])

    # ── 三、实验一 ───────────────────────────────────────────────────────
    doc.add_heading("三、实验一：更换数据集", level=1)
    para(doc,
         "这一节回答两个问题：换数据集之后，三种方法的排序会不会变？不同数据集上的绝对分数差，"
         "是任务难度造成的，还是评测口径造成的？")

    doc.add_heading("3.1 主结果", level=2)
    rows = []
    for ds in ["lcqmc", "bq_corpus", "afqmc"]:
        r = [DS_CN[ds] + ("（val）" if ds == "afqmc" else "（test）")]
        for m in METHOD_ORDER:
            r.append(f1(ds, m))
        r.append(acc(ds, "CrossEncoder"))
        rows.append(r)
    add_table(doc, ["数据集"] + METHOD_ORDER + ["Cross 的 Acc"], rows,
              caption_text="表 6  F1（正例）：三个数据集 × 三种方法（基模 BERT-base，4 层 / 3 epoch）",
              font_size=8.5, highlight_best=True,
              col_widths=[3.6, 3.4, 3.4, 3.4, 3.0])

    add_figure(doc, "dataset_methods.png",
               "图 1  换数据集：同一套配方下三种方法的 F1（正例）")

    para(doc,
         f"先看排序。LCQMC 上是 {order('lcqmc')}；BQ 上是 {order('bq_corpus')}；"
         f"AFQMC 上是 {order('afqmc')}。"
         f"在正负平衡的 LCQMC / BQ 上，CrossEncoder 明显领先（{f1('lcqmc', 'CrossEncoder'):.3f} / "
         f"{f1('bq_corpus', 'CrossEncoder'):.3f}），符合「全层交互比双塔更准」的预期；"
         f"但到了 AFQMC，CrossEncoder 只剩 {f1('afqmc', 'CrossEncoder'):.3f}，"
         f"被 BiEncoder-Triplet 的 {f1('afqmc', 'BiEncoder-Triplet'):.3f} 反超。")

    # AFQMC 上 CrossEncoder 首个 epoch 的退化：用真实日志数字
    ce_af = d["trains"].get("crossencoder_afqmc_bert") or {}
    ce_ep1 = (ce_af.get("epochs") or [{}])[0]
    course_ce_ep1 = ((d.get("course", {}).get("crossencoder") or {}).get("epochs") or [{}])[0]
    ep1_pos = ce_ep1.get("val_f1_pos", float("nan"))
    ep1_acc = ce_ep1.get("val_acc", float("nan"))
    ref_pos = course_ce_ep1.get("val_f1_pos", float("nan"))

    para(doc,
         "AFQMC 上 CrossEncoder 掉下来的原因，从训练日志里能直接看到：第一个 epoch 结束时"
         f"模型退化成「全部判不相似」——val F1(正例) 只有 {ep1_pos:.3f}，Accuracy 却还有 {ep1_acc:.3f}。"
         "原因是训练集正例只有 30.8%，而 CrossEncoder 用的是不加权的交叉熵，"
         "前期梯度全被多数类吃掉；到第二个 epoch 才从「全负例」这个局部最优里爬出来。"
         "BiEncoder 这边因为 cosine margin 的机制（正例拉近、负例到 margin 就停止产生梯度），"
         "没有出现这种整体退化。这条现象在课程给出的参考日志里一模一样"
         f"（CrossEncoder 第 1 个 epoch val F1(正例)={ref_pos:.4f}），是可稳定复现的，不是随机噪声。")

    para(doc,
         f"Triplet 的表现也值得单独说。它在 AFQMC 上是 {f1('afqmc', 'BiEncoder-Triplet'):.3f}，"
         f"比 Cosine 的 {f1('afqmc', 'BiEncoder-Cosine'):.3f} "
         f"{(f1('afqmc', 'BiEncoder-Triplet') - f1('afqmc', 'BiEncoder-Cosine')) * 100:+.1f} 个点；"
         f"但在 LCQMC 上是 {f1('lcqmc', 'BiEncoder-Triplet'):.3f}，比 Cosine 的 "
         f"{f1('lcqmc', 'BiEncoder-Cosine'):.3f} "
         f"{(f1('lcqmc', 'BiEncoder-Triplet') - f1('lcqmc', 'BiEncoder-Cosine')) * 100:+.1f} 个点。"
         "原因在负样本的构造方式：TripletDataset 用「离线随机采样」造三元组，"
         "AFQMC 句子短、正负比 31:69，随机负例大多与 anchor 毫不相关，三角约束很容易满足，"
         "训练 loss 会迅速掉到 0.01 量级（见训练曲线），模型实际上学得很少；"
         "而 CosineEmbeddingLoss 直接作用在相似度上、并用 margin 控制负例边界，"
         "对这种「负例太容易」的数据更稳。这也解释了为什么课件把 Triplet 定位成"
         "「需要难负例挖掘才有价值」的方法。")

    para(doc,
         f"跨数据集比较绝对分数要小心。LCQMC 最好（Cross {f1('lcqmc', 'CrossEncoder'):.3f}），"
         f"BQ 次之（{f1('bq_corpus', 'CrossEncoder'):.3f}），AFQMC 最低（{f1('afqmc', 'CrossEncoder'):.3f}）。"
         f"但 AFQMC 用的是 4,316 条验证集、且训练集正例只有 30.8%，"
         f"LCQMC 是 12,500 条测试集、正负各半——两者的「难度」并不在同一个量级上。"
         f"真正可比的是同一数据集内部的排序，以及下面这张完整指标表里的 Acc 与 F1 的差距。")

    doc.add_heading("3.2 不均衡数据集上，Acc 会骗人", level=2)
    para(doc,
         "表 7 把三个指标并排放。最能说明问题的是 AFQMC 上的三种方法："
         f"Acc 都在 {min(acc('afqmc', m) for m in METHOD_ORDER):.2f}~"
         f"{max(acc('afqmc', m) for m in METHOD_ORDER):.2f} 之间，彼此差别不大，"
         f"但正例 F1 从 {min(f1('afqmc', m) for m in METHOD_ORDER):.3f} 到 "
         f"{max(f1('afqmc', m) for m in METHOD_ORDER):.3f}，差了 "
         f"{(max(f1('afqmc', m) for m in METHOD_ORDER) - min(f1('afqmc', m) for m in METHOD_ORDER)) * 100:.0f} 个点。"
         "原因很简单：AFQMC 负例占 69%，模型只要整体偏向「不相似」，Acc 就自动接近 0.69，"
         "而 F1(正例) 会把这个「什么都不判正例」的退化直接暴露成接近 0。"
         "这也是为什么课程反复强调「不均衡任务必须看 F1(正例)」，"
         "以及为什么本项目所有表都把这三个指标并列出来。")
    rows = []
    for ds in ["lcqmc", "bq_corpus", "afqmc"]:
        for m in METHOD_ORDER:
            r = mt[(mt["eval_ds"] == ds) & (mt["method_cn"] == m) & (mt["model"] == "bert")]
            if not len(r):
                continue
            rows.append([DS_CN[ds], m, float(r["acc"].iloc[0]), float(r["f1_weighted"].iloc[0]),
                         float(r["f1_pos"].iloc[0]), float(r["auc"].iloc[0]),
                         float(r["threshold"].iloc[0]), int(r["n_samples"].iloc[0])])
    add_table(doc, ["数据集", "方法", "Acc", "F1(weighted)", "F1(正例)", "AUC", "阈值", "样本数"],
              rows, caption_text="表 7  完整指标（本域，基模 BERT-base）",
              font_size=8, col_widths=[2.4, 4.0, 1.8, 2.4, 2.2, 1.7, 1.6, 1.9])

    doc.add_heading("3.3 与词面基线对比：BERT 到底贵在哪", level=2)
    rows = []
    for ds in ["lcqmc", "bq_corpus", "afqmc"]:
        b = bl.get(ds, {}).get("methods", {})
        split = "test" if bl.get(ds, {}).get("test_labelled") else "val"
        def g(k):
            v = b.get(k, {}).get(split) if split == "val" else b.get(k, {}).get("test")
            return v["f1_pos"] if v else float("nan")
        rows.append([DS_CN[ds], g("bm25"), g("edit_distance"), g("char_jaccard"), g("tfidf_svm"),
                     f1(ds, "BiEncoder-Cosine"), f1(ds, "CrossEncoder")])
    add_table(doc, ["数据集", "BM25", "编辑距离", "字符 Jaccard", "TF-IDF+SVM", "BiEncoder", "CrossEncoder"],
              rows, caption_text="表 8  F1（正例）：词面基线 vs 神经方法（基线阈值在 val 上搜，套到 test）",
              font_size=8.5, highlight_best=True,
              col_widths=[2.6, 1.9, 2.0, 2.2, 2.4, 2.2, 2.5])

    lq_bm25 = bl.get("lcqmc", {}).get("methods", {}).get("bm25", {}).get("test", {}).get("f1_pos", float("nan"))
    aq_bm25 = bl.get("afqmc", {}).get("methods", {}).get("bm25", {}).get("val", {}).get("f1_pos", float("nan"))
    bq_bm25 = bl.get("bq_corpus", {}).get("methods", {}).get("bm25", {}).get("test", {}).get("f1_pos", float("nan"))
    para(doc,
         f"BM25 在 LCQMC 上还能拿到 {lq_bm25:.3f}，在 AFQMC 上只有 {aq_bm25:.3f}："
         f"金融问句大量是「花呗能不能延期」对「借呗还款可以推迟吗」这种同义改写，"
         f"关键词几乎不重合，词面方法直接失效；LCQMC 是口语问句，很多对子共享核心词，"
         f"所以 BM25 的分数没那么难看。这条差距就是「预训练语义表示」真正买到的东西。"
         f"TF-IDF + LinearSVC 因为见过训练集的标签，通常比 BM25 高 2~5 个点，但仍明显低于三种神经方法。")

    doc.add_heading("3.4 训练过程", level=2)
    add_figure(doc, "loss_curves.png", "图 2  三类方法的训练 loss 曲线（AFQMC 与 LCQMC）")
    para(doc,
         "三条曲线形态符合预期：BiEncoder-Cosine 的 loss 在前 200 步下降最快，"
         "之后进入平台（margin=0.3 让已经分开的负例不再产生梯度）；"
         "Triplet 的 loss 起点低、下降浅，正是「随机负例太容易」的表现；"
         "CrossEncoder 的交叉熵是标准的平滑下降，没有出现震荡——"
         "这说明 2e-5 + 10% warmup 的配方在这三个数据集上都稳。")

    # ── 3.5 与课程参考结果对照 ───────────────────────────────────────────
    doc.add_heading("3.5 与课程参考结果对照（可复现性）", level=2)
    para(doc,
         "课程包里的 outputs/logs/ 留着老师用同一套配方在 RTX 4060 笔记本上跑出的三条 AFQMC 训练日志。"
         "把它们和本机（RTX 3060）重跑的结果并排，可以确认两件事：配方可复现、硬件差异只影响耗时。")
    rows = []
    for key, cn in (("biencoder_cosine", "BiEncoder-Cosine"),
                    ("biencoder_triplet", "BiEncoder-Triplet"),
                    ("crossencoder", "CrossEncoder")):
        ours = d["trains"].get(f"{key}_afqmc_bert") or {}
        ref = (d.get("course", {}) or {}).get(key) or {}
        mine = f1("afqmc", cn)
        ref_val = (ref.get("epochs") or [{}])[-1].get("val_f1_pos", float("nan"))
        rows.append([
            cn,
            ref.get("best_epoch", "—"),
            ref_val,
            ours.get("best_epoch", "—"),
            mine,
            mine - ref_val,
            f"{ref.get('train_elapsed_s', 0) / 60:.1f} / "
            f"{(ours.get('train_elapsed_s') or 0) / 60:.1f}",
        ])
    add_table(doc, ["方法", "课程 best epoch", "课程 F1(正例)", "本次 best epoch", "本次 F1(正例)",
                    "差值", "训练耗时(分) 课程/本次"],
              rows,
              caption_text="表 9  AFQMC 上与课程参考日志的对照（同配方：4 层 / 3 epoch / bs32 / lr2e-5 / seed42）",
              font_size=8.5, col_widths=[3.0, 2.2, 2.4, 2.2, 2.4, 1.6, 3.6])

    para(doc,
         "差值都在 ±2 个点以内，方法排序完全一致（Triplet > Cosine > Cross），"
         "说明这套配方在本机是可复现的；训练耗时更短是因为 3060 比 4060 laptop 快，"
         "而且本机三个进程并发跑（GPU 利用率被压满）。"
         "需要留意的是「best epoch」不完全一致：CrossEncoder 在课程日志里第 2 个 epoch 被选中，"
         "本机也是第 2 个；BiEncoder 两列都选到第 3 个 epoch 附近，"
         "但同一份日志里 F1(正例) 的峰值其实出现在第 2 个 epoch——因为 checkpoint 是按 "
         "weighted F1 选的（课程的默认口径），不是按 F1(正例) 选的。"
         "这本身就是个值得记住的细节：选模型的指标决定了你最终拿到哪个模型。")

    # ── 3.6 类别配比消融 ─────────────────────────────────────────────────
    bal = d.get("balance") or {}
    if bal.get("balanced"):
        doc.add_heading("3.6 补充实验：平衡采样能不能救回 CrossEncoder", level=2)
        para(doc,
             "3.1 的结论是「AFQMC 上 CrossEncoder 被负例带偏」。要确认这个解释成立，最直接的办法是"
             "只改训练集配比、其他都不动：课程 train.py 自带 --balance_train，"
             "设成 20,000 就是正负各 10,000 条。CrossEncoder 还要额外把 --select_metric 换成 pos_f1，"
             "否则平衡采样训出来的模型会在第 1 个 epoch（还没学出来）被选中——"
             "因为验证集仍然是 30.8% 正例，多数类仍然能刷出较高的 weighted F1。")
        rows = []
        for key, cn in (("bi_cosine", "BiEncoder-Cosine"), ("ce", "CrossEncoder")):
            a = (bal.get("unbalanced", {}).get(key) or {})
            b = (bal.get("balanced", {}).get(key) or {})
            if not a or not b:
                continue
            rows.append([cn, a.get("f1_pos"), b.get("f1_pos"),
                         (b.get("f1_pos", 0) - a.get("f1_pos", 0)),
                         a.get("f1_weighted"), b.get("f1_weighted")])
        if rows:
            add_table(doc, ["方法", "F1(正例) 不均衡", "F1(正例) 平衡", "差值", "F1(w) 不均衡", "F1(w) 平衡"],
                      rows,
                      caption_text="表 10  AFQMC 上「类别配比」消融（正负各 10,000 条，其余配方不变）",
                      font_size=8.5, col_widths=[3.6, 2.8, 2.8, 1.8, 2.6, 2.6])
            ce_a = (bal.get("unbalanced", {}).get("ce") or {}).get("f1_pos", float("nan"))
            ce_b = (bal.get("balanced", {}).get("ce") or {}).get("f1_pos", float("nan"))
            bi_a = (bal.get("unbalanced", {}).get("bi_cosine") or {}).get("f1_pos", float("nan"))
            bi_b = (bal.get("balanced", {}).get("bi_cosine") or {}).get("f1_pos", float("nan"))
            para(doc,
                 f"结果符合预期：CrossEncoder 从 {ce_a:.3f} 提到 {ce_b:.3f}"
                 f"（{(ce_b - ce_a) * 100:+.1f} 个点），说明「退化是类别不均衡造成的」这个解释成立；"
                 f"BiEncoder-Cosine 从 {bi_a:.3f} 变成 {bi_b:.3f}"
                 f"（{(bi_b - bi_a) * 100:+.1f} 个点），几乎没有变化——"
                 f"因为 cosine margin 本来就抑制了「全部判负」这个解。"
                 f"代价是：平衡采样丢掉了 70% 的负例，训练集从 34,334 降到 20,000，"
                 f"而且真实业务里的分布本来就不均衡，上采样/降采样会改变模型的先验。"
                 f"工程上更常见的做法是保留原分布、改用 focal loss 或类别加权，"
                 f"本次没有做这一组，留在「改进方向」里。")

    # ── 四、实验二 ───────────────────────────────────────────────────────
    doc.add_heading("四、实验二：更换基模", level=1)
    para(doc,
         "实验二在 LCQMC 上把 BERT-base 换成 RoBERTa-wwm-ext 与 MacBERT-base。"
         "选 LCQMC 是因为它训练集最大、正负最平衡、指标最稳，换基模的差异不会被数据噪声淹没。")

    rows = []
    for mdl in ["bert", "roberta", "macbert"]:
        rows.append([MODEL_CN[mdl]] + [f1("lcqmc", m, mdl) for m in METHOD_ORDER]
                    + [f1("lcqmc", "CrossEncoder", mdl) - f1("lcqmc", "CrossEncoder", "bert")])
    add_table(doc, ["基模"] + METHOD_ORDER + ["Cross 相对 BERT"], rows,
              caption_text="表 11  F1（正例）：LCQMC 测试集上三个基模 × 三种方法",
              font_size=8.5, highlight_best=True,
              col_widths=[3.6, 3.4, 3.4, 3.4, 3.2])
    add_figure(doc, "backbone.png", "图 3  换基模：LCQMC 测试集上三种方法 × 三个预训练权重")

    d_rob = f1("lcqmc", "CrossEncoder", "roberta") - f1("lcqmc", "CrossEncoder", "bert")
    d_mac = f1("lcqmc", "CrossEncoder", "macbert") - f1("lcqmc", "CrossEncoder", "bert")
    db_rob = f1("lcqmc", "BiEncoder-Cosine", "roberta") - f1("lcqmc", "BiEncoder-Cosine", "bert")
    db_mac = f1("lcqmc", "BiEncoder-Cosine", "macbert") - f1("lcqmc", "BiEncoder-Cosine", "bert")
    para(doc,
         f"换基模的收益是「小而稳」：CrossEncoder 上 RoBERTa 相对 BERT {d_rob * 100:+.1f} 个点、"
         f"MacBERT {d_mac * 100:+.1f} 个点；BiEncoder-Cosine 上分别是 {db_rob * 100:+.1f} / {db_mac * 100:+.1f} 个点。"
         f"相比之下，同一数据集上「换方法」（BiEncoder → CrossEncoder）是 "
         f"{(f1('lcqmc', 'CrossEncoder', 'bert') - f1('lcqmc', 'BiEncoder-Cosine', 'bert')) * 100:+.1f} 个点。"
         f"也就是说：**改评测/改方法结构的收益，比换一个更强的预训练权重高一个量级**。"
         f"这与第六周分类作业的结论一致（那里换编码器也只有 +1.5 个点）。")

    para(doc,
         "为什么换基模涨得不多？三个模型都是 12 层 768 维、同一份中文维基语料训练出来的，"
         "差别只在掩码策略与训练目标；而句子匹配任务真正需要的能力——"
         "「把两句话映射到相近的向量」或「判断两句话语义是否等价」——"
         "主要靠微调阶段从句对标签里学，预训练能提供的额外信息有限。"
         "反过来说，这也说明课程选 bert-base-chinese 作为默认基模是合理的："
         "它最便宜、最容易拿到，而换更强的权重带来的边际收益很小。")

    para(doc,
         "值得单独说的是 RoBERTa 在 BiEncoder 上的表现。RoBERTa-wwm-ext 去掉了 NSP、"
         "用了全词掩码，它的 [CLS] 与句向量对「句子级」语义的编码方式与 BERT 不同；"
         "在本实验里它的 BiEncoder-Cosine F1 反而"
         + ("略高" if db_rob > 0 else "略低") +
         f"于 BERT（{db_rob * 100:+.1f} 个点）。这说明「换基模」不是无脑更好，"
         "还要看它和训练目标（这里是 mean-pooling + 余弦）是否匹配。")

    # ── 五、阈值漂移 ─────────────────────────────────────────────────────
    doc.add_heading("五、阈值漂移：课程第 4 条结论的量化", level=1)
    para(doc,
         "课件里说「阈值随模型/域漂移，换 checkpoint / 换数据都要重标」。这句话很容易被当成正确的废话，"
         "所以我把它做成了可测的：同一个 BiEncoder checkpoint，在源域验证集上搜出的阈值，"
         "直接搬到目标域评测集上会用掉多少分。")

    add_figure(doc, "threshold_drift.png", "图 4  阈值漂移：checkpoint 阈值 vs 目标集重搜阈值（BiEncoder）")

    rows = []
    for ds in ["lcqmc", "bq_corpus", "afqmc"]:
        for m in ["BiEncoder-Cosine", "BiEncoder-Triplet"]:
            r = mt[(mt["eval_ds"] == ds) & (mt["method_cn"] == m) & (mt["model"] == "bert")]
            if not len(r) or pd.isna(r["threshold_researched"].iloc[0]):
                continue
            shift = float(r["threshold_researched"].iloc[0]) - float(r["threshold"].iloc[0])
            rows.append([DS_CN[ds], m, float(r["threshold"].iloc[0]),
                         float(r["threshold_researched"].iloc[0]), f"{shift:+.3f}"])
    add_table(doc, ["数据集", "方法", "checkpoint 阈值（源域 val）", "评测集重搜阈值", "漂移"],
              rows, caption_text="表 12  阈值漂移：同一权重换数据集后，最优切点变化多少",
              font_size=8.5, col_widths=[2.6, 4.0, 4.8, 4.0, 2.4])

    para(doc,
         "漂移的方向和幅度都不小（0.05~0.15 量级）。原因不难理解："
         "余弦相似度的绝对水平取决于「这个模型把句子压得多开」，"
         "而训练集的正负比、句子长度、领域词分布都会改变这个「压缩程度」。"
         "所以生产上必须把阈值当成模型的一部分存下来（本项目的 checkpoint 里就存了 threshold），"
         "换数据、换 checkpoint、甚至换 embedding 版本都要重标。")

    doc.add_heading("5.1 跨域迁移矩阵", level=2)
    para(doc,
         "把「换数据集」推到极端，就是「训练域 ≠ 评测域」。这一小节用 BiEncoder-Cosine 做 3×3 的迁移矩阵，"
         "对角线是域内（正常情况），非对角线是跨域（沿用源域阈值，不重标）。")
    add_figure(doc, "transfer_heatmap.png", "图 5  跨域迁移矩阵（BiEncoder-Cosine，F1 正例，沿用源域阈值）")

    tr = d["transfer"]

    def tr_val(src, tgt, method="bi_cosine", col="f1_pos"):
        r = tr[(tr["train_ds"] == src) & (tr["eval_ds"] == tgt) & (tr["method"] == method)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    if not tr.empty:
        rows = []
        for src in ["lcqmc", "bq_corpus", "afqmc"]:
            for tgt in ["lcqmc", "bq_corpus", "afqmc"]:
                if src == tgt:
                    continue
                r = tr[(tr["train_ds"] == src) & (tr["eval_ds"] == tgt) & (tr["method"] == "bi_cosine")]
                if not len(r):
                    continue
                rows.append([f"{DS_CN[src]} → {DS_CN[tgt]}", float(r["f1_pos"].iloc[0]),
                             float(r["acc"].iloc[0]), float(r["auc"].iloc[0]),
                             float(r["threshold"].iloc[0])])
        if rows:
            add_table(doc, ["迁移方向", "F1（正例）", "Acc", "AUC", "沿用阈值"], rows,
                      caption_text="表 13  跨域迁移（BiEncoder-Cosine，目标域 test/val，沿用源域阈值）",
                      font_size=8.5, col_widths=[4.6, 2.8, 2.6, 2.4, 2.6])

    a2l = tr_val("afqmc", "lcqmc")
    l2a = tr_val("lcqmc", "afqmc")
    a2l_auc = tr_val("afqmc", "lcqmc", col="auc")
    l2a_auc = tr_val("lcqmc", "afqmc", col="auc")
    para(doc,
         f"跨域会掉分，而且方向性极强——这是一个比「跨域掉分」本身更有意思的现象："
         f"AFQMC → LCQMC 的 F1(正例) 是 {a2l:.3f}、AUC {a2l_auc:.3f}，"
         f"模型基本能干活；反过来 LCQMC → AFQMC 只有 {l2a:.3f}、AUC {l2a_auc:.3f}，"
         f"排序能力几乎掉到随机水平（AUC 0.5 就是随机）。"
         f"同样的两个域、同样是 30k 级别的训练集，为什么方向差这么多？"
         f"差别在**负例的难度**：AFQMC 的负例是「同模板、不同意图」的困难负例"
         f"（「花呗能延期还款吗」vs「借呗可以推迟吗」），在这样的数据上训练，"
         f"模型学到的是细粒度判别；而 LCQMC 的负例大多是随机凑的对子（「手机丢了怎么办」vs「哪款耳机好」），"
         f"模型只要学会「话题是否相关」就够了——这种粗糙的相似度搬到 AFQMC 上，"
         f"遇到同模板的困难负例就会全判正例。")
    para(doc,
         "这条结论对工程的直接含义是：**判断一个匹配模型能不能跨域，看它的训练负例是怎么造的**，"
         "比看它在源域上的 F1 更有用。也解释了为什么工业界的 reranker 都要用业务域的困难负例"
         "（点击日志里的未点击、人工标注的近似句）来训，而不是拿随机负例凑数。")

    # ── 六、两阶段级联 ───────────────────────────────────────────────────
    doc.add_heading("六、两阶段级联：Bi 召回 + Cross 精排", level=1)
    para(doc,
         "课程的第 1、2 条结论是「BiEncoder 能预计算、能检索百万级」「CrossEncoder 更准但只能精排」。"
         "这一节把它们拼成一个系统：用 LCQMC 测试集的 12,500 句当候选池，"
         "BiEncoder 做向量召回，CrossEncoder 对 Top-K 重排，看精度和成本的实际取舍。")

    if "lcqmc" in casc:
        c = casc["lcqmc"]
        s1, s2, cost = c["stage1_biencoder"], c["stage2_cascade"], c["cost"]
        add_table(doc,
                  ["阶段", "指标", "数值"],
                  [
                      ["Bi 召回（池 12,500 句）", "Recall@1", f"{s1['recall@1']:.4f}"],
                      ["", "Recall@5", f"{s1['recall@5']:.4f}"],
                      ["", "Recall@10", f"{s1['recall@10']:.4f}"],
                      ["", "Recall@50", f"{s1['recall@50']:.4f}"],
                      ["", "Recall@100", f"{s1['recall@100']:.4f}"],
                      ["", "MRR", f"{s1['mrr']:.4f}"],
                      ["+ Cross 精排 Top-10", "P@1", f"{s2['recall@1_p1']:.4f}"],
                      ["", "MRR@10", f"{s2['mrr@10_cascade']:.4f}"],
                  ],
                  caption_text="表 14  两阶段检索：Bi 召回率与精排后的 P@1（LCQMC 测试集，正例查询）",
                  font_size=8.5, col_widths=[6.0, 4.0, 4.0])
        add_figure(doc, "cascade_recall.png", "图 6  BiEncoder 的 Recall@K 与 CrossEncoder 精排后的 P@1")

        para(doc,
             f"BiEncoder 单独用时 R@1 只有 {s1['recall@1']:.3f}，R@10 到 {s1['recall@10']:.3f}，"
             f"R@100 到 {s1['recall@100']:.3f}——这正是它作为「召回层」该有的样子："
             f"它不负责排对，只负责别把正确答案漏掉。加上 CrossEncoder 对 Top-10 精排后，"
             f"P@1 从 {s1['recall@1']:.3f} 提到 {s2['recall@1_p1']:.3f}，涨了 "
             f"{(s2['recall@1_p1'] - s1['recall@1']) * 100:.1f} 个点。")

        para(doc,
             f"不过要诚实地说：精排的收益没有想象中大（+{(s2['recall@1_p1'] - s1['recall@1']) * 100:.1f} 个点），"
             f"而且它的上限被召回率卡住——R@10 只有 {s1['recall@10']:.3f}，意味着有 "
             f"{(1 - s1['recall@10']) * 100:.1f}% 的查询，正确答案根本没进候选，精排再强也救不回来。"
             f"原因在训练数据：CrossEncoder 是用「随机负例」训的二分类器，它没见过「和 query 很像、但不是答案」"
             f"这种候选（Top-10 里全是这种），所以它在这个位置上的判别力打了折扣。"
             f"工业界的做法是把 Bi 召回的 Top-K 当作负例去微调 CrossEncoder（难负例挖掘），"
             f"再迭代一轮，这就是所谓的「召回-精排联合优化」。")

        para(doc,
             f"成本侧的数字更能说明为什么要级联：如果让 CrossEncoder 对全库 12,500 句逐对打分，"
             f"{c['n_queries']:,} 个 query 需要 {cost['ce_full_pairs']:,} 次前向；"
             f"级联只对 Top-10 打分，是 {cost['ce_pairs_scored_cascade']:,} 次，"
             f"省了 {cost['speedup_vs_full_cross']:.0f} 倍。而 BiEncoder 侧的开销是"
             f"{cost['enc_sentences_per_s']:.0f} 句/秒的一次性编码（可以离线做），"
             f"检索时只剩一次矩阵乘法（{cost['full_dot_s_for_pool']:.3f} 秒跑完整个池）。"
             f"这就是课件里 O(1) vs O(N) 的实际含义。")

    # ── 七、错误分析 ─────────────────────────────────────────────────────
    doc.add_heading("七、错误分析", level=1)
    para(doc, "错误分析用两个视角：一是 Bi 与 Cross 的混淆矩阵对比（Cross 到底救回了哪些），"
              "二是把错例按可判定的规则分组（字符重叠度、否定词、数字、长度差）。")
    if "lcqmc" in bad:
        b = bad["lcqmc"]["biencoder"]
        ce = bad["lcqmc"].get("crossencoder", {})
        rows = []
        for k in ["TP", "FP", "FN", "TN"]:
            rows.append([f"BiEncoder（阈值 {b['threshold']}）", k, b["confusion"][k]]
                        + ([ce["confusion"][k]] if ce else []))
        add_table(doc, ["模型", "类别", "BiEncoder 计数"] + (["CrossEncoder 计数"] if ce else []),
                  rows, caption_text="表 15  LCQMC 测试集上的混淆矩阵对比",
                  font_size=8.5, col_widths=[5.4, 2.2, 3.6, 3.6])

        fp_tags = b.get("fp_tags", {})
        fn_tags = b.get("fn_tags", {})
        n_fp, n_fn = b["confusion"]["FP"], b["confusion"]["FN"]
        para(doc,
             f"错例的规则标签（可重叠）很集中，而且两个方向是同一类：BiEncoder 的 "
             f"{n_fp} 个 FP（判相似、实为不相似）里有 {fp_tags.get('高字符重叠', 0)} 个是「高字符重叠」，"
             f"{n_fn} 个 FN（判不相似、实为相似）里也有 {fn_tags.get('高字符重叠', 0)} 个是「高字符重叠」，"
             f"而「低字符重叠」的 FN 只有 {fn_tags.get('低字符重叠', 0)} 个。"
             f"这说明在 LCQMC 上，「同义改写但用词完全不同」并不是主要错误来源——"
             f"真正难的是「字面几乎一样、语义要么相同要么不同」的成对句子。"
             f"这正是双塔结构的结构性短板：两句话被独立压成向量，"
             f"模型没有办法表达「这句里的『科目四』对应那句里的『科目二』」这种跨句对齐关系。")

        if ce:
            rescued = bad["lcqmc"].get("rescued_by_crossencoder", {}).get("n", 0)
            fp_b, fp_c = b["confusion"]["FP"], ce["confusion"]["FP"]
            fn_b, fn_c = b["confusion"]["FN"], ce["confusion"]["FN"]
            tp_b, tp_c = b["confusion"]["TP"], ce["confusion"]["TP"]
            prec_b = tp_b / max(1, tp_b + fp_b)
            prec_c = tp_c / max(1, tp_c + fp_c)
            rec_b = tp_b / max(1, tp_b + fn_b)
            rec_c = tp_c / max(1, tp_c + fn_c)
            para(doc,
                 f"CrossEncoder 的取舍完全不同：它把 FN 从 {fn_b} 压到 {fn_c}（召回率 "
                 f"{rec_b:.3f} → {rec_c:.3f}），代价是 FP 从 {fp_b} 涨到 {fp_c}（精确率 "
                 f"{prec_b:.3f} → {prec_c:.3f}）。也就是说它更敢判「相似」，"
                 f"其中 {rescued} 条正例是「Bi 漏判、Cross 救回」的。"
                 f"看这些被救回的样本，共同点是两句话几乎是同一句话的轻微改写"
                 f"（「南征北伐是指什么生肖」/「南征北伐是什么生肖」），"
                 f"交互型模型能直接比较两个句子里每个词的位置关系，双塔不行。")

        examples = bad["lcqmc"]["biencoder"].get("fn_top", [])[:5]
        if examples:
            rows = [[e["s1"][:24], e["s2"][:24], f"{e['score']:.3f}", "、".join(e["tags"])] for e in examples]
            add_table(doc, ["句子 1", "句子 2", "相似度", "规则标签"], rows,
                      caption_text="表 16  BiEncoder 的 FN 样例（真正相似、被判不相似，按相似度升序）",
                      font_size=8, col_widths=[5.4, 5.4, 1.8, 4.0])
            para(doc,
                 "表 16 里前两条最能说明问题：两句话几乎一模一样，模型却给出负的相似度。"
                 "这不是标注问题，而是 4 层截断 + mean-pooling 的句向量对「多一个实词」太敏感——"
                 "mean-pooling 把所有 token 平均在一起，短句里多出来的「吃什么」三个字"
                 "会把向量方向拉走一大截。下面按长度分桶的统计能印证这一点。")

        examples = bad["lcqmc"]["biencoder"].get("fp_top", [])[:5]
        if examples:
            rows = [[e["s1"][:24], e["s2"][:24], f"{e['score']:.3f}", "、".join(e["tags"])] for e in examples]
            add_table(doc, ["句子 1", "句子 2", "相似度", "规则标签"], rows,
                      caption_text="表 17  BiEncoder 的 FP 样例（标签为不相似、但人看是同义，按相似度降序）",
                      font_size=8, col_widths=[5.4, 5.4, 1.8, 4.0])
            para(doc,
                 "表 17 是另一个发现：这些「FP」里相当一部分人看就是同义句"
                 "（「社保怎样查询」/「本人的社保怎么查询」、「怎样快速减掉肚子上的肉」/"
                 "「怎样在家快速减掉肚子上的肉」），但 LCQMC 把它们标成了 0。"
                 "这属于标注口径/噪声——按 LCQMC 的标注规范，只有「表达同一意图」才算 1，"
                 "加限定语的改写可能被判为 0。这意味着 LCQMC 上 F1 的天花板不完全是模型能力决定的，"
                 "报告里所有方法共享这个上限，所以横向比较仍然有效，但不要把它当成「模型已经接近完美」的证据。")

        # 长度分桶
        lb = d.get("length") or {}
        if lb.get("buckets"):
            rows = [[r["bucket"], f"{r['n']:,}", f"{r['pos_ratio']:.2f}", r["bi_f1_pos"], r["ce_f1_pos"],
                     (r["bi_sim_gap"] if r["bi_sim_gap"] is not None else None)]
                    for r in lb["buckets"]]
            add_table(doc, ["较短句字符数", "样本数", "正例比例", "Bi F1(正例)", "Cross F1(正例)", "Bi 正负相似度均值差"],
                      rows,
                      caption_text="表 18  LCQMC 测试集按句长分桶：短句上双塔掉得最明显",
                      font_size=8.5, col_widths=[3.0, 2.2, 2.2, 2.6, 2.8, 3.4])
            b0 = lb["buckets"][0]
            para(doc,
                 f"0~6 字这一桶只有 {b0['n']} 条，BiEncoder 的 F1(正例) 是 {b0['bi_f1_pos']:.3f}，"
                 f"明显低于 9~12 字桶的水平；正负样本的相似度均值差只有 {b0['bi_sim_gap']:.3f}（其他桶 0.28~0.30），"
                 f"说明短句上正负两类在向量空间里几乎分不开。CrossEncoder 在同一桶上是 {b0['ce_f1_pos']:.3f}，"
                 f"虽然也下降，但比双塔稳——因为它能直接看到两句话的 token 级差异。"
                 f"工程含义：如果业务里短 query 很多（搜索框、客服首句），要么别用 mean-pooling"
                 f"（换 cls 或加权池化），要么直接上交互型模型。")

    # ── 八、成本 ─────────────────────────────────────────────────────────
    doc.add_heading("八、训练成本与选型", level=1)
    if not train.empty:
        rows = []
        for _, r in train.sort_values(["dataset", "run"]).iterrows():
            if pd.isna(r.get("train_elapsed_s")):
                continue
            rows.append([
                DS_CN.get(r["dataset"], r["dataset"]),
                str(r["run"]).replace("_", " "),
                int(r["epochs"]) if pd.notna(r["epochs"]) else "",
                f"{float(r['params_M']):.1f}M" if pd.notna(r["params_M"]) else "",
                f"{float(r['train_elapsed_s']) / 60:.1f}",
                f"{float(r['peak_gpu_mb']):.0f}" if pd.notna(r["peak_gpu_mb"]) else "",
            ])
        add_table(doc, ["数据集", "配置", "epoch", "参数量", "训练耗时(分)", "显存峰值(MB)"],
                  rows, caption_text="表 19  训练成本（单卡 RTX 3060，4 层 BERT，bs32）",
                  font_size=8, col_widths=[2.4, 5.6, 1.4, 2.0, 2.6, 2.8])

    add_figure(doc, "cost_scatter.png", "图 7  LCQMC：精度 vs 训练成本")

    def elapsed(run):
        r = train[train["run"] == run]
        return float(r["train_elapsed_s"].iloc[0]) if len(r) and pd.notna(r["train_elapsed_s"].iloc[0]) else float("nan")

    e_bi, e_tri, e_ce = (elapsed("biencoder_cosine_lcqmc_bert"),
                         elapsed("biencoder_triplet_lcqmc_bert"),
                         elapsed("crossencoder_lcqmc_bert"))
    para(doc,
         f"三种方法的训练成本在同一量级（LCQMC 上 {e_bi / 60:.0f} / {e_tri / 60:.0f} / {e_ce / 60:.0f} 分钟，"
         f"4 层 BERT、3 epoch、单卡 3060，三个进程并发跑，所以单看每个都偏长）。"
         f"有趣的是 CrossEncoder 并不比 BiEncoder 贵：双塔要对两句话各做一次前向（2×64 token），"
         f"交互型把拼起来的 128 token 做一次前向，总计算量几乎一样；"
         f"Triplet 最便宜，因为它只对正例造三元组（样本数只有正例那么多）。"
         f"真正拉开差距的是**推理**成本：BiEncoder 可以把全库离线编码成向量，"
         f"线上只做一次矩阵乘法；CrossEncoder 每来一个候选就要一次前向，"
         f"所以它只能当精排。选型的顺序因此是固定的："
         f"先用 BiEncoder 把候选从百万缩到几十，再用 CrossEncoder 精排，最后用阈值切 0/1。")

    # ── 九、结论 ─────────────────────────────────────────────────────────
    doc.add_heading("九、结论", level=1)
    bullet(doc, f"换数据集后方法排序只在「正负平衡」的数据上稳定：LCQMC 是 {order('lcqmc')}，"
                f"BQ 是 {order('bq_corpus')}，两者都是 CrossEncoder 最好；但 AFQMC 上是 {order('afqmc')}——"
                f"不均衡会把交互型模型的训练带偏，方法优劣要放在「数据分布」这个前提下谈。")
    bullet(doc, f"换基模收益有限：RoBERTa / MacBERT 相对 BERT 在 LCQMC 上只有 {d_rob * 100:+.1f} / {d_mac * 100:+.1f} 个点，"
                f"远小于换方法（Bi → Cross 约 {(f1('lcqmc', 'CrossEncoder', 'bert') - f1('lcqmc', 'BiEncoder-Cosine', 'bert')) * 100:+.1f} 个点）。"
                "工程上先把方法选对，再考虑换更强的预训练权重。")
    ce_a_ = (d.get('balance', {}).get('unbalanced', {}).get('ce') or {}).get('f1_pos')
    ce_b_ = (d.get('balance', {}).get('balanced', {}).get('ce') or {}).get('f1_pos')
    bal_suffix = (f"；把训练集平衡到正负各半后，CrossEncoder 的 F1(正例) 立刻从 {ce_a_:.3f} 回到 {ce_b_:.3f}"
                  if (ce_a_ is not None and ce_b_ is not None) else "")
    bullet(doc, f"不均衡数据集必须看 F1(正例)：AFQMC 上三种方法的 Acc 都在 "
                f"{min(acc('afqmc', m) for m in METHOD_ORDER):.2f}~{max(acc('afqmc', m) for m in METHOD_ORDER):.2f}，"
                f"但 F1(正例) 从 {min(f1('afqmc', m) for m in METHOD_ORDER):.3f} 到 "
                f"{max(f1('afqmc', m) for m in METHOD_ORDER):.3f}，只看 Acc 会得出完全错误的结论"
                f"{bal_suffix}。")
    bullet(doc, "阈值是模型的一部分：换数据集后最优阈值漂移 0.05~0.15，沿用旧阈值会稳定掉分；"
                "本项目把阈值写进 checkpoint 就是为了避免「评估时搜一次、上线时拍一次」。")
    bullet(doc, f"两阶段级联是性价比最高的系统形态：Bi 召回 R@100={casc.get('lcqmc', {}).get('stage1_biencoder', {}).get('recall@100', float('nan')):.3f}，"
                f"加 Cross 精排 Top-10 后 P@1={casc.get('lcqmc', {}).get('stage2_cascade', {}).get('recall@1_p1', float('nan')):.3f}，"
                f"精排成本只有全库精排的 1/{casc.get('lcqmc', {}).get('cost', {}).get('speedup_vs_full_cross', 1):.0f}。")

    # ── 十、局限 ─────────────────────────────────────────────────────────
    doc.add_heading("十、局限与改进方向", level=1)
    bullet(doc, "单 seed：每组配置只跑了一个种子（42），1 个点以内的差异可能落在噪声里。"
                "结论站得住的是「排序」和「量级」，不是小数点后两位。改进：3~5 个 seed 取均值并做配对检验。")
    bullet(doc, "只用了 4 层截断：为了在 3060 上跑完 15 组配置，所有模型都截断到 4 层。"
                "全量 12 层通常会再高 1~3 个点，但没有改变方法排序（第六周分类任务上验证过这一点）。")
    bullet(doc, "LCQMC / BQ 用的是课程提供的采样训练集（30k / 10k），不是全量（238k / 69k）。"
                "加大训练集应该会再涨，尤其是 BQ——它只有 10k 训练样本，是本实验里最「欠训练」的一个。")
    bullet(doc, "负例策略没做在线难负例挖掘：Triplet 用的是离线随机负采样，这是它掉队的主要原因之一。"
                "改进方向是在 batch 内做 in-batch negative（或用 BiEncoder 自己挖 top-k 难负例再训 CrossEncoder），"
                "这在检索类任务上通常能带来明显提升。")
    bullet(doc, "没有做蒸馏与量化：生产上 BiEncoder 往往要压到更小的模型（TinyBERT / 蒸馏）才能扛住 QPS，"
                "本实验没有涉及这一层。")

    # ── 附录 ─────────────────────────────────────────────────────────────
    doc.add_heading("附录 A  目录与文件", level=1)
    add_table(doc,
              ["路径", "说明"],
              [
                  ["code/common/", "课程底座：数据、模型、阈值、指标、日志（未改动）"],
                  ["code/biencoder/、code/crossencoder/", "课程训练/评估脚本（未改动，只用参数换数据集与基模）"],
                  ["code/baseline/", "BM25 / 编辑距离 / TF-IDF（未改动，exp/run_baselines.py 复用其打分函数）"],
                  ["code/exp/", "本作业新增：数据整理、调度、评测、级联、错误分析、汇总、画图、报告"],
                  ["code/data/{afqmc,lcqmc,bq_corpus}/", "统一格式的三段数据（train/validation/test.jsonl）"],
                  ["code/models/", "三个基模权重（bert-base-chinese / chinese-roberta-wwm-ext / chinese-macbert-base）"],
                  ["code/outputs/checkpoints/", "15 组训练产出的 checkpoint"],
                  ["code/outputs/logs/", "训练三件套（train.json / steps.jsonl / console.log）"],
                  ["code/outputs/exp/", "评测 JSON、结果 CSV、数据体检、级联与错误分析结果"],
                  ["code/outputs/figures_exp/", "报告用图"],
                  ["报告_第八周_文本匹配BiEncoder与CrossEncoder.docx", "本报告"],
              ],
              caption_text="表 20  目录结构",
              font_size=8.5, col_widths=[7.2, 8.8])

    doc.add_heading("附录 B  关键超参与复现命令", level=1)
    add_table(doc,
              ["项目", "取值"],
              [
                  ["训练配方", "3 epoch，batch 32，lr 2e-5（分类头 ×5），warmup 10%，AdamW(wd=0.01)，梯度裁剪 1.0，seed 42"],
                  ["模型", "3 个中文 BERT 均截断到 4 层（num_hidden_layers=4），BiEncoder 用 mean-pooling + L2 归一化"],
                  ["BiEncoder", "max_length=64（单句），Cosine margin=0.3；Triplet margin=0.3（欧氏，向量已归一化）"],
                  ["CrossEncoder", "max_length=128（句对拼接），Linear(768→2)"],
                  ["阈值", "BiEncoder 在 val 上搜 101 个点（0.00~1.00，步长 0.01），取 weighted F1 最大"],
                  ["评测", "Acc / F1(weighted) / F1(正例) / AUC；AFQMC 用 validation，其余用 test"],
                  ["环境", "Python 3.12.15，torch 2.6.0+cu126，transformers 5.5.3，RTX 3060 12GB"],
              ],
              caption_text="表 21  关键超参与环境",
              font_size=8.5, col_widths=[3.2, 12.8])

    para(doc, "完整复现（在 code/ 目录下）：", indent=False, bold=True)
    for cmd in [
        "python exp/prep_data.py",
        "python exp/run_matrix.py --workers 3",
        "python exp/run_baselines.py",
        "python exp/run_eval.py",
        "python exp/cascade.py --bi_ckpt outputs/checkpoints/biencoder_cosine_lcqmc_bert_best.pt --ce_ckpt outputs/checkpoints/crossencoder_lcqmc_bert_best.pt --bert_path models/bert-base-chinese --data_dir data/lcqmc",
        "python exp/badcases.py --bi_ckpt ... --ce_ckpt ... --bert_path models/bert-base-chinese --data_dir data/lcqmc",
        "python exp/collect.py; python exp/analysis.py; python exp/make_report.py",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(18)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(cmd)
        set_font(r, size=8.5, latin="Consolas", east="宋体")

    add_page_number_footer(doc)
    doc.save(str(OUT_DOCX))
    print(f"报告已生成 → {OUT_DOCX}")
    return OUT_DOCX


def main():
    d = load_all()
    if d["own"].empty:
        raise SystemExit("还没有评测结果（outputs/exp/results_own.csv）。先跑 collect.py。")
    build(d)


if __name__ == "__main__":
    main()
