# -*- coding: utf-8 -*-
"""
实验路径配置 —— 数据集与产物目录集中在这里

本项目的所有脚本（训练 / 评估 / 基线 / 对比 / 服务）都从这里取路径，
不再各自写死 `data/afqmc` 与 `outputs/`。

换数据集只改 DATASET 一个常量：
  - 数据从 <项目根>/data/<DATASET>/ 读取（train / validation / test 三个 jsonl）
  - 产物写到 <项目根>/outputs/<DATASET>/（checkpoints / logs / figures）

当前数据集：bq_corpus（银行问句匹配）。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET = "bq_corpus"

DATA_DIR   = ROOT / "data" / DATASET
OUTPUT_DIR = ROOT / "outputs" / DATASET
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
LOG_DIR    = OUTPUT_DIR / "logs"
FIG_DIR    = OUTPUT_DIR / "figures"

SPLITS = ("train", "validation", "test")


def ensure_output_dirs() -> None:
    """训练/评估脚本开跑前创建产物目录。"""
    for d in (CKPT_DIR, LOG_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
