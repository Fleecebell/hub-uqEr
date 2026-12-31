"""新 harness 的本地配置。模型权重只读复用旧周产物，不复制也不修改。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEEK11 = ROOT.parent
AI_ROOT = WEEK11.parent
OUTPUT_DIR = Path(os.getenv("HARNESS_OUTPUT_DIR", str(ROOT / "outputs")))
MEMORY_DB = Path(os.getenv("HARNESS_MEMORY_DB", str(OUTPUT_DIR / "memory.db")))
TOKENIZER_PATH = Path(os.getenv("HARNESS_TOKENIZER_PATH",
                                str(AI_ROOT / "week7" / "pretrain_models" / "Qwen3-0.6B")))
UPLOAD_DIR = OUTPUT_DIR / "uploads"
MAX_IMAGE_BYTES = int(os.getenv("HARNESS_MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
MAX_DOC_BYTES = int(os.getenv("HARNESS_MAX_DOC_BYTES", str(20 * 1024 * 1024)))
MAX_ATTACHMENT_TEXT_CHARS = 18000
MAX_ATTACHMENTS_PER_TURN = 4
ALLOWED_IMAGE_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp"}
ALLOWED_DOC_EXTS = (".txt", ".md", ".csv", ".docx", ".pdf", ".xlsx")
TESTCASE_OUTPUT_ROOT = Path(os.getenv("HARNESS_TESTCASE_OUTPUT_ROOT",
                                      str(OUTPUT_DIR / "testcases")))

# 旧模型与权重：只读。
W6_DIR = Path(os.getenv("HARNESS_W6_DIR", str(AI_ROOT / "week6")))
W6_BERT_DIR = W6_DIR / "chinese-roberta-wwm-ext"
W6_CKPT = W6_DIR / "outputs" / "bert_ckpt.pt"
W7_DIR = Path(os.getenv("HARNESS_W7_DIR", str(AI_ROOT / "week7")))
W7_BERT_DIR = W7_DIR / "pretrain_models" / "bert-base-chinese"
W7_CKPT_CRF = W7_DIR / "outputs" / "checkpoints" / "bert_crf_256_hard.pt"
W7_CKPT_LINEAR = W7_DIR / "outputs" / "checkpoints" / "bert_linear_256.pt"
W8_DIR = Path(os.getenv("HARNESS_W8_DIR", str(AI_ROOT / "week8")))
W8_BERT_DIR = W8_DIR / "models" / "bert-base-chinese"
W8_BI_CKPT = W8_DIR / "outputs" / "checkpoints" / "biencoder_cosine_tr_best.pt"
W8_CROSS_CKPT = W8_DIR / "outputs" / "checkpoints" / "crossencoder_tr_best.pt"
W8_DATA = W8_DIR / "week8" / "data" / "afqmc"

DEFAULT_BUDGET = 64000
DEFAULT_RESERVE = 4000
DEFAULT_THRESHOLD = 0.8
DEFAULT_KEEP_RECENT = 3
DEFAULT_MAX_STEPS = 8
MEMORY_BUDGET = 650
MEMORY_KINDS = ("preference", "decision", "fact", "task")
MIN_CONFIDENCE = 0.6
APP_TITLE = "公告雷达"


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR
