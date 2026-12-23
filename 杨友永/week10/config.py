"""配置：DeepSeek API、联网抓取与检索参数。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"

# ---- LLM ----
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
TEMPERATURE = 0.0

# ---- Agent ----
MAX_STEPS = 8            # 工具调用循环上限
MAX_PAGES = 5            # 单次问答最多抓几个页面

# ---- 抓取 ----
HTTP_TIMEOUT = 15.0
USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")
MIN_PAGE_CHARS = 400     # 正文太短的页面（多为导航页/首页）直接丢弃

# ---- 切片 / 检索 ----
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 5
BM25_K1 = 1.5
BM25_B = 0.75


def _load_env_file() -> None:
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def api_key() -> str:
    _load_env_file()
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError(
            f"未找到 DeepSeek API Key。写入 {ENV_FILE}：DEEPSEEK_API_KEY=sk-xxx"
        )
    return key


def base_url() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)


def model() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
