"""全局配置：DeepSeek API + 运行参数。

Key 读取顺序：
  1. 环境变量 DEEPSEEK_API_KEY
  2. 同目录 .env 文件里的 DEEPSEEK_API_KEY=sk-xxx
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

MAX_STEPS = 6          # Agent 循环最大步数
TEMPERATURE = 0.0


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
            "未找到 DeepSeek API Key。请任选一种方式提供：\n"
            f"  1) 在 {ENV_FILE} 写入  DEEPSEEK_API_KEY=sk-xxx\n"
            "  2) export DEEPSEEK_API_KEY=sk-xxx"
        )
    return key


def base_url() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)


def model() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
