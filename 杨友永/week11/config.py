"""week11 配置：DeepSeek API（key 读 week11/.env）。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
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
            f"未找到 DeepSeek API Key。写入 {ENV_FILE}：DEEPSEEK_API_KEY=sk-xxx")
    return key


def base_url() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)


def model() -> str:
    _load_env_file()
    return os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
