"""运行配置：直接读本地环境变量，只读不写，不生成任何配置文件。

取值顺序：
  1. 当前进程的环境变量（os.environ）
  2. shell 配置文件里的 `export DEEPSEEK_API_KEY=...` 行

为什么要第 2 步：macOS 图形界面启动的终端、IDE、非登录 shell 都不会加载
~/.zshrc，导致 `export` 过的变量在脚本里读不到。这里直接把那一行解析出来用，
省掉"先 source 一下"的手工步骤。整个过程只读文件，不改、不复写、不落盘。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = WEEK_DIR / "outputs"

SHELL_PROFILES = ("~/.zshrc", "~/.zprofile", "~/.bash_profile", "~/.profile")

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_MAX_STEPS = 6
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 90.0
DEFAULT_MAX_RETRIES = 3


def _parse_profile_value(name: str) -> tuple[str, str] | None:
    """在 shell 配置里找 `export NAME=value`，返回 (值, 文件路径)。"""

    for pattern in SHELL_PROFILES:
        path = Path(pattern).expanduser()
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if not line.startswith(f"{name}="):
                continue
            value = line.split("=", 1)[1].split(" #", 1)[0].strip().strip('"').strip("'")
            if value:
                return value, str(path)
    return None


def resolve_env(name: str, default: str = "") -> tuple[str, str]:
    """返回 (值, 来源描述)。找不到就返回默认值和 "默认值"。"""

    value = os.environ.get(name, "").strip()
    if value:
        return value, "环境变量"
    found = _parse_profile_value(name)
    if found:
        return found[0], found[1]
    return default, "默认值"


def mask_key(key: str) -> str:
    """把密钥打成 sk-****abcd，用于终端展示与日志。"""

    if len(key) <= 8:
        return "****"
    return f"{key[:5]}****{key[-4:]}"


@dataclass(frozen=True)
class Settings:
    """agent 运行所需的一揽子配置。"""

    api_key: str
    key_source: str = "环境变量"
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    max_steps: int = DEFAULT_MAX_STEPS
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES

    @classmethod
    def load(cls, model: str | None = None, max_steps: int | None = None) -> "Settings":
        api_key, key_source = resolve_env("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "没有找到 DEEPSEEK_API_KEY。\n"
                "在 ~/.zshrc 里加一行 export DEEPSEEK_API_KEY=sk-xxxx 即可，本程序会自动读取。"
            )
        base_url, _ = resolve_env("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
        model_name, _ = resolve_env("DEEPSEEK_MODEL", DEFAULT_MODEL)
        return cls(
            api_key=api_key,
            key_source=key_source,
            base_url=base_url.rstrip("/"),
            model=model or model_name,
            max_steps=max_steps or int(resolve_env("AGENT_MAX_STEPS", str(DEFAULT_MAX_STEPS))[0]),
        )
