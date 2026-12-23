"""集中配置：环境变量 / .env，不在代码里写死任何密钥。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


def load_dotenv(path: Path = ENV_FILE) -> None:
    """极简 .env 读取（不引入额外依赖），不覆盖已经存在的环境变量。"""
    if not path.exists():
        return
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        # 环境变量优先于 .env：部署时可以用真实环境覆盖
        os.environ.setdefault(key, value)


load_dotenv()


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    """一次进程运行所需的配置快照。"""

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-flash"
    llm_extra_headers: dict = field(default_factory=dict)
    llm_disable_thinking: bool = False
    llm_timeout: float = 90.0

    search_provider: str = "auto"
    tavily_api_key: str = ""
    request_timeout: float = 15.0
    max_agent_steps: int = 8
    allow_private_urls: bool = False

    @property
    def llm_ready(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def search_label(self) -> str:
        labels = {
            "auto": "自动：360 → Bing → Bing 网页（失败自动降级）",
            "so360": "360 搜索",
            "bing": "Bing RSS",
            "bing_html": "Bing 网页",
            "tavily": "Tavily API",
        }
        return labels.get(self.search_provider, self.search_provider)

    @classmethod
    def from_env(cls) -> "Settings":
        extra_headers_raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
        extra_headers: dict = {}
        if extra_headers_raw:
            try:
                parsed = json.loads(extra_headers_raw)
                if isinstance(parsed, dict):
                    extra_headers = parsed
            except json.JSONDecodeError:
                # 配置错了要让用户看见，但不能回显可能含密钥的原文。
                raise ValueError("LLM_EXTRA_HEADERS 不是合法的 JSON 对象") from None

        api_key = (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        provider = (os.getenv("SEARCH_PROVIDER") or "auto").strip().lower()
        return cls(
            llm_api_key=api_key,
            llm_base_url=(os.getenv("LLM_BASE_URL") or "https://api.deepseek.com").strip(),
            llm_model=(os.getenv("LLM_MODEL") or "deepseek-flash").strip(),
            llm_extra_headers=extra_headers,
            llm_disable_thinking=_env_flag("LLM_DISABLE_THINKING"),
            llm_timeout=_env_float("LLM_TIMEOUT", 90.0),
            search_provider=provider,
            tavily_api_key=(os.getenv("TAVILY_API_KEY") or "").strip(),
            request_timeout=_env_float("REQUEST_TIMEOUT", 15.0),
            max_agent_steps=max(1, min(_env_int("MAX_AGENT_STEPS", 8), 15)),
            allow_private_urls=_env_flag("ALLOW_PRIVATE_URLS"),
        )


def get_settings() -> Settings:
    """每次都从环境读取，方便测试时用 monkeypatch 切换配置。"""
    return Settings.from_env()


LLM_CONFIG_HELP = (
    "未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）。\n"
    "在 week10/.env 中设置：\n"
    "  LLM_API_KEY=sk-xxxx\n"
    "  LLM_BASE_URL=https://api.deepseek.com\n"
    "  LLM_MODEL=deepseek-flash   # DeepSeek-V4.1-Flash；也可换成你的网关模型 id\n"
    "也可以使用任意 OpenAI 兼容服务（Ollama / vLLM / 其他网关），只改 BASE_URL 与 MODEL。"
)
