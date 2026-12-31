"""OpenAI 兼容的 LLM 客户端。Key 只从环境变量读；本模块不打印、不落盘。"""
from __future__ import annotations

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    pass


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def api_key_present() -> bool:
    return bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"))


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise LLMConfigError("未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）。")
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    headers = {}
    if raw_headers:
        try:
            headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e
    return OpenAI(api_key=key,
                  base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                  default_headers=headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, timeout: float | None = None,
         max_tokens: int | None = None):
    """返回 (message, usage)。usage 尽量保留接口给的缓存命中统计。"""
    client = get_client()
    kw = {"model": get_model(), "messages": messages, "temperature": temperature}
    if tools:
        kw["tools"] = tools
        kw["tool_choice"] = "auto"
    if timeout:
        kw["timeout"] = timeout
    if max_tokens:
        kw["max_tokens"] = max_tokens
    if _flag("LLM_DISABLE_THINKING"):
        kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    resp = client.chat.completions.create(**kw)
    if not getattr(resp, "choices", None):
        raise RuntimeError("模型返回 choices 为空")
    raw = {}
    try:
        raw = resp.usage.model_dump() if resp.usage is not None else {}
    except Exception:
        raw = {}
    # 不同兼容网关字段名可能不同；把常见缓存命中字段归一出来。
    usage = {
        "prompt": int(raw.get("prompt_tokens") or getattr(resp.usage, "prompt_tokens", 0) or 0),
        "completion": int(raw.get("completion_tokens") or getattr(resp.usage, "completion_tokens", 0) or 0),
        "cache_hit": int(raw.get("prompt_cache_hit_tokens") or raw.get("cached_tokens") or 0),
        "calls": 1,
    }
    return resp.choices[0].message, usage


def simple_chat_text(messages: list[dict], timeout: float = 90.0) -> str:
    msg, _usage = chat(messages, tools=None, temperature=0.0, timeout=timeout)
    return (msg.content or "").strip()
