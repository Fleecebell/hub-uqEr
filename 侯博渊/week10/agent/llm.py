"""OpenAI 兼容的聊天客户端。"""

from __future__ import annotations

import time

from .config import LLM_CONFIG_HELP, Settings, get_settings


class LLMConfigError(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


class LLMClient:
    """只依赖 OpenAI 兼容接口，换 DeepSeek / 本地 vLLM / Ollama 只改环境变量。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        if not self.settings.llm_ready:
            raise LLMConfigError(LLM_CONFIG_HELP)
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMError("缺少 openai 包，请先执行 pip install -r requirements.txt") from e
        self._openai = OpenAI
        self.client = OpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            default_headers=self.settings.llm_extra_headers or None,
            timeout=self.settings.llm_timeout,
            max_retries=0,
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.1):
        """返回 (message, usage)。临时性错误自动重试，其余错误转成可读的 LLMError。"""
        from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                            BadRequestError, RateLimitError)

        kwargs: dict = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.settings.llm_disable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except RateLimitError as e:
                last_exc = e
                if attempt < 2:
                    time.sleep(1.0 * (2 ** attempt))
                    continue
            except (APITimeoutError, APIConnectionError) as e:
                last_exc = e
                if attempt < 2:
                    time.sleep(0.8 * (2 ** attempt))
                    continue
            except BadRequestError as e:
                raise LLMError(
                    f"模型请求被拒绝（HTTP 400）：{_short_error(e)}。"
                    f"模型名：{self.settings.llm_model}；接口：{self.settings.llm_base_url}"
                ) from e
            except APIStatusError as e:
                status = getattr(e, "status_code", 0)
                if status in {429} or status >= 500:
                    last_exc = e
                    if attempt < 2:
                        time.sleep(1.0 * (2 ** attempt))
                        continue
                raise LLMError(
                    f"模型接口返回错误（HTTP {status}）：{_short_error(e)}。"
                    f"请检查 LLM_BASE_URL / LLM_MODEL / 额度或网关配置。"
                ) from e
            except Exception as e:
                raise LLMError(f"调用模型失败：{type(e).__name__}: {_short_error(e)}") from e
        else:
            raise LLMError(
                f"模型接口连续重试仍失败：{type(last_exc).__name__ if last_exc else '未知错误'}: "
                f"{_short_error(last_exc) if last_exc else ''}"
            )

        if not getattr(resp, "choices", None):
            reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
            raise LLMError(f"模型返回异常：{reason}")

        usage = {
            "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
            "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
        }
        return resp.choices[0].message, usage


def _short_error(exc: Exception | None) -> str:
    if exc is None:
        return ""
    text = str(exc)
    text = " ".join(text.split())
    return text[:400]
