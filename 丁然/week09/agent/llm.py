"""DeepSeek Chat Completions 客户端。

刻意不用 openai SDK：直接对着 HTTP 协议发 JSON，这样 function calling 的
`tools` / `tool_calls` / `role="tool"` 三件套在代码里是看得见摸得着的，
而不是被 SDK 封在方法签名后面。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import Settings

# DeepSeek 的错误码 → 人话（也决定要不要重试）
_STATUS_HINTS = {
    400: ("请求格式错误，检查 messages / tools 是否符合规范", False),
    401: ("API Key 无效或已失效，检查 DEEPSEEK_API_KEY", False),
    402: ("账户余额不足，去 platform.deepseek.com 充值", False),
    422: ("请求参数不合法", False),
    429: ("触发限流，稍后重试", True),
    500: ("服务端内部错误，可重试", True),
    503: ("服务繁忙，可重试", True),
}


class LLMError(RuntimeError):
    """模型调用失败；retryable 表示该错误是否值得退避重试。"""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@dataclass
class ChatResult:
    """一次 chat 调用的结构化结果。"""

    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    elapsed: float = 0.0
    attempts: int = 1


class DeepSeekClient:
    """极薄的同步客户端，只做两件事：发请求、把响应摊平成 ChatResult。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.url = f"{settings.base_url}/chat/completions"
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature if temperature is None else temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        started = time.perf_counter()
        last_error: LLMError | None = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                data = self._post(payload)
                result = self._parse(data)
                result.elapsed = time.perf_counter() - started
                result.attempts = attempt
                self.total_prompt_tokens += int(result.usage.get("prompt_tokens", 0))
                self.total_completion_tokens += int(result.usage.get("completion_tokens", 0))
                return result
            except LLMError as exc:
                last_error = exc
                if not exc.retryable or attempt == self.settings.max_retries:
                    raise
                time.sleep(2 ** (attempt - 1))  # 1s、2s、4s 退避
        raise last_error or LLMError("未知调用失败")  # pragma: no cover

    # ------------------------------------------------------------------ HTTP

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(self.url, data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        request.add_header("Authorization", f"Bearer {self.settings.api_key}")

        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"网络不可达：{exc.reason}（检查代理或网络）", retryable=True) from exc
        except TimeoutError as exc:
            raise LLMError("请求超时", retryable=True) from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"响应不是合法 JSON：{exc}") from exc

    @staticmethod
    def _http_error(exc: urllib.error.HTTPError) -> LLMError:
        status = exc.code
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:  # 读不到 body 也不影响主流程
            pass

        detail = raw
        try:
            error_obj = json.loads(raw).get("error") or {}
            detail = error_obj.get("message") or raw
        except (json.JSONDecodeError, AttributeError):
            pass

        hint, retryable = _STATUS_HINTS.get(
            status, ("未知服务端错误" if status < 500 else "服务端错误", status >= 500)
        )
        return LLMError(f"HTTP {status}：{hint}｜{detail[:300]}", retryable=retryable, status=status)

    # ----------------------------------------------------------------- 解析

    @staticmethod
    def _parse(data: dict[str, Any]) -> ChatResult:
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"响应缺少 choices：{json.dumps(data, ensure_ascii=False)[:300]}")
        choice = choices[0]
        message = choice.get("message") or {}
        return ChatResult(
            content=(message.get("content") or "").strip(),
            tool_calls=message.get("tool_calls") or [],
            usage=data.get("usage") or {},
            finish_reason=choice.get("finish_reason") or "",
        )
