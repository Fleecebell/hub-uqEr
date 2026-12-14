"""使用标准库连接 OpenAI 兼容的 Chat Completions 接口。"""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class ModelError(RuntimeError):
    """可直接给 CLI 用户看的模型调用错误。"""


class OpenAICompatibleClient:
    def __init__(self):
        self.api_key = (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not self.api_key:
            raise ModelError("请先设置 LLM_API_KEY。也可以先执行 python -m award_agent demo。")
        base = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip().rstrip("/")
        parsed = urlsplit(base)
        local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if (
            not parsed.hostname or not (parsed.scheme == "https" or (local and parsed.scheme == "http"))
            or parsed.username or parsed.password or parsed.query or parsed.fragment
        ):
            raise ModelError("LLM_BASE_URL 需要是 HTTPS API 基础地址。本机接口也可使用 HTTP。")
        self.url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        self.deepseek = parsed.hostname == "api.deepseek.com"
        self.model = os.getenv("LLM_MODEL", "deepseek-flash" if self.deepseek else "").strip()
        if not self.model:
            raise ModelError("使用自定义 LLM_BASE_URL 时，请设置支持工具调用的 LLM_MODEL。")

    def chat(self, messages: list[dict], tools: list[dict] | None) -> dict:
        payload = {"model": self.model, "messages": messages, "temperature": 0, "stream": False}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        if self.deepseek:
            # Matches the official DeepSeek API. Other providers get the common fields only.
            payload["thinking"] = {"type": "disabled"}

        req = Request(
            self.url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        req.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urlopen(req, timeout=40) as response:
                reply = json.load(response)["choices"][0]["message"]
            if reply.get("content") is not None and not isinstance(reply["content"], str):
                raise TypeError("unexpected content")
            seen = set()
            for call in reply.get("tool_calls") or []:
                if (
                    call.get("type") != "function" or not isinstance(call["id"], str)
                    or not call["id"] or call["id"] in seen
                    or not isinstance(call["function"]["name"], str)
                ):
                    raise TypeError("unexpected tool call")
                seen.add(call["id"])
            return reply
        except HTTPError as exc:
            raise ModelError(f"模型服务返回 HTTP {exc.code}。请核对密钥、模型名及工具调用支持。") from None
        except (URLError, TimeoutError, OSError):
            raise ModelError("未能连接模型服务。请检查网络、地址并稍后重试。") from None
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise ModelError("模型服务响应格式异常。请使用支持 Chat Completions 工具调用的接口。") from None
