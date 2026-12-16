"""DeepSeek 客户端（OpenAI 兼容协议）。"""
from __future__ import annotations

import config


class DeepSeekClient:
    """薄封装：只暴露本项目用到的 chat.completions 接口。"""

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, temperature: float | None = None) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key or config.api_key(),
            base_url=base_url or config.base_url(),
        )
        self.model = model or config.model()
        self.temperature = config.TEMPERATURE if temperature is None else temperature

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """返回 message 字典；带 tool_calls 时由上层执行工具后再次调用。"""
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.model_dump()

    def describe(self) -> str:
        return f"{self.model} @ {self.client.base_url}"
