"""DeepSeek 客户端（OpenAI 兼容协议）。"""
from __future__ import annotations

import config


class DeepSeek:
    def __init__(self, model: str | None = None, temperature: float | None = None) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=config.api_key(), base_url=config.base_url())
        self.model = model or config.model()
        self.temperature = config.TEMPERATURE if temperature is None else temperature

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        kwargs: dict = {"model": self.model, "messages": messages,
                        "temperature": self.temperature}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.model_dump()

    def complete(self, system: str, user: str) -> str:
        msg = self.chat([{"role": "system", "content": system},
                         {"role": "user", "content": user}])
        return (msg.get("content") or "").strip()

    def describe(self) -> str:
        return f"{self.model} @ {self.client.base_url}"
