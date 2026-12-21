"""会话状态：多轮对话历史 + 来源编号表。

Web 服务和 CLI 都复用同一份 Session。Agent 循环只往 history 里写
(user, assistant) 两轮文本，不把中间工具调用全部塞回去，避免上下文膨胀。
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from .sources import SourceRegistry

MAX_HISTORY_MESSAGES = 12       # 最多保留最近 6 轮问答
MAX_HISTORY_CHARS = 6000        # 单条旧消息过长会截断


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    history: list[dict] = field(default_factory=list)
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    running: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add_turn(self, question: str, answer: str) -> None:
        """记录一轮问答，并裁剪到最近若干轮。"""
        self.history.append({"role": "user", "content": (question or "").strip()})
        self.history.append({"role": "assistant", "content": (answer or "").strip()})
        self._trim()
        self.updated_at = _now()

    def _trim(self) -> None:
        if len(self.history) > MAX_HISTORY_MESSAGES:
            # 成对保留，避免历史以 assistant 开头
            drop = len(self.history) - MAX_HISTORY_MESSAGES
            self.history = self.history[drop:]
            while self.history and self.history[0].get("role") != "user":
                self.history.pop(0)
        for msg in self.history:
            content = str(msg.get("content") or "")
            if len(content) > MAX_HISTORY_CHARS:
                msg["content"] = content[:MAX_HISTORY_CHARS] + "…"

    def reset(self) -> None:
        self.history.clear()
        self.sources = SourceRegistry()
        self.updated_at = _now()

    def for_llm(self) -> list[dict]:
        """返回可放进 messages 的历史副本。"""
        return [{"role": m["role"], "content": m["content"]} for m in self.history]
