"""工具共享的上下文：当前会话、当前问题、本轮新增来源。"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..session import Session
from ..sources import Source


@dataclass
class ToolContext:
    session: Session
    question: str = ""
    # 本轮新增/重新打开的来源编号。最终只把「本轮用到 + 答案引用」的来源展示出来。
    turn_sources: set[str] = field(default_factory=set)

    def register_web(
        self,
        url: str,
        *,
        title: str = "",
        snippet: str = "",
        provider: str = "",
        published: str = "",
        opened: bool = False,
    ) -> Source:
        src = self.session.sources.add_web(
            url,
            title=title,
            snippet=snippet,
            provider=provider,
            published=published,
            opened=opened,
        )
        self.turn_sources.add(src.id)
        return src
