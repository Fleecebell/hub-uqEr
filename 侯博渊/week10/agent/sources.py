"""来源注册表：给每条网页证据一个稳定编号，供模型引用、界面展示。

编号在「一次会话」内稳定：同一个 URL 重复出现在不同搜索里，仍复用同一个 [S#]。
这样多轮对话中模型引用上一轮的来源不会指向新页面。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable
from urllib.parse import urlparse, urlunparse


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


def domain_of(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def canonical_url(url: str) -> str:
    """用于去重的轻量规范化：去 fragment、host 小写、去掉根路径尾斜杠。"""
    try:
        p = urlparse((url or "").strip())
    except ValueError:
        return (url or "").strip()
    scheme = p.scheme.lower()
    if scheme not in {"http", "https"} or not p.netloc:
        return (url or "").strip()
    path = p.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((scheme, p.netloc.lower(), path, "", p.query, ""))


def _trim(text: object, limit: int) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 1)].rstrip() + "…"


@dataclass
class Source:
    id: str
    url: str
    title: str = ""
    domain: str = ""
    snippet: str = ""
    provider: str = ""
    published: str = ""
    opened: bool = False
    content_chars: int = 0
    content_excerpt: str = ""
    accessed_at: str = field(default_factory=_now)
    kind: str = "web"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "snippet": self.snippet,
            "provider": self.provider,
            "published": self.published,
            "opened": self.opened,
            "content_chars": self.content_chars,
            "accessed_at": self.accessed_at,
        }


class SourceRegistry:
    """会话级来源表。插入顺序即编号顺序。"""

    def __init__(self) -> None:
        self._sources: dict[str, Source] = {}
        self._by_url: dict[str, str] = {}
        self._next = 1

    def __len__(self) -> int:
        return len(self._sources)

    @property
    def ids(self) -> list[str]:
        return list(self._sources)

    def get(self, source_id: str) -> Source | None:
        sid = (source_id or "").strip().strip("[]").upper()
        return self._sources.get(sid)

    def _new_id(self) -> str:
        while True:
            sid = f"S{self._next}"
            self._next += 1
            if sid not in self._sources:
                return sid

    def add_web(
        self,
        url: str,
        title: str = "",
        snippet: str = "",
        provider: str = "",
        published: str = "",
        *,
        opened: bool = False,
    ) -> Source:
        """登记一个网页来源；已存在则合并信息，不分配新编号。"""
        key = canonical_url(url)
        if key in self._by_url:
            src = self._sources[self._by_url[key]]
            if title and (not src.title or len(title) > len(src.title)):
                src.title = _trim(title, 240)
            if snippet and (not src.snippet or len(snippet) > len(src.snippet)):
                src.snippet = _trim(snippet, 420)
            if provider and not src.provider:
                src.provider = provider
            if published and not src.published:
                src.published = published
            if opened:
                src.opened = True
            src.accessed_at = _now()
            return src

        src = Source(
            id=self._new_id(),
            url=url,
            title=_trim(title, 240),
            domain=domain_of(url),
            snippet=_trim(snippet, 420),
            provider=provider,
            published=published,
            opened=opened,
        )
        self._sources[src.id] = src
        self._by_url[key] = src.id
        return src

    def resolve(self, value: str) -> Source | None:
        """把 [S3] / S3 / 已登记 URL 解析成 Source。"""
        raw = (value or "").strip().strip("[]")
        if not raw:
            return None
        if re.fullmatch(r"[sS]\d+", raw):
            return self._sources.get(raw.upper())
        key = canonical_url(raw)
        sid = self._by_url.get(key)
        return self._sources.get(sid) if sid else None

    def mark_opened(self, source_id: str, content: str) -> Source | None:
        src = self.get(source_id)
        if src is None:
            return None
        src.opened = True
        src.accessed_at = _now()
        src.content_chars = len(content or "")
        src.content_excerpt = _trim(content, 500)
        return src

    def cited_ids(self, text: str) -> list[str]:
        """按出现顺序返回答案中引用且确实存在的来源编号。"""
        out: list[str] = []
        for sid in re.findall(r"\[([sS]\d+)\]", text or ""):
            sid = sid.upper()
            if sid in self._sources and sid not in out:
                out.append(sid)
        return out

    def snapshot(self, ids: Iterable[str] | None = None) -> list[dict]:
        if ids is None:
            chosen = list(self._sources.values())
        else:
            chosen = []
            for sid in ids:
                src = self.get(str(sid))
                if src is not None and src not in chosen:
                    chosen.append(src)
        return [s.to_dict() for s in chosen]
