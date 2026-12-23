"""网页抓取：URL → 正文文本。

处理三个现实问题：
  1. 搜索结果是跳转包装页（so.com/link?、baidu.com/link?）→ 先解析真实地址
  2. 正文混杂导航/广告 → trafilatura 抽取，失败用 bs4 兜底
  3. JS 渲染页抽不出字 → 判定失败，让 Agent 换一个来源
"""
from __future__ import annotations

import re
from typing import Any

import config

# 搜索引擎的跳转包装页
REDIRECT_HINTS = ("so.com/link", "baidu.com/link", "sogou.com/link", "link?url=")

_REDIRECT_PATTERNS = (
    r'window\.location\.replace\(["\']([^"\']+)',
    r'http-equiv="refresh"[^>]*url=([^"\'>]+)',
    r"URL=['\"]?([^'\"\s>]+)",
)


def _resolve_redirect(url: str) -> str:
    """解析搜索结果的跳转链接，返回真实 URL；解析不了就原样返回。"""
    if not any(h in url for h in REDIRECT_HINTS):
        return url

    import httpx

    try:
        resp = httpx.get(url, timeout=config.HTTP_TIMEOUT, follow_redirects=True,
                         headers={"User-Agent": config.USER_AGENT})
        if len(resp.text) > 2000 and "location.replace" not in resp.text:
            return str(resp.url)          # 已经落地到目标页
        for pat in _REDIRECT_PATTERNS:
            m = re.search(pat, resp.text)
            if m and m.group(1).startswith("http"):
                return m.group(1)
    except Exception:
        pass
    return url


def _via_trafilatura(html: str, url: str) -> str:
    import trafilatura

    text = trafilatura.extract(html, url=url, include_comments=False,
                               include_tables=True, favor_recall=True)
    return text or ""


def _via_bs4(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                     "form", "noscript"]):
        tag.decompose()
    node = soup.find("article") or soup.find("main") or soup.body or soup
    return node.get_text("\n", strip=True)


def _page_title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def fetch_url(url: str, max_chars: int = 20000) -> dict[str, Any]:
    """抓取网页正文。返回 {ok, final_url, title, text, chars} 或 {ok: False, error}。"""
    import httpx

    target = _resolve_redirect(url)

    try:
        resp = httpx.get(target, timeout=config.HTTP_TIMEOUT, follow_redirects=True,
                         headers={"User-Agent": config.USER_AGENT,
                                  "Accept-Language": "zh-CN,zh;q=0.9"})
        resp.raise_for_status()
    except Exception as e:
        return {"ok": False, "url": url, "error": f"{type(e).__name__}: {e}"}

    ctype = resp.headers.get("content-type", "")
    if "html" not in ctype and "text" not in ctype:
        return {"ok": False, "url": url, "error": f"非文本内容：{ctype}"}

    html = resp.text
    text, used = "", ""
    try:
        text, used = _via_trafilatura(html, target), "trafilatura"
    except Exception:
        pass
    if len(text) < config.MIN_PAGE_CHARS:
        try:
            fallback = _via_bs4(html)
            if len(fallback) > len(text):
                text, used = fallback, "bs4"
        except Exception:
            pass

    if len(text) < config.MIN_PAGE_CHARS:
        return {"ok": False, "url": url,
                "error": f"正文过短（{len(text)} 字），可能是 JS 渲染页或反爬"}

    return {"ok": True, "url": url, "final_url": str(resp.url),
            "title": _page_title(html) or str(resp.url),
            "text": text[:max_chars], "chars": len(text), "extractor": used}
