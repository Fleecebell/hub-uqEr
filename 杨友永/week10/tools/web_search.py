"""联网搜索：多引擎自动降级（百度 → Bing → 搜狗 → 360 → DuckDuckGo）。

为什么要多引擎：
  DuckDuckGo 在国内网络不可达，而 Bing/百度可用性也不稳定，
  所以按顺序尝试，第一个拿到结果的引擎胜出。
"""
from __future__ import annotations

from typing import Any

import config

HEADERS = {
    "User-Agent": config.USER_AGENT,
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

# 广告/导航类噪声，抓正文时没用
NOISE_TITLES = ("上一条搜索内容", "大家还在搜", "相关搜索", "百度知道")


def _query_tokens(query: str) -> list[str]:
    """粗切查询词：英文按空格，中文取 2 字以上片段。"""
    import re

    toks = [t for t in re.split(r"[\s,，、]+", query) if len(t) >= 2]
    toks += [t for t in re.findall(r"[\u4e00-\u9fff]{2,4}", query)]
    return list(dict.fromkeys(toks))


def _clean(title: str, url: str, snippet: str) -> dict | None:
    title = (title or "").strip()
    url = (url or "").strip()
    snippet = (snippet or "").strip()
    if len(title) < 4 or not url.startswith("http"):
        return None
    if any(n in title for n in NOISE_TITLES):
        return None
    return {"title": title, "url": url, "snippet": snippet}


def _get(url: str, params: dict) -> str:
    import httpx

    resp = httpx.get(url, params=params, timeout=config.HTTP_TIMEOUT,
                     follow_redirects=True, headers=HEADERS)
    resp.raise_for_status()
    return resp.text


def _bing(query: str, n: int) -> list[dict]:
    from bs4 import BeautifulSoup

    html = _get("https://cn.bing.com/search", {"q": query, "count": n})
    soup = BeautifulSoup(html, "lxml")
    out = []
    for it in soup.select("li.b_algo"):
        a = it.select_one("h2 a")
        p = it.select_one(".b_caption p") or it.select_one("p")
        item = _clean(a.get_text(strip=True) if a else "",
                      a.get("href", "") if a else "",
                      p.get_text(strip=True) if p else "")
        if item:
            out.append(item)
        if len(out) >= n:
            break
    return out


def _baidu(query: str, n: int) -> list[dict]:
    from bs4 import BeautifulSoup

    html = _get("https://www.baidu.com/s", {"wd": query, "rn": n})
    soup = BeautifulSoup(html, "lxml")
    out = []
    for it in soup.select("div.result, div.c-container"):
        a = it.select_one("h3 a")
        if not a:
            continue
        text = it.get_text(" ", strip=True)
        snippet = text.replace(a.get_text(strip=True), "", 1)[:200]
        item = _clean(a.get_text(strip=True), a.get("href", ""), snippet)
        if item:
            out.append(item)
        if len(out) >= n:
            break
    return out


def _sogou(query: str, n: int) -> list[dict]:
    from bs4 import BeautifulSoup

    html = _get("https://www.sogou.com/web", {"query": query})
    soup = BeautifulSoup(html, "lxml")
    out = []
    for it in soup.select("div.vrwrap, div.rb"):
        a = it.select_one("h3 a")
        if not a:
            continue
        item = _clean(a.get_text(strip=True), a.get("href", ""),
                      it.get_text(" ", strip=True)[:200])
        if item:
            out.append(item)
        if len(out) >= n:
            break
    return out


def _so360(query: str, n: int) -> list[dict]:
    from bs4 import BeautifulSoup

    html = _get("https://www.so.com/s", {"q": query})
    soup = BeautifulSoup(html, "lxml")
    out = []
    for it in soup.select("li.res-list"):
        a = it.select_one("h3 a")
        if not a:
            continue
        item = _clean(a.get_text(strip=True), a.get("href", ""),
                      it.get_text(" ", strip=True)[:200])
        if item:
            out.append(item)
        if len(out) >= n:
            break
    return out


def _ddg(query: str, n: int) -> list[dict]:
    from ddgs import DDGS

    out = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=n):
            item = _clean(r.get("title", ""), r.get("href") or r.get("url", ""),
                          r.get("body", ""))
            if item:
                out.append(item)
    return out


# 实测（2026-12）：360 最稳定；百度/搜狗频繁触发验证码；Bing 中文相关性差；
# DuckDuckGo 国内不可达。所以按稳定性排序，逐个降级。
ENGINES = [
    ("360", _so360),
    ("bing", _bing),
    ("baidu", _baidu),
    ("sogou", _sogou),
    ("duckduckgo", _ddg),
]


# 来源质量：政府/权威媒体优先，JS 渲染站与登录墙站点降权
DOMAIN_BONUS = [
    ("gov.cn", 3), ("stats.gov.cn", 3), ("edu.cn", 2),
    ("news.cn", 2), ("xinhuanet.com", 2), ("people.com.cn", 2), ("cctv.com", 2),
    ("sina.com.cn", 1), ("sohu.com", 1), ("163.com", 1), ("ifeng.com", 1),
    ("thepaper.cn", 1), ("caixin.com", 1), ("wikipedia.org", 1),
]
DOMAIN_PENALTY = [
    ("baike.baidu.com", -3),   # 多为 JS 渲染，正文抓不到
    ("zhihu.com", -2),         # 登录墙
    ("baidu.com/link", -1),    # 跳转链接，需二次解析
    ("so.com", -1), ("sogou.com", -1),
    ("image.so.com", -3), ("image.baidu.com", -3), ("v.qq.com", -1),
]


def _score(item: dict, query: str = "") -> int:
    url = item["url"].lower()
    score = 0
    for key, bonus in DOMAIN_BONUS:
        if key in url:
            score += bonus
            break
    for key, penalty in DOMAIN_PENALTY:
        if key in url:
            score += penalty
            break
    # 首页信息量低，降权
    path = url.split("://", 1)[-1].split("/", 1)
    if len(path) == 1 or path[1] in ("", "index.html", "index.htm"):
        score -= 1
    # 标题/摘要里的查询词命中：直接反映相关性，权重高于域名
    text = (item["title"] + " " + item["snippet"]).lower()
    hits = sum(1 for tok in _query_tokens(query) if tok in text)
    score += 2 * hits
    return score


def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """搜索互联网，返回标题/链接/摘要。所有引擎都失败时返回 ok=False。"""
    errors = []
    for name, fn in ENGINES:
        try:
            results = fn(query, max_results * 2)   # 多取一些，重排后再截断
            if results:
                results.sort(key=lambda x: _score(x, query), reverse=True)
                return {"ok": True, "engine": name, "query": query,
                        "results": results[:max_results]}
            errors.append(f"{name}: 无结果")
        except Exception as e:                    # 网络/解析异常都不抛给上层
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:60]}")
    return {"ok": False, "query": query, "results": [],
            "error": " | ".join(errors)}
