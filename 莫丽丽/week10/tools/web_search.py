"""Web search provider adapters for the online workbench."""

import os
from urllib.parse import urlsplit

import requests


def search_provider() -> tuple[str, str]:
    name = os.getenv("WEB_SEARCH_PROVIDER", "bocha").strip().lower()
    keys = {"bocha": "BOCHA_API_KEY", "tavily": "TAVILY_API_KEY"}
    if name not in keys:
        raise ValueError("WEB_SEARCH_PROVIDER 只接受 bocha 或 tavily。")
    key = os.getenv(keys[name], "").strip()
    if not key:
        raise ValueError(f"请设置 {keys[name]} 后启动联网问答。")
    return name, key


def search_web(query: str, *, limit: int = 5, domains: tuple[str, ...] = ()) -> list[dict]:
    name, key = search_provider()
    if name == "bocha":
        endpoint = "https://api.bocha.cn/v1/web-search"
        payload = {"query": query, "count": limit, "summary": True}
        if domains:
            payload["include"] = "|".join(domains)
    else:
        endpoint = "https://api.tavily.com/search"
        payload = {"query": query, "max_results": limit, "include_published_date": True}
        if domains:
            payload["include_domains"] = list(domains)

    try:
        with requests.post(endpoint, json=payload, timeout=(8, 25),
                           headers={"Authorization": f"Bearer {key}"}) as response:
            response.raise_for_status()
            data = response.json()
    except requests.HTTPError as exc:
        raise RuntimeError(f"{name} 搜索返回 HTTP {exc.response.status_code}。") from None
    except (requests.RequestException, ValueError):
        raise RuntimeError(f"{name} 搜索请求失败或返回无效 JSON。") from None

    if not isinstance(data, dict):
        raise RuntimeError(f"{name} 搜索返回格式无效。")
    if name == "bocha":
        if str(data.get("code")) != "200":
            raise RuntimeError(f"博查返回错误状态 {data.get('code')}。")
        data = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
    else:
        data = data.get("results") or []

    results = []
    seen = set()
    for row in data:
        url = row.get("url") or ""
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in ("https", "http") or not parsed.hostname or url in seen:
            continue
        seen.add(url)
        results.append({
            "url": url,
            "title": row.get("name") or row.get("title") or parsed.hostname,
            "text": row.get("summary") or row.get("snippet") or row.get("content") or "",
            "published_at": row.get("datePublished") or row.get("published_date"),
        })
    return results
