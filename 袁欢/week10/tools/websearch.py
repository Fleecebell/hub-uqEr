"""
web_search 工具：公开网页搜索，补年报语料之外的时效性信息。

为什么需要第三个工具：
  语料是 2023–2025 年报的静态快照，年报发布之后的新公告、最新行情、
  行业政策，search_report 与 query_graph 都覆盖不了——search_report 的
  工具描述里明确写了「行情与预测，年报里没有这些」，但那是一个断头路：
  只告诉模型别用我，没告诉它该用什么。本工具补的就是这个缺口。

引用格式的差异：
  年报检索的每条结果带「公司 年份 页码」，溯源率建立在页码上；
  网页结果没有页码体系，所以引用要求写「来源名 + 日期 + 链接」，
  并且明确声明：财报数字一律以 search_report 检索的年报原文为准，
  网页摘要不作为财务数据的依据。

双后端降级：
  主用必应中国（cn.bing.com，无 Key、国内可达）；失败或空结果时降级到
  东方财富搜索接口（上一讲实测可达，但它是新闻搜索，覆盖面窄）。
  两个都失败才返回失败——对模型来说这是「暂时查不到」，不是接口坏了。

搜索后端可用环境变量 WEBSEARCH_BACKEND 指定（bing / eastmoney，默认 bing）。
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import time
import urllib.parse

from .http_utils import request

BING_URL = "https://cn.bing.com/search"
EM_SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"
EM_REFERER = {"Referer": "https://so.eastmoney.com/"}

# 必应结果块：<li class="b_algo">…</li>，块内 <h2><a href=URL>标题</a></h2> + <p>摘要</p>。
# 没装 bs4（requirements 里没有），正则解析是刻意取舍：结构固定、够教学用，
# 页面改版时解析数会骤降为 0，那时降级后端会接住，不会让 Agent 循环断掉。
RE_ALGO = re.compile(r'<li class="b_algo".*?</li>', re.S)
RE_TITLE = re.compile(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
RE_SNIPPET = re.compile(r'<p[^>]*>(.*?)</p>', re.S)
RE_TAG = re.compile(r'<[^>]+>')
RE_WS = re.compile(r"\s+")


def _clean(raw: str) -> str:
    text = RE_TAG.sub("", raw or "")
    text = html.unescape(text)
    return RE_WS.sub(" ", text).strip()


def _real_url(href: str) -> str:
    """必应有时把链接包成 /ck/a?...&udd=<base64url> 跳转，解出真实地址；解不出就原样用。"""
    href = html.unescape(href or "")
    if "bing.com/ck/a" not in href:
        return href
    try:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        udd = (qs.get("udd") or [""])[0]
        pad = "=" * (-len(udd) % 4)
        target = base64.urlsafe_b64decode(udd + pad).decode("utf-8", "ignore")
        return target if target.startswith("http") else href
    except Exception:
        return href


def _bing_search(query: str, limit: int) -> dict:
    """返回 {ok, rows, error_type, error, latency_ms}。ok=True 且 rows 为空 = 搜索无结果。

    retries=0 是刻意的：网络被拦时不重试（重试也是同样结果，白等），
    同后端的重试换成跨后端冗余——必应失败立刻试东财。"""
    r = request("GET", BING_URL, params={"q": query, "count": 10},
                timeout=5.0, retries=0,
                headers={"Accept-Language": "zh-CN,zh;q=0.9"})
    if not r.ok:
        return {"ok": False, "rows": [], "error_type": r.error_type,
                "error": r.error, "latency_ms": r.latency_ms}

    rows = []
    for block in RE_ALGO.findall(r.data):
        if len(rows) >= limit:
            break
        tm = RE_TITLE.search(block)
        if not tm:
            continue
        title = _clean(tm.group(2))
        url = _real_url(tm.group(1))
        sm = RE_SNIPPET.search(block)
        snippet = _clean(sm.group(1))[:120] if sm else ""
        rows.append({"title": title, "url": url, "snippet": snippet,
                     "source": "", "date": ""})
    return {"ok": True, "rows": rows, "error_type": None,
            "error": "", "latency_ms": r.latency_ms}


def _eastmoney_search(query: str, limit: int) -> dict:
    """东方财富新闻搜索（JSONP）。与必应返回同一形状的 rows，便于上层不关心后端。"""
    param = {
        "uid": "", "keyword": query, "type": ["cmsArticleWebOld"],
        "client": "web", "clientType": "web", "clientVersion": "curr",
        "param": {"cmsArticleWebOld": {
            "searchScope": "default", "sort": "default",
            "pageIndex": 1, "pageSize": limit,
        }},
    }
    r = request("GET", EM_SEARCH_URL,
                params={"cb": "x", "param": json.dumps(param, ensure_ascii=False)},
                headers=EM_REFERER, timeout=5.0, retries=0)
    if not r.ok:
        return {"ok": False, "rows": [], "error_type": r.error_type,
                "error": r.error, "latency_ms": r.latency_ms}

    text = r.data.strip()
    if text.startswith("x(") and text.endswith(")"):
        text = text[2:-1]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {"ok": False, "rows": [], "error_type": "exec_error",
                "error": "返回的不是合法 JSON", "latency_ms": r.latency_ms}

    rows = []
    for it in ((payload.get("result") or {}).get("cmsArticleWebOld") or [])[:limit]:
        rows.append({
            "title": (it.get("title") or "").replace("<em>", "").replace("</em>", ""),
            "snippet": (it.get("content") or "").replace("<em>", "").replace("</em>", "")[:120],
            "source": it.get("mediaName", ""),
            "date": (it.get("date") or "")[:10],
            "url": it.get("url", ""),
        })
    return {"ok": True, "rows": rows, "error_type": None,
            "error": "", "latency_ms": r.latency_ms}


_BACKENDS = {"bing": _bing_search, "eastmoney": _eastmoney_search}


def web_search(query: str, limit: int = 5) -> dict:
    """
    在公开网页上搜索。

    语料之外的信息走这里：年报发布后的新公告、最新行情、行业政策、
    语料年份之外的事件。语料内的问题模型应该用 search_report / query_graph，
    工具描述里写了这条边界，但模型不一定照做，所以返回文案里再压一层。
    """
    t0 = time.perf_counter()
    if not (query or "").strip():
        return {"ok": False, "content": "query 不能为空", "error_type": "bad_args",
                "latency_ms": 0, "data": None}

    limit = max(1, min(int(limit or 5), 10))
    backend = os.getenv("WEBSEARCH_BACKEND", "bing").strip().lower()
    order = [backend] + [b for b in ("bing", "eastmoney") if b != backend]
    order = [b for b in order if b in _BACKENDS]

    used, rows = None, []
    errors = []
    for name in order:
        out = _BACKENDS[name](query, limit)
        latency = out["latency_ms"]
        if out["ok"] and out["rows"]:
            used, rows = name, out["rows"]
            break
        # ok=True 但零结果：主后端没搜到也算「这一路没戏」，换下一路，别提前返回空
        if out["ok"]:
            errors.append(f"{name}: 无结果")
            continue
        errors.append(f"{name}: {out['error_type']}({out['error'][:80]})")

    ms = int((time.perf_counter() - t0) * 1000)

    if used is None:
        # 两个后端都没产出：如实告诉模型暂时查不到，附上各路的失败原因便于判断
        return {"ok": True, "error_type": "empty", "latency_ms": ms,
                "content": (f"公开网页搜索「{query}」没有返回结果（{'；'.join(errors)}）。\n"
                            "不要用记忆编造网页内容，如实说明公开渠道暂未查到。"),
                "data": {"rows": [], "backend": None, "query": query}}

    lines = [f"公开网页搜索「{query}」共 {len(rows)} 条（backend={used}）："]
    for i, row in enumerate(rows, 1):
        date_part = f"{row['date']} " if row.get("date") else ""
        src_part = f"[{row['source']}] " if row.get("source") else ""
        lines.append(f"[{i}] {date_part}{src_part}{row['title']}\n"
                     f"{row['snippet']}\n链接：{row['url']}")

    lines.append("引用时写明「来源名 + 日期 + 链接」；只依据以上摘要回答，不要凭记忆补充细节。")
    lines.append("注意：搜索引擎对查无结果的词也会返回「猜你想搜」的兜底条目。"
                 "如果以上条目与问题明显无关，如实说明公开渠道未查到相关信息，不要硬套。")
    lines.append("网页不是财务数据的权威来源：语料内公司的财报数字一律用 search_report "
                 "检索年报原文；本工具只用于年报语料之外的信息。")

    return {"ok": True, "error_type": None, "latency_ms": ms,
            "content": "\n\n".join(lines),
            "data": {"rows": rows, "backend": used, "query": query}}
