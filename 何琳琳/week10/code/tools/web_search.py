"""联网搜索工具：解析必应（cn.bing.com）搜索结果页，零 API Key。"""
import html
import re
import urllib.parse

from .http_utils import request
from . import messages

BING = "https://cn.bing.com/search?q="
HEADERS = {"Accept-Language": "zh-CN,zh;q=0.9"}

_BLOCK = re.compile(r'<li class="b_algo".*?</li>', re.S)
_TITLE = re.compile(r'<h2>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIP = re.compile(r"<p[^>]*>(.*?)</p>", re.S)
_TAG = re.compile(r"<.*?>")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub("", html.unescape(s))).strip()


def web_search(query: str, limit: int = 4) -> dict:
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    if not isinstance(query, str) or not query.strip():
        result.update(error_type="exec_error", content=messages.param_block(
            "web_search", "query", "非空字符串", query, 'web_search("海康威视 2025 年营业收入")'))
        return result

    limit = max(1, min(int(limit or 5), 10))
    r = request("GET", BING + urllib.parse.quote(query.strip()), headers=HEADERS, timeout=8.0)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block("联网搜索", f"必应搜索页抓取失败（{r.error_type}）。", next_steps=[
                          "把关键词缩短、去掉标点后再试一次",
                          "换同义词重试一次，仍失败就如实说「现在搜不到」",
                          "不要凭记忆补搜索结果"]))
        return result

    blocks = _BLOCK.findall(r.data or "")
    rows = []
    for block in blocks:
        mt, ms = _TITLE.search(block), _SNIP.search(block)
        if not mt:
            continue
        rows.append({"title": _clean(mt.group(2)), "url": mt.group(1).strip(),
                     "snippet": _clean(ms.group(1)) if ms else ""})
    if not rows:
        result.update(error_type="empty", latency_ms=r.latency_ms, content=messages.empty_block(
            "联网搜索", f"「{query}」相关的网页",
            reasons=["关键词太窄或太长", "必应返回了改版页面，解析没命中"],
            next_steps=["换更短、更通用的关键词（去掉年份、去掉问句）", "换一个说法再搜一次"]))
        return result

    rows = rows[:limit]
    lines = [f"{i}. {row['title']}\n   {row['url']}\n   {row['snippet'][:120]}" for i, row in enumerate(rows, 1)]
    result.update(ok=True, latency_ms=r.latency_ms, data=rows, content=messages.ok_block(
        "联网搜索", f"「{query}」的前 {len(rows)} 条结果（整页共 {len(blocks)} 条）",
        lines=lines, source="cn.bing.com", as_of=messages.now_str(),
        note="这里只有标题与摘要：摘要可能不是答案，要原文细节请对 URL 再抓一次正文；"
             "这些不是权威数据源，涉及数字要交叉核对。"))
    return result
