"""网页正文抓取工具：给一个 URL，返回这一页的正文前 N 字（纯文本）。"""
import html
import re

from .http_utils import request
from . import messages

HEADERS = {"Accept-Language": "zh-CN,zh;q=0.9"}

_TAG = re.compile(r"<.*?>", re.S)
_DROP = re.compile(r"(?is)<(script|style|noscript|nav|header|footer|aside|form|svg).*?</\1>")
_P = re.compile(r"(?is)<p[^>]*>(.*?)</p>")
_TITLE = re.compile(r"(?is)<title[^>]*>(.*?)</title>")
_META = re.compile(r'(?i)<meta[^>]+charset=["\']?([\w-]+)')
_MOJI = re.compile(r"[\u00c0-\u00ff]{3,}")          # 典型的 latin-1 误解码痕迹


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", html.unescape(s))).strip()


def _get(url: str):
    """取一页 HTML；若发现乱码，按页面声明的 charset 重取一次。"""
    r = request("GET", url, headers=HEADERS, timeout=10.0)
    if not r.ok:
        return r, ""
    text = r.data or ""
    if _MOJI.search(text[:5000]):                  # 只有真乱码才多花一次请求
        m = _META.search(text[:3000])
        enc = (m.group(1).lower() if m else "utf-8")
        if enc in ("gb2312", "gbk", "gb18030"):
            enc = "gb18030"
        r2 = request("GET", url, headers=HEADERS, timeout=10.0, encoding=enc)
        if r2.ok:
            text = r2.data
    return r, text


def fetch_page(url: str, max_chars: int = 4000) -> dict:
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        result.update(error_type="exec_error", content=messages.param_block(
            "fetch_page", "url", "以 http(s):// 开头的完整网址", url,
            'fetch_page("https://finance.eastmoney.com/a/20251030xxxx.html")'))
        return result

    max_chars = max(500, min(int(max_chars or 4000), 12000))
    r, text_html = _get(url)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block("网页正文", f"抓取 {url} 失败（{r.error_type}）。", next_steps=[
                          "这一页可能禁止爬取、需要登录、或本身是 PDF/图片",
                          "退回搜索结果里的摘要，并在回答中说明「只看到摘要」",
                          "换一条相关性接近的 URL 再试一次"]))
        return result

    raw = _DROP.sub(" ", text_html)
    whole = _clean(raw)
    paras = [_clean(p) for p in _P.findall(raw)]
    paras = [p for p in paras if len(p) > 15]
    joined = " ".join(paras)
    text = joined if len(joined) > 200 else whole     # 新闻页走段落，首页类退化到整页
    mt = _TITLE.search(raw)
    title = _clean(mt.group(1)) if mt else ""

    if len(text) < 80:
        result.update(error_type="empty", latency_ms=r.latency_ms, content=messages.empty_block(
            "网页正文", f"{url} 的正文",
            reasons=["页面由 JavaScript 动态渲染，静态抓取拿不到正文",
                     "这一页是纯导航页、图片页或 PDF"],
            next_steps=["换搜索结果里另一条 URL", "退回摘要层回答，并说明没有读到原文"]))
        return result

    total = len(text)
    cut = text[:max_chars]
    tail = f"（已截断：本页正文共 {total} 字，这里只给前 {max_chars} 字）" if total > max_chars else ""
    result.update(ok=True, latency_ms=r.latency_ms,
                  data={"url": url, "title": title, "chars": total, "text": cut},
                  content=messages.ok_block(
                      "网页正文", title or url, lines=[cut], source=url, as_of=messages.now_str(),
                      note=(tail + " " if tail else "") + "这是抓到的原文，不是摘要；引用时给出来源 URL。"))
    return result
