"""联网搜索工具。

为什么不用搜索 API Key：作业环境不一定有，而搜索能力本身不能被 Key 卡住。
默认用公开的 360 / Bing 搜索页面与 RSS 接口，结果足够；配置 TAVILY_API_KEY 后
可以切到官方 API。每个源都可能限频，所以按优先级探测、失败自动降级。

注意：搜索引擎的摘要只是检索线索，不是事实本身。工具会显式提示模型用 open_url
打开原文核对；最终引用使用会话内稳定编号 [S#]。
"""

from __future__ import annotations

import base64
import html
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

from ..config import Settings, get_settings
from ..sources import canonical_url, domain_of
from .base import ToolContext

DEFAULT_TIMEOUT = 15.0
MAX_RESULTS = 8
MAX_QUERY_CHARS = 300

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept": "*/*",
}

PROVIDER_LABELS = {
    "so360": "360 搜索",
    "bing": "Bing RSS",
    "bing_html": "Bing 网页",
    "tavily": "Tavily API",
}

_CJK_RE = re.compile(r"[\u3400-\u9fff]")


class SearchProviderError(RuntimeError):
    def __init__(self, provider: str, error_type: str, message: str):
        super().__init__(message)
        self.provider = provider
        self.error_type = error_type


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    provider: str = ""
    date: str = ""
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- 文本与 URL 清洗

def clean_text(raw: object) -> str:
    """去掉搜索高亮标签、HTML 实体与多余空白。"""
    s = str(raw or "")
    if "<" in s and ">" in s:
        s = BeautifulSoup(s, "html.parser").get_text(" ", strip=True)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def clean_snippet(raw: object) -> str:
    s = clean_text(raw)
    s = re.sub(r"\s*(点击查看|查看全文|反馈|广告|推广)\s*$", "", s).strip()
    # 有些结果在摘要末尾贴「域名 反馈」，去掉明显不是正文的尾巴
    s = re.sub(r"\s+(?:[\w.-]+\.[A-Za-z]{2,})(?:\s*反馈)?\s*$", "", s).strip()
    return s[:420]


def normalize_date(raw: object) -> str:
    """把 RSS/页面里的多种日期格式归一成 YYYY-MM-DD；失败则返回空串。"""
    s = clean_text(raw)
    if not s:
        return ""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    # RFC 2822（Bing RSS 的英文日期）
    try:
        dt = parsedate_to_datetime(s)
        if dt and dt.year >= 1900:
            return dt.strftime("%Y-%m-%d")
    except (TypeError, ValueError, IndexError):
        pass
    m = re.search(r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.search(r"(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    # 某些区域设置会给出「17 12月 2026」这样的中文月份格式
    m = re.search(r"(\d{1,2})\s+(\d{1,2})\s*月\s+(20\d{2})", s)
    if m:
        return f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    return ""


def _decode_bing_link(url: str) -> str:
    """Bing 偶发的 /ck/a 跳转链接里带 u=a1<base64>，尽量还原成目标 URL。"""
    try:
        p = urlparse(url)
        if p.hostname and p.hostname.endswith("bing.com") and p.path == "/ck/a":
            u = (parse_qs(p.query).get("u") or [""])[0]
            if u.startswith("a1"):
                raw = u[2:]
                raw += "=" * (-len(raw) % 4)
                decoded = base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8", "ignore")
                if decoded.startswith(("http://", "https://")):
                    return decoded
    except Exception:
        pass
    return url


def _valid_url(url: str) -> bool:
    try:
        p = urlparse((url or "").strip())
        return p.scheme in {"http", "https"} and bool(p.netloc)
    except ValueError:
        return False


def _dedupe(hits: list[SearchHit]) -> list[SearchHit]:
    out: list[SearchHit] = []
    seen: set[str] = set()
    for h in hits:
        if not _valid_url(h.url):
            continue
        key = canonical_url(h.url)
        if key in seen:
            continue
        h.title = clean_text(h.title)[:240]
        h.snippet = clean_snippet(h.snippet)
        h.url = h.url.strip()
        h.source = h.source or domain_of(h.url)
        if not h.title:
            h.title = h.source or h.url
        seen.add(key)
        out.append(h)
    return out


# ---------------------------------------------------------------- 各搜索源

def parse_bing_rss(content: bytes, limit: int = MAX_RESULTS) -> list[SearchHit]:
    """解析 Bing 的 `format=rss` 返回。纯函数，便于离线测试。"""
    # 防止 XML 中有非法控制字符
    text = content.decode("utf-8", errors="replace")
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise ValueError(f"Bing RSS 不是合法 XML：{e}") from e

    hits: list[SearchHit] = []
    for item in root.findall(".//item")[:limit]:
        url = _decode_bing_link(clean_text(item.findtext("link")))
        title = clean_text(item.findtext("title"))
        desc = clean_text(item.findtext("description"))
        # 实测 Bing RSS 的 pubDate 更接近索引/抓取日期：一份发布日期为 4 月的年报
        # 会显示成当前月份，容易被模型当成发布时间。这里宁可不填，交给 open_url 用
        # 页面元数据（以及 PDF 封面）确认真实日期。
        source = clean_text(item.findtext("source") or "")
        hit = SearchHit(title=title, url=url, snippet=clean_snippet(desc),
                        provider="bing", date="", source=source)
        hits.append(hit)
    return _dedupe(hits)


def parse_bing_html(html_text: str, limit: int = MAX_RESULTS) -> list[SearchHit]:
    """解析 Bing 网页结果（`li.b_algo`）。"""
    soup = BeautifulSoup(html_text, "html.parser")
    hits: list[SearchHit] = []
    for li in soup.select("li.b_algo")[:limit * 2]:
        a = li.select_one("h2 a") or li.select_one("h3 a")
        if not a:
            continue
        url = _decode_bing_link(a.get("href") or "")
        title = a.get_text(" ", strip=True)
        p = li.select_one("div.b_caption p") or li.select_one("p")
        snippet = p.get_text(" ", strip=True) if p else ""
        # 搜索结果标签里有时带日期，如「2026年4月18日 · 正文」
        date = ""
        m = re.search(r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", snippet)
        if m:
            date = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
            snippet = re.sub(r"^\s*20\d{2}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日\s*[·\-–—:]?\s*", "", snippet)
        hits.append(SearchHit(title=title, url=url, snippet=clean_snippet(snippet),
                              provider="bing_html", date=date))
        if len(hits) >= limit:
            break
    return _dedupe(hits)


def parse_so360(html_text: str, limit: int = MAX_RESULTS) -> list[SearchHit]:
    """解析 360 搜索结果。优先用 360 的 data-mdurl 拿到目标 URL，避开跳转链接。"""
    soup = BeautifulSoup(html_text, "html.parser")
    hits: list[SearchHit] = []
    for li in soup.select("li.res-list"):
        a = li.select_one("h3 a") or li.select_one("h3 a.g-title")
        if not a:
            continue
        title = a.get_text(" ", strip=True)
        url = (a.get("data-mdurl") or a.get("href") or "").strip()
        url = html.unescape(url)
        if not title or not _valid_url(url):
            continue
        host = (urlparse(url).hostname or "").lower()
        if host in {"www.so.com", "so.com", "wenku.so.com", "m.so.com",
                    "image.so.com", "baike.so.com", "news.so.com"}:
            continue

        snippet = ""
        for sel in (".res-desc", ".res-rich", ".mh-desc", ".g-ellipsis", ".desc"):
            e = li.select_one(sel)
            if e and e.get_text(" ", strip=True):
                snippet = e.get_text(" ", strip=True)
                break
        if not snippet:
            text = li.get_text(" ", strip=True)
            text = text.replace(title, "", 1).strip()
            snippet = text[:420]

        date = normalize_date(snippet)
        if date:
            snippet = re.sub(r"^\s*20\d{2}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日\s*[·\-–—:]?\s*", "", snippet)
        hits.append(SearchHit(title=title, url=url, snippet=clean_snippet(snippet),
                              provider="so360", date=date))
        if len(hits) >= limit:
            break
    return _dedupe(hits)


# ---------------------------------------------------------------- 请求

def _timeout(settings: Settings) -> float:
    return max(3.0, float(settings.request_timeout or DEFAULT_TIMEOUT))


def _bing_locale(query: str) -> dict:
    if _CJK_RE.search(query):
        return {"mkt": "zh-CN", "setlang": "zh-hans"}
    return {"mkt": "en-US", "setlang": "en"}


def _search_bing_rss(query: str, limit: int, settings: Settings) -> list[SearchHit]:
    params = {
        "q": query,
        "format": "rss",
        **_bing_locale(query),
        "count": min(max(limit * 2, 10), 20),
        "first": 1,
    }
    try:
        resp = requests.get("https://www.bing.com/search", params=params,
                            headers=BROWSER_HEADERS, timeout=_timeout(settings))
    except requests.Timeout as e:
        raise SearchProviderError("bing", "timeout", "Bing RSS 请求超时") from e
    except requests.RequestException as e:
        raise SearchProviderError("bing", "exec_error", f"Bing RSS 请求失败：{e}") from e
    if resp.status_code >= 400:
        raise SearchProviderError("bing", "exec_error", f"Bing RSS 返回 HTTP {resp.status_code}")
    try:
        return parse_bing_rss(resp.content, limit)
    except ValueError as e:
        raise SearchProviderError("bing", "exec_error", str(e)) from e


def _search_bing_html(query: str, limit: int, settings: Settings) -> list[SearchHit]:
    params = {"q": query, "count": min(max(limit, 5), 10), **_bing_locale(query)}
    try:
        resp = requests.get("https://www.bing.com/search", params=params,
                            headers=BROWSER_HEADERS, timeout=_timeout(settings))
    except requests.Timeout as e:
        raise SearchProviderError("bing_html", "timeout", "Bing 网页请求超时") from e
    except requests.RequestException as e:
        raise SearchProviderError("bing_html", "exec_error", f"Bing 网页请求失败：{e}") from e
    if resp.status_code >= 400:
        raise SearchProviderError("bing_html", "exec_error", f"Bing 网页返回 HTTP {resp.status_code}")
    text = _decode_html(resp.content, resp.headers.get("content-type", ""))
    return parse_bing_html(text, limit)


def _search_so360(query: str, limit: int, settings: Settings) -> list[SearchHit]:
    try:
        resp = requests.get("https://www.so.com/s", params={"q": query},
                            headers=BROWSER_HEADERS, timeout=_timeout(settings))
    except requests.Timeout as e:
        raise SearchProviderError("so360", "timeout", "360 搜索请求超时") from e
    except requests.RequestException as e:
        raise SearchProviderError("so360", "exec_error", f"360 搜索请求失败：{e}") from e
    if "captcha" in resp.url.lower():
        raise SearchProviderError("so360", "exec_error", "360 搜索跳出验证码，当前被限频")
    if resp.status_code >= 400:
        raise SearchProviderError("so360", "exec_error", f"360 搜索返回 HTTP {resp.status_code}")
    text = _decode_html(resp.content, resp.headers.get("content-type", ""))
    return parse_so360(text, limit)


def _search_tavily(query: str, limit: int, settings: Settings) -> list[SearchHit]:
    key = settings.tavily_api_key
    if not key:
        raise SearchProviderError("tavily", "config_error", "未配置 TAVILY_API_KEY")
    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": key, "query": query, "max_results": limit,
                  "search_depth": "basic", "include_answer": False,
                  "include_raw_content": False},
            headers={"Content-Type": "application/json"},
            timeout=max(15.0, _timeout(settings)),
        )
    except requests.Timeout as e:
        raise SearchProviderError("tavily", "timeout", "Tavily 请求超时") from e
    except requests.RequestException as e:
        raise SearchProviderError("tavily", "exec_error", f"Tavily 请求失败：{e}") from e
    if resp.status_code >= 400:
        raise SearchProviderError("tavily", "exec_error", f"Tavily 返回 HTTP {resp.status_code}")
    try:
        payload = resp.json()
    except ValueError as e:
        raise SearchProviderError("tavily", "exec_error", "Tavily 返回的不是 JSON") from e
    hits = []
    for item in (payload.get("results") or [])[:limit]:
        hits.append(SearchHit(
            title=item.get("title") or "",
            url=item.get("url") or "",
            snippet=item.get("content") or "",
            provider="tavily",
            date=normalize_date(item.get("published_date") or ""),
        ))
    return _dedupe(hits)


_RUNNERS = {
    "bing": _search_bing_rss,
    "bing_html": _search_bing_html,
    "so360": _search_so360,
    "tavily": _search_tavily,
}


def provider_chain(query: str, settings: Settings | None = None,
                   site_restricted: bool = False) -> list[str]:
    """返回本次搜索的降级顺序。

    实测 360 对中英文财经查询都更贴题，作为 auto 首选；但 `site:` 限定交给
    Bing 更准（Bing 能直接找到 cninfo 的年报 PDF，360 容易只返回站点首页）。
    """
    settings = settings or get_settings()
    configured = (settings.search_provider or "auto").strip().lower()
    if configured and configured != "auto":
        parts = [p.strip() for p in configured.split(",") if p.strip()]
        # 兼容别称
        alias = {"bing_rss": "bing", "360": "so360", "tavily_api": "tavily"}
        return [alias.get(p, p) for p in parts]

    chain = (["bing", "bing_html", "so360"] if site_restricted
             else ["so360", "bing", "bing_html"])
    if settings.tavily_api_key:
        chain.append("tavily")
    return chain


_REPORT_HINTS = ("年度报告", "半年度报告", "季度报告", "年报", "公告", "财报", "业绩")
_GENERIC_REPORT_WORDS = {"年报", "年度报告", "半年度报告", "公告", "财报", "业绩",
                          "业绩快报", "年度报告摘要", "半年度报告摘要"}


def _normalize_report_query(query: str) -> str:
    """Bing 对「2025年年度报告」会返回公司官网，对「2025 年报」才会返回年报。

    这里只做报告词的归一化，不改公司名和年份；避免降级时把查询改得面目全非。
    """
    s = re.sub(r"\s+", " ", (query or "")).strip()
    s = re.sub(r"(20\d{2})\s*年\s*年度报告", r"\1 年报", s)
    s = s.replace("半年度报告", "半年报").replace("年度报告", "年报").replace("季度报告", "季报")
    s = re.sub(r"(20\d{2})\s*年\s*年报", r"\1 年报", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])(20\d{2})", r" \1", s)
    s = re.sub(r"(20\d{2})(?=[\u4e00-\u9fff])", r"\1 ", s)
    return re.sub(r"\s+", " ", s).strip()


def _core_query(query: str) -> str:
    """把「公司 + 年份 + 年报 + 查询指标」压缩成能稳定命中公告的查询。

    实测 Bing 对「海康威视 2025年年度报告 营业收入 净利润」会返回官网首页，
    但对「海康威视 2025 年报」能直接返回年报。降级时先找到报告类关键词，
    截断其后的指标限定词，并把「2025年年度报告」归一成「2025 年报」。
    普通新闻/知识类查询不在这里改写，避免未经判断地改变用户问法。
    """
    tokens = (query or "").split()
    if not any(hint in token for token in tokens for hint in _REPORT_HINTS):
        return query
    core = query
    if len(tokens) >= 3:
        for idx, token in enumerate(tokens):
            if any(hint in token for hint in _REPORT_HINTS):
                # 只有「年报 / 公告」这类裸报告词在第一个位置时才不截断；前面已有实体或年份时可以截。
                if not (idx == 0 and token in _GENERIC_REPORT_WORDS) and idx + 1 < len(tokens):
                    core = " ".join(tokens[:idx + 1])
                break
    return _normalize_report_query(core)


def _attempt_providers(query: str, limit: int, settings: Settings,
                       site_restricted: bool = False,
                       core_query: str = "") -> tuple[list[SearchHit], str, list[dict], str]:
    attempts: list[dict] = []
    chain = provider_chain(query, settings, site_restricted=site_restricted)
    for index, provider in enumerate(chain):
        # 站点查询直接使用简化查询；非站点查询仅在主源失败后的 Bing 降级时简化。
        query_for_provider = query
        if core_query and (site_restricted or (index > 0 and provider in {"bing", "bing_html"})):
            query_for_provider = core_query
        runner = _RUNNERS.get(provider)
        if runner is None:
            attempts.append({"provider": provider, "status": "config_error",
                             "query": query_for_provider,
                             "detail": "未知搜索源（可选：so360 / bing / bing_html / tavily）"})
            continue
        t0 = time.perf_counter()
        try:
            hits = runner(query_for_provider, limit, settings)
        except SearchProviderError as e:
            attempts.append({"provider": provider,
                             "status": e.error_type,
                             "query": query_for_provider,
                             "detail": str(e),
                             "latency_ms": int((time.perf_counter() - t0) * 1000)})
            continue
        except Exception as e:  # 不让单个引擎的异常打断整个搜索
            attempts.append({"provider": provider, "status": "exec_error",
                             "query": query_for_provider,
                             "detail": f"{type(e).__name__}: {e}",
                             "latency_ms": int((time.perf_counter() - t0) * 1000)})
            continue
        attempts.append({"provider": provider, "status": "ok" if hits else "empty",
                         "query": query_for_provider,
                         "detail": f"{len(hits)} 条结果",
                         "latency_ms": int((time.perf_counter() - t0) * 1000)})
        if hits:
            return hits, provider, attempts, query_for_provider
    return [], "", attempts, ""


# ---------------------------------------------------------------- 工具入口

def web_search(ctx: ToolContext, query: str, max_results: int = 5, site: str = "") -> dict:
    """联网搜索。返回带来源编号的文本给模型，结构化结果放进 data。"""
    t0 = time.perf_counter()
    q = re.sub(r"\s+", " ", str(query or "")).strip()
    if not q:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0,
                "content": "query 不能为空。请传入要搜索的关键词（2–6 个词，保留公司/机构名）。",
                "data": None}
    if len(q) > MAX_QUERY_CHARS:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0,
                "content": f"query 太长（{len(q)} 字）。请压缩到 {MAX_QUERY_CHARS} 字以内，"
                           f"只保留实体、年份和核心关键词。",
                "data": None}
    try:
        limit = max(1, min(int(max_results or 5), MAX_RESULTS))
    except (TypeError, ValueError):
        limit = 5

    site = (site or "").strip()
    if site:
        # 允许用户传域名或 URL，只保留 host
        if "://" in site:
            site = urlparse(site).hostname or ""
        site = site.strip().strip("/")

    core = _core_query(q)

    def with_site(value: str) -> str:
        return f"{value} site:{site}" if site else value

    q_effective = with_site(q)
    q_core_effective = with_site(core) if core != q else ""

    try:
        settings = get_settings()
    except ValueError as e:
        return {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                "content": f"搜索配置错误：{e}", "data": None}

    hits, used, attempts, used_query = _attempt_providers(
        q_effective, limit, settings, site_restricted=bool(site),
        core_query=q_core_effective,
    )
    latency = int((time.perf_counter() - t0) * 1000)
    data_attempts = attempts

    if not hits:
        empty_only = all(a["status"] in {"empty"} for a in attempts) and attempts
        src_desc = "、".join(f"{a['provider']}={a['status']}" for a in attempts) or "未配置可用搜索源"
        if empty_only:
            return {
                "ok": False, "error_type": "empty", "latency_ms": latency,
                "content": (
                    f"【联网搜索】没有搜到与「{q}」相关的结果（尝试：{src_desc}）。"
                    "这不是接口故障。\n"
                    "下一步：缩短关键词、去掉过窄的年份/站点限制，或换一个角度再搜；"
                    "如果仍没有，就如实告诉用户没有找到，不要凭记忆补充。"
                ),
                "data": {"results": [], "attempts": data_attempts, "query": q},
            }
        return {
            "ok": False, "error_type": "exec_error", "latency_ms": latency,
            "content": (
                f"【联网搜索】搜索源暂不可用（尝试：{src_desc}）。"
                "这不代表「没有这条信息」；可能是网络、限频或页面结构变化。\n"
                "下一步：换一个搜索源/稍后重试；如果仍失败，告诉用户当前无法联网核实，"
                "不要用训练记忆编造结果。"
            ),
            "data": {"results": [], "attempts": data_attempts, "query": q},
        }

    # 只有实际找到结果后才登记来源：模型看到 [S#] 就必须能在会话里查到
    registered: list[dict] = []
    fallback_used = bool(attempts and attempts[0].get("provider") not in {"", used}
                         and attempts[0].get("status") != "ok")
    query_simplified = bool(used_query and used_query != q_effective)
    content_lines = [
        f"【联网搜索 · {PROVIDER_LABELS.get(used, used)}】查询「{used_query or q_effective}」"
        f"返回 {len(hits)} 条结果："
    ]
    if fallback_used:
        failed_chain = "、".join(
            f"{PROVIDER_LABELS.get(a['provider'], a['provider'])}={a['status']}"
            for a in attempts if a.get("provider") != used
        )
        content_lines.append(
            f"注意：首选搜索源未成功（{failed_chain}），本次已自动降级到 "
            f"{PROVIDER_LABELS.get(used, used)}。降级结果相关性可能下降；"
            "如果结果明显跑题，请缩短关键词、去掉过窄限定或换 `site:` 再搜，不要硬用。"
        )
    if query_simplified:
        content_lines.append(
            f"说明：原查询「{q_effective}」包含更多限定词，本次改用简化查询"
            f"「{used_query}」以提高官方文档命中率；具体指标请用 open_url 的 focus 在原文中定位。"
        )
    if site:
        content_lines.append(
            f"注意：site={site} 是交给搜索源的站点限制，但搜索引擎不保证严格过滤；"
            "实测会混入其他域名，请逐条核对结果来源，不要把非目标站点的内容当作该站点证据。"
        )
    for h in hits:
        src = ctx.register_web(
            h.url, title=h.title, snippet=h.snippet, provider=used,
            published=h.date, opened=False,
        )
        registered.append({"source_id": src.id, **h.to_dict()})
        when = f"（{h.date}）" if h.date else ""
        content_lines.append(
            f"[{src.id}] {h.title}\n"
            f"    来源：{h.source or src.domain or '未知'}{when}\n"
            f"    链接：{src.url}\n"
            f"    摘要：{h.snippet or '（无摘要）'}"
        )
    content_lines.append(
        "提示：摘要可能被搜索页截断。涉及关键数字、日期、引语或结论时，"
        "请调用 open_url(url=\"[S#]\") 打开原文核对。最终引用写 [S#]；"
        "不得引用未出现在结果中的编号。"
    )
    return {
        "ok": True, "error_type": None, "latency_ms": latency,
        "content": "\n".join(content_lines),
        "data": {"results": registered, "provider": used, "attempts": data_attempts,
                 "fallback_used": fallback_used, "query": q,
                 "effective_query": used_query, "query_simplified": query_simplified,
                 "requested": limit},
    }


# 放在后面避免循环导入影响 _search_bing_html / _search_so360 的可读性
def _decode_html(raw: bytes, content_type: str = "") -> str:
    from .fetch import decode_bytes
    return decode_bytes(raw, content_type)
