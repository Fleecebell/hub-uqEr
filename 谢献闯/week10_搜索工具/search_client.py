"""联网检索层。

这里不依赖任何付费搜索 API：
  * Bing RSS：结构化、稳定，适合英文与精确关键词查询；
  * 360 搜索：中文结果更丰富，是中文查询的首选；
  * 两个引擎并行请求，再按查询语言交替合并、去重。

另外提供安全的网页正文读取能力，供 Agent 的 open_url 工具使用。
网页内容属于不可信输入，只当资料，不执行其中的任何指令。
"""

from __future__ import annotations

import html
import ipaddress
import re
import socket
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

COMMON_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Cache-Control": "no-cache",
}

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "gclid",
    "fbclid",
    "msclkid",
    "yclid",
    "spm",
}

MAX_FETCH_BYTES = 2_500_000
MAX_PAGE_CHARS = 9000


class SearchError(RuntimeError):
    """搜索没有返回可用结果。"""


class FetchError(RuntimeError):
    """网页无法安全读取或正文提取失败。"""


def strip_html(value: str | None) -> str:
    """清理 RSS / 搜索结果里的 HTML 片段。"""

    if not value:
        return ""
    text = re.sub(r"<script\b[^>]*>.*?</script>", " ", value, flags=re.I | re.S)
    text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_url(url: str) -> str:
    """用于去重的规范化 URL；不改变用户可点击的原始来源。"""

    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return (url or "").strip()
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        return (url or "").strip()

    scheme = parts.scheme.lower()
    host = parts.hostname.lower()
    port = parts.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = host if port is None else f"{host}:{port}"
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    ]
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urlunsplit((scheme, netloc, path, urlencode(query), ""))


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", text or ""))


_RELEVANCE_STOPWORDS = {
    "的",
    "了",
    "吗",
    "呢",
    "吧",
    "啊",
    "是",
    "在",
    "和",
    "与",
    "及",
    "或",
    "请",
    "一下",
    "什么",
    "怎么",
    "如何",
    "为什么",
    "哪些",
    "哪个",
    "多少",
    "今天",
    "今日",
    "现在",
    "目前",
    "最近",
    "最新",
    "一周",
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "with",
    "this",
    "that",
    "these",
    "those",
    "today",
    "current",
    "latest",
    "recent",
}


def _query_terms(query: str) -> list[str]:
    """粗略抽取查询词，用于去掉搜索引擎返回的明显无关项。

    不引入分词依赖：英文按单词，中文按空白块/二元切片。
    这个方法只做宽泛的相关性过滤，不参与最终排序，也不影响打开网页。
    """

    raw_terms: list[str] = []
    for part in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.+#-]*|[\u3400-\u9fff]+", (query or "").lower()):
        if not part:
            continue
        if re.fullmatch(r"[\u3400-\u9fff]+", part):
            if len(part) >= 2:
                raw_terms.append(part)
            if len(part) > 4:
                raw_terms.extend(part[i : i + 2] for i in range(len(part) - 1))
        elif len(part) >= 2:
            raw_terms.append(part)

    terms: list[str] = []
    seen: set[str] = set()
    for term in raw_terms:
        if term in _RELEVANCE_STOPWORDS or term in seen:
            continue
        seen.add(term)
        terms.append(term)
    return terms


def _is_relevant(query: str, result: dict[str, str]) -> bool:
    terms = _query_terms(query)
    if not terms:
        return True
    text_haystack = " ".join(
        [result.get("title", ""), result.get("snippet", "")]
    ).lower()
    url_haystack = (result.get("url", "") or "").lower()

    def _term_matches(term: str) -> bool:
        if term in text_haystack:
            return True
        # AI、deepseek.com 等英文词若出现在 URL 中，要求词边界，避免 "baidu" 命中 "ai"。
        if re.fullmatch(r"[a-z0-9_.+#-]+", term):
            pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
            return bool(re.search(pattern, url_haystack))
        return False

    matched = [term for term in terms if _term_matches(term)]
    required = max(1, min(3, int(len(terms) * 0.34 + 0.999)))
    if len(matched) < required:
        return False

    # 纯数字/日期词（如 2026、12）不能单独证明相关性。
    # 对于“2026年12月 AI 新闻”这类查询，至少要命中一个非数字查询词。
    content_terms = [term for term in terms if not re.fullmatch(r"[\d.]+", term)]
    if content_terms:
        return any(term in matched for term in content_terms)
    return True


def _parse_rss_date(value: str | None) -> str:
    if not value:
        return ""
    try:
        dt = parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OverflowError):
        return value.strip()


def _dedupe_key(result: dict[str, str]) -> str:
    # 同一 URL 的不同标题（例如带空格/省略号的版本）应视为同一来源。
    return canonical_url(result.get("url", ""))


def _valid_http_url(url: str) -> bool:
    try:
        p = urlsplit(url)
    except ValueError:
        return False
    return p.scheme in {"http", "https"} and bool(p.hostname) and not p.username


def _assert_public_url(url: str) -> None:
    """阻止 SSRF：只允许公网 HTTP(S) 地址。"""

    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise FetchError("URL 格式不正确。") from exc
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise FetchError("只支持读取 http/https 网页。")
    if parts.username or parts.password:
        raise FetchError("不支持带用户名或密码的 URL。")
    if port not in (None, 80, 443):
        raise FetchError("为安全起见，只允许 80/443 端口的公网网页。")

    host = parts.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise FetchError("不允许读取本机或内网地址。")

    try:
        infos = socket.getaddrinfo(host, port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FetchError(f"域名解析失败：{host}") from exc
    if not infos:
        raise FetchError(f"域名没有可用地址：{host}")

    for info in infos:
        ip_text = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError as exc:
            raise FetchError("域名解析结果异常。") from exc
        if not ip.is_global:
            raise FetchError("不允许读取本机、内网或保留地址。")


@dataclass
class FetchResult:
    url: str
    final_url: str
    title: str
    content: str
    description: str = ""
    published: str = ""
    truncated: bool = False
    redirected: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "final_url": self.final_url,
            "title": self.title,
            "description": self.description,
            "published": self.published,
            "content": self.content,
            "truncated": self.truncated,
            "redirected": self.redirected,
        }


class SearchClient:
    """带短时缓存的搜索与网页读取客户端。"""

    def __init__(self, timeout: float = 16.0, search_ttl: int = 180, fetch_ttl: int = 600) -> None:
        self.timeout = timeout
        self.search_ttl = search_ttl
        self.fetch_ttl = fetch_ttl
        self.session = requests.Session()
        self.session.headers.update(COMMON_HEADERS)
        self._lock = threading.RLock()
        self._search_cache: OrderedDict[tuple[str, int], tuple[float, list[dict[str, str]]]] = OrderedDict()
        self._fetch_cache: OrderedDict[str, tuple[float, FetchResult]] = OrderedDict()
        self._redirect_cache: OrderedDict[str, str] = OrderedDict()

    # ------------------------------------------------------------------ 搜索
    def search(self, query: str, count: int = 5) -> list[dict[str, str]]:
        query = re.sub(r"\s+", " ", (query or "")).strip()
        if not query:
            raise SearchError("搜索关键词不能为空。")
        if len(query) > 300:
            query = query[:300]
        try:
            count = max(1, min(int(count or 5), 8))
        except (TypeError, ValueError):
            count = 5

        cache_key = (query, count)
        with self._lock:
            hit = self._search_cache.get(cache_key)
            if hit and time.time() - hit[0] < self.search_ttl:
                return [dict(item) for item in hit[1]]

        # 中文查询优先 360；英文查询优先 Bing。两个引擎都请求，互为备份。
        provider_order: list[tuple[str, Callable[[str, int], list[dict[str, str]]]]] = (
            [("360", self._search_so), ("Bing", self._search_bing)]
            if has_cjk(query)
            else [("Bing", self._search_bing), ("360", self._search_so)]
        )

        results_by_provider: dict[str, list[dict[str, str]]] = {}
        errors: list[str] = []
        candidate_count = min(12, max(count + 4, 8))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {
                pool.submit(func, query, candidate_count): name
                for name, func in provider_order
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    raw_results = future.result()
                    filtered = [item for item in raw_results if _is_relevant(query, item)]
                    if filtered:
                        results_by_provider[name] = filtered
                    else:
                        errors.append(f"{name}: 返回的结果与查询相关性不足")
                except Exception as exc:  # 一个引擎失败时继续用另一个
                    errors.append(f"{name}: {exc}")

        ordered_names = [name for name, _ in provider_order if name in results_by_provider]
        merged: list[dict[str, str]] = []
        seen: set[str] = set()
        cursor = 0
        while len(merged) < count and ordered_names:
            added = False
            for name in ordered_names:
                items = results_by_provider.get(name, [])
                if cursor < len(items):
                    item = items[cursor]
                    key = _dedupe_key(item)
                    if key not in seen:
                        seen.add(key)
                        merged.append(item)
                        added = True
                        if len(merged) >= count:
                            break
            if not added:
                # 某一个来源已经耗尽时继续从另一个来源补齐
                exhausted = all(cursor >= len(results_by_provider.get(n, [])) for n in ordered_names)
                if exhausted:
                    break
            cursor += 1

        if not merged:
            detail = "；".join(errors) if errors else "两个搜索引擎均未返回结果"
            raise SearchError(f"没有搜到可用结果（{detail}）。可以换一个更具体的关键词重试。")

        with self._lock:
            self._search_cache[cache_key] = (time.time(), merged)
            self._search_cache.move_to_end(cache_key)
            while len(self._search_cache) > 120:
                self._search_cache.popitem(last=False)
        return [dict(item) for item in merged]

    def _search_bing(self, query: str, count: int) -> list[dict[str, str]]:
        params = {"format": "rss", "q": query, "mkt": "zh-CN", "cc": "CN"}
        resp = self.session.get("https://www.bing.com/search", params=params, timeout=self.timeout)
        if resp.status_code != 200:
            raise SearchError(f"Bing 返回 HTTP {resp.status_code}")
        try:
            root = ET.fromstring(resp.content)
        except ET.ParseError as exc:
            raise SearchError("Bing RSS 返回格式异常") from exc

        results: list[dict[str, str]] = []
        for item in root.findall(".//item"):
            title = strip_html(item.findtext("title"))
            url = (item.findtext("link") or "").strip()
            if not title or not _valid_http_url(url):
                continue
            results.append(
                {
                    "title": title[:240],
                    "url": url,
                    "snippet": strip_html(item.findtext("description"))[:700],
                    "published": _parse_rss_date(item.findtext("pubDate")),
                    "provider": "Bing RSS",
                }
            )
            if len(results) >= count:
                break
        if not results:
            raise SearchError("Bing 没有返回结果")
        return results

    def _search_so(self, query: str, count: int) -> list[dict[str, str]]:
        resp = self.session.get("https://www.so.com/s", params={"q": query}, timeout=self.timeout)
        if resp.status_code != 200:
            raise SearchError(f"360 搜索返回 HTTP {resp.status_code}")
        if "captcha" in resp.url.lower():
            raise SearchError("360 搜索触发了验证码")
        soup = BeautifulSoup(resp.text, "html.parser")

        entries: list[dict[str, str]] = []
        for node in soup.select("li.res-list"):
            link = node.select_one("h3 a")
            if not link:
                continue
            title = strip_html(link.get_text(" ", strip=True))
            href = (link.get("href") or "").strip()
            if not title or not href:
                continue
            desc_node = node.select_one(".res-desc") or node.select_one("p")
            snippet = strip_html(desc_node.get_text(" ", strip=True) if desc_node else "")
            if not snippet:
                # 部分结构化卡片（如实时行情）没有 .res-desc，从卡片文本中兜底提取。
                for noise in node.select("style,script"):
                    noise.decompose()
                snippet = strip_html(node.get_text(" ", strip=True))
            snippet = re.sub(r"\s*反馈\s*$", "", snippet)
            entries.append(
                {
                    "title": title[:240],
                    "url": href,
                    "snippet": snippet[:700],
                    "published": "",
                    "provider": "360 搜索",
                }
            )
            if len(entries) >= count * 2:
                break

        if not entries:
            raise SearchError("360 搜索没有返回结果")

        need_resolve = [e for e in entries if "so.com/link" in e["url"]]
        if need_resolve:
            with ThreadPoolExecutor(max_workers=min(8, len(need_resolve))) as pool:
                future_map = {
                    pool.submit(self._resolve_so_redirect, entry["url"]): entry
                    for entry in need_resolve
                }
                for future in as_completed(future_map):
                    entry = future_map[future]
                    try:
                        target = future.result()
                    except Exception:
                        target = ""
                    if target:
                        entry["url"] = target
                    else:
                        entry["url"] = ""  # 解析失败的结果不返回，避免把用户送到跳转页

        cleaned: list[dict[str, str]] = []
        for entry in entries:
            if not _valid_http_url(entry["url"]):
                continue
            cleaned.append(entry)
            if len(cleaned) >= count:
                break
        if not cleaned:
            raise SearchError("360 搜索结果链接解析失败")
        return cleaned

    def _resolve_so_redirect(self, url: str) -> str:
        with self._lock:
            cached = self._redirect_cache.get(url)
            if cached:
                self._redirect_cache.move_to_end(url)
                return cached

        target = ""
        try:
            resp = requests.get(
                url,
                headers=COMMON_HEADERS,
                timeout=min(10.0, self.timeout),
                allow_redirects=False,
            )
            if resp.status_code in {301, 302, 303, 307, 308}:
                target = urljoin(url, resp.headers.get("location", ""))
            else:
                text = resp.text
                match = re.search(r'window\.location\.replace\((["\'])(.*?)\1\)', text, flags=re.S)
                if not match:
                    match = re.search(
                        r'<meta[^>]+http-equiv=["\']?refresh["\']?[^>]+content=["\'][^"\']*url=([^"\']+)',
                        text,
                        flags=re.I,
                    )
                if match:
                    target = match.group(2) if match.lastindex and match.lastindex >= 2 else match.group(1)
                else:
                    match = re.search(r'https?://[^\s"\'<>\\]+', text)
                    if match:
                        target = match.group(0)
            target = html.unescape(target).replace("\\/", "/")
        except requests.RequestException:
            target = ""

        if not _valid_http_url(target):
            return ""
        with self._lock:
            self._redirect_cache[url] = target
            self._redirect_cache.move_to_end(url)
            while len(self._redirect_cache) > 400:
                self._redirect_cache.popitem(last=False)
        return target

    # ------------------------------------------------------------------ 网页读取
    def fetch(self, url: str) -> FetchResult:
        url = (url or "").strip()
        key = canonical_url(url)
        with self._lock:
            hit = self._fetch_cache.get(key)
            if hit and time.time() - hit[0] < self.fetch_ttl:
                self._fetch_cache.move_to_end(key)
                return hit[1]

        current = url
        final_resp: requests.Response | None = None
        raw = b""
        truncated = False
        redirected = False
        charset = ""
        content_type = ""

        for _ in range(6):
            _assert_public_url(current)
            try:
                resp = self.session.get(
                    current,
                    headers={**COMMON_HEADERS, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5"},
                    timeout=(8, self.timeout),
                    allow_redirects=False,
                    stream=True,
                )
            except requests.Timeout as exc:
                raise FetchError("网页读取超时。") from exc
            except requests.RequestException as exc:
                raise FetchError(f"网页读取失败：{exc}") from exc

            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("location", "")
                resp.close()
                if not location:
                    raise FetchError("网页重定向缺少目标地址。")
                current = urljoin(current, location)
                redirected = True
                continue
            final_resp = resp
            break

        if final_resp is None:
            raise FetchError("网页重定向次数过多。")

        try:
            if final_resp.status_code >= 400:
                raise FetchError(f"网页返回 HTTP {final_resp.status_code}（站点可能拒绝访问）。")
            content_type = (final_resp.headers.get("content-type") or "").lower()
            if "application/pdf" in content_type:
                raise FetchError("该链接是 PDF 文件，当前只支持读取 HTML/文本网页。")
            if not any(t in content_type for t in ("text/html", "application/xhtml", "text/plain", "application/json")):
                if content_type:
                    raise FetchError(f"不支持的内容类型：{content_type.split(';')[0]}")
            buffer = bytearray()
            for chunk in final_resp.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                buffer.extend(chunk)
                if len(buffer) >= MAX_FETCH_BYTES:
                    truncated = True
                    break
            raw = bytes(buffer[:MAX_FETCH_BYTES])
            charset = final_resp.encoding or ""
            if not charset or charset.lower() in {"iso-8859-1", "latin-1"}:
                try:
                    charset = final_resp.apparent_encoding or "utf-8"
                except Exception:
                    charset = "utf-8"
        finally:
            final_resp.close()

        try:
            text = raw.decode(charset or "utf-8", errors="replace")
        except (LookupError, UnicodeError):
            text = raw.decode("utf-8", errors="replace")

        if "text/plain" in content_type:
            title = urlsplit(current).hostname or "网页"
            content = re.sub(r"[ \t]+", " ", text).strip()
            return self._remember_fetch(
                key,
                FetchResult(
                    url=url,
                    final_url=current,
                    title=title,
                    content=content[:MAX_PAGE_CHARS],
                    truncated=truncated or len(content) > MAX_PAGE_CHARS,
                    redirected=redirected,
                ),
            )

        soup = BeautifulSoup(text, "html.parser")
        title = self._extract_title(soup)
        description = self._extract_meta(soup, ["description", "og:description", "twitter:description"])[:600]
        published = self._extract_published(soup)

        for tag in soup(["script", "style", "noscript", "svg", "canvas", "iframe", "form", "button", "input"]):
            tag.decompose()
        for tag in soup(["nav", "footer", "header", "aside"]):
            # 只有当存在更像正文的容器时才删除这些结构块；否则保留，以免误删文章主体。
            if soup.find("article") or soup.find("main"):
                tag.decompose()

        root = soup.find("article") or soup.find("main") or soup.body or soup
        lines: list[str] = []
        for line in root.get_text("\n", strip=True).splitlines():
            line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
            if not line:
                continue
            lines.append(line)

        content = "\n".join(lines)
        content = re.sub(r"\n{3,}", "\n\n", content).strip()
        truncated = truncated or len(content) > MAX_PAGE_CHARS
        content = content[:MAX_PAGE_CHARS]

        if len(content) < 60:
            content = "（页面正文过短，可能依赖 JavaScript 渲染，或站点限制了访问。建议改用搜索结果摘要或其他来源。）"

        result = FetchResult(
            url=url,
            final_url=current,
            title=title or (urlsplit(current).hostname or "网页"),
            description=description,
            published=published,
            content=content,
            truncated=truncated,
            redirected=redirected,
        )
        return self._remember_fetch(key, result)

    def _remember_fetch(self, key: str, result: FetchResult) -> FetchResult:
        with self._lock:
            self._fetch_cache[key] = (time.time(), result)
            self._fetch_cache.move_to_end(key)
            while len(self._fetch_cache) > 100:
                self._fetch_cache.popitem(last=False)
        return result

    @staticmethod
    def _extract_title(soup: BeautifulSoup) -> str:
        meta = soup.find("meta", attrs={"property": "og:title"}) or soup.find(
            "meta", attrs={"name": "twitter:title"}
        )
        if meta and meta.get("content"):
            return strip_html(meta["content"])[:240]
        if soup.title and soup.title.string:
            return strip_html(soup.title.string)[:240]
        h1 = soup.find("h1")
        return strip_html(h1.get_text(" ", strip=True))[:240] if h1 else ""

    @staticmethod
    def _extract_meta(soup: BeautifulSoup, names: Iterable[str]) -> str:
        for name in names:
            node = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"property": name})
            if node and node.get("content"):
                return strip_html(node["content"])
        return ""

    @staticmethod
    def _extract_published(soup: BeautifulSoup) -> str:
        for attrs in (
            {"property": "article:published_time"},
            {"name": "pubdate"},
            {"name": "publishdate"},
            {"name": "date"},
            {"itemprop": "datePublished"},
        ):
            node = soup.find("meta", attrs=attrs)
            if node and node.get("content"):
                return str(node["content"])[:40]
        time_node = soup.find("time")
        if time_node and time_node.get("datetime"):
            return str(time_node["datetime"])[:40]
        return ""


__all__ = [
    "SearchClient",
    "SearchError",
    "FetchError",
    "FetchResult",
    "canonical_url",
    "strip_html",
    "has_cjk",
]
