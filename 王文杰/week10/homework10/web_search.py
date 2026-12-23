"""
DeepSeek 网页搜索 / 抓取客户端。

用的接口（不是 chat 里的服务端联网工具）：
    POST https://api.deepseek.com/v1/tools/search
      body: {query(1~128字符), count(1~50), ori_question, need_content}
    POST https://api.deepseek.com/v1/tools/fetch
      body: {url}  返回 {title, content}

计费：成功请求 5 元 / 1000 次；失败、空结果、超时不计费。
限速：Search 100 QPS，Fetch 25 QPS。

依赖：requests
"""

from __future__ import annotations

import os
import time

import requests

BASE_URL = "https://api.deepseek.com"
SEARCH_PATH = "/v1/tools/search"
FETCH_PATH = "/v1/tools/fetch"
PRICE_PER_1000 = 5.0


class WebSearchError(RuntimeError):
    """搜索/抓取失败。带状态码与可读原因，上层据此决定换词还是直接答。"""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def explain_http_error(status: int, body) -> WebSearchError:
    if isinstance(body, dict):
        err = body.get("error") or {}
        detail = err.get("message") or str(body)[:300]
    else:
        detail = str(body)[:300]
    hints = {
        400: "请求不合法：检查 query 长度（1~128 字符）、count（1~50）。",
        401: "鉴权失败：检查 API Key 是否写错或带了空格。",
        402: "余额不足：先充值。",
        403: "被安全策略拒绝（Fetch 常见）：换一个来源。",
        404: "没抓到可用网页：URL 失效或被站点拦截。",
        408: "读请求体超时：稍后重试。",
        429: "触发限速（Search 100 / Fetch 25 QPS）：稍后重试。",
        500: "服务端内部错误：可重试。",
        504: "下游超时：可重试。",
    }
    hint = hints.get(status, "未知错误，先看原始信息。")
    return WebSearchError(
        f"HTTP {status}：{hint}\n  服务端原文：{detail}",
        status=status, retryable=status in (408, 429, 500, 502, 503, 504),
    )


class WebSearchClient:
    def __init__(self, *, timeout: float = 25.0, max_retries: int = 2):
        self.base_url = BASE_URL
        self.api_key = _env("DEEPSEEK_SEARCH_API_KEY") or _env("DEEPSEEK_API_KEY") \
            or _env("LLM_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.stats = {"search_ok": 0, "fetch_ok": 0}   # 成功请求计数，用来算钱

    def search(self, query: str, count: int = 5, need_content: bool = False,
               ori_question: str | None = None) -> dict:
        query = (query or "").strip()
        if not query:
            raise WebSearchError("query 不能为空")
        if len(query) > 128:
            # 不截断：截断会悄悄改变检索意图，宁可让模型拆成两个短查询
            raise WebSearchError(f"query 太长（{len(query)} 字符，上限 128），请拆短。")
        count = max(1, min(int(count or 5), 50))

        payload = {"query": query, "count": count, "need_content": bool(need_content)}
        if ori_question:
            payload["ori_question"] = ori_question[:128]
        data = self._post(SEARCH_PATH, payload)

        results = []
        for r in data.get("results") or []:
            results.append({
                "title": (r.get("title") or "").strip(),
                "url": (r.get("url") or "").strip(),
                "summary": (r.get("summary") or r.get("snippet") or "").strip(),
                "date": r.get("date") or "",
                "site": r.get("site_name") or "",
            })
        if results:
            self.stats["search_ok"] += 1
        return {"query": query, "results": results}

    def fetch(self, url: str, max_chars: int = 6000) -> dict:
        url = (url or "").strip()
        if not url:
            raise WebSearchError("url 不能为空")
        data = self._post(FETCH_PATH, {"url": url})
        content = data.get("content") or ""
        if content:
            self.stats["fetch_ok"] += 1
        return {
            "url": url,
            "title": data.get("title") or "",
            "chars": len(content),
            "truncated": len(content) > max_chars,
            "content": content[:max_chars],   # 一次抓几万字会把上下文顶满
        }

    def _post(self, path: str, payload: dict) -> dict:
        if not self.api_key:
            raise WebSearchError(
                "没有 API Key：请设置 DEEPSEEK_API_KEY（或 LLM_API_KEY）环境变量。")

        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(url, headers=headers, json=payload, timeout=self.timeout)
            except requests.exceptions.SSLError as e:
                # 内网 HTTPS 代理会报证书校验失败。正确做法：换直连网络，或让 IT 提供根证书
                # 后设 REQUESTS_CA_BUNDLE。不要 verify=False —— 等于把 Key 明文送出去。
                raise WebSearchError(
                    "TLS 证书校验失败（可能被网络代理拦截）。换直连网络，"
                    f"或设 REQUESTS_CA_BUNDLE=根证书路径。\n  原始错误：{e}") from e
            except requests.exceptions.Timeout as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(1.2 ** attempt)
                    continue
                raise WebSearchError(f"请求超时（{self.timeout}s），重试仍失败。") from e
            except requests.exceptions.RequestException as e:
                raise WebSearchError(f"网络错误：{type(e).__name__}: {e}") from e

            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as e:
                    raise WebSearchError(f"返回体不是合法 JSON：{resp.text[:200]}") from e

            try:
                body = resp.json()
            except ValueError:
                body = resp.text[:400]
            error = explain_http_error(resp.status_code, body)
            if error.retryable and attempt < self.max_retries:
                last_error = error
                time.sleep(1.2 ** attempt)
                continue
            raise error

        raise WebSearchError(f"重试耗尽：{last_error}")


# ── 给模型看的文本格式 ────────────────────────────────────────────────────────

def format_results_for_model(result: dict, max_summary: int = 700) -> str:
    rows = result.get("results") or []
    if not rows:
        return (f"搜索「{result.get('query', '')}」没有返回结果。\n"
                "建议：换更短的关键词、改用英文、或去掉太具体的限定词再试。")
    lines = [f"搜索「{result.get('query', '')}」返回 {len(rows)} 条："]
    for i, r in enumerate(rows, start=1):
        meta = " —— ".join(x for x in [r.get("site") or "", r.get("date") or ""] if x)
        lines.append(f"\n[{i}] {r.get('title', '')}" + (f"（{meta}）" if meta else ""))
        lines.append(f"    URL: {r.get('url', '')}")
        summary = (r.get("summary") or "").strip()
        if summary:
            lines.append(f"    摘要: {summary[:max_summary]}")
    return "\n".join(lines)


def format_fetch_for_model(page: dict, max_chars: int = 3000) -> str:
    if not page.get("content"):
        return (f"抓取 {page.get('url', '')} 没有得到正文（可能需要登录、被拦截，"
                "或没有可提取内容）。换一个来源再试。")
    head = f"已抓取：{page.get('title') or page.get('url')}\nURL: {page.get('url')}\n"
    if page.get("truncated"):
        head += f"（原文 {page.get('chars')} 字，已截断到前 {max_chars} 字）\n"
    return head + "\n正文：\n" + page["content"][:max_chars]


def estimate_cost(stats: dict) -> float:
    """按成功请求次数估算花费（失败、无结果不计费）。"""
    return round((stats.get("search_ok", 0) + stats.get("fetch_ok", 0))
                 * PRICE_PER_1000 / 1000, 4)
