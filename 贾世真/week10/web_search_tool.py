"""Week10 的检索工具：只调用固定搜索 API，不访问模型或网页提供的任意 URL。"""
from __future__ import annotations

import json
import re
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "搜索公开互联网，返回标题、页面链接和搜索摘要。"
            "用于可能变化的事实、需要外部证据或用户明确要求联网的问题；"
            "证据不足时换更具体的关键词或寻找独立来源。"
            "不要用于纯改写、计算或搜索私密资料。只传必要关键词，不传密码、密钥或个人隐私。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "简短而具体的公开搜索关键词"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 5, "description": "结果条数，默认 3"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


class SearchError(Exception):
    """只向 Agent 传递可安全展示的错误，不回显凭据或接口响应正文。"""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def clean_text(value, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", value).split())[:limit]


def decode_search_args(raw: str) -> tuple[str, int]:
    try:
        args = json.loads(raw)
    except (ValueError, TypeError, RecursionError) as exc:
        raise SearchError("工具参数必须是 JSON 对象") from exc
    if not isinstance(args, dict) or args.keys() - {"query", "max_results"}:
        raise SearchError("参数仅允许 query 和 max_results")
    q = args.get("query")
    query = " ".join(q.split()) if isinstance(q, str) else ""
    count = args.get("max_results", 3)
    if not 1 <= len(query) <= 200 or any(ord(ch) < 32 for ch in query):
        raise SearchError("query 须为 1–200 字的公开搜索关键词")
    if type(count) is not int or not 1 <= count <= 5:
        raise SearchError("max_results 须为 1 到 5 的整数")
    return query, count


class TavilySearch:
    URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str):
        if not api_key.strip():
            raise ValueError("缺少 TAVILY_API_KEY")
        self.api_key = api_key.strip()
        self.opener = build_opener(NoRedirect())

    def search(self, query: str, count: int) -> list[dict]:
        payload = {
            "query": query,
            "max_results": count,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
            "auto_parameters": False,
        }
        req = Request(
            self.URL,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=12) as response:
                body = response.read(1_000_001)
            if len(body) > 1_000_000:
                raise SearchError("搜索接口响应超过 1 MB")
            data = json.loads(body)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code in (401, 403):
                detail = "搜索鉴权失败，请检查 TAVILY_API_KEY"
            elif code in (429, 432, 433):
                detail = f"搜索被限流或额度受限，请检查账户（HTTP {code}）"
            else:
                detail = f"搜索服务返回 HTTP {code}"
            raise SearchError(detail) from exc
        except (URLError, TimeoutError, OSError, HTTPException) as exc:
            raise SearchError("搜索网络请求失败或超时") from exc
        except (ValueError, RecursionError) as exc:
            raise SearchError("搜索服务未返回有效 JSON") from exc
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            raise SearchError("搜索接口返回格式异常：缺少结果列表")

        results = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("url"), str):
                continue
            url = row["url"].strip()
            if not url or len(url) > 2048 or any(ch.isspace() or ord(ch) < 32 for ch in url):
                continue
            try:
                parts = urlsplit(url)
                if parts.scheme not in ("https", "http") or not parts.hostname or parts.username is not None:
                    continue
            except ValueError:
                continue
            snippet = clean_text(row.get("content"), 650)
            if snippet:
                results.append({"title": clean_text(row.get("title"), 160) or parts.hostname,
                                "url": parts._replace(fragment="").geturl(), "snippet": snippet})
            if len(results) >= count:
                break
        return results
