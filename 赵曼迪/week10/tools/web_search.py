"""
联网检索工具：把「网页搜索」包装成 Agent 可调用的形态。

设计目标（与 knowledge/ 那套本地 RAG 保持同一套规范）：
  1. 返回给模型的内容必须带「标题 / 站点 / 日期 / URL」——否则它只能编一个出处；
  2. 「搜不到」(empty) 与「接口坏了」(exec_error) 必须分开措辞；
  3. 永不抛异常，失败也要变成结构化结果（registry.dispatch 的契约）；
  4. 多 provider 可插拔，换搜索源不改调用方。

四个 provider：
  tavily   官方 API，专为 LLM 设计，能直接给清洗后的正文（推荐，需 Key）
  serper   Google 结果，需 Key
  bing     抓 Bing 结果页（零 Key，容易碎，只适合演示）
  searxng  自建/公共实例，零 Key，可控（需给 base_url）

环境变量：
  TAVILY_API_KEY     tavily 用
  SERPER_API_KEY     serper 用
  SEARXNG_BASE_URL   searxng 用，如 http://127.0.0.1:8080
  WEB_SEARCH_PROVIDER  默认 provider（默认 bing，零 Key 可跑）

自测（不需要任何 Key）：
  python tools/web_search.py --query "DeepSeek 最新模型" --provider bing
  python tools/web_search.py --query "..." --provider bing --top_k 3 --json
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import time
import urllib.parse
from pathlib import Path

import requests

DEFAULT_PROVIDER = os.getenv("WEB_SEARCH_PROVIDER", "").strip().lower()
TIMEOUT = 12
MAX_SNIPPET = 500          # 每条摘要最多多少字（进上下文，必须受控）
CACHE_TTL = 600            # 10 分钟内同一 query 直接复用，避免重复花钱
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "web_search"


def pick_provider(explicit: str = "") -> str:
    """决定用哪个检索源。

    优先级：
      1. 调用方显式传的 provider
      2. 环境变量 WEB_SEARCH_PROVIDER（强制）
      3. 有 TAVILY_API_KEY → tavily
      4. 有 SERPER_API_KEY → serper
      5. 有 SEARXNG_BASE_URL → searxng
      6. 都没有 → bing（零 Key 兜底）

    这样「只设了 Key、没设 provider」也能自动生效，不会出现
    「明明配了 Tavily Key，却一直在用 Bing」的困惑。
    """
    if explicit:
        return explicit.strip().lower()
    if DEFAULT_PROVIDER:
        return DEFAULT_PROVIDER
    if os.getenv("TAVILY_API_KEY", "").strip():
        return "tavily"
    if os.getenv("BOCHA_API_KEY", "").strip():
        return "bocha"
    if os.getenv("SERPER_API_KEY", "").strip():
        return "serper"
    if os.getenv("SEARXNG_BASE_URL", "").strip():
        return "searxng"
    return "bing"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


# ---------------------------------------------------------------- 工具函数

def _clean(text: str) -> str:
    """去标签、还原实体、压空白。"""
    text = re.sub(r"<script.*?</script>", " ", text or "", flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _site(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).netloc
    except Exception:
        return ""


def _cache_path(key: str) -> Path:
    return CACHE_DIR / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] + ".json")


def _cache_get(key: str):
    p = _cache_path(key)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        if time.time() - payload.get("ts", 0) > CACHE_TTL:
            return None
        return payload.get("items")
    except Exception:
        return None


def _cache_put(key: str, items: list[dict]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(key).write_text(
            json.dumps({"ts": time.time(), "items": items}, ensure_ascii=False),
            encoding="utf-8")
    except Exception:
        pass          # 缓存失败不影响主流程


# ---------------------------------------------------------------- providers
# 统一返回：list[{"title","url","site","date","snippet","content"(可选)}]

def _tavily(query: str, top_k: int) -> list[dict]:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise RuntimeError("缺少 TAVILY_API_KEY（https://tavily.com 免费领取）")
    resp = requests.post("https://api.tavily.com/search", timeout=TIMEOUT, json={
        "api_key": key,
        "query": query,
        "max_results": top_k,
        "search_depth": "basic",
        "include_raw_content": True,     # 要正文：摘要往往不够回答问题
        "include_answer": False,
    })
    resp.raise_for_status()
    data = resp.json()
    out = []
    for r in (data.get("results") or [])[:top_k]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "url": r.get("url") or "",
            "site": _site(r.get("url") or ""),
            "date": (r.get("published_date") or "")[:10],
            "snippet": _clean(r.get("content") or "")[:MAX_SNIPPET],
            "content": _clean(r.get("raw_content") or ""),
        })
    return out


def _serper(query: str, top_k: int) -> list[dict]:
    key = os.getenv("SERPER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("缺少 SERPER_API_KEY（https://serper.dev 免费领取）")
    resp = requests.post("https://google.serper.dev/search", timeout=TIMEOUT,
                         headers={"X-API-KEY": key, "Content-Type": "application/json"},
                         json={"q": query, "num": top_k})
    resp.raise_for_status()
    data = resp.json()
    out = []
    for r in (data.get("organic") or [])[:top_k]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "url": r.get("link") or "",
            "site": _site(r.get("link") or ""),
            "date": (r.get("date") or "")[:10],
            "snippet": _clean(r.get("snippet") or "")[:MAX_SNIPPET],
            "content": "",
        })
    return out


_BING_ITEM = re.compile(r'<li class="b_algo".*?</li>', re.S)


def _bing(query: str, top_k: int) -> list[dict]:
    """抓 Bing 结果页。零 Key，靠解析 HTML，容易随改版失效——只用于演示。"""
    url = "https://cn.bing.com/search?q=" + urllib.parse.quote(query)
    resp = requests.get(url, timeout=TIMEOUT,
                        headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"})
    resp.raise_for_status()
    out = []
    for block in _BING_ITEM.findall(resp.text):
        m = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        link, title = m.group(1), _clean(m.group(2))
        cap = re.search(r'<p[^>]*>(.*?)</p>', block, re.S) or \
              re.search(r'class="b_caption".*?<div[^>]*>(.*?)</div>', block, re.S)
        snippet = _clean(cap.group(1)) if cap else ""
        date = ""
        dm = re.search(r'(\d{4})[-年/](\d{1,2})[-月/](\d{1,2})', block)
        if dm:
            date = f"{dm.group(1)}-{int(dm.group(2)):02d}-{int(dm.group(3)):02d}"
        out.append({
            "title": title, "url": link, "site": _site(link),
            "date": date, "snippet": snippet[:MAX_SNIPPET], "content": "",
        })
        if len(out) >= top_k:
            break
    return out


def _searxng(query: str, top_k: int) -> list[dict]:
    base = os.getenv("SEARXNG_BASE_URL", "").strip().rstrip("/")
    if not base:
        raise RuntimeError("缺少 SEARXNG_BASE_URL（自建实例地址，如 http://127.0.0.1:8080）")
    resp = requests.get(f"{base}/search", timeout=TIMEOUT,
                        headers={"User-Agent": UA},
                        params={"q": query, "format": "json", "language": "zh-CN"})
    resp.raise_for_status()
    out = []
    for r in (resp.json().get("results") or [])[:top_k]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "url": r.get("url") or "",
            "site": _site(r.get("url") or ""),
            "date": (r.get("publishedDate") or "")[:10],
            "snippet": _clean(r.get("content") or "")[:MAX_SNIPPET],
            "content": "",
        })
    return out


def _bocha(query: str, top_k: int) -> list[dict]:
    """博查（Bocha）Web Search API —— 国内可直连、支持支付宝按次付费。

    文档：https://docs.bocha.cn/
    请求：POST https://api.bochaai.com/v1/web-search，Bearer 鉴权
    返回：data.webPages.value[]，每项带 name / url / snippet / summary / siteName / datePublished
    """
    key = os.getenv("BOCHA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("缺少 BOCHA_API_KEY（https://bochaai.com 注册，免费送 1000 次）")

    resp = requests.post(
        os.getenv("BOCHA_BASE_URL", "https://api.bochaai.com").rstrip("/") + "/v1/web-search",
        timeout=TIMEOUT,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"query": query, "count": max(1, min(top_k, 10)),
              "summary": True, "freshness": "noLimit"},
    )
    if resp.status_code in (401, 403):
        # 401 = Key 不对；403 常见于「余额/套餐用尽」，两者都别当成「搜不到」
        raise RuntimeError(f"博查返回 HTTP {resp.status_code}："
                           f"Key 无效、或余额/套餐已用尽（去控制台看用量）")
    resp.raise_for_status()

    payload = resp.json()
    if isinstance(payload, dict) and payload.get("code") not in (None, 200, "200"):
        raise RuntimeError(f"博查返回错误 code={payload.get('code')}：{payload.get('msg')}")

    data = (payload.get("data") or {}) if isinstance(payload, dict) else {}
    items = (((data.get("webPages") or {}).get("value")) or data.get("value")
             or payload.get("data") or [])
    if not isinstance(items, list):
        items = []

    out = []
    for r in items[:top_k]:
        if not isinstance(r, dict):
            continue
        # 字段映射按官方文档（docs.bocha.cn/api-reference/web-search）：
        #   name=标题  url  displayUrl  snippet=短摘要  summary=完整摘要
        #   siteName   datePublished（ISO 时间，取前 10 位当日期）
        raw_title = (r.get("name") or "").strip()
        title = _clean(raw_title)
        if len(title) > 80:                       # 有些页面把长描述塞进 name
            title = title[:80] + "…"
        snippet = _clean((r.get("summary") or r.get("snippet") or "").strip())
        out.append({
            "title": title or _site(r.get("url") or ""),
            "url": r.get("url") or "",
            "site": r.get("siteName") or _site(r.get("url") or ""),
            "date": (r.get("datePublished") or "")[:10],
            "snippet": snippet[:MAX_SNIPPET],
            "content": _clean((r.get("summary") or "").strip()),
        })
    return out


PROVIDERS = {"tavily": _tavily, "serper": _serper, "bing": _bing,
             "searxng": _searxng, "bocha": _bocha}


# ---------------------------------------------------------------- 工具入口

def web_search(query: str, top_k: int = 5, provider: str = "",
               with_content: bool = False) -> dict:
    """
    联网检索。返回 Agent 统一契约的字典。

    query        检索词。建议只写「要查什么」，不要写成整句客套话。
    top_k        返回条数，1~10（默认 5）。条数越多上下文越长。
    provider     搜索源：tavily / serper / bing / searxng（默认取环境变量）
    with_content 是否把正文一并带进 content（tavily 才有；其它源为空）
    """
    started = time.perf_counter()

    def _elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    def _fail(content: str, etype: str = "exec_error") -> dict:
        return {"ok": False, "content": content, "error_type": etype,
                "latency_ms": _elapsed(), "data": None}

    q = (query or "").strip()
    if not q:
        return _fail("【参数错误】query 不能为空。正确写法示例：query=\"DeepSeek 最新模型 发布\"", "param")

    try:
        k = max(1, min(int(top_k or 5), 10))
    except (TypeError, ValueError):
        return _fail(f"【参数错误】top_k 应为 1~10 的整数，收到 {top_k!r}。示例：top_k=5", "param")

    name = pick_provider(provider)
    if name not in PROVIDERS:
        return _fail(f"【参数错误】provider 必须是 {'/'.join(PROVIDERS)} 之一，收到 {name!r}", "param")

    key = f"{name}|{q}|{k}|{int(with_content)}"
    items = _cache_get(key)
    cached = items is not None

    if not cached:
        try:
            items = PROVIDERS[name](q, k)
        except RuntimeError as e:                    # 缺 Key 等配置问题
            return _fail(f"【检索工具不可用】{e}", "exec_error")
        except requests.Timeout:
            return _fail(f"【网页检索·调用失败】{name} 接口超时（>{TIMEOUT}s）。"
                         f"可换 provider 或稍后重试；不要据此编造结果。", "timeout")
        except requests.HTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", "?")
            return _fail(f"【网页检索·调用失败】{name} 返回 HTTP {code}。"
                         f"可能是 Key 无效/额度用尽/被限频；不代表「网上没有」。", "exec_error")
        except Exception as e:
            return _fail(f"【网页检索·调用失败】{name}: {type(e).__name__}: {e}", "exec_error")
        _cache_put(key, items)

    if not items:
        return {"ok": True, "error_type": "empty", "latency_ms": _elapsed(),
                "content": (f"【网页检索·无结果】“{q}”在 {name} 上没有检索到结果。\n"
                            f"可能原因：词太窄/太具体；或该引擎对这类查询没有收录。\n"
                            f"下一步：换更短更通用的关键词重试一次；仍没有就如实告诉用户查不到，"
                            f"不要用记忆补。"),
                "data": {"results": [], "provider": name, "query": q}}

    lines = [f"【网页检索】「{q}」找到 {len(items)} 条（来源：{name}，"
             f"抓取时间：{time.strftime('%Y-%m-%d %H:%M')}{'，缓存' if cached else ''}）"]
    for i, it in enumerate(items, 1):
        head = f"[{i}] {it['title']}（{it['site']}{('，' + it['date']) if it['date'] else ''}）"
        lines.append(head)
        if it.get("snippet"):
            lines.append("    " + it["snippet"])
        if with_content and it.get("content"):
            lines.append("    正文节选：" + it["content"][:1200])
        lines.append("    链接：" + it["url"])
    lines.append("引用规则：必须写明「站点 + 日期 + 链接」；不要编造链接，"
                 "也不要引用上面没出现过的网址。")

    return {"ok": True, "error_type": None, "latency_ms": _elapsed(),
            "content": "\n".join(lines),
            "data": {"results": items, "provider": name, "query": q,
                     "cached": cached}}


# ---------------------------------------------------------------- CLI

def main() -> int:
    ap = argparse.ArgumentParser(description="联网检索自测（无需 Key 也能跑 --provider bing）")
    ap.add_argument("--query", required=True)
    ap.add_argument("--provider", default="",
                    choices=list(PROVIDERS))
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--with_content", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    r = web_search(args.query, top_k=args.top_k, provider=args.provider,
                   with_content=args.with_content)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(r["content"])
        print(f"\n[状态] ok={r['ok']} error_type={r['error_type']} "
              f"{r['latency_ms']}ms provider={args.provider}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
