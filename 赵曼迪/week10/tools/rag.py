r"""
RAG 工具（联网版）：search_report 只做联网检索。

关键设计：**一次调用可以带多种检索词**（`extra_queries`）。
  为什么需要：网页检索不是向量检索，措辞不同可能召回不到——
  「G20峰会有什么看点」≠「G20 议程 议题」≠「G20 峰会 争议」。
  与其让模型分 3 步各搜一次（3 轮模型往返、上下文翻三倍），
  不如在一次调用里给 2~3 种说法，由本函数合并去重。
  代价仍然只是 N 次搜索 API 调用，但只花 1 轮模型。

与 `D:\AI\week10` 原版的关系：
  工具名（search_report）、参数名（query / company / year / top_k）、
  返回契约（ok / content / error_type / latency_ms / data）**保持不变**，
  只新增了一个可选参数 extra_queries —— 老调用方式完全不受影响。

error_type 取值：None | "param" | "empty" | "timeout" | "exec_error"
"""

from __future__ import annotations

import os
import re
import sys
import time
import urllib.parse
from pathlib import Path

try:                                   # 作为包被 import（registry 就是这么用的）
    from . import web_search
except ImportError:                    # 直接 `python tools/rag.py` 跑时没有包上下文
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools import web_search      # noqa: E402

MAX_QUERIES = 3          # 一次调用最多几种说法（超过的丢弃，防止模型堆十几个）

# 低质/推广稿来源（域名+路径前缀）。命中不丢弃，只「垫底 + 提示」：
# 有些小众主题全网只有这类稿件，直接丢会让结果变空。
LOW_QUALITY_PREFIXES = (
    "mtz.china.com/touzi",     # 中华网「投融资」频道：常见企业/机构推广稿
    "www.china.com/touzi",
)

PER_HOST_QUOTA = 2       # 同一域名最多占几条（保证来源多样）


def _dedupe_query(text: str) -> str:
    """去掉检索词里重复的 token。

    真实案例：模型传 query="古筝 新作品 首演 2026" 且 year="2026"，
    _build_query 拼成 "2026 古筝 新作品 首演 2026" —— 年份出现两次。
    重复 token 会让引擎更偏向「2026 年发布的推广稿」，明显拉低召回质量。
    """
    seen: set[str] = set()
    out: list[str] = []
    for tok in (text or "").split():
        key = tok.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(tok)
    return " ".join(out)


def _is_low_quality(url: str) -> bool:
    u = (url or "").lower()
    u = u.split("://", 1)[-1]
    return any(u.startswith(p) for p in LOW_QUALITY_PREFIXES)


def _host(url: str) -> str:
    try:
        return urllib.parse.urlparse(url or "").netloc.lower()
    except Exception:
        return ""


def _rank_and_diversify(items: list[dict], k: int) -> tuple[list[dict], dict]:
    """排序 + 按域名轮转取样。

    为什么要做：
      实测「古筝 新作品」那次，12 次检索全部命中 mtz.china.com（同一家推广稿频道），
      候选池同质化 → 模型只能得出「查不到」。检索的成本不在次数，在候选池质量。
    做法：
      1. 低质来源垫底（不丢，避免小众主题直接变空）；
      2. 同一域名最多 PER_HOST_QUOTA 条，先轮转取一轮，不够再补。
    """
    good = [it for it in items if not _is_low_quality(it.get("url") or "")]
    low = [it for it in items if _is_low_quality(it.get("url") or "")]
    ordered = good + low

    buckets: dict[str, list[dict]] = {}
    for it in ordered:
        buckets.setdefault(_host(it.get("url") or ""), []).append(it)

    out: list[dict] = []
    # 第一轮：每个域名最多 PER_HOST_QUOTA 条
    for _ in range(PER_HOST_QUOTA):
        for h in list(buckets):
            if buckets[h] and len(out) < k:
                out.append(buckets[h].pop(0))
    # 第二轮：仍不够就放宽配额
    while len(out) < k and any(buckets.values()):
        for h in list(buckets):
            if buckets[h] and len(out) < k:
                out.append(buckets[h].pop(0))

    hosts = [_host(it.get("url") or "") for it in items]
    stats: dict[str, int] = {}
    for h in hosts:
        stats[h] = stats.get(h, 0) + 1
    top_host, top_n = (max(stats.items(), key=lambda kv: kv[1]) if stats else ("", 0))
    info = {
        "domains": stats,
        "distinct_domains": len(stats),
        "top_domain": top_host,
        "top_domain_ratio": round(top_n / len(items), 2) if items else 0.0,
        "low_quality_count": len(low),
        "low_diversity": bool(items) and len(stats) <= 2 and len(items) >= 4,
    }
    return out, info


def _build_query(query: str, company: str, year: str) -> str:
    """把限定条件拼进检索词。

    网页检索没有「元数据过滤」，公司名与年份只能当关键词带进去——
    这一点和本地检索的改写逻辑正好相反（那边是删掉，这边是拼上）。
    """
    parts = []
    if company:
        parts.append(str(company).strip())
    if year:
        parts.append(str(year).strip())
    q = (query or "").strip()
    if q:
        parts.append(q)
    return _dedupe_query(" ".join(p for p in parts if p))


def _dedupe(items: list[dict]) -> list[dict]:
    """按 URL 去重，保留先出现的那条（多个检索词常返回同一篇）。"""
    seen: set[str] = set()
    out: list[dict] = []
    for it in items:
        url = (it.get("url") or "").strip()
        key = url or (it.get("title") or "")
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


MAX_ATTEMPTS = int(os.getenv("SEARCH_MAX_ATTEMPTS", "2"))  # 1=不升级；2=加一轮"主体词"
MIN_ITEMS, MIN_DOMAINS, MIN_COVERAGE = 2, 2, 0.2          # 质量合格线

AUTHORITY_HINTS = (".gov.cn", ".edu.cn", "cninfo.com.cn", "cnki.net",
                   "wanfangdata", "sciencenet", ".org.cn")


def _terms(q: str) -> list[str]:
    """把 query 切成"可匹配的词"。

    中文没有空格，整句会被当成一个词（"民营经济促进法什么时候开始施行"），
    标题里永远匹配不上 → 词覆盖率恒为 0。所以对中文补 2-gram。
    """
    q = (q or "").lower()
    toks = [t for t in re.split(r"[\s,，、；;]+", q) if t]
    out: set[str] = set()
    for t in toks:
        if len(t) < 2:
            continue
        out.add(t)
        if re.search(r"[\u4e00-\u9fff]", t):
            for i in range(len(t) - 1):
                out.add(t[i:i + 2])
    return sorted(out)[:60]


def _coverage(items: list[dict], terms: list[str]) -> float:
    """逐条算「命中词数 / 总词数」，再取平均——比二值命中更能区分相关度。"""
    if not items or not terms:
        return 0.0
    scores = []
    for it in items:
        blob = ((it.get("title") or "") + " " + (it.get("snippet") or "")).lower()
        hit = sum(1 for t in terms if t in blob)
        scores.append(hit / len(terms))
    return round(sum(scores) / len(scores), 2)


def _assess(items: list[dict], query: str) -> dict:
    """结果质量自评（不含任何领域知识，换任何题都成立）。

    四个通用指标：
      n                条数（太少说明召回不足）
      distinct_domains 域名数（太少说明被单一站点垄断）
      term_coverage    query 词在结果里的平均命中比例（相关性的廉价代理）
      authority_ratio  gov/edu/期刊 域名占比（权威度）
    """
    hosts = [_host(it.get("url") or "") for it in items]
    stats: dict[str, int] = {}
    for h in hosts:
        stats[h] = stats.get(h, 0) + 1
    top_host, top_n = (max(stats.items(), key=lambda kv: kv[1]) if stats else ("", 0))

    auth = sum(1 for h in hosts if any(a in h for a in AUTHORITY_HINTS))

    return {
        "n": len(items),
        "distinct_domains": len(stats),
        "top_domain": top_host,
        "top_domain_ratio": round(top_n / len(items), 2) if items else 0.0,
        "low_quality_count": sum(1 for it in items if _is_low_quality(it.get("url") or "")),
        "low_diversity": bool(items) and len(stats) <= 2 and len(items) >= 4,
        "term_coverage": _coverage(items, _terms(query)),
        "authority_ratio": round(auth / len(items), 2) if items else 0.0,
    }


def _poor(info: dict) -> bool:
    """质量不合格 → 触发策略升级。"""
    return (info["n"] < MIN_ITEMS
            or info["distinct_domains"] < MIN_DOMAINS
            or info["term_coverage"] < MIN_COVERAGE)


def _verdict(info: dict) -> str:
    if info["n"] == 0:
        return "无结果"
    if not _poor(info) and info["authority_ratio"] >= 0.3:
        return "较可靠"
    if not _poor(info):
        return "可用"
    return "偏弱"


def _core_query(q: str) -> str:
    """去掉年份/数字，只留主体——升级策略用的"放宽版"检索词。

    中文常写成整句（"民营经济促进法什么时候开始施行"），这时取前 6 个字当主体，
    即"民营经济促进法"。这是通用做法，不含任何领域知识。
    """
    toks = [t for t in re.split(r"\s+", (q or "").strip())
            if t and not re.fullmatch(r"\d{4}年?", t)]
    if len(toks) == 1 and len(toks[0]) > 6:
        return toks[0][:6]
    return " ".join(toks[:3])


def _retrieve_once(queries: list[str], k: int) -> tuple[list[dict], list[str], str]:
    merged: list[dict] = []
    errors: list[str] = []
    prov = ""
    for q in queries:
        r = web_search.web_search(q, top_k=k, provider="", with_content=True)
        if r.get("ok"):
            merged.extend(((r.get("data") or {}).get("results") or []))
            prov = ((r.get("data") or {}).get("provider") or prov)
        else:
            errors.append(f"{q} → {r.get('error_type')}")
    return merged, errors, prov


def search_report(query: str, company: str = "", year: str = "", top_k: int = 5,
                  extra_queries: list[str] | None = None) -> dict:
    """
    联网检索公开网页。

    query         主检索词（写关键词，不要写成整句客套话）
    company       限定公司名（拼进检索词）
    year          限定年份（拼进检索词）
    top_k         最终返回条数 1~10，默认 5
    extra_queries 同一意图的**其它说法**（最多 2 个）。
                  例：主词「G20峰会 看点」，补充「G20 议程」「G20 峰会 争议」。
    """
    started = time.perf_counter()

    def _elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    # ---- ① 组装检索词列表（主词 + 补充说法，去重、限 3 个）
    raw_queries = [_build_query(query, company, year)]
    for q in (extra_queries or []):
        if isinstance(q, str) and q.strip():
            raw_queries.append(_build_query(q, company, year))

    queries: list[str] = []
    for q in raw_queries:
        if q and q not in queries:
            queries.append(q)
    queries = queries[:MAX_QUERIES]

    if not queries:
        return {"ok": False, "error_type": "param", "latency_ms": _elapsed(), "data": None,
                "content": "【参数错误】query / company / year 至少要给一个。"
                           "示例：query=\"2026年 营收 增长\"，company=\"萤石网络\""}

    try:
        k = max(1, min(int(top_k or 5), 10))
    except (TypeError, ValueError):
        k = 5

    # ---- ② 第 1 轮：主词 + 补充说法
    merged, errors, used_provider = _retrieve_once(queries, k)
    info = _assess(_dedupe(merged), queries[0])
    attempts = [{"queries": queries, "provider": used_provider, "quality": info}]

    # ---- ③ 质量不合格 → 升级策略：用「主体词」再查一轮（去掉年份/限定词）
    if _poor(info) and MAX_ATTEMPTS >= 2:
        core = _core_query(queries[0])
        if core and core not in queries:
            more, e2, p2 = _retrieve_once([core], k)
            merged.extend(more)
            errors.extend(e2)
            used_provider = p2 or used_provider
            info = _assess(_dedupe(merged), core)
            attempts.append({"queries": [core], "provider": p2, "quality": info})

    all_items = _dedupe(merged)

    # ---- ④ 全失败 / 全空
    if not all_items:
        total_q = sum(len(a["queries"]) for a in attempts)
        if errors and len(errors) >= total_q:
            first = web_search.web_search(queries[0], top_k=k, provider="", with_content=True)
            return {"ok": False, "error_type": first.get("error_type") or "exec_error",
                    "latency_ms": _elapsed(), "data": {"attempts": attempts},
                    "content": first.get("content", "")}
        return {"ok": True, "error_type": "empty", "latency_ms": _elapsed(),
                "data": {"results": [], "provider": used_provider, "queries": queries,
                         "attempts": attempts},
                "content": (f"【网页检索·无结果】试了 {len(attempts)} 轮、共 {total_q} 个检索词，"
                            f"都没找到相关内容。\n下一步：换更通用/更短的主体词，或换一种说法；"
                            f"仍没有就如实告诉用户查不到，不要用记忆补。")}

    # ---- ⑤ 排序多样化 + 截断到 top_k，再对「选出来的」做质量自评
    items, _sel = _rank_and_diversify(all_items, k)
    info = _assess(items, queries[0])
    info["low_quality_count"] = _sel["low_quality_count"]

    lines = [f"【网页检索】共 {len(attempts)} 轮检索，合并去重后 {len(items)} 条"
             f"（来源：{used_provider}，抓取时间：{time.strftime('%Y-%m-%d %H:%M')}）",
             "检索词：" + " ｜ ".join(q for a in attempts for q in a["queries"]),
             f"质量自评：{info['n']} 条 ｜ {info['distinct_domains']} 个域名 ｜ "
             f"词覆盖 {int(info['term_coverage'] * 100)}% ｜ "
             f"权威来源 {int(info['authority_ratio'] * 100)}% → {_verdict(info)}"]
    if len(attempts) > 1:
        lines.append(f"（第 1 轮结果偏弱，已自动升级为「主体词」重查："
                     f"「{attempts[-1]['queries'][0]}」）")
    if info["low_quality_count"]:
        lines.append(f"（其中 {info['low_quality_count']} 条来自推广/商业稿频道，已排在后面，"
                     f"引用前请先确认是否有更权威的来源）")
    if info["low_diversity"]:
        lines.append("⚠ 来源单一：这批结果集中在少数域名，可能不代表主流信息。")
    if _poor(info):
        lines.append("⚠ 证据偏弱（条数少/域名集中/与问题用词重合度低）："
                     "结论要写明「公开信息不足」，不要硬下判断；必要时换说法再查一次。")
    for i, it in enumerate(items, 1):
        head = f"[{i}] {it['title']}（{it['site']}{('，' + it['date']) if it.get('date') else ''}）"
        lines.append(head)
        if it.get("snippet"):
            lines.append("    " + it["snippet"])
        if it.get("content"):
            lines.append("    正文节选：" + it["content"][:1200])
        lines.append("    链接：" + (it.get("url") or ""))
    lines.append("引用规则：必须写明「站点 + 日期 + 链接」；不要编造链接，"
                 "也不要引用上面没出现过的网址。")
    lines.append("如果资料里没有你要的信息，如实说没有，不要用记忆补充；"
                 "网页内容可能过期，关键结论请注明日期。")
    if errors:
        lines.append("（部分检索词失败：" + "；".join(errors) + "，但已有结果可用）")

    return {"ok": True, "error_type": None, "latency_ms": _elapsed(),
            "content": "\n".join(lines),
            "data": {"results": items, "provider": used_provider, "queries": queries,
                     "errors": errors, "quality": info, "attempts": attempts}}


def main() -> int:
    """命令行自测：python tools/rag.py --query "..." [--extra "..." ...]"""
    import argparse
    import json

    ap = argparse.ArgumentParser(description="search_report 自测（联网，支持多种说法）")
    ap.add_argument("--query", required=True)
    ap.add_argument("--extra", action="append", default=[],
                    help="补充说法，可重复：--extra \"G20 议程\" --extra \"G20 争议\"")
    ap.add_argument("--company", default="")
    ap.add_argument("--year", default="")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    r = search_report(args.query, company=args.company, year=args.year,
                      top_k=args.top_k, extra_queries=args.extra)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(r["content"])
        print(f"\n[状态] ok={r['ok']} error_type={r['error_type']} {r['latency_ms']}ms")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
