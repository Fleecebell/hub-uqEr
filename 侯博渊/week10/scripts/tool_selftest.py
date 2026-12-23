"""不调用 LLM 的联网工具自检：搜索 → 打开 PDF/网页 → 查询年报图谱。

运行：python scripts/tool_selftest.py
产物：outputs/tool_selftest.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.config import get_settings  # noqa: E402
from agent.session import Session  # noqa: E402
from agent.tools import fetch, kg, search  # noqa: E402
from agent.tools.base import ToolContext  # noqa: E402


def brief(result: dict, keep: int = 600) -> dict:
    data = result.get("data") or {}
    return {
        "ok": result.get("ok"), "error_type": result.get("error_type"),
        "latency_ms": result.get("latency_ms"),
        "content_preview": (result.get("content") or "")[:keep],
        "provider": data.get("provider"),
        "attempts": data.get("attempts"),
        "fallback_used": data.get("fallback_used"),
        "n_results": len(data.get("results") or data.get("edges") or []),
        "content_type": data.get("content_type"),
        "pages_read": data.get("pages_read"),
        "page_count": data.get("page_count"),
    }


def main() -> int:
    out: dict = {"ran_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    settings = get_settings()
    out["config"] = {
        "search_provider": settings.search_provider,
        "search_label": settings.search_label,
        "llm_configured": settings.llm_ready,
    }
    print(f"[配置] 搜索={settings.search_label}  模型已配置={settings.llm_ready}")

    # 1) 常规中文财经搜索：360 优先；若触发验证码会自动降级到 Bing
    session = Session()
    ctx = ToolContext(session=session, question="海康威视 2025 年报 营业收入")
    r = search.web_search(ctx, "海康威视 2025 年报", max_results=3)
    out["search_news"] = brief(r)
    print(f"[搜索/普通] ok={r.get('ok')} 来源={(r.get('data') or {}).get('provider')} "
          f"降级={bool((r.get('data') or {}).get('fallback_used'))} "
          f"耗时={r.get('latency_ms')}ms")

    # 2) 限定 cninfo，找年报 PDF；随后读 PDF（focus 到财务指标）
    session = Session()
    ctx = ToolContext(session=session, question="海康威视 2025 年营业收入和净利润")
    r = search.web_search(ctx, "海康威视 2025 年报", max_results=5, site="cninfo.com.cn")
    out["search_pdf"] = brief(r)
    print(f"[搜索/年报] ok={r.get('ok')} 来源={(r.get('data') or {}).get('provider')} "
          f"耗时={r.get('latency_ms')}ms")
    pdf = next((x for x in (r.get("data") or {}).get("results", [])
                if (x.get("url") or "").lower().endswith(".pdf")), None)
    if pdf:
        ctx.question = "海康威视 2025 年营业收入和净利润"
        fr = fetch.open_url(ctx, f"[{pdf['source_id']}]",
                            focus="营业收入 净利润 主要会计数据", max_chars=4000)
        out["fetch_pdf"] = brief(fr)
        out["fetch_pdf"]["published"] = (fr.get("data") or {}).get("published")
        out["fetch_pdf"]["has_revenue"] = "92,507,796,069.94" in (fr.get("content") or "")
        print(f"[阅读/PDF] ok={fr.get('ok')} 页数={(fr.get('data') or {}).get('page_count')} "
              f"耗时={fr.get('latency_ms')}ms 收录核心数据="
              f"{out['fetch_pdf']['has_revenue']}")
    else:
        print("[阅读/PDF] 没搜到 PDF，跳过")

    # 3) 图谱四类查询
    kg_ctx = ToolContext(session=Session())
    kg_out = {}
    for name, ops in {
        "chain": {"op": "chain", "company": "萤石网络"},
        "listed": {"op": "listed"},
        "related": {"op": "related", "company": "萤石网络", "party": "海康威视",
                    "years": ["2024"]},
        "exists": {"op": "exists", "company": "国睿科技", "party": "四创电子"},
    }.items():
        kr = kg.query_kg(kg_ctx, **ops)
        kg_out[name] = brief(kr, 400)
        print(f"[图谱/{name}] ok={kr.get('ok')} 耗时={kr.get('latency_ms')}ms")
    out["kg"] = kg_out

    outputs = ROOT / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    path = outputs / "tool_selftest.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 结果已保存：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
