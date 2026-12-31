"""用 DeepSeek 给 AI 资讯逐条打分（0-100，对 A 股 AI 板块的影响），再聚合出「预估分」。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # week11/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402

SYSTEM = "你是 A 股 AI 板块分析师。只输出 JSON 数组，不要任何解释性文字。"

PROMPT = """下面是最近 24 小时抓到的 AI 相关资讯 / 政策，共 {n} 条。

请逐条打分（0-100）：这条资讯对 A 股 AI 板块整体的影响。

评分锚点：
- 50 = 中性，无实质影响
- 60~80 = 温和利好；80~100 = 重大利好（国家级政策、技术突破、行业需求爆发）
- 40~60 = 影响有限 / 情绪扰动
- 20~40 = 温和利空；0~20 = 重大利空（监管收紧、制裁、重大事故）
考虑：政策层级、对板块的覆盖范围（全板块 vs 单家公司）、时效性、是否已被市场预期。

同时给出：
- importance: 1~5（对板块整体的影响权重；5=全板块级别）
- direction: 利好 / 利空 / 中性
- sector: 受影响细分（算力 / 应用 / 算力芯片 / 数据要素 / 机器人 …）
- reason: 一句话理由（≤40字）

只输出 JSON 数组，格式：
[{{"id":1,"score":72,"importance":4,"direction":"利好","sector":"算力","reason":"..."}}, ...]

资讯列表：
{items}
"""


def _format_items(items: list[dict]) -> str:
    lines = []
    for it in items:
        body = (it.get("summary") or "")[:200].replace("\n", " ")
        lines.append(f"[{it['id']}] {it.get('time','')} {it.get('source','')} | "
                     f"{it.get('title','')}\n     {body}")
    return "\n".join(lines)


def _extract_json(text: str):
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    i, j = t.find("["), t.rfind("]")
    if i < 0 or j < 0:
        return None
    try:
        return json.loads(t[i:j + 1])
    except Exception:
        return None


def score_items(items: list[dict], retries: int = 1) -> list[dict]:
    """调 DeepSeek 给每条资讯打分；返回带 score/importance/direction/sector/reason 的列表。"""
    from openai import OpenAI

    client = OpenAI(api_key=config.api_key(), base_url=config.base_url())
    prompt = PROMPT.format(n=len(items), items=_format_items(items))

    parsed = None
    for attempt in range(retries + 1):
        resp = client.chat.completions.create(
            model=config.model(), temperature=0.0, max_tokens=3000,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": prompt}])
        parsed = _extract_json(resp.choices[0].message.content or "")
        if parsed:
            break
        prompt += "\n\n注意：上次输出无法解析为 JSON 数组。请只输出合法 JSON 数组。"

    by_id = {}
    for p in (parsed or []):
        try:
            by_id[int(p.get("id"))] = p
        except Exception:
            continue

    out = []
    for it in items:
        p = by_id.get(it["id"], {})
        s = p.get("score", 50)
        imp = p.get("importance", 3)
        try:
            s = max(0, min(100, float(s)))
        except Exception:
            s = 50
        try:
            imp = max(1, min(5, int(imp)))
        except Exception:
            imp = 3
        out.append({**it, "score": s, "importance": imp,
                    "direction": p.get("direction", "中性"),
                    "sector": p.get("sector", ""),
                    "reason": p.get("reason", "")})
    return out


def aggregate(scored: list[dict]) -> dict:
    """预估分 = Σ(score × importance) / Σ importance。"""
    if not scored:
        return {"score": 50.0, "n": 0, "counts": {}, "policy_n": 0}
    w = sum(x["importance"] for x in scored) or 1
    total = sum(x["score"] * x["importance"] for x in scored) / w
    counts = {}
    for x in scored:
        counts[x.get("direction", "中性")] = counts.get(x.get("direction", "中性"), 0) + 1
    return {"score": round(total, 1), "n": len(scored), "counts": counts,
            "policy_n": sum(1 for x in scored if x.get("is_policy"))}


if __name__ == "__main__":
    from news import fetch_news

    items = fetch_news(24, 30)
    scored = score_items(items)
    agg = aggregate(scored)
    print(json.dumps(agg, ensure_ascii=False))
    for s in sorted(scored, key=lambda x: -x["score"])[:5]:
        print(f"  {s['score']:.0f} imp{s['importance']} {s['direction']} {s['title'][:46]}")
