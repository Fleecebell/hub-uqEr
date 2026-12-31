"""最近 24 小时的 AI 资讯 / 政策抓取。

来源（akshare，全部免费）：
  stock_info_global_em    东方财富 财经快讯（约 200 条）
  stock_info_cjzc_em      东方财富 财经早餐（约 400 条）
  stock_info_global_cls   财联社 电报（约 20 条）
  stock_info_global_sina  新浪 财经快讯（约 20 条）

流程：拉取 → 合并去重 → 按时间窗过滤 → AI 关键词筛选 → 标记是否「政策」
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

# AI 相关关键词（中文 + 英文）
AI_KEYWORDS = [
    "人工智能", "AI", "大模型", "大语言模型", "算力", "智算", "超算", "GPU", "HBM",
    "英伟达", "NVIDIA", "OpenAI", "ChatGPT", "AIGC", "智能体", "Agent",
    "DeepSeek", "豆包", "通义", "文心", "Gemini", "Claude", "Kimi", "通义千问",
    "数据中心", "CPO", "光模块", "液冷", "芯片", "推理", "具身智能", "机器人",
    "自动驾驶", "智能驾驶", "智驾", "大模型网信", "模型训练",
]

# 政策类关键词
POLICY_KEYWORDS = [
    "政策", "国务院", "工信部", "工业和信息化部", "发改委", "网信办", "数据局",
    "科技部", "财政部", "规划", "意见", "通知", "方案", "行动计划", "指导意见",
    "试点", "标准", "规范", "支持", "补贴", "监管",
]

_AI_EN = re.compile(r"(?<![A-Za-z0-9])AI(?![A-Za-z0-9])")


def is_ai(text: str) -> bool:
    t = text or ""
    if _AI_EN.search(t):
        return True
    return any(k in t for k in AI_KEYWORDS if k != "AI")


def is_policy(text: str) -> bool:
    return any(k in (text or "") for k in POLICY_KEYWORDS)


def _norm(s) -> str:
    return re.sub(r"[\s\u3000]+", " ", str(s or "")).strip()


def _fetch_all() -> list[dict]:
    """拉四个快讯源，统一成 [{title, summary, time, source, url}]。"""
    import akshare as ak
    out: list[dict] = []

    # 1) 东财快讯
    try:
        df = ak.stock_info_global_em()
        for _, r in df.iterrows():
            out.append({"title": _norm(r.get("标题")), "summary": _norm(r.get("摘要")),
                        "time": _norm(r.get("发布时间")), "source": "东财快讯",
                        "url": _norm(r.get("链接"))})
    except Exception as e:
        print(f"[news] stock_info_global_em 失败: {type(e).__name__}: {e}")

    # 2) 东财财经早餐
    try:
        df = ak.stock_info_cjzc_em()
        for _, r in df.iterrows():
            out.append({"title": _norm(r.get("标题")), "summary": _norm(r.get("摘要")),
                        "time": _norm(r.get("发布时间")), "source": "东财早餐",
                        "url": _norm(r.get("链接"))})
    except Exception as e:
        print(f"[news] stock_info_cjzc_em 失败: {type(e).__name__}: {e}")

    # 3) 财联社电报（日期和时刻分两列）
    try:
        df = ak.stock_info_global_cls()
        for _, r in df.iterrows():
            d = str(r.get("发布日期"))[:10]
            t = str(r.get("发布时间"))[:8]
            out.append({"title": _norm(r.get("标题")),
                        "summary": _norm(r.get("内容"))[:500],
                        "time": f"{d} {t}", "source": "财联社", "url": ""})
    except Exception as e:
        print(f"[news] stock_info_global_cls 失败: {type(e).__name__}: {e}")

    # 4) 新浪快讯
    try:
        df = ak.stock_info_global_sina()
        for _, r in df.iterrows():
            text = _norm(r.get("内容"))
            out.append({"title": text[:60], "summary": text[:500],
                        "time": _norm(r.get("时间")), "source": "新浪快讯", "url": ""})
    except Exception as e:
        print(f"[news] stock_info_global_sina 失败: {type(e).__name__}: {e}")

    return out


def _parse_time(s: str):
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:19], fmt)
        except Exception:
            continue
    return None


def fetch_news(hours: int = 24, limit: int = 30) -> list[dict]:
    """返回时间窗内、AI 相关的资讯（按时间倒序）。"""
    now = datetime.now()
    cutoff = now - timedelta(hours=hours)
    raw = _fetch_all()

    seen = set()
    items = []
    for r in raw:
        text = r["title"] + " " + r["summary"]
        if not is_ai(text):
            continue
        ts = _parse_time(r["time"])
        if ts is None or ts < cutoff:
            continue
        key = re.sub(r"[^\w\u4e00-\u9fff]", "", r["title"])[:40]
        if not key or key in seen:
            continue
        seen.add(key)
        r["ts"] = ts
        r["is_policy"] = is_policy(text)
        items.append(r)

    items.sort(key=lambda x: x["ts"], reverse=True)
    for i, it in enumerate(items[:limit], 1):
        it["id"] = i
        it["time"] = it["ts"].strftime("%m-%d %H:%M")
        del it["ts"]
    return items[:limit]


if __name__ == "__main__":
    items = fetch_news(24, 30)
    print(f"最近 24 小时 AI 资讯 {len(items)} 条")
    for it in items[:10]:
        print(f"  [{it['id']}] {it['time']} {it['source']} | {it['title'][:50]}"
              f" {'[政策]' if it['is_policy'] else ''}")
