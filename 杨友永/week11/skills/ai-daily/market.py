"""A股 AI 板块行情：板块快照 + 概念指数历史 + AI 核心股样本 → 实际分。"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
AI_BOARD = "人工智能"
STOCKS_FILE = HERE / "ai_stocks.json"


def _f(s) -> float | None:
    try:
        return float(str(s).replace("%", "").replace(",", "").strip())
    except Exception:
        return None


def load_stocks() -> list[dict]:
    try:
        return json.loads(STOCKS_FILE.read_text(encoding="utf-8")).get("stocks", [])
    except Exception:
        return []


def board_snapshot() -> dict:
    """同花顺「人工智能」概念板块实时/收盘快照。"""
    import akshare as ak

    df = ak.stock_board_concept_info_ths(symbol=AI_BOARD)
    d = dict(zip(df["项目"].astype(str), df["值"].astype(str)))

    up = down = 0
    parts = str(d.get("涨跌家数", "")).replace(" ", "").split("/")
    if len(parts) == 2:
        up, down = int(_f(parts[0]) or 0), int(_f(parts[1]) or 0)

    return {
        "board": AI_BOARD,
        "open": _f(d.get("今开")), "prev_close": _f(d.get("昨收")),
        "high": _f(d.get("最高")), "low": _f(d.get("最低")),
        "pct": _f(d.get("板块涨幅")),
        "rank": str(d.get("涨幅排名", "")),
        "up": up, "down": down,
        "inflow_yi": _f(d.get("资金净流入(亿)")),
        "turnover_yi": _f(d.get("成交额(亿)")),
        "volume_wan": _f(d.get("成交量(万手)")),
    }


def board_history(days: int = 10) -> list[dict]:
    """概念指数近 N 日日线（用于 5 日涨跌等）。"""
    import akshare as ak

    end = datetime.now().date()
    start = end - timedelta(days=days * 2)
    df = ak.stock_board_concept_index_ths(symbol=AI_BOARD,
                                          start_date=start.strftime("%Y%m%d"),
                                          end_date=end.strftime("%Y%m%d"))
    out = []
    for _, r in df.tail(days).iterrows():
        out.append({"date": str(r["日期"])[:10], "close": float(r["收盘价"]),
                    "open": float(r["开盘价"]), "high": float(r["最高价"]),
                    "low": float(r["最低价"]), "volume": float(r["成交量"]),
                    "amount": float(r["成交额"])})
    return out


def stock_quotes(stocks: list[dict], date: str | None = None) -> list[dict]:
    """逐只拉当日行情。先试东财日线；失败就退回新浪全市场快照（一次请求）。"""
    import akshare as ak

    end = (date or datetime.now().strftime("%Y-%m-%d")).replace("-", "")
    start = (datetime.strptime(end, "%Y%m%d") - timedelta(days=14)).strftime("%Y%m%d")

    out: list[dict] = []
    for s in stocks:
        try:
            df = ak.stock_zh_a_hist(symbol=s["code"], period="daily",
                                   start_date=start, end_date=end, adjust="")
            if df is not None and len(df) > 0:
                r = df.iloc[-1]
                out.append({**s, "date": str(r["日期"])[:10],
                            "close": float(r["收盘"]), "pct": float(r["涨跌幅"]),
                            "turnover": float(r["成交额"]),
                            "turnover_rate": float(r.get("换手率", 0) or 0)})
        except Exception:
            pass

    if out:
        return out

    # ---- fallback: 新浪全市场快照（一次请求，~20s）----
    try:
        sp = ak.stock_zh_a_spot()
        by_code = {str(c)[-6:]: i for i, c in enumerate(sp["代码"].astype(str))}
        for s in stocks:
            i = by_code.get(s["code"])
            if i is None:
                continue
            r = sp.iloc[i]
            out.append({**s, "date": date or datetime.now().strftime("%Y-%m-%d"),
                        "close": float(r["最新价"]), "pct": float(r["涨跌幅"]),
                        "turnover": float(r["成交额"]),
                        "turnover_rate": float(r.get("换手率", 0) or 0)})
    except Exception as e:
        print("[market] 新浪快照失败:", type(e).__name__, str(e)[:80])
    return out


def clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def score_market(snap: dict, quotes: list[dict] | None = None) -> dict:
    """综合分 = 0.5×涨跌分 + 0.3×广度分 + 0.2×资金分（全部映射到 0-100）。

        涨跌分 = clip(50 + 板块涨幅% × 10)       -5% → 0, +5% → 100
        广度分 = 上涨家数 / (上涨+下跌) × 100
        资金分 = clip(50 + 净流入/成交额 × 200)   净流入占成交额 25% → 100
    """
    pct = snap.get("pct") or 0.0
    chg_score = clamp(50 + pct * 10)
    total = (snap.get("up") or 0) + (snap.get("down") or 0)
    breadth = (snap.get("up") or 0) / total * 100 if total else 50.0
    to = snap.get("turnover_yi") or 0
    ratio = (snap.get("inflow_yi") or 0) / to if to else 0
    fund_score = clamp(50 + ratio * 200)
    total_score = 0.5 * chg_score + 0.3 * breadth + 0.2 * fund_score

    q = [x for x in (quotes or []) if "pct" in x]
    stats = {}
    if q:
        up_n = sum(1 for x in q if x["pct"] > 0)
        stats = {"sample_n": len(q), "sample_avg_pct": round(sum(x["pct"] for x in q) / len(q), 2),
                 "sample_up": up_n, "sample_down": len(q) - up_n,
                 "top": sorted(q, key=lambda x: -x["pct"])[:5],
                 "bottom": sorted(q, key=lambda x: x["pct"])[:5]}

    return {"score": round(total_score, 1),
            "components": {"chg_score": round(chg_score, 1), "breadth_score": round(breadth, 1),
                           "fund_score": round(fund_score, 1),
                           "weights": "0.5 / 0.3 / 0.2"},
            "stats": stats}


def fetch_market() -> dict:
    snap = board_snapshot()
    try:
        hist = board_history(8)
    except Exception as e:
        hist = []
        print("[market] 历史数据失败:", e)
    quotes = stock_quotes(load_stocks())
    score = score_market(snap, quotes)
    return {"snapshot": snap, "history": hist, "quotes": quotes,
            "score": score["score"], "components": score["components"],
            "stats": score["stats"], "fetched_at": datetime.now().isoformat(timespec="seconds")}


if __name__ == "__main__":
    m = fetch_market()
    s = m["snapshot"]
    print(json.dumps({k: s[k] for k in ("board", "pct", "up", "down",
                                         "inflow_yi", "turnover_yi")}, ensure_ascii=False))
    print("实际分:", m["score"], m["components"])
    print("样本:", m["stats"].get("sample_n"), "均值", m["stats"].get("sample_avg_pct"))
