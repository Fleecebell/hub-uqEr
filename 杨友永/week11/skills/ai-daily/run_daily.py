"""AI 板块每日打分：资讯预估分 → 实际分 → 偏差。

    python skills/ai-daily/run_daily.py --step all
    python skills/ai-daily/run_daily.py --step predict    # 只做资讯 + 预估分
    python skills/ai-daily/run_daily.py --step close      # 只做行情 + 实际分（+ 对比）
    python skills/ai-daily/run_daily.py --step compare    # 只算偏差

产物：data/ai_daily/YYYY-MM-DD.json + YYYY-MM-DD.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date as _date
from pathlib import Path

HERE = Path(__file__).resolve().parent
W13 = HERE.parents[1]
for p in (str(W13), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT_DIR = W13 / "data" / "ai_daily"


def _paths(d: str) -> tuple[Path, Path]:
    return OUT_DIR / f"{d}.json", OUT_DIR / f"{d}.md"


def load_payload(d: str) -> dict:
    js, _ = _paths(d)
    if js.exists():
        return json.loads(js.read_text(encoding="utf-8"))
    return {"date": d}


def save_payload(d: str, payload: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    js, md = _paths(d)
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md.write_text(render_markdown(payload), encoding="utf-8")


# --------------------------------------------------------------------------- #
def _fmt_direction(x: str) -> str:
    return {"利好": "▲", "利空": "▼"}.get(x, "—")


def render_markdown(p: dict) -> str:
    L: list[str] = []
    d = p.get("date", "")
    L.append(f"# AI 板块每日打分 · {d}")
    L.append("")
    pred = p.get("prediction")
    mkt = p.get("market")
    cmp_ = p.get("comparison")

    if pred:
        L.append("## 一、最近 24 小时 AI 资讯 / 政策")
        L.append("")
        L.append(f"- 共 **{pred['n']}** 条（其中政策 {pred.get('policy_n', 0)} 条）· 模型 {pred.get('model','')} · 生成于 {pred.get('at','')}")
        L.append("")
        L.append("| 时间 | 标题 | 评分 | 权重 | 方向 | 细分 | 理由 |")
        L.append("|---|---|---:|---:|---|---|---|")
        for it in sorted(pred["items"], key=lambda x: -x["score"]):
            title = (it["title"] or "").replace("|", " ")[:46]
            L.append(f"| {it.get('time','')} | {title} | {it['score']:.0f} | {it['importance']} "
                     f"| {_fmt_direction(it.get('direction',''))} {it.get('direction','')} "
                     f"| {it.get('sector','')} | {it.get('reason','').replace('|',' ')[:30]} |")
        L.append("")
        L.append(f"**预估分（资讯影响）：{pred['score']} / 100**")
        c = pred.get("counts", {})
        L.append(f"（利好 {c.get('利好',0)} · 利空 {c.get('利空',0)} · 中性 {c.get('中性',0)}；"
                 f"= Σ(score×importance)/Σ(importance)）")
        L.append("")

    if mkt:
        s = mkt["snapshot"]
        L.append("## 二、A 股 AI 板块当日表现")
        L.append("")
        L.append(f"- 同花顺「{s['board']}」概念：**{s.get('pct')}%**，排名 {s.get('rank','')}；"
                 f"涨 {s.get('up')} / 跌 {s.get('down')}；资金净流入 {s.get('inflow_yi')} 亿；"
                 f"成交额 {s.get('turnover_yi')} 亿")
        st = mkt.get("stats") or {}
        if st.get("sample_n"):
            L.append(f"- AI 核心股样本（{st['sample_n']} 只）：平均 {st['sample_avg_pct']:+.2f}%，"
                     f"上涨 {st['sample_up']} / 下跌 {st['sample_down']}")
        L.append("")
        if st.get("top"):
            L.append("涨幅前 5：" + "、".join(f"{x['name']} {x['pct']:+.2f}%" for x in st["top"]))
            L.append("")
            L.append("跌幅前 5：" + "、".join(f"{x['name']} {x['pct']:+.2f}%" for x in st["bottom"]))
            L.append("")
        comp = mkt.get("components", {})
        L.append(f"**实际分（收盘）：{mkt['score']} / 100**")
        L.append(f"- 涨跌分 {comp.get('chg_score')}（0.5）· 广度分 {comp.get('breadth_score')}（0.3）"
                 f"· 资金分 {comp.get('fund_score')}（0.2）")
        L.append("")

    if cmp_:
        L.append("## 三、预估 vs 实际：分数偏差")
        L.append("")
        L.append(f"| 项目 | 分数 |")
        L.append(f"|---|---:|")
        L.append(f"| 预估分（资讯影响） | {cmp_['predicted']} |")
        L.append(f"| 实际分（收盘） | {cmp_['actual']} |")
        L.append(f"| 偏差（预估−实际） | **{cmp_['deviation']:+.1f}** |")
        L.append(f"| 绝对偏差 | {cmp_['abs_deviation']} |")
        L.append(f"| 相对偏差 | {cmp_.get('relative_pct', 0):.1f}% |")
        L.append("")
        L.append(f"**结论：{cmp_['verdict']}**")
        L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
def step_predict(d: str, hours: int = 24) -> dict:
    from news import fetch_news
    import scoring

    print(f"[predict] 抓取最近 {hours} 小时 AI 资讯…")
    items = fetch_news(hours, 30)
    print(f"[predict] 命中 {len(items)} 条 AI 资讯")
    scored = scoring.score_items(items)
    agg = scoring.aggregate(scored)
    from datetime import datetime

    payload = load_payload(d)
    payload["prediction"] = {
        "score": agg["score"], "n": agg["n"], "counts": agg["counts"],
        "policy_n": agg["policy_n"], "items": scored,
        "model": __import__("config").model(),
        "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if payload.get("market"):
        payload["comparison"] = compare(payload["prediction"]["score"], payload["market"]["score"])
    save_payload(d, payload)
    print(f"[predict] 预估分 = {agg['score']}  ({agg['n']} 条, 政策 {agg['policy_n']} 条)")
    return payload


def step_close(d: str) -> dict:
    import market as mk

    print("[close] 拉取 A 股 AI 板块行情…")
    m = mk.fetch_market()
    payload = load_payload(d)
    payload["market"] = m
    if payload.get("prediction"):
        payload["comparison"] = compare(payload["prediction"]["score"], m["score"])
    save_payload(d, payload)
    print(f"[close] 实际分 = {m['score']}  板块 {m['snapshot']['pct']}%")
    if payload.get("comparison"):
        print("[close] 偏差:", payload["comparison"]["deviation"])
    return payload


def compare(predicted: float, actual: float) -> dict:
    dev = round(predicted - actual, 1)
    ad = round(abs(dev), 1)
    rel = round(ad / actual * 100, 1) if actual else 0.0
    if ad <= 5:
        verdict = "预测很准（偏差 ≤5）"
    elif ad <= 15:
        verdict = "预测较接近（偏差 5-15）"
    else:
        verdict = ("预估偏乐观（高估）" if dev > 0 else "预估偏悲观（低估）")
    return {"predicted": predicted, "actual": actual, "deviation": dev,
            "abs_deviation": ad, "relative_pct": rel, "verdict": verdict}


def step_compare(d: str) -> dict:
    payload = load_payload(d)
    if not payload.get("prediction") or not payload.get("market"):
        print("[compare] 缺少 prediction 或 market，请先跑 --step predict / close")
        return payload
    payload["comparison"] = compare(payload["prediction"]["score"], payload["market"]["score"])
    save_payload(d, payload)
    print("[compare] 偏差:", payload["comparison"])
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["all", "predict", "close", "compare"])
    ap.add_argument("--date", default=_date.today().isoformat())
    ap.add_argument("--hours", type=int, default=24)
    a = ap.parse_args()

    if a.step in ("all", "predict"):
        step_predict(a.date, a.hours)
    if a.step in ("all", "close"):
        step_close(a.date)
    if a.step == "compare":
        step_compare(a.date)

    p = load_payload(a.date)
    js, md = _paths(a.date)
    print(f"\n报告：{md.relative_to(W13)}")
    print(f"数据：{js.relative_to(W13)}")


if __name__ == "__main__":
    main()
