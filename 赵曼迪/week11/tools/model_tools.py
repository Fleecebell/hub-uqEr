"""把 week6–8 的模型适配器包装成统一工具返回。"""
from __future__ import annotations

import json
import time


def _result(ok: bool, content: str, *, data=None, error_type: str | None = None) -> dict:
    return {"ok": ok, "content": content, "error_type": error_type, "data": data}


def classify_title_tool(title: str, conf_threshold: float = 0.8) -> dict:
    from models.week6_classify import classify_title
    d = classify_title(title, conf_threshold=conf_threshold)
    text = (f"标题分类：{d['sub_topic']}（主题：{d['topic']}）\n"
            f"是否投研相关：{'是' if d['relevant'] else '否'}；置信度：{d['confidence']:.1%}\n"
            f"建议队列：{d['queue']}（置信度阈值 {d['threshold']}）\n"
            f"模型：{d['model']}")
    return _result(True, text, data=d)


def extract_events_tool(text: str, backend: str = "crf") -> dict:
    if backend not in ("crf", "linear"):
        return _result(False, "backend 只能是 crf 或 linear。", error_type="param")
    from models.week7_events import extract_events
    d = extract_events(text, backend=backend)
    events = d.get("events") or []
    if events:
        content = "【事件抽取｜" + backend + "】抽取到 " + str(len(events)) + " 个事件：\n" + \
                  json.dumps(events, ensure_ascii=False, indent=2)
    else:
        content = "【事件抽取｜" + backend + "】没有抽取到带触发词的事件。"
    return _result(True, content, data=d)


def match_text_tool(query: str, candidates: list[str], top_k: int = 3,
                    backend: str = "hybrid") -> dict:
    if not isinstance(candidates, list) or not candidates or not all(isinstance(x, str) for x in candidates):
        return _result(False, "candidates 必须是非空字符串列表。", error_type="param")
    if backend not in ("hybrid", "cross", "bi", "bm25"):
        return _result(False, "backend 只能是 hybrid/cross/bi/bm25。", error_type="param")
    try:
        top_k = max(1, min(int(top_k), len(candidates)))
    except (TypeError, ValueError):
        return _result(False, "top_k 必须是正整数。", error_type="param")
    from models.week8_match import get_matcher
    d = get_matcher().rank(query, candidates, top_k=top_k, backend=backend)
    lines = [f"【文本匹配｜{backend}】共 {len(candidates)} 个候选，返回前 {len(d['ranking'])} 个："]
    for i, r in enumerate(d["ranking"], 1):
        lines.append(f"{i}. 候选索引 {r['index']}，分数 {r['score']:.6f}；{r['text'][:180]}")
        if backend == "hybrid":
            lines.append(f"   交叉编码器概率={r['cross_prob']:.4f}；"
                         f"BiEncoder余弦={r['bi_score']:.4f}；BM25={r['bm25_score']:.4f}")
    return _result(True, "\n".join(lines), data=d)


def search_public_web_tool(query: str, top_k: int = 5, provider: str = "") -> dict:
    from .web_search import web_search
    r = web_search(query, top_k=top_k, provider=provider)
    if not r.get("ok"):
        return r
    # 旧实现已带统一字段；content 可直接给模型看。
    return r
