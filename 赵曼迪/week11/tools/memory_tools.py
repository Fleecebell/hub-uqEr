"""长期记忆的工具包装。source 不从模型入参取，避免伪造来源。"""
from __future__ import annotations

from memory.store import MemoryStore

_store: MemoryStore | None = None


def bind_store(store: MemoryStore | None) -> None:
    global _store
    _store = store


def get_store() -> MemoryStore:
    global _store
    if _store is None:
        import config
        _store = MemoryStore(config.MEMORY_DB)
    return _store


def memory_search_tool(query: str, limit: int = 5) -> dict:
    rows = get_store().search(query, limit=limit)
    if not rows:
        return {"ok": True, "error_type": "empty", "data": {"entries": []},
                "content": "长期记忆里没有命中。没命中不等于用户没说过，换更短的关键词再找；"
                           "如果是本轮之前的对话，它可能只在当前会话历史里。"}
    lines = [f"长期记忆命中 {len(rows)} 条："]
    for r in rows:
        lines.append(f"- #{r['id']} [{r['kind']}] {r['key']}: {r['text']}"
                     f"（来源 {r['source']}，{r['created_at']}，置信 {r['confidence']}）")
    return {"ok": True, "error_type": None, "content": "\n".join(lines), "data": {"entries": rows}}


def memory_write_tool(kind: str, key: str, text: str, confidence: float = 0.8) -> dict:
    r = get_store().add(kind, key, text, source="tool:memory_write", confidence=confidence)
    if not r.get("ok"):
        return {"ok": False, "error_type": "rejected", "data": r,
                "content": f"记忆写入被拒：{r.get('reason')}。可以告诉用户原因，不要绕过检查。"}
    e = r["entry"]
    msg = ("已记住" if r["action"] == "add" else "已更新（旧同 key 条目被取代）") + \
          f"：#{e['id']} [{e['kind']}] {e['key']} = {e['text']}"
    return {"ok": True, "error_type": None, "content": msg, "data": r}
