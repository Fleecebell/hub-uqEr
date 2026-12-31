"""单 SQLite 的轻量长期记忆：entries + write_log。

相对旧 week11：没有 markdown 镜像/独立审计文件，没有自动 LLM 提炼与跨会话搜索。
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import config

_SENSITIVE = [
    re.compile(r"\b\d{17}[\dXx]\b"),
    re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
    re.compile(r"(密码|口令|api[_-]?key|secret)\s*[:：=]", re.I),
]


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _terms(query: str) -> list[str]:
    q = (query or "").lower()
    out: list[str] = []
    for w in re.findall(r"[a-z0-9_.-]+", q):
        if len(w) >= 2 and w not in out:
            out.append(w)
    for seg in re.findall(r"[\u4e00-\u9fff]+", q):
        if len(seg) == 1:
            continue
        for n in (2, 3):
            for i in range(len(seg) - n + 1):
                t = seg[i:i + n]
                if t not in out:
                    out.append(t)
    return out[:24]


class MemoryStore:
    def __init__(self, path: str | Path = config.MEMORY_DB):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                key TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                supersedes INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_entries_status_key ON entries(status, key);
            CREATE TABLE IF NOT EXISTS write_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                action TEXT NOT NULL,
                key TEXT,
                reason TEXT,
                detail TEXT
            );
            """)

    def _log(self, conn: sqlite3.Connection, action: str, key: str,
             reason: str = "", detail: str = "") -> None:
        conn.execute("INSERT INTO write_log(ts,action,key,reason,detail) VALUES(?,?,?,?,?)",
                     (_now(), action, key, reason, detail[:500]))

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        return dict(r)

    def add(self, kind: str, key: str, text: str, *, source: str,
            confidence: float = 0.8) -> dict:
        """写入前检查。成功返回 ok=True, entry, action；失败返回 ok=False, reason。"""
        key = (key or "").strip()
        text = (text or "").strip()
        source = (source or "").strip()
        now = _now()
        with self._connect() as conn:
            reason = ""
            if kind not in config.MEMORY_KINDS:
                reason = f"kind 必须是 {list(config.MEMORY_KINDS)}"
            elif not key or len(key) > 80:
                reason = "key 不能为空且不超过 80 字符"
            elif not text or len(text) > 2000:
                reason = "text 不能为空且不超过 2000 字符"
            elif not source:
                reason = "source 必填（由运行环境注入）"
            else:
                try:
                    confidence = float(confidence)
                except (TypeError, ValueError):
                    reason = "confidence 要是数字"
                else:
                    if not (0 <= confidence <= 1):
                        reason = "confidence 要在 0~1 之间"
                    elif confidence < config.MIN_CONFIDENCE:
                        reason = f"confidence 低于 {config.MIN_CONFIDENCE}"
            if not reason and any(p.search(text) for p in _SENSITIVE):
                reason = "疑似证件号/长数字串/凭据，拒绝写入"
            if reason:
                self._log(conn, "rejected", key, reason, text)
                return {"ok": False, "reason": reason, "action": "rejected"}
            old = conn.execute("SELECT id FROM entries WHERE key=? AND status='active' "
                               "ORDER BY id DESC LIMIT 1", (key,)).fetchone()
            supersedes = None
            if old:
                supersedes = int(old["id"])
                conn.execute("UPDATE entries SET status='superseded', updated_at=? WHERE id=?",
                             (now, supersedes))
            cur = conn.execute(
                "INSERT INTO entries(kind,key,text,source,confidence,status,supersedes,created_at,updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (kind, key, text, source, round(confidence, 4), "active", supersedes, now, now))
            action = "supersede" if old else "add"
            self._log(conn, action, key, "ok", f"id={cur.lastrowid};" + text)
            row = conn.execute("SELECT * FROM entries WHERE id=?", (cur.lastrowid,)).fetchone()
            return {"ok": True, "action": action, "entry": self._row(row)}

    def list_entries(self, include_superseded: bool = False) -> list[dict]:
        sql = "SELECT * FROM entries"
        if not include_superseded:
            sql += " WHERE status='active'"
        sql += " ORDER BY CASE kind WHEN 'preference' THEN 0 WHEN 'decision' THEN 1 " \
               "WHEN 'fact' THEN 2 ELSE 3 END, id DESC"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql).fetchall()]

    def delete(self, memory_id: int) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT key FROM entries WHERE id=?", (memory_id,)).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM entries WHERE id=?", (memory_id,))
            self._log(conn, "delete", row["key"], "web/ui", f"id={memory_id}")
            return True

    def clear(self) -> int:
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
            conn.execute("DELETE FROM entries")
            self._log(conn, "clear", "", "web/ui", f"deleted={n}")
            return int(n)

    def search(self, query: str, limit: int = 6) -> list[dict]:
        """关键词打分：正文命中 +2，key/种类命中 +1；无命中不返回。"""
        terms = _terms(query)
        rows = self.list_entries()
        if not terms:
            return []
        scored = []
        for r in rows:
            hay = (r["text"] + " " + r["key"]).lower()
            hit = sum(1 for t in terms if t in hay)
            if hit:
                scored.append((hit, r))
        scored.sort(key=lambda x: (-x[0], -x[1]["id"]))
        return [r for _, r in scored[:max(1, min(int(limit), 20))]]

    def recall(self, query: str, *, counter=None, budget_tokens: int = config.MEMORY_BUDGET) -> tuple[list[dict], str]:
        """长期记忆读取：全部 preference 优先，再按当前问题关键词补相关条目。"""
        rows = self.list_entries()
        prefs = [r for r in rows if r["kind"] == "preference"]
        seen = {r["id"] for r in prefs}
        for r in self.search(query, limit=8):
            if r["id"] not in seen:
                rows_other = [r]
                prefs.extend(rows_other)
                seen.add(r["id"])
        selected: list[dict] = []
        for r in prefs:
            probe = selected + [r]
            block = _format_block(probe)
            n = counter.count_text(block) if counter else max(1, len(block)//2)
            if n <= budget_tokens or not selected:
                selected = probe
            else:
                break
        return selected, _format_block(selected)

    def log_rows(self, limit: int = 30) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM write_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]


def _format_block(entries: list[dict]) -> str:
    if not entries:
        return ""
    lines = ["【长期记忆｜本轮注入】",
             "以下是之前保存的偏好和结论；若与新的工具结果冲突，以新结果为准。"]
    for e in entries:
        lines.append(f"- [{e.get('kind','')}] {e.get('key','')}: {e.get('text','')}"
                     f"  (来源 {e.get('source','')}，{str(e.get('created_at',''))[:10]})")
    return "\n".join(lines)
