"""公告雷达网页服务：会话、SSE 推送、记忆管理、工具状态、上下文账本。"""
from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import config
from common import llm_client
from harness.context import ContextManager
from harness.attachments import AttachmentError, AttachmentStore, ocr_available
from memory.store import MemoryStore
from tools import registry, memory_tools, testcase_tools
from harness.loop import run_agent
from skills.registry import default_registry as skill_registry

config.ensure_output_dir()
MEMORY = MemoryStore(config.MEMORY_DB)
memory_tools.bind_store(MEMORY)
ATTACHMENTS = AttachmentStore(config.UPLOAD_DIR)
testcase_tools.bind_attachment_store(ATTACHMENTS)
TRACE_DIR = config.OUTPUT_DIR / "traces"
TRACE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="公告雷达 · 投研公告分析工作台", version="1.0")


class NewSession(BaseModel):
    budget: int = Field(default=config.DEFAULT_BUDGET, ge=4000, le=128000)
    strategy: str = "truncate"
    max_steps: int = Field(default=config.DEFAULT_MAX_STEPS, ge=1, le=20)


class TurnReq(BaseModel):
    question: str
    attachment_ids: list[str] = Field(default_factory=list)


class ConfigReq(BaseModel):
    budget: int | None = Field(default=None, ge=4000, le=128000)
    strategy: str | None = None
    max_steps: int | None = Field(default=None, ge=1, le=20)


class MemReq(BaseModel):
    kind: str = "preference"
    key: str
    text: str
    confidence: float = 0.9


@dataclass
class Session:
    id: str
    manager: ContextManager
    history: list = field(default_factory=list)
    max_steps: int = config.DEFAULT_MAX_STEPS
    created_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    lock: threading.Lock = field(default_factory=threading.Lock)
    busy: bool = False
    turns: int = 0
    last_trajectory: dict | None = None


SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()
STRATEGIES = ["none", "window", "truncate", "summary"]


def _sess(sid: str) -> Session:
    s = SESSIONS.get(sid)
    if s is None:
        raise HTTPException(404, "会话不存在或服务重启了，请点新建对话。")
    return s


@app.get("/")
def index():
    return FileResponse(config.ROOT / "service" / "static" / "index.html",
                        headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/api/health")
def health():
    sr = skill_registry()
    return {"ok": True, "app": config.APP_TITLE, "model": llm_client.get_model(),
            "key_configured": llm_client.api_key_present(),
            "strategies": STRATEGIES, "default_budget": config.DEFAULT_BUDGET,
            "default_strategy": "truncate", "memory_db": str(config.MEMORY_DB),
            "token_counter": ContextManager().counter.name,
            "skills": len(sr.list_skills()), "skill_errors": sr.errors,
            "ocr_available": ocr_available(), "ocr_engine": "RapidOCR（本地 CPU）",
            "testcase_output_root": str(config.TESTCASE_OUTPUT_ROOT)}


@app.get("/api/tools")
def tools_info():
    models = {
        "classify_title": {"primary": "week6 BERT 分类",
                           "checkpoint": config.W6_CKPT.exists(), "path": str(config.W6_CKPT)},
        "extract_events": {"primary": "week7 BERT-CRF", "backends": ["crf", "linear"],
                           "checkpoint": config.W7_CKPT_CRF.exists(), "path": str(config.W7_CKPT_CRF)},
        "match_text": {"primary": "week8 BiEncoder + BM25 + CrossEncoder",
                       "backends": ["hybrid", "cross", "bi", "bm25"],
                       "checkpoint": config.W8_CROSS_CKPT.exists() and config.W8_BI_CKPT.exists(),
                       "path": str(config.W8_DIR / "outputs" / "checkpoints")},
        "search_public_web": {"primary": "week10 多源联网搜索（无 Key 时 Bing 回退）",
                              "bocha_key": bool(__import__("os").getenv("BOCHA_API_KEY"))},
    }
    return {"tools": registry.schemas_for_ui(), "models": models}


@app.get("/api/skills")
def skills_info():
    sr = skill_registry()
    rows = []
    for s in sr.list_skills():
        rows.append({**s, "body": sr.load(s["name"]),
                     "body_tokens": ContextManager().counter.count_text(sr.load(s["name"]))})
    return {"skills": rows, "index": sr.index_block(),
            "index_tokens": ContextManager().counter.count_text(sr.index_block()),
            "errors": sr.errors}


@app.post("/api/uploads")
async def upload_image(file: UploadFile = File(...)):
    """上传图片/需求文档/Excel模板：图片做OCR，文档本地抽文本；返回附件 id。"""
    raw = await file.read(max(config.MAX_IMAGE_BYTES, config.MAX_DOC_BYTES) + 1)
    try:
        meta = await run_in_threadpool(ATTACHMENTS.save, raw, file.filename or "upload")
    except AttachmentError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "attachment": ATTACHMENTS.public(meta)}


@app.get("/api/attachments/{aid}")
def attachment_info(aid: str):
    meta = ATTACHMENTS.get(aid)
    if meta is None:
        raise HTTPException(404, "附件不存在")
    return ATTACHMENTS.public(meta)


@app.get("/api/attachments/{aid}/image")
def attachment_image(aid: str):
    meta = ATTACHMENTS.get(aid)
    if meta is None:
        raise HTTPException(404, "附件不存在")
    p = ATTACHMENTS.root / f"{aid}{meta['ext']}"
    return FileResponse(p)


@app.post("/api/sessions")
def new_session(req: NewSession):
    if req.strategy not in STRATEGIES:
        raise HTTPException(400, f"strategy 必须属于 {STRATEGIES}")
    sid = uuid.uuid4().hex[:12]
    mgr = ContextManager(budget=req.budget, strategy=req.strategy,
                         summarizer=_default_summary)
    s = Session(id=sid, manager=mgr, max_steps=req.max_steps)
    SESSIONS[sid] = s
    return {"session_id": sid, "budget": mgr.budget, "strategy": mgr.strategy,
            "max_steps": max_steps_of(s)}


def max_steps_of(s: Session) -> int:
    return int(s.max_steps)


def _default_summary(text: str) -> str:
    return llm_client.simple_chat_text([
        {"role": "system", "content": "把旧对话压缩成 300 字以内的进度摘要，保留关键事实、数字和工具结论。只输出摘要。"},
        {"role": "user", "content": text[:12000]},
    ])


@app.post("/api/sessions/{sid}/config")
def update_config(sid: str, req: ConfigReq):
    s = _sess(sid)
    if s.busy:
        raise HTTPException(409, "这一轮还在运行，等结束再改配置。")
    if req.strategy is not None:
        if req.strategy not in STRATEGIES:
            raise HTTPException(400, f"strategy 必须属于 {STRATEGIES}")
        s.manager.strategy = req.strategy
    if req.budget is not None:
        s.manager.budget = req.budget
    if req.max_steps is not None:
        s.max_steps = req.max_steps
    return {"budget": s.manager.budget, "strategy": s.manager.strategy, "max_steps": s.max_steps}


@app.post("/api/sessions/{sid}/turn")
def turn(sid: str, req: TurnReq):
    s = _sess(sid)
    q = (req.question or "").strip()
    aid_list = list(dict.fromkeys(req.attachment_ids or []))
    if len(aid_list) > config.MAX_ATTACHMENTS_PER_TURN:
        raise HTTPException(400, f"每轮最多 {config.MAX_ATTACHMENTS_PER_TURN} 张图片。")
    metas = []
    for aid in aid_list:
        meta = ATTACHMENTS.get(aid)
        if meta is None:
            raise HTTPException(404, f"附件不存在：{aid}")
        metas.append(meta)
    if not q and not metas:
        raise HTTPException(400, "问题不能为空（只发图片时可以不写字）。")
    if not q:
        q = "请阅读并整理上传文件的内容。"
    if len(q) > 12000:
        raise HTTPException(400, "单条输入不超过 12000 字，避免一次塞满上下文。")
    attachment_text = "\n\n".join(ATTACHMENTS.context_text(m) for m in metas)
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "上一轮还在运行，请等它结束。")
    s.busy = True
    events: queue.Queue = queue.Queue()
    turn_no = s.turns + 1

    def worker():
        try:
            entries, memblock = MEMORY.recall(q, counter=s.manager.counter,
                                              budget_tokens=config.MEMORY_BUDGET)
            events.put({"type": "memory", "count": len(entries),
                        "keys": [e["key"] for e in entries],
                        "block_tokens": s.manager.counter.count_text(memblock)})
            if metas:
                events.put({"type": "attachments", "count": len(metas),
                            "items": [{"id": m["id"], "name": m.get("original_name", ""),
                                       "kind": m.get("kind"),
                                       "ocr_status": m.get("ocr_status"),
                                       "chars": m.get("text_chars", len(m.get("ocr_text") or ""))} for m in metas],
                            "tokens": s.manager.counter.count_text(attachment_text)})
            def emit(ev):
                events.put(ev)
            traj = run_agent(q, history=s.history, memory_block=memblock,
                             manager=s.manager, max_steps=s.max_steps, emit=emit,
                             attachment_text=attachment_text)
            s.turns = turn_no
            s.last_trajectory = traj.to_dict()
            path = TRACE_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{sid}.json"
            path.write_text(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
            events.put({"type": "saved", "path": str(path)})
        except Exception as e:
            events.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            s.busy = False
            try:
                s.lock.release()
            except RuntimeError:
                pass
            events.put(None)

    threading.Thread(target=worker, daemon=True, name=f"turn-{sid}").start()

    def gen():
        while True:
            try:
                item = events.get(timeout=12)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            if item is None:
                break
            yield "data: " + json.dumps(item, ensure_ascii=False, default=str) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/sessions/{sid}")
def session_info(sid: str):
    s = _sess(sid)
    return {"session_id": sid, "busy": s.busy, "turns": s.turns,
            "budget": s.manager.budget, "strategy": s.manager.strategy,
            "max_steps": s.max_steps, "history_len": len(s.history),
            "last_trajectory": s.last_trajectory}


@app.get("/api/memory")
def list_memory():
    return {"entries": MEMORY.list_entries(), "log": MEMORY.log_rows(30)}


@app.post("/api/memory")
def add_memory(req: MemReq):
    r = MEMORY.add(req.kind, req.key, req.text, source="web:manual", confidence=req.confidence)
    if not r.get("ok"):
        raise HTTPException(400, r.get("reason", "写入被拒"))
    return r


@app.delete("/api/memory/{mid}")
def delete_memory(mid: int):
    if not MEMORY.delete(mid):
        raise HTTPException(404, "记忆条目不存在")
    return {"ok": True}


@app.post("/api/memory/clear")
def clear_memory():
    return {"ok": True, "deleted": MEMORY.clear()}
