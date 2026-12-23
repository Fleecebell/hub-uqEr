"""FastAPI 服务：对话流（SSE）+ 搜索工具自检 + 会话记忆。"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import traceback
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.config import PROJECT_ROOT, Settings, get_settings
from agent.llm import LLMClient, LLMConfigError, LLMError
from agent.loop import run_agent
from agent.session import Session
from agent.tools import registry, search
from agent.tools.base import ToolContext

STATIC_DIR = PROJECT_ROOT / "static"
MAX_SESSIONS = 200
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionStore:
    """进程内会话表；只保存对话与来源，不落盘。"""

    def __init__(self) -> None:
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, conversation_id: str | None = None) -> tuple[Session | None, bool]:
        """占用一个会话开始回答。返回 (session, busy)。"""
        with self._lock:
            cid = conversation_id if conversation_id and ID_RE.match(conversation_id) else None
            if cid is None:
                cid = uuid.uuid4().hex[:16]
            if cid in self._sessions:
                session = self._sessions[cid]
                if session.running:
                    return session, True
                self._sessions.move_to_end(cid)
            else:
                session = Session(id=cid)
                self._sessions[cid] = session
            session.running = True
            self._evict()
            return session, False

    def finish(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.running = False

    def reset(self, conversation_id: str) -> bool | None:
        """返回 True=已清空，False=正在运行，None=会话不存在。"""
        with self._lock:
            session = self._sessions.get(conversation_id)
            if session is None:
                return None
            if session.running:
                return False
            session.reset()
            return True

    def get(self, conversation_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(conversation_id)

    def _evict(self) -> None:
        # 只淘汰空闲会话，防止把正在跑的对话丢掉
        for cid in list(self._sessions):
            if len(self._sessions) <= MAX_SESSIONS:
                break
            s = self._sessions[cid]
            if not s.running:
                self._sessions.pop(cid, None)


STORE = SessionStore()
READY = {"llm": False, "kg": False, "error": ""}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        settings = get_settings()
        READY["llm"] = settings.llm_ready
    except ValueError as e:
        READY["error"] = str(e)
    try:
        from agent.tools.kg import _graph
        _graph()
        READY["kg"] = True
    except Exception as e:
        READY["error"] = f"{READY['error']} 图谱加载失败：{type(e).__name__}: {e}"
    # 不主动联网预热搜索：避免服务启动被外网阻塞；首次搜索由工具自己处理超时与降级。
    yield


app = FastAPI(title="观潮研究 Agent · 第十周作业", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    question: str
    conversation_id: str | None = None
    max_steps: int | None = None


class SearchRequest(BaseModel):
    query: str
    max_results: int = 5
    site: str = ""


class ResetRequest(BaseModel):
    conversation_id: str


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _error_stream(message: str, code: str, conversation_id: str | None = None):
    async def gen():
        yield _sse({"type": "start", "conversation_id": conversation_id, "tools": [],
                    "model": ""})
        yield _sse({"type": "error", "message": message, "code": code})
        yield _sse({"type": "done"})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


def _safe_settings() -> Settings:
    return get_settings()


def _health_payload() -> dict:
    try:
        settings = _safe_settings()
    except ValueError as e:
        return {"ok": False, "llm_configured": False, "error": str(e), **READY}
    graph_info = {"nodes": 0, "edges": 0}
    try:
        from agent.tools.kg import _graph
        g = _graph()
        graph_info = {"nodes": len(g.nodes), "edges": len(g.edges)}
    except Exception as e:
        READY["error"] = f"图谱加载失败：{type(e).__name__}: {e}"
    return {
        "ok": True,
        "llm_configured": settings.llm_ready,
        "llm_model": settings.llm_model,
        "llm_base_url": settings.llm_base_url,
        "search_provider": settings.search_provider,
        "search_label": settings.search_label,
        "graph": graph_info,
        "max_steps": settings.max_agent_steps,
        "error": READY.get("error", ""),
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return _health_payload()


@app.get("/api/meta")
def meta():
    payload = _health_payload()
    examples = [
        {"category": "联网搜索", "q": "海康威视2025年的营业收入和净利润分别是多少？请打开年报原文核对。",
         "note": "web_search → open_url（PDF）"},
        {"category": "联网搜索", "q": "最近一个月有什么值得关注的人工智能行业动态？",
         "note": "多轮搜索 + 来源比对"},
        {"category": "年报图谱", "q": "萤石网络的间接控股股东是谁？请给出完整控股链。",
         "note": "query_kg · chain（多跳）"},
        {"category": "年报图谱", "q": "国睿科技和四创电子之间有没有直接关联交易？",
         "note": "query_kg · exists（否证）"},
        {"category": "年报图谱", "q": "中国电子科技集团有限公司控制的上市公司一共有几家？",
         "note": "query_kg · listed（聚合）"},
        {"category": "年报图谱", "q": "萤石网络2024年向海康威视的关联采购金额是多少？",
         "note": "query_kg · related（时序）"},
    ]
    return {
        **payload,
        "tools": registry.get_specs(),
        "examples": examples,
        "graph_files": "data/kg/nodes.jsonl + edges.jsonl（本课第 10 周语料）",
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    question = (req.question or "").strip()
    if not question:
        return _error_stream("问题不能为空。", "bad_request", req.conversation_id)
    if len(question) > 4000:
        return _error_stream("问题太长（超过 4000 字），请分段提问。", "bad_request",
                             req.conversation_id)

    try:
        settings = _safe_settings()
    except ValueError as e:
        return _error_stream(f"配置错误：{e}", "config_error", req.conversation_id)

    if not settings.llm_ready:
        return _error_stream(
            "尚未配置模型 API Key。请在 week10/.env 中填写 "
            "LLM_API_KEY（或 DEEPSEEK_API_KEY），然后重启服务。"
            "现在仍可以使用「仅搜索」按钮或命令行 `python main.py search` 自检联网搜索。",
            "no_llm", req.conversation_id,
        )

    session, busy = STORE.begin(req.conversation_id)
    if session is None or busy:
        return _error_stream("当前会话正在回答上一个问题，请等它结束后再发。", "busy",
                             getattr(session, "id", req.conversation_id))

    async_queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        try:
            loop.call_soon_threadsafe(async_queue.put_nowait, event)
        except RuntimeError:
            pass

    max_steps = req.max_steps
    if max_steps is not None:
        max_steps = max(1, min(int(max_steps), 12))

    def worker() -> None:
        try:
            llm = LLMClient(settings)
            run_agent(question, session, llm=llm, max_steps=max_steps, emit=emit)
        except LLMConfigError as e:
            emit({"type": "error", "message": str(e), "code": "no_llm",
                  "conversation_id": session.id})
        except LLMError as e:
            emit({"type": "error", "message": f"模型调用失败：{e}", "code": "llm_error",
                  "conversation_id": session.id})
        except Exception as e:
            traceback.print_exc()
            emit({"type": "error", "message": f"服务内部错误：{type(e).__name__}: {e}",
                  "code": "internal_error", "conversation_id": session.id})
        finally:
            STORE.finish(session.id)
            emit({"type": "done", "conversation_id": session.id})

    threading.Thread(target=worker, daemon=True, name=f"agent-{session.id}").start()

    async def gen():
        while True:
            try:
                event = await asyncio.wait_for(async_queue.get(), timeout=10.0)
            except asyncio.TimeoutError:
                # SSE 注释心跳：防止反向代理/浏览器在长工具调用时空闲断开
                yield ": ping\n\n"
                continue
            yield _sse(event)
            if event.get("type") == "done":
                break

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no",
                                      "Connection": "keep-alive"})


@app.post("/api/search")
def direct_search(req: SearchRequest):
    """不调用模型，直接跑联网搜索，用于无 Key 环境和工具自检。"""
    query = (req.query or "").strip()
    if not query:
        return {"ok": False, "error_type": "bad_args", "content": "query 不能为空。",
                "data": None, "latency_ms": 0}
    session = Session()
    ctx = ToolContext(session=session, question=query)
    return search.web_search(ctx, query, max_results=req.max_results, site=req.site or "")


@app.post("/api/session/reset")
def reset_session(req: ResetRequest):
    result = STORE.reset(req.conversation_id)
    if result is None:
        return {"ok": True, "message": "会话不存在（可能是新对话或已过期）。"}
    if result is False:
        return {"ok": False, "message": "会话正在运行，不能清空。"}
    return {"ok": True, "message": "会话已清空。"}
