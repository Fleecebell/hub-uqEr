"""Agent 循环：模型 → 工具调用 → 观察 → 再问模型。

同一个循环支撑 CLI 和 Web。接入方式（函数调用 / 命令行 / MCP）不在本作业范围内，
但工具调用协议仍然是 OpenAI function-calling 的标准格式。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .llm import LLMClient
from .prompts import build_system_prompt
from .session import Session
from .tools import registry
from .tools.base import ToolContext

Emit = Callable[[dict], None]
_CITE_RE = re.compile(r"\[([sS]\d+)\]")


@dataclass
class Step:
    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    data: dict | None = None

    def to_dict(self) -> dict:
        return {
            "step": self.step, "thought": self.thought, "tool": self.tool,
            "args": self.args, "observation": self.observation, "ok": self.ok,
            "error_type": self.error_type, "latency_ms": self.latency_ms,
            "tokens": self.tokens, "data": self.data,
        }


@dataclass
class Trajectory:
    question: str
    mode: str = "agent"
    model: str = ""
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)
    sources: list[dict] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    stop_reason: str = "answer"

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "mode": self.mode, "model": self.model,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer, "total_ms": self.total_ms,
            "total_tokens": self.total_tokens, "step_count": self.step_count,
            "error_count": self.error_count, "sources": self.sources,
            "cited_ids": self.cited_ids, "invalid_citations": self.invalid_citations,
            "stop_reason": self.stop_reason,
        }


def _safe_emit(emit: Emit | None, event: dict) -> None:
    if emit is None:
        return
    try:
        emit(event)
    except Exception:
        # 前端断开不应导致 Agent 崩溃；轨迹仍然会完整返回。
        pass


def _content_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _tool_call_parts(tc: Any) -> tuple[str, str, str]:
    """兼容 SDK 对象；测试时也兼容简单命名空间对象。"""
    cid = str(getattr(tc, "id", "") or "")
    fn = getattr(tc, "function", None)
    if fn is None and isinstance(tc, dict):
        fn = tc.get("function")
        cid = cid or str(tc.get("id", "") or "")
    name = str(getattr(fn, "name", "") or (fn.get("name") if isinstance(fn, dict) else "") or "")
    raw_args = getattr(fn, "arguments", None)
    if raw_args is None and isinstance(fn, dict):
        raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        raw_args = json.dumps(raw_args, ensure_ascii=False)
    return cid, name, str(raw_args or "{}")


def _select_source_ids(ctx: ToolContext, answer: str) -> tuple[list[str], list[str], list[str]]:
    registry_ = ctx.session.sources
    cited = registry_.cited_ids(answer)
    all_ids = sorted(set(ctx.turn_sources) | set(cited),
                     key=lambda s: int(re.sub(r"\D", "", s) or 0))
    invalid: list[str] = []
    for token in _CITE_RE.findall(answer or ""):
        sid = token.upper()
        if registry_.get(sid) is None and sid not in invalid:
            invalid.append(sid)
    return cited, all_ids, invalid


def _final_event(traj: Trajectory, ctx: ToolContext, session: Session,
                 usage: dict, stop_reason: str) -> dict:
    return {
        "type": "final",
        "conversation_id": session.id,
        "answer": traj.final_answer,
        "steps": [s.to_dict() for s in traj.steps],
        "sources": traj.sources,
        "cited_ids": traj.cited_ids,
        "invalid_citations": traj.invalid_citations,
        "total_ms": traj.total_ms,
        "total_tokens": traj.total_tokens,
        "model": traj.model,
        "stop_reason": stop_reason,
    }


def run_agent(
    question: str,
    session: Session,
    *,
    llm: LLMClient | None = None,
    max_steps: int | None = None,
    emit: Emit | None = None,
    tools: list[dict] | None = None,
    dispatch: Callable[[str, dict, ToolContext], dict] | None = None,
) -> Trajectory:
    """跑一次完整问答。"""
    from .config import get_settings
    settings = get_settings()
    if max_steps is None:
        max_steps = settings.max_agent_steps
    max_steps = max(1, min(int(max_steps), 15))
    if not (question or "").strip():
        raise ValueError("问题不能为空")

    llm = llm or LLMClient(settings)
    tools = registry.openai_tools() if tools is None else tools
    dispatch = dispatch or registry.dispatch

    ctx = ToolContext(session=session, question=question.strip())
    traj = Trajectory(
        question=question.strip(),
        mode="agent",
        model=getattr(getattr(llm, "settings", None), "llm_model", "") or "",
    )
    started = time.perf_counter()
    final_usage = {"prompt": 0, "completion": 0}

    messages: list[dict] = [
        {"role": "system", "content": build_system_prompt(max_steps)},
        *session.for_llm(),
        {"role": "user", "content": question.strip()},
    ]
    _safe_emit(emit, {
        "type": "start", "conversation_id": session.id, "question": question.strip(),
        "tools": [t.get("function", {}).get("name", "") for t in tools],
        "model": traj.model, "max_steps": max_steps,
    })

    stop_reason = "answer"
    step_no = 0
    while step_no < max_steps:
        msg, usage = llm.chat(messages, tools=tools)
        for key in final_usage:
            final_usage[key] += int((usage or {}).get(key, 0) or 0)

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            traj.final_answer = _content_text(msg) or "（模型没有返回文字内容。）"
            stop_reason = "answer"
            break

        assistant_content = _content_text(msg)
        call_parts: list[tuple[str, str, str]] = []
        for tc in tool_calls:
            cid, name, raw_args = _tool_call_parts(tc)
            if not cid:
                cid = f"call_{step_no + len(call_parts) + 1}"
            call_parts.append((cid, name or "unknown", raw_args))
        messages.append({
            "role": "assistant",
            "content": assistant_content,
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": raw_args},
                }
                for (cid, name, raw_args) in call_parts
            ],
        })

        for cid, name, raw_args in call_parts:
            if step_no >= max_steps:
                # 同一条 assistant 消息可能带多个并行 tool_calls；超出预算的调用不能再执行，
                # 但仍必须回填一个 tool 消息，否则下一轮消息序列不合法。
                messages.append({
                    "role": "tool", "tool_call_id": cid,
                    "content": (f"已达到最大工具调用步数（{max_steps}），本次调用未执行。"
                                "请仅根据已经拿到的观察作答，并明确说明还缺哪些信息。"),
                })
                continue
            step_no += 1
            thought = assistant_content
            _safe_emit(emit, {"type": "tool_start", "step": step_no, "tool": name,
                              "args": _safe_args(raw_args), "raw_args": raw_args,
                              "thought": thought})
            parse_err = ""
            args: dict = {}
            try:
                parsed = json.loads(raw_args or "{}")
                if not isinstance(parsed, dict):
                    raise ValueError("参数必须是 JSON object")
                args = parsed
            except (json.JSONDecodeError, ValueError) as e:
                parse_err = f"参数不是合法 JSON object：{e}"
                args = {}

            if parse_err:
                result = {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                          "content": parse_err, "data": None}
            else:
                try:
                    result = dispatch(name, args, ctx)
                except Exception as e:
                    result = {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                              "content": f"工具执行异常：{type(e).__name__}: {e}", "data": None}

            observation = str(result.get("content", "") or "")
            step = Step(
                step=step_no, thought=thought, tool=name, args=args,
                observation=observation, ok=bool(result.get("ok")),
                error_type=result.get("error_type"),
                latency_ms=int(result.get("latency_ms") or 0),
                tokens=dict(usage or {}), data=result.get("data"),
            )
            traj.steps.append(step)
            messages.append({"role": "tool", "tool_call_id": cid, "content": observation})
            _safe_emit(emit, {"type": "step", "step": step.to_dict()})

        if step_no >= max_steps:
            break

    if not traj.final_answer:
        # 步数用尽，强制收尾：再给一次「只准说话、不准调工具」的机会
        traj.final_answer = _forced_summary(messages, llm, step_no, max_steps)
        stop_reason = "max_steps"

    cited, source_ids, invalid = _select_source_ids(ctx, traj.final_answer)
    traj.cited_ids = cited
    traj.invalid_citations = invalid
    traj.sources = session.sources.snapshot(source_ids)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = final_usage
    traj.stop_reason = stop_reason

    session.add_turn(question.strip(), traj.final_answer)
    _safe_emit(emit, _final_event(traj, ctx, session, final_usage, stop_reason))
    return traj


def _safe_args(raw_args: str) -> dict:
    try:
        value = json.loads(raw_args or "{}")
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _forced_summary(messages: list[dict], llm, step_no: int, max_steps: int) -> str:
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请只根据上面已经拿到的信息回答用户；拿不到的部分直接说明，不要编造。"
            "不要再请求调用工具。"
        ),
    }]
    try:
        msg, _usage = llm.chat(closing, tools=None)
        text = _content_text(msg)
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}: {e}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
