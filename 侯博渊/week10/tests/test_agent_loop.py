import copy
import json
from types import SimpleNamespace

from agent.loop import run_agent
from agent.session import Session


def final_message(text):
    return SimpleNamespace(content=text, tool_calls=None)


def tool_call_message(*calls):
    """calls: (id, name, args_dict_or_raw_string)"""
    tool_calls = []
    for cid, name, args in calls:
        raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        tool_calls.append(SimpleNamespace(
            id=cid,
            function=SimpleNamespace(name=name, arguments=raw),
        ))
    return SimpleNamespace(content="", tool_calls=tool_calls)


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, temperature=0.1):
        self.calls.append({"messages": copy.deepcopy(messages), "tools": tools})
        if not self.responses:
            raise AssertionError("FakeLLM 的脚本已用尽")
        return self.responses.pop(0), {"prompt": 10, "completion": 5}


def make_dispatch(log):
    def fake_dispatch(name, args, ctx):
        log.append((name, dict(args)))
        if name == "web_search":
            src = ctx.register_web(
                "https://example.com/a", title="Example", snippet="snippet",
                provider="fake", published="2026-04-18",
            )
            return {"ok": True, "latency_ms": 12, "data": {"provider": "fake"},
                    "content": f"搜索结果 [{src.id}] Example"}
        if name == "query_kg":
            return {"ok": True, "latency_ms": 1, "data": {"exists": False},
                    "content": "图谱结果：没有直接边"}
        return {"ok": True, "latency_ms": 1, "data": None, "content": "ok"}
    return fake_dispatch


def test_single_tool_then_final_with_citation():
    events = []
    log = []
    fake = FakeLLM([
        tool_call_message(("call_1", "web_search", {"query": "海康威视 2025 年报"})),
        final_message("结论：2025 年营业收入见 [S1]。"),
    ])
    session = Session()
    traj = run_agent("海康威视2025年营业收入是多少", session, llm=fake,
                     max_steps=4, emit=events.append, dispatch=make_dispatch(log))
    assert traj.step_count == 1
    assert traj.steps[0].ok is True
    assert traj.steps[0].tool == "web_search"
    assert traj.final_answer == "结论：2025 年营业收入见 [S1]。"
    assert traj.cited_ids == ["S1"]
    assert [s["id"] for s in traj.sources] == ["S1"]
    assert events[0]["type"] == "start"
    assert any(e["type"] == "step" for e in events)
    assert events[-1]["type"] == "final"
    # 第二次调用必须已经带回 assistant tool_call 和 tool 结果，协议才合法
    second_messages = fake.calls[1]["messages"]
    assert second_messages[-2]["role"] == "assistant"
    assert second_messages[-2]["tool_calls"][0]["id"] == "call_1"
    assert second_messages[-1]["role"] == "tool"
    assert second_messages[-1]["tool_call_id"] == "call_1"
    assert session.history[-2]["role"] == "user"
    assert session.history[-1]["role"] == "assistant"


def test_invalid_json_arguments_become_tool_error():
    log = []
    fake = FakeLLM([
        tool_call_message(("call_bad", "web_search", "{not json")),
        final_message("参数错了，我改为直接说明。"),
    ])
    traj = run_agent("x", Session(), llm=fake, max_steps=3,
                     dispatch=make_dispatch(log))
    assert log == []  # 参数解析失败时不会执行工具
    assert traj.steps[0].ok is False
    assert traj.steps[0].error_type == "exec_error"
    assert "JSON" in traj.steps[0].observation
    assert traj.final_answer


def test_parallel_tool_calls_keep_protocol_valid():
    fake = FakeLLM([
        tool_call_message(
            ("call_a", "web_search", {"query": "q1"}),
            ("call_b", "query_kg", {"op": "exists", "company": "A", "party": "B"}),
        ),
        final_message("两个工具都返回了 [S1]。"),
    ])
    traj = run_agent("x", Session(), llm=fake, max_steps=4, dispatch=make_dispatch([]))
    assert traj.step_count == 2
    assistant = fake.calls[1]["messages"][-3]
    assert [tc["id"] for tc in assistant["tool_calls"]] == ["call_a", "call_b"]
    tool_messages = fake.calls[1]["messages"][-2:]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_a", "call_b"]


def test_parallel_tool_calls_respect_max_steps_budget():
    fake = FakeLLM([
        tool_call_message(
            ("call_a", "web_search", {"query": "q1"}),
            ("call_b", "web_search", {"query": "q2"}),
        ),
        final_message("预算用尽后的总结。"),
    ])
    traj = run_agent("x", Session(), llm=fake, max_steps=1, dispatch=make_dispatch([]))
    assert traj.step_count == 1
    assert traj.stop_reason == "max_steps"
    assert traj.final_answer == "预算用尽后的总结。"
    # 两个 tool_call 都必须有对应的 tool 消息；第二个以「未执行」占位，否则下一轮请求非法
    last_messages = fake.calls[-1]["messages"]
    tool_msgs = [m for m in last_messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_a", "call_b"]
    assert "工具调用步数" in tool_msgs[1]["content"]


def test_max_steps_forces_final_summary_without_tools():
    fake = FakeLLM([
        tool_call_message(("call_1", "web_search", {"query": "q"})),
        final_message("步数用尽后的总结 [S1]"),
    ])
    traj = run_agent("x", Session(), llm=fake, max_steps=1, dispatch=make_dispatch([]))
    assert traj.stop_reason == "max_steps"
    assert "总结" in traj.final_answer
    assert traj.step_count == 1
    assert fake.calls[-1]["tools"] is None
    assert fake.calls[-1]["messages"][-1]["role"] == "user"


def test_multi_turn_history_and_source_ids_persist():
    fake = FakeLLM([
        tool_call_message(("call_1", "web_search", {"query": "q"})),
        final_message("第一轮回答 [S1]"),
        final_message("第二轮继续引用 [S1]"),
    ])
    session = Session()
    dispatch = make_dispatch([])
    first = run_agent("第一问", session, llm=fake, max_steps=3, dispatch=dispatch)
    second = run_agent("第二问", session, llm=fake, max_steps=3, dispatch=dispatch)
    assert first.final_answer.endswith("[S1]")
    assert second.cited_ids == ["S1"]
    assert [s["id"] for s in second.sources] == ["S1"]
    messages = fake.calls[-1]["messages"]
    assert any(m["role"] == "assistant" and "第一轮回答" in m["content"] for m in messages)
    assert messages[-1]["role"] == "user" and messages[-1]["content"] == "第二问"
    assert len(session.history) == 4


def test_invalid_citation_and_sources_without_citation():
    fake = FakeLLM([
        tool_call_message(("call_1", "web_search", {"query": "q"})),
        final_message("回答里写了不存在的 [S9]，但工具给过 S1。"),
    ])
    traj = run_agent("x", Session(), llm=fake, max_steps=3, dispatch=make_dispatch([]))
    assert traj.cited_ids == []
    assert traj.invalid_citations == ["S9"]
    assert [s["id"] for s in traj.sources] == ["S1"]

    fake2 = FakeLLM([
        tool_call_message(("call_1", "web_search", {"query": "q"})),
        final_message("这次没有写引用。"),
    ])
    traj2 = run_agent("x", Session(), llm=fake2, max_steps=3, dispatch=make_dispatch([]))
    assert traj2.sources and traj2.cited_ids == []


def test_no_tool_answer():
    fake = FakeLLM([final_message("直接回答。")])
    traj = run_agent("你好", Session(), llm=fake, max_steps=3, dispatch=make_dispatch([]))
    assert traj.step_count == 0
    assert traj.final_answer == "直接回答。"
