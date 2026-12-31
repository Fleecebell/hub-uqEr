"""公告雷达主循环：每轮向 ContextManager 要消息，调模型→执行工具→回填。"""
from __future__ import annotations

import json
import time

from common import llm_client
from common.trajectory import Step, Trajectory
from .context import ContextManager, Turn
from tools import registry
from skills.registry import default_registry as default_skills

SYSTEM_PROMPT = """你是「公告雷达」——一个面向投研公告、新闻标题和短文本的分析助手。你不做投资建议。

你的工具：
- classify_title：给新闻/公告标题分主题、细分类、相关性与建议队列。
- extract_events：从公告/新闻正文抽事件类型、触发词和论元。
- match_text：比较/排序两段或多段文字（只作语义参考，不是事实核验器）。
- calculate / percentage / convert_unit：安全计算与单位换算。
- search_public_web：查公开网页的时效信息，必须带来源；失败时不要编造。
- memory_search / memory_write：查/写长期记忆。用户明确说“记住”时可用 memory_write；不要记凭据、证件号或你的猜测。

工作规则：
1. 涉及公告归类、事件、金额、股权等事实时优先调用工具；工具失败就如实说查不到及原因。
2. 分类和匹配模型来自教学数据，输出只是参考信号；结合结果谨慎措辞，不把低置信度当事实。
3. 一个回答需要多个动作时逐步调用工具；同一调用失败两次就换方法或停止，不要原样死循环。
4. 长期记忆只作参考，若与新的工具结果冲突，以新结果为准。
5. 最终回答先给简短结论，再列工具依据/关键结果，最后说明不确定性或建议动作。不要声称你调用了没有调用过的工具。
6. 系统提示里的【技能索引】只是目录；只有问题命中且本轮消息末尾出现【已加载技能正文】的技能，才按其步骤执行。不要臆测未加载技能的内容。
7. 如果用户上传了需求文档并要求生成/写测试用例（例如“生成测试用例，放到桌面上”，不要求必须说出“模板”二字）：按【testcase-generation】技能完成全部步骤。用户没有另传 Excel 模板时，不要停下来要模板：inspect_testcase_template/write_testcase_file 的 template_id 省略或传 "default"，会自动使用 harness 自带的 templates\测试用例模板.xlsx；用户上传了别的模板才用它的附件 id。先读需求和模板，生成 cases/coverage，再写入选定目录（未指定用默认输出根目录）；不要只在聊天里贴用例，不要修改输入模板。成功后把真实文件路径、写入条数、覆盖行数和待确认项告诉用户。
8. 如果用户反馈刚生成的测试用例不符合要求并给出可复用的修改规则（“以后都这样/下次按这个方式写”），按 testcase-generation 的“记住用户的测试用例风格”调用 memory_write(kind="preference", key="pref.testcase.<主题>", text="<可直接执行的规则>", confidence=0.95)，并告诉用户已记住；以后生成前先应用系统自动注入的 pref.testcase.* 长期偏好。不要只口头答应不记录，也不要把本轮一次性补充当成全局风格。
"""


def _emit(emit, event: dict) -> None:
    if emit is not None:
        try:
            emit(event)
        except Exception:
            pass


def _assistant_to_dict(msg) -> dict:
    return {"role": "assistant", "content": msg.content or ""}


def run_agent(question: str, *, history: list[Turn] | None = None,
              memory_block: str = "", manager: ContextManager | None = None,
              max_steps: int = 8, emit=None, system: str = SYSTEM_PROMPT,
              skills_enabled: bool = True, attachment_text: str = "") -> Trajectory:
    """就地追加 history；返回轨迹。调用方的 history 是跨轮上下文。"""
    if history is None:
        history = []
    cm = manager or ContextManager()
    traj = Trajectory(question=question)
    started = time.perf_counter()
    tools = registry.get_python_schema()
    skill_index = ""
    skill_names: list[str] = []
    skill_text = ""
    if skills_enabled:
        sreg = default_skills()
        skill_index = sreg.index_block()
        skill_names, skill_text = sreg.context_for(question)
    system_for_call = system + ("\n\n" + skill_index if skill_index else "")
    history.append(Turn(role="user", content=question, kind="user",
                        memory=memory_block, skill_text=skill_text,
                        attachment_text=attachment_text))
    _emit(emit, {"type": "start", "question": question, "tools": registry.tool_names(),
                 "budget": cm.budget, "strategy": cm.strategy,
                 "memory_injected": bool(memory_block)})
    _emit(emit, {"type": "skill", "names": skill_names,
                 "tokens": cm.counter.count_text(skill_text)})
    if attachment_text:
        _emit(emit, {"type": "attachment",
                     "tokens": cm.counter.count_text(attachment_text)})
    step_no = 0
    round_no = 0
    while step_no < max_steps:
        messages, ledger = cm.build(system_for_call, tools, history)
        round_no += 1
        if ledger.compacted:
            _emit(emit, {"type": "compaction", "round": round_no, "ledger": ledger.to_dict()})
        try:
            msg, usage = llm_client.chat(messages, tools=tools)
        except Exception as e:
            # 调用失败时保留已产生的消息与错误，供调用方把未完成轮记进轨迹。
            e.partial_history = history
            e.partial_trajectory = traj
            _emit(emit, {"type": "error", "message": f"{type(e).__name__}: {e}"})
            raise
        ledger.skills_index_tokens = cm.counter.count_text(skill_index)
        ledger.skill_body_tokens = sum(cm.counter.count_text(t.skill_text)
                                       for t in history if t.role == "user")
        ledger.skills_loaded = list(skill_names)
        ledger.attachment_tokens = sum(cm.counter.count_text(t.attachment_text)
                                       for t in history if t.role == "user")
        ledger.usage = usage
        traj.context_rounds.append(ledger.to_dict())
        _emit(emit, {"type": "context", "round": round_no, "ledger": ledger.to_dict(),
                     "window": cm.summary_snapshot(messages)})
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            traj.final_answer = (msg.content or "").strip()
            if traj.final_answer:
                history.append(Turn(role="assistant", content=traj.final_answer, kind="final"))
            break
        norm_calls = [{"id": tc.id, "type": "function",
                       "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                      for tc in tool_calls]
        history.append(Turn(role="assistant", content=msg.content or "",
                            tool_calls=norm_calls, kind="assistant_tool_calls"))
        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args, parse_err = {}, f"参数不是合法 JSON：{e}"
            _emit(emit, {"type": "tool_start", "step": step_no, "tool": name,
                         "args": args, "raw_args": raw_args})
            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "param",
                       "latency_ms": 0, "data": None}
            else:
                res = registry.dispatch(name, args)
            step = Step(step=step_no, tool=name, args=args,
                        observation=res.get("content", ""), ok=bool(res.get("ok")),
                        error_type=res.get("error_type"),
                        latency_ms=int(res.get("latency_ms") or 0), tokens=usage)
            traj.add(step)
            obs = res.get("content", "")
            history.append(Turn(role="tool", content=obs, tool_call_id=tc.id,
                                name=name, kind="tool_result"))
            _emit(emit, {"type": "tool_result", "step": step_no, "tool": name,
                         "ok": step.ok, "error_type": step.error_type,
                         "latency_ms": step.latency_ms, "observation": obs[:6000],
                         "data": res.get("data")})
        if step_no >= max_steps:
            break
    if not traj.final_answer:
        # 步数用尽或空回答：再给一次只准说的收尾机会，不带工具。
        messages, ledger = cm.build(system_for_call, tools, history)
        closing = messages + [{"role": "user", "content":
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据已有信息给出最终回答；拿不到的部分说拿不到，不要编造，不要请求工具。"}]
        try:
            msg, usage = llm_client.chat(closing, tools=None)
            traj.final_answer = (msg.content or "").strip()
        except Exception as e:
            traj.final_answer = f"（已达到最大工具步数，且收尾回答失败：{type(e).__name__}）"
            _emit(emit, {"type": "error", "message": str(e)})
        if traj.final_answer:
            history.append(Turn(role="assistant", content=traj.final_answer, kind="final"))
        ledger.skills_index_tokens = cm.counter.count_text(skill_index)
        ledger.skill_body_tokens = sum(cm.counter.count_text(t.skill_text)
                                       for t in history if t.role == "user")
        ledger.skills_loaded = list(skill_names)
        ledger.attachment_tokens = sum(cm.counter.count_text(t.attachment_text)
                                       for t in history if t.role == "user")
        ledger.usage = locals().get("usage", {})
        traj.context_rounds.append(ledger.to_dict())
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = (traj.context_rounds[-1].get("usage") if traj.context_rounds else {}) or {}
    traj.turns = [t.to_dict() for t in history]
    _emit(emit, {"type": "final", "trajectory": traj.to_dict()})
    return traj
