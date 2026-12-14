"""纯文本 ReAct：靠 prompt 约定格式，自己解析、自己执行、自己拼回 Observation。

这一版的意义在于把 agent 的"秘密"摊开：没有黑魔法，只有
  while 循环 + 正则解析 + 字符串拼接。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm import DeepSeekClient, LLMError
from .tools import run_tool, tools_prompt_block
from .trace import Trace

MAX_FORMAT_ERRORS = 2

SYSTEM_PROMPT_TEMPLATE = """你是一个会调度外部工具的智能助手。你通过多轮"思考-行动"解决问题，\
每一轮只输出一个步骤。

# 可用工具
{tools}

# 输出格式（严格遵守，一次只输出一步）
需要调用工具时：
Thought: 你的推理，说明为什么下一步要这么做
Action: 工具名，必须是上面列出的工具之一
Action Input: 工具参数的 JSON 对象，例如 {{"city": "北京"}}

已经能回答时：
Thought: 我需要的证据已经齐全
Final Answer: 给用户的最终回答

# 规则
1. 不要自己编造 Observation，Observation 只能由系统返回给你。
2. Action Input 必须是严格 JSON，只能出现上面工具声明过的参数，不要加注释、不要包代码块。
3. 一次只做一件事：需要多个信息，就分多步，每步一个 Action。
4. 拿到 Observation 后先判断它是否出错（含 "error" 字段），出错就修正参数重试或换工具。
5. Final Answer 用中文，直接回答问题，需要时给出计算过程或数据来源。

# 示例
用户：23 乘 47 等于多少？
Thought: 这是纯算术，交给计算工具比我自己算更可靠
Action: calculate
Action Input: {{"expression": "23*47"}}
系统：Observation: {{"expression": "23*47", "result": 1081}}
Thought: 已经拿到结果，可以直接回答
Final Answer: 23 × 47 = 1081
"""


@dataclass
class AgentResult:
    """一次 agent 运行的结论。"""

    answer: str
    steps: int
    stopped_reason: str  # final / max_steps / format_error
    trace: Trace


def strip_code_fence(text: str) -> str:
    """去掉模型偶尔套上的 ```json ... ``` 包裹。"""

    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    body = stripped[3:]
    if "\n" in body:
        first_line, rest = body.split("\n", 1)
        if first_line.strip().lower() in {"json", "python", "text", ""}:
            body = rest
    return body.rstrip("`").strip()


def _parse_json_value(raw: str | None) -> str | None:
    """从"看起来像 JSON 的一段文本"里抠出 JSON 对象原文。"""

    if not raw:
        return None
    candidate = strip_code_fence(raw)
    try:
        _, end = json.JSONDecoder().raw_decode(candidate.lstrip())
        return candidate.lstrip()[:end]
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        return candidate[start : end + 1]
    return candidate.strip() or None


def parse_react_output(text: str) -> dict[str, str | None]:
    """把一段模型输出拆成 thought / action / action_input / final。"""

    text = strip_code_fence(text)

    final_match = re.search(r"Final\s*Answer\s*[:：]\s*(.*)$", text, re.DOTALL)
    thought_match = re.search(
        r"Thought\s*[:：]\s*(.*?)(?=\n\s*(?:Action|Final\s*Answer)\s*[:：]|$)",
        text,
        re.DOTALL,
    )
    action_match = re.search(r"^\s*Action\s*[:：]\s*(.+?)\s*$", text, re.MULTILINE)
    input_match = re.search(r"Action\s*Input\s*[:：]\s*(.*)$", text, re.DOTALL)

    return {
        "thought": thought_match.group(1).strip() if thought_match else "",
        "action": action_match.group(1).strip().strip("`'\"") if action_match else None,
        "action_input": _parse_json_value(input_match.group(1)) if input_match else None,
        "final": final_match.group(1).strip() if final_match else None,
    }


class ReactAgent:
    """文本协议版 ReAct 循环。"""

    def __init__(self, client: DeepSeekClient, *, max_steps: int = 6) -> None:
        self.client = client
        self.max_steps = max_steps

    def run(self, question: str, trace: Trace) -> AgentResult:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(tools=tools_prompt_block())},
            {"role": "user", "content": question},
        ]
        format_errors = 0
        last_thought = ""

        for step in range(1, self.max_steps + 1):
            reply = self.client.chat(messages)
            parsed = parse_react_output(reply.content)
            thought = parsed["thought"] or "（未输出 Thought）"
            last_thought = thought
            trace.add(
                "thought",
                f"第 {step} 步",
                thought,
                meta=f"{reply.elapsed:.1f}s · {reply.usage.get('total_tokens', '?')} tokens",
            )

            # 1) 有最终答案就收工
            if parsed["final"]:
                answer = strip_code_fence(str(parsed["final"]))
                trace.add("answer", "", answer)
                return AgentResult(answer=answer, steps=step, stopped_reason="final", trace=trace)

            # 2) 有动作就执行，把 Observation 拼回上下文
            if parsed["action"]:
                action = str(parsed["action"])
                observation = run_tool(action, parsed["action_input"])
                trace.add("action", action, parsed["action_input"] or "{}")
                trace.add("observation", "", observation)
                messages.append({"role": "assistant", "content": reply.content})
                messages.append({"role": "user", "content": f"Observation: {observation}"})
                continue

            # 3) 两种都没有：格式坏了，回灌一次纠偏
            format_errors += 1
            trace.add(
                "error",
                f"格式不合规（第 {format_errors} 次）",
                reply.content,
                meta="回灌纠偏提示",
            )
            if format_errors > MAX_FORMAT_ERRORS:
                return AgentResult(
                    answer=f"连续 {format_errors} 次输出不符合 ReAct 格式，提前终止。最后一次思考：{last_thought}",
                    steps=step,
                    stopped_reason="format_error",
                    trace=trace,
                )
            messages.append({"role": "assistant", "content": reply.content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "格式不合规：必须输出 `Thought: ...` 加上 `Action:`/`Action Input:`，"
                        "或 `Thought: ...` 加上 `Final Answer:`。请不要输出其它解释文字，重新输出这一步。"
                    ),
                }
            )

        trace.add("error", "达到步数上限", f"max_steps={self.max_steps}，未收敛")
        return AgentResult(
            answer=f"达到最大步数 {self.max_steps} 仍未得出结论。最后一次思考：{last_thought}",
            steps=self.max_steps,
            stopped_reason="max_steps",
            trace=trace,
        )
