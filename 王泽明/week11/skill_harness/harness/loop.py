"""Agent 循环：模型要工具就执行，直到它给出文本。"""
import json
import sys

from harness.llm import chat
from harness.skills import catalog
from harness.tools import SCHEMA, run

SYSTEM = (
    "你是一个本地 Agent，可以用工具读写文件、执行 shell 命令。\n\n"
    "可用技能：\n"
    f"{catalog()}\n\n"
    "当用户请求与某个技能的描述匹配时，先调用 load_skill(name) 取得完整步骤，"
    "再按步骤执行。不要凭猜测跳过步骤。"
)

MAX_STEPS = 15

# 未实现历史截断：messages 随轮次线性增长，长对话会超出模型上下文窗口。
# 完整的上下文管理与记忆系统见同级工程 ../agent_memory_harness/agent_memory_system
# （四层记忆、FAISS + FTS5 混合检索、Memory Flush）。


def loop(messages):
    for _ in range(MAX_STEPS):
        msg = chat(messages, SCHEMA)
        messages.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            return msg.content

        for tc in msg.tool_calls:
            print(
                f"  → {tc.function.name} {tc.function.arguments[:70]}",
                file=sys.stderr, flush=True,
            )
            try:
                result = run(tc.function.name, json.loads(tc.function.arguments))
            except Exception as e:
                result = f"工具执行失败：{type(e).__name__}: {e}"
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result}
            )

    return f"已达到最大步数 {MAX_STEPS}，停止。"
