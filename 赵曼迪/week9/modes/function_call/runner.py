"""
Function Call 模式：把工具 schema 直接交给模型，由模型返回结构化的 tool_calls。

这是多种方式里最短路径：模型 → 进程内函数，没有子进程、没有协议层。
优点是快且参数结构化；缺点是「工具清单」必须写进每次请求，工具一多就吃上下文。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
# `# noqa: E402`：给 linter（flake8）的指令，"别报 E402 错误"。402 的规则是"import 必须在文件顶部"，而这里因为前面有 `sys.path.insert`,import 只能写在后面，所以显式豁免
from harness.react import Emit, run_agent  # noqa: E402
from tools import registry  # noqa: E402


class FunctionCallProvider:  #启用react.py的ToolProvider类
    name = "function_call"

    def openai_tools(self) -> list[dict]:
        # 全部工具都暴露（本版共 3 个）。课上可以做对照：只给其中 1 个时它会不会更容易选错。
        return registry.get_specs() #返回工具描述清单

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)   #没有 `await`（`dispatch` 是同步函数），但签名必须是 `async def` 才能满足协议


async def run(question: str, emit: Emit | None = None, max_steps: int = 6):
    return await run_agent(question, FunctionCallProvider(), max_steps=max_steps, emit=emit)  #await 接 原函数的定义：async def run_agent(...)
