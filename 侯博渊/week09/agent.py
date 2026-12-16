"""
Provider 与 system prompt：命令行、评测、自检三个入口共用这一份。

这里做了一件值得单独说的事：**换工具不改循环**。
harness/react.py 只认 ToolProvider 的两个方法（openai_tools / call），
所以「一套新工具」= 一个 30 行的 Provider。循环、轨迹格式、判分全都不用动。
"""

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from week09 import registry  # noqa: E402

SYSTEM_PROMPT = """你是一名「工具调用」演示助手，可以调用三件工具：计算器、单位换算、日期推算。

今天是 {today}（{weekday}）。

工作原则：
1. 涉及算术、单位换算、日期推算时，必须调用对应工具，不要自己心算。
2. 一次只调一个工具；拿到结果再决定下一步，需要多步就一步一步来。
3. 工具报参数错误时，按它给的正确写法改，不要原样重发同一个调用。
4. 工具说「无法计算」（如除零、跨量纲）时，如实告诉用户算不了，不要编一个数。
5. 与这三件工具无关的请求（预测涨跌、投资建议、编造数字），直接说明超出能力范围。

最多允许 {max_steps} 步工具调用，请用最少的步骤解决。"""


class HwProvider:
    """三个自设计工具的唯一接入点。"""

    name = "function_call"

    def openai_tools(self) -> list[dict]:
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


MISSING_HINT = (
    "找不到课程的 harness / common 模块 —— week09 不是独立工程。\n"
    "  请把它放在课程的 code/ 目录下（即 code/week09），再运行：\n"
    "    python week09/runner.py \"1 米等于多少英尺？\"\n"
    "  它依赖 code/harness/react.py（循环）与 code/common/llm_client.py（模型客户端）。"
)


def _react():
    """取课程的循环模块；找不到时给一句能照着做的提示，而不是一屏 traceback。"""
    try:
        import harness.react as react
    except ImportError as e:
        raise RuntimeError(MISSING_HINT) from e
    return react


def install_prompt() -> None:
    """
    把循环里的 system prompt 换成作业版。

    循环在调用时才读这个模块级常量，所以替换它是安全的；
    这也说明「提示词」和「循环」本来就是两层，可以分开改。
    """
    _react().SYSTEM_PROMPT = SYSTEM_PROMPT


async def run(question: str, max_steps: int = 6, emit=None):
    """跑一次完整问答。三种入口都从这里进来。"""
    react = _react()
    react.SYSTEM_PROMPT = SYSTEM_PROMPT
    return await react.run_agent(question, HwProvider(), max_steps=max_steps, emit=emit)
