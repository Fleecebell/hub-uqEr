"""方式二：Function Call —— 工具说明随请求发给 LLM，由模型决定调哪个。

链路：
    user 问题 + tools schema  →  DeepSeek  →  tool_calls
         ↑                                      ↓
         └────── 工具结果回填 ←────── 本地函数执行
"""
from __future__ import annotations

import config
from common.llm_client import DeepSeekClient
from harness.react import run_agent
from tools.weather import TOOL_SPECS, call_tool


def run(query: str, verbose: bool = True) -> str:
    llm = DeepSeekClient()
    if verbose:
        print(f"[FunctionCall] {llm.describe()}")
        print(f"[FunctionCall] 注入 {len(TOOL_SPECS)} 个工具，"
              f"max_steps={config.MAX_STEPS}")

    answer, traj = run_agent(
        query=query,
        llm=llm,
        tools=TOOL_SPECS,
        dispatch=call_tool,
        max_steps=config.MAX_STEPS,
        verbose=verbose,
    )
    print(f"\n[FunctionCall] 最终回答：\n{answer}")
    return answer
