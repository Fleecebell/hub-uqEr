import json
import os

from openai import OpenAI

from tools import TOOL_FUNCTIONS, TOOLS


def run_tool(name, raw_args):
    return TOOL_FUNCTIONS[name](**json.loads(raw_args))


def run_agent(task):
    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
    )
    messages = [
        {"role": "system", "content": "需要计算或读写文件时调用工具。"},
        {"role": "user", "content": task},
    ]
    while True:
        msg = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            tools=TOOLS,
        ).choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": run_tool(call.function.name, call.function.arguments),
                }
            )
