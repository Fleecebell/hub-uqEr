"""LLM 调用封装：发消息，收回复 """
import sys

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage

API_KEY = "sk-PA85j1e6Jpv16fy1QUV6rGUnVuuv49DqKI7mE6abCmFPqjrY"
BASE_URL = "http://192.168.13.58:3000/v1"
MODEL = "deepseek-v4-pro"
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=120)


def chat(messages, tools=None) -> ChatCompletionMessage:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=4096,
        **({"tools": tools} if tools else {}),
    )
    return resp.choices[0].message


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    msg = chat([{"role": "user", "content":  "你好"}])
    print(msg.content)
