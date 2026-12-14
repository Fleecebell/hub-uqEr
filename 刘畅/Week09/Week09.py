#!/usr/bin/env python3
"""Week 9 作业：用原生 Function Calling 调用 Python 计算器。

离线演示：python3 calculator_agent.py --demo
真实模型：先设置 LLM_API_KEY 或 DEEPSEEK_API_KEY，再运行
    python3 calculator_agent.py "两本书各 39.9 元，打八五折后共多少钱？"

使用其他 OpenAI 兼容服务时，设置 LLM_BASE_URL 和 LLM_MODEL。
LLM_BASE_URL 填 API 根地址（如 https://api.deepseek.com），程序会追加 /chat/completions。
"""

import argparse
import ast
import json
import operator
import os
import re
import sys
from decimal import Context, Decimal, DecimalException, localcontext
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DEMO_QUESTION = "两本书各 39.9 元，打八五折后共多少钱？"
MAX_TOOL_ROUNDS = 4
SYSTEM_PROMPT = (
    "你是一个中文计算助手。用户要求得到具体计算结果时，先调用 calculate。"
    "把自然语言转换成工具支持的算式，例如八五折写成乘以 0.85，百分数写成除以 100。"
    "根据工具返回的数值回答，并按题意补上单位或四舍五入。"
    "工具报错时，按提示修正可修正的参数。无法计算或条件不足时，如实说明。"
    "不需要计算的问题可以直接回答。"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数值算式。适用于四则运算、折扣、百分比和括号内的组合运算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "只用数字、小数点、半角括号及 + - * /。"
                            "例如 '(39.9 * 2) * 0.85'，单位和百分号需先转换。"
                        ),
                    },
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    }
]
BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression):
    """从语法树读取数字和运算符，使用 28 位有效数字做十进制运算。"""
    expression = expression.strip()
    if len(expression) > 200 or not re.fullmatch(r"[0-9.+*/() \t-]+", expression):
        raise ValueError("请传入 1 到 200 个字符的算式，只使用半角数字、小数点、括号和 + - * /。")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("算式语法有误，请检查括号和运算符，例如 (12.5 + 3) * 2。") from exc

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # 直接用原始数字文本创建 Decimal，以保留小数精度。
            return Decimal(ast.get_source_segment(expression, node))
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("除数为零。请核对数据，或向用户说明该算式无定义。")
            return BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
            return UNARY_OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("请将算式改写成加、减、乘、除与括号。")

    with localcontext(Context(prec=28)):
        result = evaluate(tree.body)
    text = format(result, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def run_tool(name, raw_arguments):
    """验证模型传入的工具名和参数，返回可回填给模型的 JSON 对象。"""
    if name != "calculate":
        return {"ok": False, "error": "未知工具。请调用 calculate。"}

    try:
        arguments = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        return {"ok": False, "error": '参数必须是 JSON 对象，例如 {"expression":"1 + 2"}。'}
    if (
        not isinstance(arguments, dict)
        or arguments.keys() != {"expression"}
        or not isinstance(arguments["expression"], str)
    ):
        return {"ok": False, "error": '请只传入一个字符串字段，例如 {"expression":"1 + 2"}。'}

    expression = arguments["expression"]
    try:
        return {"ok": True, "expression": expression, "result": calculate(expression)}
    except DecimalException:
        return {"ok": False, "error": "算术运算无定义，请检查算式中的除数与操作数。"}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}


def chat_api(messages, tools):
    """按课程示例的环境变量调用 OpenAI 兼容的 Chat Completions 接口。"""
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.getenv("LLM_MODEL", "deepseek-flash")
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请设置 LLM_API_KEY 或 DEEPSEEK_API_KEY，也可以使用 --demo 离线演示。")

    payload = {"model": model, "messages": messages}
    if tools:
        payload.update(tools=tools, tool_choice="auto")
    if urlparse(base_url).hostname == "api.deepseek.com":
        payload["thinking"] = {"type": "disabled"}

    request = Request(
        base_url + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)["choices"][0]["message"]
    except HTTPError as exc:
        raise RuntimeError(f"模型接口返回 HTTP {exc.code}，请核对 API Key、模型名和接口地址。") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"无法连接模型接口（{exc}）。") from exc
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("模型接口回包格式有误，请确认服务支持 Chat Completions。") from exc


def run_agent(question, chat):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for _ in range(MAX_TOOL_ROUNDS):
        # 让模型决定是否调用工具，以及要传什么参数。
        assistant = chat(messages, TOOLS)
        tool_calls = assistant.get("tool_calls") or []
        if not tool_calls:
            answer = (assistant.get("content") or "").strip()
            if answer:
                return answer
            raise RuntimeError("模型没有返回工具调用或回答。")

        # 先保留完整的 assistant 调用消息，再按调用 ID 逐个回填。
        message = {"role": "assistant", "content": assistant.get("content"), "tool_calls": tool_calls}
        if assistant.get("reasoning_content") is not None:
            message["reasoning_content"] = assistant["reasoning_content"]
        messages.append(message)
        for call in tool_calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            print(f"[调用] {name} {arguments}")
            content = json.dumps(run_tool(name, arguments), ensure_ascii=False)
            print(f"[结果] {content}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})

    messages.append({
        "role": "user",
        "content": "工具调用次数已用完。请根据上面的结果回答，说明仍无法计算的部分。",
    })
    answer = (chat(messages, None).get("content") or "").strip()
    if not answer:
        raise RuntimeError("已达到工具调用轮数上限，模型没有给出最终回答。")
    return answer


def demo_chat(messages, tools):
    """用固定的模型回包演示同一个调用循环，无需联网。"""
    if messages[-1]["role"] == "user":
        return {
            "content": None,
            "tool_calls": [{
                "id": "demo-1",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression":"(39.9 * 2) * 0.85"}'},
            }],
        }
    result = json.loads(messages[-1]["content"])
    return {"content": f"两本书打八五折后共 {result['result']} 元。"}


def main():
    parser = argparse.ArgumentParser(description="用大模型的 Function Calling 调用计算器。")
    parser.add_argument("question", nargs="?", help="要交给模型的中文计算题")
    parser.add_argument("--demo", action="store_true", help="使用固定的课后示例做离线演示")
    args = parser.parse_args()
    if args.demo and args.question is not None:
        parser.error("--demo 使用固定例题，请省略题目。")
    question = DEMO_QUESTION if args.question is None else args.question.strip()
    if not question:
        parser.error("题目不能为空。")
    if args.demo:
        print("[离线演示] 使用模拟模型回包")
    print(f"[问题] {question}")
    try:
        answer = run_agent(question, demo_chat if args.demo else chat_api)
    except RuntimeError as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1
    print(f"[回答] {answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
