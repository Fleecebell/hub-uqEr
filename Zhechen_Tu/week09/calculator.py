"""Week 09: a local Ollama tool call and result round trip."""
import argparse
from decimal import Decimal, localcontext
import json
import operator
import re
from urllib.request import Request, urlopen

MODEL = "qwen2.5:1.5b"
OPS = {"add": operator.add, "subtract": operator.sub,
       "multiply": operator.mul, "divide": operator.truediv}
TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Compute one arithmetic operation on a and b, in that order.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": list(OPS)},
                "a": {"type": "number", "description": "Left operand"},
                "b": {"type": "number", "description": "Right operand"}
            },
            "required": ["operation", "a", "b"], "additionalProperties": False
        }
    }
}


def number(value):
    if type(value) not in (float, int) or not re.fullmatch(
            r"-?\d{1,12}(?:\.\d{1,8})?", str(value)):
        raise ValueError("需要普通十进制数，整数部分最多12位，小数最多8位")
    return Decimal(str(value))


def execute(call):
    """The only dispatch point. Never run model text as code."""
    try:
        fn = call.get("function", {}) if isinstance(call, dict) else {}
        if not isinstance(fn, dict) or fn.get("name") != "calculate":
            raise ValueError("未知工具")
        args = fn.get("arguments")
        if not isinstance(args, dict) or set(args) != {"operation", "a", "b"}:
            raise ValueError("参数不完整或存在多余参数")
        op = args["operation"]
        if not isinstance(op, str) or op not in OPS:
            raise ValueError("不支持的运算")
        a, b = number(args["a"]), number(args["b"])
        if op == "divide" and b == 0:
            raise ValueError("除数不能为零")
        with localcontext() as ctx:
            ctx.prec = 40
            result = OPS[op](a, b)
            return {"ok": True, "result": format(result.normalize(), "f")}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}


def chat(messages, tools):
    body = dict(model=MODEL, messages=messages, stream=False,
                options=dict(temperature=0, seed=9, num_predict=180))
    if tools:
        body["tools"] = [TOOL]
    req = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=60) as response:
        return json.load(response)["message"]


def run(question, send=chat):
    if not 1 <= len(question.strip()) <= 300:
        raise ValueError("请输入 1 到 300 个字符")
    messages = [
        {"role": "system", "content": "对单步四则运算必须调用一次 calculate，按原题顺序传入数字。"
         "每组数量乘以组数求总数时调用 multiply，平均分配用 divide。应用题也要调用工具。缺少参数时请追问。收到工具结果后只回答结果数值，失败时说明错误。"},
        {"role": "user", "content": question}
    ]
    first = send(messages, True)
    messages.append(first)
    calls = first.get("tool_calls", [])
    if not calls:
        messages.append({"role": "user", "content": "请使用 calculate 工具验证原题，不要自行计算。只发起函数调用。"})
        retry = send([messages[0], messages[1], messages[-1]], True)
        messages.append(retry)
        calls = retry.get("tool_calls", [])
    trace = dict(model=MODEL, messages=messages)
    if not isinstance(calls, list) or len(calls) != 1:
        return dict(trace, status="no_single_call", answer="未获得单次工具调用，请提供一个完整的两数算式。")
    output = execute(calls[0])
    messages.append(dict(role="tool", tool_name="calculate",
                         content=json.dumps(output, ensure_ascii=False)))
    final = send(messages, False)
    messages.append(final)
    if not output["ok"]:
        return dict(trace, status="tool_error", answer=output["error"])
    answer = final.get("content", "").strip()
    pattern = r"(?:(?:计算)?(?:结果|答案)(?:是|为|：|:)?\s*)?" + re.escape(output["result"]) + r"[。.]?"
    if not re.fullmatch(pattern, answer):
        return dict(trace, status="fallback", answer="采用计算器原始结果 " + output["result"])
    return dict(trace, status="verified", answer=output["result"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    try:
        trace = run(args.question)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"{exc}。请检查输入、本机 Ollama 服务及模型。")
    print(json.dumps(trace, ensure_ascii=False, indent=2) if args.trace else trace["answer"])
