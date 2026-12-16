"""
离线自检：不调模型、不联网，验证「工具 + 循环」都正常。

为什么需要：
  1. 计算器工具不需要网络，可以纯本地验证对错；
  2. Agent 循环可以用一个「假 LLM」驱动——按剧本返回 tool_calls，
     就能验证：回填 assistant → 逐条执行 → 追加 tool 消息 → 收尾/步数兜底 是否正确。

用法：
  python selftest.py
全部通过返回 0，有失败返回 1。

为什么"假 LLM"能测出真问题：
  `run_agent` 只调 `llm_client.chat(...)` 这一个入口，它不关心背后是真模型还是剧本。
  把 chat 换成一个函数，就能精确控制"模型下一步要调什么工具"，
  于是「多步编排 / 消息协议 / 失败恢复 / 步数兜底」全都可以离线断言。
"""

import asyncio
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import llm_client  # noqa: E402
from harness.react import run_agent  # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402
from tools import calc, registry, units  # noqa: E402

RESULTS: list[tuple[bool, str, str]] = []   #收集每一项结果，最后统一汇总（不通过就非零退出）


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((bool(condition), name, detail))
    flag = "PASS" if condition else "FAIL"
    print(f"[{flag}] {name}" + (f"  ({detail})" if detail and not condition else ""))


# ------------------------------------------------------------------ 一、工具单测

def test_tools() -> None:
    r = calc.calculate("(12.5+7.5)*3")
    check("calculate 基本运算", r["ok"] and abs(r["data"]["value"] - 60) < 1e-9, str(r["data"]))

    r = calc.calculate("sqrt(2)")
    check("calculate 白名单函数", r["ok"] and abs(r["data"]["value"] - 2 ** 0.5) < 1e-9)

    r = calc.calculate("1/0")
    check("calculate 除零 → exec_error",
          (not r["ok"]) and r["error_type"] == "exec_error", r["content"][:60])

    r = calc.calculate("__import__('os').system('dir')")
    check("calculate 拒绝危险表达式",
          (not r["ok"]) and "白名单" in r["content"], r["content"][:60])

    r = calc.calculate("2**1000")
    check("calculate 结果溢出被拦住", (not r["ok"]))

    r = calc.calculate("(1+2")
    check("calculate 括号不配对 → 报错", (not r["ok"]))

    r = calc.percentage(45, 200)
    check("percentage 45/200 = 22.5%", r["ok"] and abs(r["data"]["percent"] - 22.5) < 1e-9,
          str(r["data"]))

    r = calc.percentage(1, 0)
    check("percentage 分母为 0 → exec_error", (not r["ok"]) and r["error_type"] == "exec_error")

    r = units.convert_unit(3.5, "km", "mi")
    expect = 3.5 * 1000 / 1609.344
    check("convert_unit 3.5 km → mi", r["ok"] and abs(r["data"]["result"] - expect) < 1e-9,
          str(r["data"]))

    r = units.convert_unit(100, "c", "f")
    check("convert_unit 100°C → 212°F", r["ok"] and abs(r["data"]["result"] - 212) < 1e-9,
          str(r["data"]))

    r = units.convert_unit(1, "kg", "mi")
    check("convert_unit 跨类别 → exec_error", (not r["ok"]) and r["error_type"] == "exec_error")

    r = units.convert_unit(1, "斤", "kg")
    check("convert_unit 未知单位 → exec_error", (not r["ok"]) and r["error_type"] == "exec_error")

    r = registry.dispatch("不存在的工具", {})
    check("dispatch 未知工具不抛异常", (not r["ok"]) and r["error_type"] == "exec_error")

    r = registry.dispatch("calculate", {"expr": "1+1"})  # 参数名写错
    check("dispatch 参数名错不抛异常", (not r["ok"]) and "参数不匹配" in r["content"])


# ------------------------------------------------------------------ 二、假 LLM

def _tool_call(call_id: str, name: str, args: dict):
    fn = types.SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False))
    return types.SimpleNamespace(id=call_id, function=fn)


def _message(content: str, tool_calls=None):
    return types.SimpleNamespace(content=content, tool_calls=tool_calls)


class ScriptedLLM:  #假 LLM：按剧本依次返回消息，模拟模型的 tool_calls 行为；同时把收到的 messages 存下来供检查
    """按剧本依次返回消息，模拟模型的 tool_calls 行为。"""

    def __init__(self, script: list):
        self.script = list(script)
        self.requests: list[dict] = []

    def __call__(self, messages, tools=None, temperature=0.0):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        item = self.script.pop(0)
        return item, {"prompt": 100, "completion": 20}


def test_loop_two_steps() -> None:  #多步编排：换算 → 计算，断言步数、工具顺序、消息协议三件事
    miles = 3.5 * 1000 / 1609.344
    script = [
        _message("先换算单位", [
            _tool_call("c1", "convert_unit", {"value": 3.5, "from_unit": "km", "to_unit": "mi"}),
        ]),
        _message("再乘以 2", [
            _tool_call("c2", "calculate", {"expression": f"{miles}*2"}),
        ]),
        _message("3.5 km 约 2.1748 mi，乘以 2 约 4.3496 mi。"),
    ]
    fake = ScriptedLLM(script)
    original = llm_client.chat
    llm_client.chat = fake
    try:
        traj = asyncio.run(run_agent("把 3.5 公里换成英里，再乘以 2",
                                     FunctionCallProvider(), max_steps=6))
    finally:
        llm_client.chat = original

    check("两步编排：步数 = 2", traj.step_count == 2, f"实际 {traj.step_count}")
    check("两步编排：零失败", traj.error_count == 0)
    check("两步编排：工具名正确",
          [s.tool for s in traj.steps] == ["convert_unit", "calculate"],
          str([s.tool for s in traj.steps]))
    check("两步编排：最终答案非空", bool(traj.final_answer))

    # 消息协议检查：第二次请求里必须包含 assistant(tool_calls) 和对应的 tool 消息
    second = fake.requests[1]["messages"]
    has_assistant = any(m.get("role") == "assistant" and m.get("tool_calls") for m in second)
    has_tool = any(m.get("role") == "tool" and m.get("tool_call_id") == "c1" for m in second)
    check("消息协议：assistant.tool_calls 已回填", has_assistant)
    check("消息协议：tool 结果带正确 tool_call_id", has_tool)


def test_loop_failure_recovery() -> None:  #失败恢复：1/0 被记成 exec_error，但循环不中断，模型仍能收尾
    script = [
        _message("直接算", [_tool_call("c1", "calculate", {"expression": "1/0"})]),
        _message("除以 0 没有意义，我换个说法：结果不存在。"),
    ]
    fake = ScriptedLLM(script)
    original = llm_client.chat
    llm_client.chat = fake
    try:
        traj = asyncio.run(run_agent("算一下 1/0", FunctionCallProvider(), max_steps=4))
    finally:
        llm_client.chat = original

    check("失败路径：记为失败步", traj.step_count == 1 and traj.error_count == 1)
    check("失败路径：error_type = exec_error",
          traj.steps[0].error_type == "exec_error", str(traj.steps[0].error_type))
    check("失败路径：模型仍拿到了失败消息并收尾", "没有意义" in traj.final_answer or bool(traj.final_answer))


def test_loop_max_steps() -> None:  #步数兜底：max_steps=2 用尽后必须再发一次 tools=None 的收尾请求
    script = [
        _message("算第一步", [_tool_call("c1", "calculate", {"expression": "1+1"})]),
        _message("算第二步", [_tool_call("c2", "calculate", {"expression": "2+2"})]),
        _message("（收尾）根据已有结果，1+1=2，2+2=4。"),  # 这一轮给 _forced_summary 用
    ]
    fake = ScriptedLLM(script)
    original = llm_client.chat
    llm_client.chat = fake
    try:
        traj = asyncio.run(run_agent("连算两次", FunctionCallProvider(), max_steps=2))
    finally:
        llm_client.chat = original

    check("步数耗尽：只跑了 2 步", traj.step_count == 2, f"实际 {traj.step_count}")
    check("步数耗尽：有收尾答案", bool(traj.final_answer))
    check("步数耗尽：最后一次请求 tools=None",
          fake.requests[-1]["tools"] is None, str(fake.requests[-1]["tools"]))


# ------------------------------------------------------------------ 三、入口

def main() -> int:
    print("=" * 70)
    print("一、工具单测（不联网）")
    print("=" * 70)
    test_tools()

    print()
    print("=" * 70)
    print("二、Agent 循环自检（假 LLM，不联网）")
    print("=" * 70)
    test_loop_two_steps()
    test_loop_failure_recovery()
    test_loop_max_steps()

    failed = [r for r in RESULTS if not r[0]]
    print()
    print("=" * 70)
    print(f"总计 {len(RESULTS)} 项，通过 {len(RESULTS) - len(failed)} 项，失败 {len(failed)} 项")
    if failed:
        print("失败清单：")
        for _, name, detail in failed:
            print(f"  - {name}  {detail}")
        return 1
    print("全部通过：工具与循环都正常，可以接真实模型了。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
