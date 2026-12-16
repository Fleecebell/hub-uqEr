"""
无 Key 自检：用一个脚本化假模型驱动**真正的循环**。

它验证的不是「模型聪不聪明」，而是这条链路接对了没有：
  工具清单 → tool_calls → dispatch 执行 → 结果回填 → 再问 → 收尾。

没配 Key 的时候，整条链路到底通不通，只有这一步能回答
（工具自检只证明工具对，证明不了循环接得上）。

跑法（在 code/ 目录下执行）：
  python week09/smoke.py
"""

import asyncio
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from week09 import console  # noqa: E402

console.ensure_utf8()  # 先修好控制台编码，后面报错的中文才不会花屏

try:
    from common import llm_client  # noqa: E402
except ImportError:
    raise SystemExit(
        "找不到课程的 common/llm_client.py —— week09 不是独立工程，"
        "请把它放在课程的 code/ 目录下（code/week09）再运行。"
    )
from week09 import agent  # noqa: E402


class _Function:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.type = "function"
        self.function = _Function(name, arguments)


class _Message:
    def __init__(self, content: str = "", tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls


# 三轮脚本：查总价 → 换算 → 收尾。它模拟的是「模型会怎么走」，不是模型本身。
SCRIPT = [
    ("先算 100 股的总价。", [("calc", {"expression": "1478.93*100"})]),
    ("总价拿到了，再按 7.15 换算成美元。", [("calc", {"expression": "147893/7.15"})]),
    ("100 股共 147893 元，按 1 美元 = 7.15 元折算，约 20684.34 美元。", []),
]


def fake_chat(messages, tools=None, temperature=0.0):
    """替身：按已经有几轮 assistant 消息，返回脚本里的下一轮。"""
    turn = sum(1 for m in messages if m.get("role") == "assistant")
    content, calls = SCRIPT[min(turn, len(SCRIPT) - 1)]
    tool_calls = [
        _ToolCall(f"call_{turn}_{i}", name, json.dumps(args, ensure_ascii=False))
        for i, (name, args) in enumerate(calls)
    ] or None
    return _Message(content, tool_calls), {"prompt": 0, "completion": 0}


def main() -> int:
    console.ensure_utf8()
    llm_client.chat = fake_chat  # 只替换「模型」这一步，循环与工具都是真的

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"[工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args')}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            print(f"    [{flag}] {s['latency_ms']:>4}ms  " + (s["observation"] or "").replace("\n", " | ")[:150])

    question = "100 股，每股 1478.93 元，按 1 美元 = 7.15 元换算成美元是多少？"
    traj = asyncio.run(agent.run(question, max_steps=6, emit=emit))

    print(f"\n[答案] {traj.final_answer}")
    print(f"[统计] {traj.step_count} 步 / 失败 {traj.error_count} 次")

    problems = []
    if traj.step_count != 2:
        problems.append(f"步数应为 2，实际 {traj.step_count}")
    if traj.error_count != 0:
        problems.append(f"失败次数应为 0，实际 {traj.error_count}")
    if "20684" not in traj.final_answer:
        problems.append("最终答案里没有工具算出的 20684.34")
    if [s.tool for s in traj.steps] != ["calc", "calc"]:
        problems.append("工具序列不是 calc → calc")

    print()
    if problems:
        print("自检失败：" + "；".join(problems))
        return 1
    print("自检通过：循环、工具清单、参数解析、结果回填、收尾都对得上")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
