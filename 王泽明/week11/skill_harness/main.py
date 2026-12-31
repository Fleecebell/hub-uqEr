"""最小 REPL：连续对话，历史累积。输入 exit 退出。"""
import sys

from harness.loop import SYSTEM, loop

sys.stdin.reconfigure(encoding="utf-8")   # type: ignore[attr-defined]
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

messages = [{"role": "system", "content": SYSTEM}]
while (line := input("你> ")) != "exit":  # :=(海象运算符)省掉一次覆写，但只能用在表达式位置
    messages.append({"role": "user", "content": line})
    print(f"AI> {loop(messages)}")
