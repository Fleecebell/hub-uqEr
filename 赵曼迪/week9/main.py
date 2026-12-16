"""
统一入口：在终端里跑一次 Agent 问答，并打印轨迹。

用法：
  python main.py "计算 (12.5+7.5)*3"
  python main.py "45 占 200 的百分之几" --mode cli
  python main.py "把 3.5 公里换成英里，再乘以 2 是多少" --json

多种模式共用同一套工具、同一个循环、同一份轨迹，只是接入方式不同。
计算器版删掉了原项目的 `--mock`：工具是纯本地计算，没有"断网"这回事。
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)) #不管从哪启动，都先按"我所在的目录"去找包(common/、tools/...)

MODES = ("function_call", "cli") #是**模块级常量**（全大写是约定俗成的"别改我"）；计算器版只有两种接法，原项目的 "mcp" 已去掉


def make_printer() -> callable:  #callable：定义函数。
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:  # 1.参数 `event: dict`：一个字典，代表"发生了一件事"；2.`emit` 能"记住"外面的 `started` 变量
        etype = event.get("type")  #如果键不存在，`.get` 返回 `None`，event["type"]写法会抛 `KeyError`
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")  # [模式] function_call    [工具] calculate, percentage, convert_unit
        elif etype == "tool_start":
            args = event.get("args") or {}  #如果 `get` 返回 `None`（键不存在）或 `{}`（空字典，也算假值），就取后面的 `{}`，等价于"给我一个字典，没有就给个空的
            print(f"  → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}") #1.>5：`>` 右对齐，`5` 是宽度 5 个字符，例：`  312ms`；2.{body[:160]}：取前 160 个字符
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")  #`（time.perf_counter() - started) * 1000`：秒 → 毫秒；`int(...)` 取整

    return emit  #`make_printer()` **不打印任何东西**，它返回一个"打印函数"给后面用


def main() -> int:
    parser = argparse.ArgumentParser(description="计算器 Agent 命令行")  #python main.py "计算 (12.5+7.5)*3"
    parser.add_argument("question", help="要问的问题")   #位置参数（不带 `--`）：必填
    parser.add_argument("--mode", choices=MODES, default="function_call")  #`choices=MODES` 限制只能取那两种值，敲错会被 `argparse` 直接拦下并打印用法。
    parser.add_argument("--max-steps", type=int, default=6)  #计算题一般 1~2 步，原项目默认 8 是留给多工具编排的
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # 先确认模型配置有没有配好。
    # 客户端是懒加载的：不预检的话，「没配 Key」会在十几层调用栈之后才炸，
    # 学生看到的是 traceback —— 其实只需要一句「去设环境变量」。
    from common import llm_client

    try:
        llm_client.get_client()  #生成一个实例化的LLM客户端对象
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")  #sk-xxxx可改成真实的key，不过不建议代码明文
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2  #LLM 配置缺失

    emit = (lambda _e: None) if args.json else make_printer()  #造出打印函数；--json 时给个"什么都不做"的空函数，免得过程文字混进 JSON

    try:
        if args.mode == "function_call":
            from modes.function_call.runner import run as run_fc
            traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
        else:
            from modes.cli.runner import run as run_cli
            traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
    except Exception as e:
        # 网络类错误单独给提示：公司网络对 api.deepseek.com 做 TLS 中间人时，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(e).__name__  #拿到异常对象的**类名**，比如 `"APIConnectionError"`
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 是否能访问（公司网络可能对 api.deepseek.com 做 TLS 中间人）；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 工具本身不联网，但模型调用仍需联网——网络不通时工具再好也跑不起来。")
            return 3  # 网络/证书类错误
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0  #成功退出码


if __name__ == "__main__":
    raise SystemExit(main())  #`raise SystemExit(main())`：`main()` 返回的整数交给 `SystemExit`， 它会让解释器**以这个码退出**，正常不报错是返回 0


# 用户： python main.py "把 3.5 公里换成英里，再乘以 2 是多少" --mode function_call
#   │
#   ├─ 第 17 行  把 D:\AI\week9\week9 加进搜索路径
#   ├─ 第 49–53 行  argparse 解析出 question / mode=function_call / max_steps=6
#   ├─ 第 60–63 行  llm_client.get_client() 预检 Key（common/llm_client.py）
#   ├─ 第 65 行     emit = make_printer() 造出打印函数
#   ├─ 第 69 行     asyncio.run(run_fc(...)) 进入接入层 modes，再进主循环 harness/react
#   │        └── 循环里每走一步，emit 被调一次，于是屏幕上出现：
#   │              [模式] function_call    [工具] calculate, percentage, convert_unit
#   │                → 第 1 步  convert_unit  {'value': 3.5, 'from_unit': 'km', 'to_unit': 'mi'}
#   │                  [OK ]     0ms  【单位换算】3.5 km = 2.174799 mi | 换算关系 1 km = 0.621371 mi ...
#   │                → 第 2 步  calculate  {'expression': '2.174799172830669*2'}
#   │                  [OK ]     0ms  【计算】2.174799172830669*2 = 4.349598 ...
#   │              [答案] 3.5 公里约 2.1748 英里，乘以 2 约 4.3496 英里。
#   │              [统计] 2 步 / 失败 0 次 / 0ms / token {'prompt': 620, 'completion': 48}
#   └─ 第 92 行     return 0 → 进程退出码 0

#调用结果（用假 LLM 跑出的真实形状，真模型只是 token 数和耗时不同）：
# D:\AI\week9\week9>python main.py "把 3.5 公里换成英里，再乘以 2 是多少" --mode function_call

# [模式] function_call    [工具] calculate, percentage, convert_unit

#   → 第 1 步  convert_unit  {'value': 3.5, 'from_unit': 'km', 'to_unit': 'mi'}
#     [OK ]     0ms  【单位换算】3.5 km = 2.174799 mi | 换算关系 1 km = 0.621371 mi | 来源：本地换算表（不联网） · 时间：2026-12-10 17:49 | 换算结果保留到小数点后 6 位；回答时请写出原值与目标单位。
#   → 第 2 步  calculate  {'expression': '2.174799172830669*2'}
#     [OK ]     0ms  【计算】2.174799172830669*2 = 4.349598 | 精确值 4.349598345661338 | 来源：本地计算引擎（不联网） · 时间：2026-12-10 17:49 | 这是精确计算结果；回答时请给出算式，不要只报一个数。

# [答案] 3.5 公里约 2.1748 英里，乘以 2 约 4.3496 英里。

# [统计] 2 步 / 失败 0 次 / 0ms / token {'prompt': 620, 'completion': 48}
# [墙钟] 0ms

# 注意两个 0ms：
#   latency_ms 只计工具执行（本地计算，快到 0）；
#   total_ms/墙钟 计整轮，主要由模型调用决定——所以真模型跑起来会是 1~3 秒。
