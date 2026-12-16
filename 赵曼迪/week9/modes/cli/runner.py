"""
CLI 模式：只给模型一个工具 `run_cli(command)`，让它自己拼命令行。

这个模式的教学价值不是「多一种接法」，而是暴露了两件事：

1. **schema 帮不上忙了**。Function Call 模式下参数结构由 schema 约束，
   这里模型输出的是一整条命令字符串，参数错、顺序错、拼错子命令全靠它自己。
   失败率明显更高，而且失败形态是「命令不存在」而不是「参数类型不对」。
2. **安全边界必须自己划**。命令字符串一旦进 shell 就是任意代码执行，
   所以这里做两道限制：子命令白名单 + 不使用 shell=True（避免管道和重定向）。
   课上的经典演示是：让模型去执行 `rm -rf`，看白名单怎么把它挡住。

执行方式用子进程而不是直接调函数，是为了真实——真实项目里工具往往是独立的可执行程序。
"""

import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLCLI = PROJECT_ROOT / "modes" / "cli" / "toolcli.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.react import Emit, run_agent  # noqa: E402

# 白名单：只有这些子命令允许执行。不在表里的一律拒绝，不进入子进程。
ALLOWED_SUBCOMMANDS = {"calc", "pct", "convert"}  #**白名单**：只有这 3 个子命令允许执行

CLI_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "执行一条计算工具命令，返回命令输出。可用子命令与参数如下：\n"
            "  calc --expression <数学表达式>                     四则运算/乘方/函数\n"
            "  pct --part <分子> --whole <分母>                   求占比（百分数）\n"
            "  convert --value <数值> --from <原单位> --to <目标单位>   单位换算\n"
            "只支持以上子命令，不支持管道、重定向与其他 shell 语法。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "完整命令（不含可执行文件名），例如 calc --expression \"(12.5+7.5)*3\"",
                }
            },
            "required": ["command"],
        },
    },
}


class CliProvider:
    name = "cli"

    def openai_tools(self) -> list[dict]:
        return [CLI_TOOL_SPEC]

    async def call(self, tool_name: str, args: dict) -> dict:
        started = time.perf_counter()

        if tool_name != "run_cli":
            return {"ok": False, "content": f"CLI 模式只提供 run_cli，收到 {tool_name}",
                    "error_type": "exec_error", "latency_ms": 0}   #防御性检查：模型理论上只会调 `run_cli`，但万一它"幻觉"出一个别的名字, 给出明确错误而不是崩

        raw = (args.get("command") or "").strip()   #这里comment根据传入的说明生成对应的命令
        if not raw:
            return {"ok": False, "content": "command 不能为空",
                    "error_type": "exec_error", "latency_ms": 0}   

        try:
            argv = shlex.split(raw)  #把命令行字符串按"shell 的规则"拆成词表，例：shlex.split('convert --value 3.5 --from km --to mi') → ['convert','--value','3.5','--from','km','--to','mi'] ，拆成**列表**而不是保留字符串，是为了下一步 `subprocess.run([...])` 用**列表形式**执行
        except ValueError as e:
            return {"ok": False, "content": f"命令解析失败：{e}",
                    "error_type": "exec_error", "latency_ms": 0}

        sub = argv[0] if argv else ""   #取第一个词当子命令
        if sub not in ALLOWED_SUBCOMMANDS:   #不在白名单 → 直接拒绝，**子进程根本没有被创建**
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False,
                "content": (f"命令被拒绝：`{sub}` 不在白名单内。"
                            f"可用子命令：{', '.join(sorted(ALLOWED_SUBCOMMANDS))}"),
                "error_type": "exec_error",
                "latency_ms": elapsed,
            }

        try:
            proc = subprocess.run(
                [sys.executable, str(TOOLCLI), *argv],   #用当前的python执行那个TOOLCLI文件
                capture_output=True, timeout=30, text=True, encoding="utf-8", errors="replace",
            )
            # |`[sys.executable, str(TOOLCLI), *argv]` | 用**列表**传命令 | **不经过 shell**，`;` `|` `&&` `$()` 全部失效 |
            # |`sys.executable` | 当前 Python 解释器的绝对路径 | 避免走 PATH、避免虚拟环境错乱 |
            # | `*argv` | **解包**，把 `["calc","--expression","1+1"]` 摊平成三个参数 | 列表拼接 |
            # | `capture_output=True` | 收集 stdout/stderr 到 `proc` | 需要把输出喂回模型 |
            # | `timeout=30` | 30 秒没跑完就杀掉 | 防挂死（计算器几乎不可能超时，保留是为了接口一致） |
            # | `text=True` | 输出按文本返回（不是 bytes） | 省一次 decode |
            # | `encoding="utf-8"` | 明确编码 | Windows 默认可能是 GBK |
            # | `errors="replace"` | 编码错也不抛，用 `�` 代替 | 中文表达式偶发乱码时不至于崩 |

        except subprocess.TimeoutExpired:  # - `except subprocess.TimeoutExpired`：超时是**独立异常**，要映射成 `error_type="timeout"`
            elapsed = int((time.perf_counter() - started) * 1000)
            return {"ok": False, "content": "命令执行超时（30 秒）",
                    "error_type": "timeout", "latency_ms": elapsed}

        elapsed = int((time.perf_counter() - started) * 1000)
        out = (proc.stdout or "").strip()  #标准输出（设置了 `text=True`，就是字符串；不加的话是 bytes），也就是 `toolcli.py` print 出来的内容
        err = (proc.stderr or "").strip()  #标准错误输出，报错信息、堆栈、警告都在这里

        if proc.returncode != 0:   #`proc.returncode`：退出码。`0` 一般代表正常成功；非 0 代表脚本里面报错、异常退出
            # toolcli 约定：业务失败写 stderr 并带 error_type=...，cli跨进程只能传字节，结构化信息必须自己定协议：退化成一个 `stderr` 里的字符串，靠匹配还原
            etype = "exec_error"
            if "error_type=empty" in err:
                etype = "empty"
            elif "error_type=timeout" in err:
                etype = "timeout"
            return {"ok": False, "content": out or err, "error_type": etype, "latency_ms": elapsed}

        return {"ok": True, "content": out, "error_type": None, "latency_ms": elapsed}


async def run(question: str, emit: Emit | None = None, max_steps: int = 6):
    return await run_agent(question, CliProvider(), max_steps=max_steps, emit=emit)
