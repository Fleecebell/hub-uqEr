"""工具：给模型看的 schema + 真正执行的函数。"""
import os
import subprocess
import sys
from pathlib import Path

from harness.skills import load_skill

SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文本文件的完整内容",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "把文本写入文件，父目录不存在时自动创建",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "执行一条 shell 命令，返回退出码、标准输出和标准错误",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "加载某个技能的完整说明。用户请求与技能目录中的描述匹配时，先调用它拿到执行步骤",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
]


def read_file(path):
    return Path(path).read_text(encoding="utf-8")


def write_file(path, content):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"已写入 {path}（{len(content)} 字符）"


def run_bash(command):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(
        ["bash", "-c", command], capture_output=True,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    return (
        f"exit={r.returncode}\n"
        f"stdout:\n{r.stdout}\n"
        f"stderr:\n{r.stderr}"
    )


TOOLS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_bash": run_bash,
    "load_skill": load_skill,
}


LIMIT, HEAD, TAIL = 8000, 6000, 2000


def run(name, args):
    result = TOOLS[name](**args)
    if len(result) > LIMIT:
        cut = len(result) - LIMIT
        result = (
            result[:HEAD]
            + f"\n...（中间省略 {cut} 字符，全文 {len(result)} 字符）...\n"
            + result[-TAIL:]
        )
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    print(run("write_file", {"path": "workspace/probe.txt", "content": "你好\n第二行"}))
    print(run("read_file", {"path": "workspace/probe.txt"}))
    print(run("run_bash", {"command": 'python -c "print(123)"'}))
