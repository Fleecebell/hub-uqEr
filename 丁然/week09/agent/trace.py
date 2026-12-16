"""轨迹记录：把 agent 每一步的推理与工具调用打到终端，并落盘成日志。

trace 是这个 demo 的主要交付物之一——agent 到底"想"了什么、调了谁、
拿到了什么，全在轨迹里，出问题时先看这个。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

_USE_COLOR = sys.stdout.isatty()

_KIND_STYLE = {
    "thought": ("🧠", "\033[36m"),      # 青
    "action": ("🔧", "\033[33m"),       # 黄
    "observation": ("📦", "\033[32m"),  # 绿
    "answer": ("✅", "\033[35m"),       # 紫
    "error": ("⚠️ ", "\033[31m"),       # 红
    "info": ("·", "\033[90m"),          # 灰
}

_KIND_LABEL = {
    "thought": "Thought",
    "action": "Action",
    "observation": "Observation",
    "answer": "Final Answer",
    "error": "Error",
    "info": "Info",
}


def _paint(text: str, color: str) -> str:
    return f"{color}{text}\033[0m" if _USE_COLOR else text


def _shorten(text: str, limit: int = 600) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f" …（共 {len(text)} 字，已截断）"


@dataclass
class Step:
    index: int
    kind: str
    title: str
    body: str = ""
    meta: str = ""


@dataclass
class Trace:
    """一次 run 的完整轨迹。"""

    mode: str
    model: str
    question: str
    steps: list[Step] = field(default_factory=list)
    started_at: datetime = field(default_factory=datetime.now)
    quiet: bool = False

    def add(self, kind: str, title: str, body: str = "", meta: str = "") -> Step:
        index = len(self.steps) + 1
        step = Step(index=index, kind=kind, title=title, body=body, meta=meta)
        self.steps.append(step)
        if not self.quiet:
            self._print(step)
        return step

    def _print(self, step: Step) -> None:
        icon, color = _KIND_STYLE.get(step.kind, ("·", ""))
        label = _KIND_LABEL.get(step.kind, step.kind)
        header = f"{icon} {_paint(label, color)}"
        if step.title:
            header += f" · {step.title}"
        if step.meta:
            header += _paint(f"  {step.meta}", "\033[90m")
        print(header)
        if step.body:
            for line in _shorten(step.body).splitlines():
                print(f"   {line}")
            print()

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# mode={self.mode} model={self.model}",
            f"# started_at={self.started_at:%Y-%m-%d %H:%M:%S}",
            f"# question={self.question}",
            "",
        ]
        for step in self.steps:
            label = _KIND_LABEL.get(step.kind, step.kind)
            head = f"[{step.index:02d}] {label.upper()}"
            if step.title:
                head += f" · {step.title}"
            if step.meta:
                head += f"  [{step.meta}]"
            lines.append(head)
            if step.body:
                lines.append(step.body)
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")
        return path
