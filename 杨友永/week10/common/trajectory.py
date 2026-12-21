"""轨迹记录：便于观察 Agent 每一步在做什么。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class Step:
    index: int
    kind: str
    name: str
    payload: dict

    def brief(self, limit: int = 80) -> str:
        body = json.dumps(self.payload, ensure_ascii=False)
        if len(body) > limit:
            body = body[:limit] + "…"
        return f"[{self.index}] {self.kind:<5} {self.name:<12} {body}"


@dataclass
class Trajectory:
    query: str
    mode: str
    steps: list[Step] = field(default_factory=list)

    def add(self, kind: str, name: str, payload: dict) -> None:
        self.steps.append(Step(len(self.steps) + 1, kind, name, payload))

    def to_markdown(self) -> str:
        lines = [f"# 轨迹：{self.query}", "", f"- 模式：{self.mode}",
                 f"- 步数：{len(self.steps)}", ""]
        for s in self.steps:
            lines.append(f"## [{s.index}] {s.kind} · {s.name}")
            lines.append("```json")
            lines.append(json.dumps(s.payload, ensure_ascii=False, indent=2)[:800])
            lines.append("```")
        return "\n".join(lines)
