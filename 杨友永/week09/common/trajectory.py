"""轨迹记录：把每一步（谁发起的调用、参数、结果）记下来，便于教学与排错。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Step:
    index: int
    kind: str            # "llm" | "tool" | "final"
    name: str
    payload: dict

    def brief(self, limit: int = 80) -> str:
        body = json.dumps(self.payload, ensure_ascii=False)
        if len(body) > limit:
            body = body[:limit] + "…"
        return f"[{self.index}] {self.kind:<5} {self.name:<14} {body}"


@dataclass
class Trajectory:
    query: str
    mode: str
    steps: list[Step] = field(default_factory=list)

    def add(self, kind: str, name: str, payload: dict) -> None:
        self.steps.append(Step(len(self.steps) + 1, kind, name, payload))

    def show(self) -> None:
        print(f"\n--- 轨迹（{self.mode}）---")
        for s in self.steps:
            print("  " + s.brief())

    def save(self, path: Path) -> None:
        data = {"query": self.query, "mode": self.mode,
                "steps": [s.__dict__ for s in self.steps]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
