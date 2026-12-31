"""运行轨迹的数据结构。只记录可序列化的普通数据，不塞模型对象。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Step:
    step: int
    tool: str
    args: dict
    observation: str
    ok: bool
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    question: str
    mode: str = "function_call"
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict = field(default_factory=dict)
    context_rounds: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "final_answer": self.final_answer,
            "steps": [s.to_dict() for s in self.steps],
            "step_count": len(self.steps),
            "error_count": sum(1 for s in self.steps if not s.ok),
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "context_rounds": self.context_rounds,
            "turns": self.turns,
        }

    def usage_totals(self) -> dict:
        """累计所有模型调用的 usage；total_tokens 保留最后一次调用口径。"""
        out = {"prompt": 0, "completion": 0, "calls": 0, "cache_hit": 0}
        for r in self.context_rounds:
            u = r.get("usage") or {}
            for k in ("prompt", "completion"):
                out[k] += int(u.get(k) or 0)
            out["cache_hit"] += int(u.get("cache_hit") or 0)
            out["calls"] += int(u.get("calls") or 0)
        return out


def json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return str(value)
