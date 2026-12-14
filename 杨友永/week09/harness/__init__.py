"""Harness：LLM 与工具之间的调度层（本项目的核心）。"""
from harness.react import SYSTEM_PROMPT, run_agent

__all__ = ["run_agent", "SYSTEM_PROMPT"]
