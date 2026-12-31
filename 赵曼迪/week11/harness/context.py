"""上下文预算、账本与压缩。新写实现：四种策略，不做 externalize/句柄。

缓存友好的排列约定：
- 固定 system 在最前，工具 schema 顺序稳定；
- history 只追加，不重写旧消息；
- 本轮召回的记忆存在当轮 user Turn.memory 中，之后作为该 Turn 的固定部分。
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import config


class TokenCounter:
    """尽量用本地 Qwen3 tokenizer 数；没有时退回按字符估算。只是内容估算口径。"""

    def __init__(self, tokenizer_path: str | Path | None = None):
        self.exact = False
        self._tok = None
        path = Path(tokenizer_path) if tokenizer_path else config.TOKENIZER_PATH
        try:
            f = path / "tokenizer.json" if path.is_dir() else path
            if f.exists():
                from tokenizers import Tokenizer
                self._tok = Tokenizer.from_file(str(f))
                self.exact = True
        except Exception:
            self._tok = None
            self.exact = False
        self.name = "本地Tokenizer内容估算" if self.exact else "字符估算"

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False).ids)
        return max(1, int(len(text) / 1.5 + 0.5))

    def count_obj(self, obj) -> int:
        return self.count_text(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                          separators=(",", ":")))


@dataclass
class Turn:
    role: str
    content: str = ""
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    kind: str = "chat"
    memory: str = ""                    # 只用于 user：当轮冻结的记忆尾注
    skill_text: str = ""                # 只用于 user：当轮命中的技能正文，固定不动
    attachment_text: str = ""           # 只用于 user：当轮图片 OCR 文本，固定不动

    def content_for_model(self) -> str:
        if self.role == "user":
            # 前缀缓存友好：动态内容全部在本轮 user 尾部，不改 system/旧历史。
            parts = [self.content]
            if self.memory:
                parts.append(self.memory)
            if self.skill_text:
                parts.append(self.skill_text)
            if self.attachment_text:
                parts.append(self.attachment_text)
            return "\n\n".join(parts)
        return self.content

    def to_message(self) -> dict:
        d: dict = {"role": self.role, "content": self.content_for_model()}
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Ledger:
    budget: int
    reserve: int
    threshold: float
    strategy: str
    counter: str
    trigger: int
    input_budget: int
    system_tokens: int = 0
    tools_tokens: int = 0
    memory_tokens: int = 0
    history_tokens: int = 0
    total_tokens: int = 0
    total_before: int = 0
    history_before: int = 0
    compacted: bool = False
    action: str = "none"
    removed_units: int = 0
    summarized: bool = False
    summary_tokens: int = 0
    skills_index_tokens: int = 0
    skill_body_tokens: int = 0
    skills_loaded: list[str] = field(default_factory=list)
    attachment_tokens: int = 0
    over_budget: bool = False
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["blocks"] = {
            "system": self.system_tokens,
            "tools": self.tools_tokens,
            "memory": self.memory_tokens,
            "history": self.history_tokens,
        }
        return d


def _message_tokens(counter: TokenCounter, turn: Turn, include_memory: bool = True) -> int:
    msg = turn.to_message()
    if not include_memory:
        msg["content"] = turn.content
    # role / 分隔符的粗略固定开销（不是网关精确模板）。
    return counter.count_obj(msg) + 6


def make_memory_block(entries: list[dict]) -> str:
    if not entries:
        return ""
    lines = ["【长期记忆｜本轮注入】",
             "以下是之前保存的偏好和结论；若与新的工具结果冲突，以新结果为准。"]
    for e in entries:
        lines.append(f"- [{e.get('kind','')}] {e.get('key','')}: {e.get('text','')}"
                     f"  (来源 {e.get('source','')}，{str(e.get('created_at',''))[:10]})")
    return "\n".join(lines)


def _units(history: list[Turn]) -> list[list[Turn]]:
    """一次 assistant tool_calls 及其紧随的 tool 结果 = 一个不可拆单元。"""
    units: list[list[Turn]] = []
    i = 0
    while i < len(history):
        t = history[i]
        if t.role == "assistant" and t.tool_calls:
            g = [t]
            i += 1
            while i < len(history) and history[i].role == "tool":
                g.append(history[i])
                i += 1
            units.append(g)
        else:
            units.append([t])
            i += 1
    return units


def default_summarizer(text: str) -> str:
    from common.llm_client import simple_chat_text
    return simple_chat_text([
        {"role": "system", "content": "把下面的旧对话压缩为 300 字以内的进度摘要，"
                                      "保留关键事实、工具结论、数字和未完成事项。只输出摘要。"},
        {"role": "user", "content": text[:12000]},
    ])


class ContextManager:
    def __init__(self, budget: int = config.DEFAULT_BUDGET,
                 reserve: int = config.DEFAULT_RESERVE,
                 threshold: float = config.DEFAULT_THRESHOLD,
                 keep_recent: int = config.DEFAULT_KEEP_RECENT,
                 strategy: str = "truncate",
                 counter: TokenCounter | None = None,
                 summarizer: Callable[[str], str] | None = None):
        self.budget = int(budget)
        self.reserve = int(reserve)
        self.threshold = float(threshold)
        self.keep_recent = int(keep_recent)
        self.strategy = strategy
        self.counter = counter or TokenCounter()
        self.summarizer = summarizer
        self._summary_cache: dict[str, str] = {}

    @property
    def input_budget(self) -> int:
        return self.budget - self.reserve

    @property
    def trigger(self) -> int:
        return int(self.input_budget * self.threshold)

    def _base_ledger(self) -> Ledger:
        return Ledger(budget=self.budget, reserve=self.reserve, threshold=self.threshold,
                      strategy=self.strategy, counter=self.counter.name,
                      trigger=self.trigger, input_budget=self.input_budget)

    def _messages(self, system: str, history: list[Turn], summary: str = "",
                  tools: list[dict] | None = None) -> list[dict]:
        out = [{"role": "system", "content": system}]
        if summary:
            out.append({"role": "system", "content": "【前情摘要】" + summary})
        out.extend(t.to_message() for t in history)
        return out

    def _measure(self, messages: list[dict], system: str, tools: list[dict] | None,
                 history: list[Turn], ledger: Ledger, summary_tokens: int = 0) -> None:
        sys_tok = self.counter.count_text(system) + 6
        tools_tok = self.counter.count_obj(tools or []) + 2
        mem_tok = sum(self.counter.count_text(t.memory) for t in history if t.role == "user")
        total = sum(self.counter.count_obj(m) + 6 for m in messages) + tools_tok
        ledger.system_tokens = sys_tok
        ledger.tools_tokens = tools_tok
        ledger.memory_tokens = mem_tok
        ledger.history_tokens = max(0, total - sys_tok - tools_tok - mem_tok)
        ledger.total_tokens = total
        ledger.over_budget = total > self.input_budget

    def _summary(self, text: str) -> str:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if key in self._summary_cache:
            return self._summary_cache[key]
        if self.summarizer is None:
            raise RuntimeError("未配置摘要器")
        out = (self.summarizer(text) or "").strip()
        if not out:
            raise RuntimeError("摘要器返回空")
        self._summary_cache[key] = out
        return out

    def build(self, system: str, tools: list[dict] | None,
              history: list[Turn]) -> tuple[list[dict], Ledger]:
        """返回 (messages, ledger)。history 本身永不修改。"""
        history = list(history)
        tools = tools or []
        messages = self._messages(system, history, tools=tools)
        ledger = self._base_ledger()
        self._measure(messages, system, tools, history, ledger)
        ledger.total_before = ledger.total_tokens
        ledger.history_before = ledger.history_tokens
        if ledger.total_tokens <= self.trigger:
            return messages, ledger
        if self.strategy == "none":
            return messages, ledger

        units = _units(history)
        # 当前任务（最后一个 user 单元）绝不在软阈值被删；更早的用户原话可以进摘要/被截掉。
        user_idxs = [i for i, u in enumerate(units) if any(t.role == "user" for t in u)]
        current_user = user_idxs[-1] if user_idxs else -1
        removable = [i for i in range(len(units)) if i != current_user]
        # 最近的几个非用户单元不在软阈值被删（刚返回的工具结果优先保护）。
        protected_recent = set(removable[-self.keep_recent:]) if self.keep_recent > 0 else set()
        removed: set[int] = set()
        summary = ""
        action = ""

        if self.strategy == "window":
            # 当前 user 单元始终保留，再保留最近的 keep_recent 个可删单元。
            keep = ({current_user} | set(removable[-self.keep_recent:])) if self.keep_recent > 0 else {current_user}
            removed = set(range(len(units))) - keep
            action = "window"
        elif self.strategy in ("truncate", "summary"):
            old_units = [i for i in removable if i not in protected_recent]
            if self.strategy == "summary" and old_units:
                text = "\n".join(f"{t.role}: {t.content[:1800]}" for i in old_units for t in units[i])
                try:
                    summary = self._summary(text)
                    removed = set(old_units)
                    action = "summary"
                except Exception:
                    summary = ""
            if not removed:
                # truncate：仅从最旧、且不在最近保护区的非用户单元开始删到触发线内。
                action = "truncate" if self.strategy == "truncate" else "summary→truncate"
                for i in old_units:
                    removed.add(i)
                    trial = [t for j, u in enumerate(units) if j not in removed for t in u]
                    tm = self._messages(system, trial, tools=tools)
                    total = (sum(self.counter.count_obj(m) + 6 for m in tm)
                             + self.counter.count_obj(tools) + 2)
                    if total <= self.trigger:
                        break
        else:
            raise ValueError(f"未知压缩策略: {self.strategy}")

        kept = [t for j, u in enumerate(units) if j not in removed for t in u]
        messages = self._messages(system, kept, summary=summary, tools=tools)
        ledger = self._base_ledger()
        self._measure(messages, system, tools, kept, ledger, summary_tokens=self.counter.count_text(summary))
        ledger.total_before = ledger.total_before or 0  # set below from saved values
        # _measure replaced ledger; restore before counts explicitly
        ledger.compacted = bool(removed or summary)
        ledger.action = action if ledger.compacted else "none"
        ledger.removed_units = len(removed)
        ledger.summarized = bool(summary)
        # before values were captured on old ledger; recompute cheaply from pre-build again
        before_msgs = self._messages(system, history, tools=tools)
        before_total = (sum(self.counter.count_obj(m) + 6 for m in before_msgs)
                        + self.counter.count_obj(tools) + 2)
        ledger.total_before = before_total
        ledger.history_before = max(0, before_total - ledger.system_tokens
                                    - ledger.tools_tokens - ledger.memory_tokens)
        return messages, ledger

    def summary_snapshot(self, messages: list[dict]) -> list[dict]:
        """给网页看的逐条快照（不参与模型输入）。"""
        out = []
        for i, m in enumerate(messages):
            content = m.get("content") or ""
            out.append({"i": i, "role": m.get("role"), "tokens": self.counter.count_obj(m) + 6,
                        "chars": len(content), "preview": content[:240],
                        "tool_call_id": m.get("tool_call_id")})
        return out


def quick_estimate(text: str) -> int:
    return max(1, int(len(text or "") / 1.5 + 0.5))
