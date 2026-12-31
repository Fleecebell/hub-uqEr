#!/usr/bin/env python3
"""Merge per-chunk evidence ledgers into one de-duplicated meeting ledger.

The agent extracts structured evidence from each transcript chunk / document
section into a ``*.ledger.json`` file (schema in ``references/workflow.md``).
This script merges them deterministically:

* de-duplicates repeated action items / decisions / parking-lot topics,
* unions their source references,
* applies chronological status updates (a later "已完成" can supersede an
  earlier "进行中"), and
* flags contradictory owners, due dates or decision statuses instead of
  silently choosing one.

It never promotes a proposal to a confirmed decision; it only merges what the
ledgers already state.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    configure_stdio,
    parse_hms,
    write_json,
)

STATUS_VALUES = ["未开始", "进行中", "已完成", "受阻", "已取消", "未说明"]
DECISION_STATUSES = ["已确认", "待确认", "已否决", "已推迟", "未说明"]
UNKNOWN_VALUES = {"", "未说明", "待确认", "未知", "未提及", "n/a", "na", "none", "null", "-", "—"}


def norm(value: Any) -> str:
    # NFC preserves Chinese punctuation in the output; key_text uses NFKC for matching.
    text = unicodedata.normalize("NFC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def key_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", norm(value)).lower()
    return re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】\-—…/]+", "", text)


def is_unknown(value: str) -> bool:
    return norm(value).lower() in UNKNOWN_VALUES


def canonical_status(value: str) -> str:
    text = norm(value)
    if text in STATUS_VALUES:
        return text
    for candidate in STATUS_VALUES:
        if candidate in text:
            return candidate
    return "未说明"


def canonical_decision_status(value: str) -> str:
    text = norm(value)
    if text in DECISION_STATUSES:
        return text
    for candidate in DECISION_STATUSES:
        if candidate in text:
            return candidate
    return "待确认"


def similarity(a: str, b: str) -> float:
    left, right = key_text(a), key_text(b)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if left in right or right in left:
        return min(len(left), len(right)) / max(len(left), len(right))
    return difflib.SequenceMatcher(None, left, right).ratio()


def _hms_from_range(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("start")
    if value is None or str(value).strip() == "":
        return None
    try:
        return parse_hms(str(value))
    except (ValueError, TypeError):
        return None


@dataclass
class Item:
    kind: str
    text: str
    fields: dict[str, str] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    segment_ids: list[str] = field(default_factory=list)
    first_time: float = 0.0
    last_time: float = 0.0
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ident: str | None = None

    def add_source(self, source: str) -> None:
        if source and source not in self.sources:
            self.sources.append(source)


def _source_label(segment: dict[str, Any], extra: str) -> str:
    segment_id = norm(segment.get("segment_id")) or norm(segment.get("source")) or "片段"
    time_range = segment.get("time_range") or {}
    start = time_range.get("start") if isinstance(time_range, dict) else None
    label = f"{segment_id}"
    if start:
        label += f" {start}"
    if extra:
        label += f" @ {extra}"
    return label


def _merge_fields(
    item: Item,
    incoming: dict[str, str],
    *,
    source: str,
    segment_time: float,
    timestamped: bool,
    previous_last: float,
) -> None:
    for field_name, raw_value in incoming.items():
        value = norm(raw_value)
        if is_unknown(value):
            continue
        old = item.fields.get(field_name, "")
        if is_unknown(old):
            item.fields[field_name] = value
            continue
        if old == value:
            continue
        if field_name in {"reason", "rationale", "scope", "conditions", "dependencies", "deliverable"}:
            # Free-text fields: a longer version that contains the shorter one is
            # an enrichment, not a contradiction.
            if old in value or value in old:
                item.fields[field_name] = old if len(old) >= len(value) else value
                continue
        if field_name == "status" and timestamped and segment_time > previous_last:
            if item.kind == "decision":
                if old == "已确认" and value != "已确认":
                    item.notes.append(
                        f"较晚片段给出 {value}，但已有明确确认记录；保留“已确认”并请复核（{source}）。"
                    )
                    continue
                if value == "已确认":
                    item.notes.append(
                        f"决策状态按时间由 {old} 更新为“已确认”（{source}）。"
                    )
                    item.fields[field_name] = value
                    continue
            else:
                item.notes.append(
                    f"状态按时间更新：{old} → {value}（{source}）；以较晚记录为准，请复核。"
                )
                item.fields[field_name] = value
                continue
        if field_name == "status" and timestamped and segment_time < item.first_time:
            item.notes.append(
                f"较早片段给出不同状态 {value}，已保留较晚记录 {old}（{source}）。"
            )
            continue
        if field_name == "status" and item.kind == "decision" and old == "已确认":
            item.notes.append(
                f"已有明确确认记录，忽略后来的 {value}（{source}），请复核。"
            )
            continue
        item.conflicts.append(
            {
                "kind": item.kind,
                "id": item.ident,
                "field": field_name,
                "values": [
                    {"value": old, "source": item.sources[0] if item.sources else "unknown"},
                    {"value": value, "source": source},
                ],
            }
        )
        item.fields[field_name] = f"{old} / {value}（冲突，待确认）"


def _find_match(items: list[Item], kind: str, text: str, threshold: float) -> Item | None:
    best: Item | None = None
    best_score = 0.0
    for item in items:
        if item.kind != kind:
            continue
        score = similarity(item.text, text)
        if score >= threshold and score > best_score:
            best, best_score = item, score
    return best


def _add_item(
    items: list[Item],
    kind: str,
    text: str,
    *,
    fields: dict[str, str],
    source: str,
    segment: dict[str, Any],
    segment_time: float,
    threshold: float,
    timestamped: bool,
) -> Item:
    text = norm(text)
    item = _find_match(items, kind, text, threshold) if text else None
    if item is None:
        item = Item(kind=kind, text=text, first_time=segment_time, last_time=segment_time)
        items.append(item)
        previous_last = float("-inf")
    else:
        item.notes.append(f"合并重复记录：{item.sources[0] if item.sources else '?'} 与 {source}")
        previous_last = item.last_time
        item.first_time = min(item.first_time, segment_time)
        item.last_time = max(item.last_time, segment_time)
    item.add_source(source)
    segment_id = norm(segment.get("segment_id"))
    if segment_id and segment_id not in item.segment_ids:
        item.segment_ids.append(segment_id)
    _merge_fields(
        item,
        fields,
        source=source,
        segment_time=segment_time,
        timestamped=timestamped,
        previous_last=previous_last,
    )
    return item


def merge_ledgers(payloads: list[dict[str, Any]], *, threshold: float = 0.88) -> dict[str, Any]:
    actions: list[Item] = []
    decisions: list[Item] = []
    parking: list[Item] = []
    risks: list[Item] = []
    questions: list[Item] = []
    topics: list[Item] = []
    warnings: list[str] = []
    input_summaries: list[dict[str, Any]] = []

    ordered = sorted(
        payloads,
        key=lambda payload: _hms_from_range(payload.get("time_range")) or 0.0,
    )
    for segment in ordered:
        if not isinstance(segment, dict):
            warnings.append("跳过一个不是对象的 ledger 条目。")
            continue
        segment_id = norm(segment.get("segment_id")) or norm(segment.get("source")) or "片段"
        parsed_time = _hms_from_range(segment.get("time_range"))
        segment_time = parsed_time or 0.0
        timestamped = parsed_time is not None
        source = _source_label(segment, "")
        input_summaries.append(
            {
                "segment_id": segment_id,
                "source": segment.get("source"),
                "time_range": segment.get("time_range"),
                "topics": len(segment.get("topics") or []),
                "decisions": len(segment.get("decisions") or []),
                "actions": len(segment.get("actions") or []),
            }
        )
        warnings.extend(f"{segment_id}: {norm(w)}" for w in segment.get("warnings") or [] if norm(w))

        for topic in segment.get("topics") or []:
            if isinstance(topic, str):
                topic = {"name": topic}
            name = norm(topic.get("name") or topic.get("topic") or "")
            if not name:
                continue
            summary = norm(topic.get("summary") or topic.get("detail") or "")
            evidence = norm(topic.get("evidence") or topic.get("source") or "")
            item = _find_match(topics, "topic", name, 0.92)
            if item is None:
                item = Item(kind="topic", text=name, first_time=segment_time, last_time=segment_time)
                topics.append(item)
            item.add_source(_source_label(segment, evidence))
            if summary and summary not in item.fields.get("summary", ""):
                item.fields["summary"] = (item.fields.get("summary", "") + " " + summary).strip()
            if evidence:
                item.fields["evidence"] = (item.fields.get("evidence", "") + "；" + evidence).strip("；")

        for decision in segment.get("decisions") or []:
            if isinstance(decision, str):
                decision = {"text": decision}
            text = norm(decision.get("text") or decision.get("decision") or "")
            if not text:
                continue
            fields = {
                "rationale": norm(decision.get("rationale") or decision.get("basis") or ""),
                "scope": norm(decision.get("scope") or decision.get("applicability") or ""),
                "conditions": norm(decision.get("conditions") or ""),
                "status": canonical_decision_status(decision.get("status", "待确认")),
            }
            _add_item(
                decisions, "decision", text,
                fields={k: v for k, v in fields.items() if v},
                source=_source_label(segment, norm(decision.get("source") or decision.get("evidence") or "")),
                segment=segment, segment_time=segment_time, threshold=threshold, timestamped=timestamped,
            )

        for action in segment.get("actions") or []:
            if isinstance(action, str):
                action = {"action": action}
            text = norm(action.get("action") or action.get("task") or "")
            if not text:
                continue
            fields = {
                "owner": norm(action.get("owner") or ""),
                "due": norm(action.get("due") or action.get("due_date") or ""),
                "status": canonical_status(action.get("status", "未说明")),
                "dependencies": norm(action.get("dependencies") or action.get("blockers") or ""),
                "deliverable": norm(action.get("deliverable") or ""),
            }
            _add_item(
                actions, "action", text,
                fields={k: v for k, v in fields.items() if v},
                source=_source_label(segment, norm(action.get("source") or action.get("evidence") or "")),
                segment=segment, segment_time=segment_time, threshold=threshold, timestamped=timestamped,
            )

        for entry in segment.get("parking_lot") or []:
            if isinstance(entry, str):
                entry = {"topic": entry}
            text = norm(entry.get("topic") or entry.get("text") or "")
            if not text:
                continue
            fields = {
                "reason": norm(entry.get("reason") or ""),
                "owner": norm(entry.get("owner") or ""),
                "revisit": norm(entry.get("revisit") or entry.get("condition") or ""),
            }
            _add_item(
                parking, "parking", text,
                fields={k: v for k, v in fields.items() if v},
                source=_source_label(segment, norm(entry.get("source") or "")),
                segment=segment, segment_time=segment_time, threshold=threshold, timestamped=timestamped,
            )

        for risk in segment.get("risks") or []:
            text = norm(risk if isinstance(risk, str) else risk.get("text") or risk.get("risk") or "")
            if text:
                _add_item(
                    risks, "risk", text, fields={}, source=_source_label(segment, ""),
                    segment=segment, segment_time=segment_time, threshold=0.94,
                    timestamped=timestamped,
                )
        for question in segment.get("open_questions") or []:
            text = norm(question if isinstance(question, str) else question.get("text") or question.get("question") or "")
            if text:
                _add_item(
                    questions, "question", text, fields={}, source=_source_label(segment, ""),
                    segment=segment, segment_time=segment_time, threshold=0.94,
                    timestamped=timestamped,
                )

    for index, item in enumerate(sorted(actions, key=lambda i: (i.first_time, i.text)), 1):
        item.ident = f"A-{index:02d}"
    for index, item in enumerate(sorted(decisions, key=lambda i: (i.first_time, i.text)), 1):
        item.ident = f"D-{index:02d}"
    for index, item in enumerate(sorted(parking, key=lambda i: (i.first_time, i.text)), 1):
        item.ident = f"P-{index:02d}"

    conflicts = [conflict for item in actions + decisions + parking for conflict in item.conflicts]
    for item in actions + decisions + parking:
        for conflict in item.conflicts:
            conflict["id"] = item.ident
    duplicates_merged = sum(
        1 for item in actions + decisions + parking + risks + questions + topics
        for note in item.notes if note.startswith("合并重复记录")
    )

    return {
        "schema_version": 1,
        "input_segments": input_summaries,
        "topics": [
            {
                "name": item.text,
                "summary": item.fields.get("summary", ""),
                "sources": item.sources,
            }
            for item in topics
        ],
        "decisions": [
            {
                "id": item.ident,
                "text": item.text,
                "rationale": item.fields.get("rationale", ""),
                "scope": item.fields.get("scope", ""),
                "conditions": item.fields.get("conditions", ""),
                "status": item.fields.get("status", "待确认"),
                "sources": item.sources,
                "segment_ids": item.segment_ids,
                "notes": item.notes,
            }
            for item in sorted(decisions, key=lambda i: i.ident or "")
        ],
        "actions": [
            {
                "id": item.ident,
                "action": item.text,
                "owner": item.fields.get("owner", "未说明"),
                "due": item.fields.get("due", "未说明"),
                "status": item.fields.get("status", "未说明"),
                "dependencies": item.fields.get("dependencies", ""),
                "deliverable": item.fields.get("deliverable", ""),
                "sources": item.sources,
                "segment_ids": item.segment_ids,
                "notes": item.notes,
            }
            for item in sorted(actions, key=lambda i: i.ident or "")
        ],
        "parking_lot": [
            {
                "id": item.ident,
                "topic": item.text,
                "reason": item.fields.get("reason", ""),
                "owner": item.fields.get("owner", "未说明"),
                "revisit": item.fields.get("revisit", ""),
                "sources": item.sources,
                "notes": item.notes,
            }
            for item in sorted(parking, key=lambda i: i.ident or "")
        ],
        "risks": [
            {"text": item.text, "sources": item.sources}
            for item in risks
        ],
        "open_questions": [
            {"text": item.text, "sources": item.sources}
            for item in questions
        ],
        "conflicts": conflicts,
        "stats": {
            "input_ledgers": len(payloads),
            "actions": len(actions),
            "decisions": len(decisions),
            "parking_lot": len(parking),
            "duplicates_merged": duplicates_merged,
            "conflicts": len(conflicts),
            "warnings": len(warnings),
        },
        "warnings": warnings,
    }


def write_markdown(merged: dict[str, Any], path: Path) -> None:
    lines = [
        "# 合并后的证据台账",
        "",
        f"- 输入片段：{merged['stats']['input_ledgers']}",
        f"- 行动项候选：{merged['stats']['actions']}；决策候选：{merged['stats']['decisions']}；"
        f"待议事项：{merged['stats']['parking_lot']}",
        f"- 合并重复记录：{merged['stats']['duplicates_merged']}；冲突：{merged['stats']['conflicts']}",
        "",
        "> 本文件是中间证据台账，不是最终纪要。建议/讨论/待定内容不得直接当作正式决策。",
        "",
        "## 议题线索",
        "",
    ]
    for topic in merged["topics"]:
        lines.append(f"- **{topic['name']}**：{topic['summary'] or '（无摘要）'}")
        if topic["sources"]:
            lines.append(f"  - 来源：{'；'.join(topic['sources'])}")
    lines += ["", "## 决策候选", "", "| ID | 决策内容 | 依据 / 适用范围 | 状态 | 来源 |", "|---|---|---|---|---|"]
    for decision in merged["decisions"]:
        basis = "；".join(
            part for part in [
                decision.get("rationale", ""),
                f"范围：{decision['scope']}" if decision.get("scope") else "",
                f"条件：{decision['conditions']}" if decision.get("conditions") else "",
            ] if part
        )
        lines.append(
            f"| {decision['id']} | {decision['text']} | {basis or '待补充'} | "
            f"{decision['status']} | {'；'.join(decision['sources'])} |"
        )
    lines += [
        "",
        "## 行动项候选",
        "",
        "| ID | 行动 / 交付物 | 负责人 | 截止日期 | 状态 | 依赖 / 阻塞 | 来源 |",
        "|---|---|---|---|---|---|---|",
    ]
    for action in merged["actions"]:
        task = action["action"]
        if action.get("deliverable"):
            task += f"（交付物：{action['deliverable']}）"
        lines.append(
            f"| {action['id']} | {task} | {action['owner']} | {action['due']} | "
            f"{action['status']} | {action['dependencies'] or '无/未说明'} | {'；'.join(action['sources'])} |"
        )
    lines += ["", "## Parking Lot 候选", "", "| ID | 待议问题 | 原因 | 后续负责人 | 重新讨论条件 | 来源 |", "|---|---|---|---|---|---|"]
    for entry in merged["parking_lot"]:
        lines.append(
            f"| {entry['id']} | {entry['topic']} | {entry['reason'] or '未说明'} | "
            f"{entry['owner']} | {entry['revisit'] or '未说明'} | {'；'.join(entry['sources'])} |"
        )
    lines += ["", "## 风险 / 开放问题", ""]
    for risk in merged["risks"]:
        lines.append(f"- 风险：{risk['text']}（来源：{'；'.join(risk['sources'])}）")
    for question in merged["open_questions"]:
        lines.append(f"- 开放问题：{question['text']}（来源：{'；'.join(question['sources'])}）")
    if merged["conflicts"]:
        lines += ["", "## 冲突（必须人工确认）", ""]
        for conflict in merged["conflicts"]:
            values = "；".join(f"{v['value']}（{v['source']}）" for v in conflict["values"])
            lines.append(f"- {conflict.get('id') or '?'} 的 {conflict['field']} 存在冲突：{values}")
    if merged["warnings"]:
        lines += ["", "## 片段警告", ""] + [f"- {warning}" for warning in merged["warnings"]]
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ledgers", nargs="*", type=Path, help="*.ledger.json 文件")
    parser.add_argument("--ledger-dir", type=Path, help="包含 *.ledger.json 的目录")
    parser.add_argument("--output", type=Path, default=None, help="合并 JSON（默认 <工作目录>/ledger.merged.json）")
    parser.add_argument("--markdown", type=Path, default=None, help="合并 Markdown")
    parser.add_argument("--similarity", type=float, default=0.88, help="重复判定的文本相似度阈值（0-1）")
    parser.add_argument("--strict", action="store_true", help="存在冲突时返回非零退出码")
    args = parser.parse_args(argv)

    paths = list(args.ledgers)
    if args.ledger_dir:
        paths += sorted(args.ledger_dir.glob("*.ledger.json"))
    unique: list[Path] = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    if not unique:
        print("错误：没有输入台账。请传入 *.ledger.json 或使用 --ledger-dir。", file=sys.stderr)
        return 2

    payloads: list[dict[str, Any]] = []
    for path in unique:
        if not path.is_file():
            print(f"错误：台账文件不存在：{path}", file=sys.stderr)
            return 2
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            print(f"错误：{path} 不是合法 JSON（第 {exc.lineno} 行）：{exc.msg}", file=sys.stderr)
            return 2
        if isinstance(payload, list):
            payloads.extend(payload)
        elif isinstance(payload, dict):
            payloads.append(payload)
        else:
            print(f"错误：{path} 顶层必须是对象或数组。", file=sys.stderr)
            return 2

    merged = merge_ledgers(payloads, threshold=args.similarity)
    output = args.output or (unique[0].parent / "ledger.merged.json")
    markdown = args.markdown or output.with_suffix(".md")
    write_json(output, merged)
    write_markdown(merged, markdown)

    print(
        f"台账合并完成：{merged['stats']['input_ledgers']} 段 / "
        f"{merged['stats']['actions']} 个行动项 / {merged['stats']['decisions']} 个决策 / "
        f"合并重复 {merged['stats']['duplicates_merged']} 条 / 冲突 {merged['stats']['conflicts']} 个"
    )
    print(f"JSON：{output}")
    print(f"Markdown：{markdown}")
    if merged["conflicts"]:
        for conflict in merged["conflicts"]:
            print(
                f"冲突：{conflict.get('id')} 的 {conflict['field']} → "
                + "；".join(f"{v['value']}（{v['source']}）" for v in conflict["values"]),
                file=sys.stderr,
            )
        print("请在最终纪要中标注冲突及出处，不要自行选择其中一个版本。", file=sys.stderr)
        if args.strict:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
