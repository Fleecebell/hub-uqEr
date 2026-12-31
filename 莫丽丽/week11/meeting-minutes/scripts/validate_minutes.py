#!/usr/bin/env python3
"""Validate a generated meeting-minutes Markdown file against the skill's contract.

Checks (non-exhaustive):
  * required sections are present and non-empty;
  * the basic-information block has title/date/time/venue/chair/attendees/purpose
    and uses 未说明/待确认 instead of blanks;
  * decisions are in a table with basis/scope/status/source;
  * action items are in a table with all seven required columns and a status from
    the fixed vocabulary;
  * unknowns are explicitly marked, template placeholders are not left behind,
    and source references are not silently empty.

Exit codes: 0 valid, 2 validation errors, 3 warnings only with ``--strict``,
1 unreadable input.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import configure_stdio, write_json  # noqa: E402

ACTION_STATUSES = {"未开始", "进行中", "已完成", "受阻", "已取消", "未说明"}
DECISION_STATUSES = {"已确认", "待确认", "已否决", "已推迟", "未说明", "讨论中", "待定"}
UNKNOWN_MARKERS = {"未说明", "待确认", "未知", "未提及", "无", "—", "-", "n/a", "na", "暂无", "未提供"}

SECTION_RULES: list[tuple[str, list[str]]] = [
    ("basic", ["会议基本信息", "基本信息", "会议信息"]),
    ("summary", ["会议摘要", "摘要", "会议概要"]),
    ("agenda", ["议程与讨论要点", "议程", "讨论要点", "议题"]),
    ("decisions", ["决策记录", "决议", "决策"]),
    ("actions", ["行动项", "行动清单", "待办事项"]),
    ("next", ["下一步安排", "后续安排", "下一步", "后续工作"]),
    ("parking", ["parking lot", "parking", "待议事项", "停车场", "搁置事项"]),
    ("risks", ["风险与开放问题", "风险", "开放问题"]),
    ("next_meeting", ["下次会议", "下一次会议"]),
]


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    line_no: int = 0


@dataclass
class Section:
    key: str
    heading: str
    level: int
    lines: list[str] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)


@dataclass
class ParsedMinutes:
    title: str = ""
    sections: dict[str, Section] = field(default_factory=dict)
    headings: list[tuple[int, str]] = field(default_factory=list)


def _clean_cell(value: str) -> str:
    text = value.replace("**", "").replace("`", "").strip()
    text = re.sub(r"^#+\s*", "", text)
    return text.strip()


def _norm_header(value: str) -> str:
    text = _clean_cell(value).lower()
    text = re.sub(r"[\s_*`（）()【】\[\]：:]+", "", text)
    return text


def _section_key(heading: str) -> str | None:
    text = _clean_cell(heading).lower()
    text = re.sub(r"^\s*\d+(\.\d+)*[.、)]?\s*", "", text)
    text = re.sub(r"[\s#*_`：:（）()【】\[\]-]+", "", text)
    for key, keywords in SECTION_RULES:
        for keyword in keywords:
            if keyword.lower().replace(" ", "") in text:
                return key
    return None


def _split_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    cells: list[str] = []
    current = ""
    escaped = False
    for char in body:
        if escaped:
            current += char
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            cells.append(_clean_cell(current))
            current = ""
        else:
            current += char
    cells.append(_clean_cell(current))
    return cells


def _is_separator(cells: list[str]) -> bool:
    non_empty = [cell for cell in cells if cell]
    return bool(non_empty) and all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in non_empty)


def parse_minutes(text: str) -> ParsedMinutes:
    parsed = ParsedMinutes()
    current: Section | None = None
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    in_fence = False
    while i < len(lines):
        line = lines[i]
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence:
            if current:
                current.lines.append(line)
            i += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if heading:
            level = len(heading.group(1))
            title = _clean_cell(heading.group(2))
            parsed.headings.append((level, title))
            if level == 1 and not parsed.title:
                parsed.title = title
            key = _section_key(title)
            if key and level >= 2:
                if key in parsed.sections and parsed.sections[key].lines:
                    # Keep the first occurrence but remember the duplicate.
                    parsed.sections[key].lines.append(f"[重复标题] {title}")
                    current = parsed.sections[key]
                else:
                    current = Section(key=key, heading=title, level=level)
                    parsed.sections[key] = current
            elif current is not None and level > current.level:
                # A subsection of the current chapter (for example "### 3.1 议题").
                current.lines.append(line)
            else:
                current = None
            i += 1
            continue

        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2:
            raw_rows: list[list[str]] = []
            start_line = i + 1
            while i < len(lines):
                candidate = lines[i].strip()
                if not (candidate.startswith("|") and candidate.endswith("|")):
                    break
                cells = _split_row(candidate)
                if not _is_separator(cells):
                    raw_rows.append(cells)
                i += 1
            if raw_rows and current is not None:
                current.tables.append(Table(header=raw_rows[0], rows=raw_rows[1:], line_no=start_line))
            continue

        if current is not None:
            current.lines.append(line)
        i += 1
    return parsed


def _find_table(section: Section | None, required: list[list[str]]) -> Table | None:
    if section is None:
        return None
    for table in section.tables:
        headers = [_norm_header(h) for h in table.header]
        if all(any(any(alias in header for alias in group) for header in headers) for group in required):
            return table
    return None


def _column_index(table: Table, aliases: list[str], *, exclude: tuple[str, ...] = ()) -> int | None:
    for index, header in enumerate(table.header):
        normalized = _norm_header(header)
        if any(token in normalized for token in exclude):
            continue
        if any(alias in normalized for alias in aliases):
            return index
    return None


def _meaningful_lines(section: Section | None) -> list[str]:
    if section is None:
        return []
    result: list[str] = []
    for line in section.lines:
        stripped = line.strip()
        if not stripped or re.fullmatch(r"[-*+_]{3,}", stripped):
            continue
        if stripped.startswith(">"):
            continue
        # Bullet that only has an empty label such as "- **会议结论：**"
        if re.fullmatch(r"[-*+]\s*(\*\*)?[^*：:]+[：:]?(\*\*)?", stripped):
            continue
        result.append(stripped)
    return result


def validate_text(text: str) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    parsed = parse_minutes(text)

    if not parsed.title:
        errors.append("缺少一级标题（# 会议纪要：…）。")
    elif "纪要" not in parsed.title:
        warnings.append(f"一级标题未包含“纪要”：{parsed.title}")

    required_sections = {
        "basic": "1. 会议基本信息",
        "summary": "2. 会议摘要",
        "agenda": "3. 议程与讨论要点",
        "decisions": "4. 决策记录",
        "actions": "5. 行动项",
        "next": "6. 下一步安排",
        "parking": "7. Parking Lot",
        "risks": "8. 风险与开放问题",
    }
    for key, label in required_sections.items():
        if key not in parsed.sections:
            errors.append(f"缺少必需章节：{label}（按关键词识别标题）。")

    leftover = re.findall(r"\{[^{}\n]{1,40}\}", text)
    if leftover:
        errors.append(f"纪要中仍有未填充的模板占位符：{'、'.join(sorted(set(leftover))[:5])}")
    for marker in ("TODO", "TBD", "XXX", "待填写", "待补充内容"):
        if marker.lower() in text.lower():
            warnings.append(f"发现待办标记“{marker}”，交付前请替换为实际内容或“未说明”。")

    # 1. Basic information -------------------------------------------------
    basic = parsed.sections.get("basic")
    if basic is None:
        errors.append("无法校验会议基本信息：章节缺失。")
    else:
        field_table = _find_table(basic, [["字段"], ["内容"]]) or (basic.tables[0] if basic.tables else None)
        if field_table is None:
            errors.append("会议基本信息必须是“字段 | 内容”表格。")
        else:
            fields: dict[str, str] = {}
            for row in field_table.rows:
                if len(row) < 2:
                    warnings.append(f"会议基本信息存在少于 2 列的表格行：{row}")
                    continue
                fields[_norm_header(row[0])] = " ".join(cell.strip() for cell in row[1:] if cell.strip())
            required_fields = {
                "会议标题": ["会议标题", "标题"],
                "日期": ["日期"],
                "时间": ["时间"],
                "地点/会议形式": ["地点", "形式", "平台"],
                "主持人": ["主持人", "主席"],
                "参会人": ["参会人", "出席"],
                "会议目的": ["会议目的", "目的", "目标"],
            }
            for label, aliases in required_fields.items():
                matched = next((value for name, value in fields.items() if any(alias in name for alias in aliases)), None)
                if matched is None:
                    errors.append(f"会议基本信息缺少字段：{label}")
                elif not matched:
                    errors.append(f"会议基本信息字段“{label}”为空；请写“未说明”或“待确认”。")

    # 2. Summary -----------------------------------------------------------
    summary = parsed.sections.get("summary")
    if summary is not None and not _meaningful_lines(summary):
        errors.append("会议摘要章节为空。")

    # 3. Agenda ------------------------------------------------------------
    agenda = parsed.sections.get("agenda")
    if agenda is not None:
        if not _meaningful_lines(agenda) and not agenda.tables:
            errors.append("议程与讨论要点章节为空。")
        if "归纳" not in agenda.heading and not any(
            "归纳" in line for line in agenda.lines
        ):
            warnings.append("如果议题是根据讨论归纳的（没有正式议程），请在章节中明确标注“根据讨论内容归纳的议题”。")

    # 4. Decisions ---------------------------------------------------------
    decisions = parsed.sections.get("decisions")
    if decisions is not None:
        table = _find_table(
            decisions,
            [["决策"], ["依据", "理由", "basis"], ["范围", "适用"], ["状态"], ["来源", "出处", "证据"]],
        )
        if table is None:
            errors.append(
                "决策记录必须使用表格，且包含：决策内容、决策依据、适用范围、决策状态、来源。"
            )
        else:
            id_index = _column_index(table, ["id", "编号"])
            text_index = _column_index(
                table,
                ["决策内容", "决策事项", "内容"],
                exclude=("依据", "理由", "范围", "状态", "来源", "条件"),
            )
            status_index = _column_index(table, ["状态"])
            source_index = _column_index(table, ["来源", "出处", "证据"])
            seen_ids: set[str] = set()
            for row_no, row in enumerate(table.rows, 1):
                if not any(cell.strip() for cell in row):
                    continue
                content = row[text_index] if text_index is not None and text_index < len(row) else ""
                if not content:
                    errors.append(f"决策表第 {row_no} 行缺少决策内容。")
                status = row[status_index] if status_index is not None and status_index < len(row) else ""
                if status not in DECISION_STATUSES:
                    errors.append(
                        f"决策表第 {row_no} 行状态“{status}”非法；允许：{'、'.join(sorted(DECISION_STATUSES))}。"
                    )
                source = row[source_index] if source_index is not None and source_index < len(row) else ""
                if not source:
                    warnings.append(f"决策表第 {row_no} 行缺少来源，建议补充时间戳或文档位置。")
                if id_index is not None and id_index < len(row) and row[id_index]:
                    decision_id = row[id_index].strip()
                    if decision_id in seen_ids:
                        errors.append(f"决策 ID 重复：{decision_id}")
                    seen_ids.add(decision_id)
                if status == "已确认" and any(token in content for token in ("建议", "可以考虑", "是否")):
                    warnings.append(
                        f"决策第 {row_no} 行标为已确认，但文字看起来像建议/问题，请复核是否被明确批准。"
                    )

    # 5. Actions -----------------------------------------------------------
    actions = parsed.sections.get("actions")
    if actions is not None:
        table = _find_table(
            actions,
            [
                ["id", "编号"],
                ["行动", "任务", "交付"],
                ["负责人", "执行人", "owner"],
                ["截止", "期限", "due"],
                ["状态"],
                ["依赖", "阻塞", "前置"],
                ["来源", "出处", "证据"],
            ],
        )
        if table is None:
            errors.append(
                "行动项必须使用表格，且包含七列：ID、行动/交付物、负责人、截止日期、状态、依赖/阻塞、来源。"
            )
        else:
            indexes = {
                "id": _column_index(table, ["id", "编号"]),
                "task": _column_index(
                    table,
                    ["行动", "任务", "交付"],
                    exclude=("id", "编号", "负责人", "截止", "状态", "依赖", "来源"),
                ),
                "owner": _column_index(table, ["负责人", "执行人", "owner"]),
                "due": _column_index(table, ["截止", "期限", "due"]),
                "status": _column_index(table, ["状态"]),
                "deps": _column_index(table, ["依赖", "阻塞", "前置"]),
                "source": _column_index(table, ["来源", "出处", "证据"]),
            }
            data_rows = [row for row in table.rows if any(cell.strip() for cell in row)]
            if not data_rows:
                errors.append("行动项表格没有任何数据行；如确实没有行动项，请写一行“（无）”。")
            seen_ids: set[str] = set()
            for row_no, row in enumerate(data_rows, 1):
                def cell(name: str) -> str:
                    index = indexes[name]
                    return row[index].strip() if index is not None and index < len(row) else ""

                task = cell("task")
                if task in {"（无）", "无", "（无行动项）"}:
                    continue
                action_id = cell("id")
                if not action_id:
                    errors.append(f"行动项第 {row_no} 行缺少 ID。")
                elif not re.fullmatch(r"[A-Za-z]+-\d+", action_id):
                    warnings.append(f"行动项 ID“{action_id}”不是 A-01 形式，建议统一格式。")
                if action_id in seen_ids:
                    errors.append(f"行动项 ID 重复：{action_id}")
                seen_ids.add(action_id)
                if not task:
                    errors.append(f"行动项第 {row_no} 行缺少具体任务/交付物。")
                owner = cell("owner")
                if not owner:
                    errors.append(f"行动项 {action_id or row_no} 负责人为空；请写“未说明”或“待确认”。")
                due = cell("due")
                if not due:
                    errors.append(f"行动项 {action_id or row_no} 截止日期为空；请写“未说明”或“待确认”。")
                status = cell("status")
                if status not in ACTION_STATUSES:
                    errors.append(
                        f"行动项 {action_id or row_no} 状态“{status}”非法；"
                        f"允许：{'、'.join(sorted(ACTION_STATUSES))}。"
                    )
                source = cell("source")
                if not source:
                    warnings.append(f"行动项 {action_id or row_no} 缺少来源，无法追溯。")
                if status == "已完成" and not source:
                    warnings.append(f"行动项 {action_id or row_no} 标为已完成但无来源证据，请复核。")
                if owner in UNKNOWN_MARKERS and status == "已完成":
                    warnings.append(f"行动项 {action_id or row_no} 负责人未知却已完成，请人工确认。")

    # 6. Next steps --------------------------------------------------------
    next_section = parsed.sections.get("next")
    if next_section is not None and not _meaningful_lines(next_section) and not next_section.tables:
        errors.append("下一步安排章节为空。")

    # 7. Parking lot -------------------------------------------------------
    parking = parsed.sections.get("parking")
    if parking is not None:
        if not parking.tables and not _meaningful_lines(parking):
            errors.append("Parking Lot 章节为空；如无待议事项请写“无”。")
        for table in parking.tables:
            headers = [_norm_header(h) for h in table.header]
            if not any("待议" in h or "问题" in h or "事项" in h for h in headers):
                warnings.append("Parking Lot 表格缺少“待议问题/事项”列。")
            if not any("负责人" in h for h in headers):
                warnings.append("Parking Lot 表格缺少“后续负责人”列；没有证据时请写“未说明”。")
            if not any("条件" in h or "时间" in h or "再次" in h for h in headers):
                warnings.append("Parking Lot 表格缺少“重新讨论条件/时间”列。")

    # 8. Risks -------------------------------------------------------------
    risks = parsed.sections.get("risks")
    if risks is not None and not _meaningful_lines(risks) and not risks.tables:
        errors.append("风险与开放问题章节为空；如无请写“无”。")

    # Cross-cutting evidence checks ---------------------------------------
    timestamps = re.findall(r"\b\d{2}:\d{2}:\d{2}\b", text)
    stats = {
        "title": parsed.title,
        "sections_found": sorted(parsed.sections),
        "tables": sum(len(section.tables) for section in parsed.sections.values()),
        "timestamps": len(timestamps),
        "decisions": len(parsed.sections["decisions"].tables[0].rows) if "decisions" in parsed.sections and parsed.sections["decisions"].tables else 0,
        "actions": len(parsed.sections["actions"].tables[0].rows) if "actions" in parsed.sections and parsed.sections["actions"].tables else 0,
    }
    if not timestamps and not re.search(r"\[#p\d+|\[#T\d+|第\s*\d+\s*段", text):
        warnings.append("纪要中没有任何时间戳或文档位置，建议为重要决策/行动项补充来源。")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("minutes", type=Path, help="会议纪要 Markdown 文件")
    parser.add_argument("--json", action="store_true", help="输出 JSON 结果")
    parser.add_argument("--json-output", type=Path, help="把校验结果写入 JSON")
    parser.add_argument("--strict", action="store_true", help="存在警告时也返回非零（3）")
    args = parser.parse_args(argv)

    if not args.minutes.is_file():
        print(f"错误：文件不存在：{args.minutes}", file=sys.stderr)
        return 1
    try:
        text = args.minutes.read_text(encoding="utf-8-sig")
    except OSError as exc:
        print(f"错误：无法读取 {args.minutes}：{exc}", file=sys.stderr)
        return 1

    result = validate_text(text)
    result["file"] = str(args.minutes)
    if args.json_output:
        write_json(args.json_output, result)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))

    print(f"校验：{args.minutes.name}")
    for error in result["errors"]:
        print(f"  ❌ {error}")
    for warning in result["warnings"]:
        print(f"  ⚠ {warning}")
    stats = result["stats"]
    print(
        f"  章节 {len(stats['sections_found'])}/8，表格 {stats['tables']} 个，"
        f"时间戳 {stats['timestamps']} 个，错误 {len(result['errors'])}，警告 {len(result['warnings'])}"
    )
    if result["errors"]:
        print("结果：未通过。请修正错误后重新校验。", file=sys.stderr)
        return 2
    if result["warnings"]:
        print("结果：通过（有警告，请人工复核）。")
        return 3 if args.strict else 0
    print("结果：通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
