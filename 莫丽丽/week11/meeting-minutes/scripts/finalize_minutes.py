#!/usr/bin/env python3
"""Validate a draft meeting-minutes Markdown file and save it to ``output/``.

This is the last deterministic step of the skill:

1. run the structural validator (``validate_minutes.py``);
2. derive a safe filename from the meeting title and date (never invent a date);
3. write ``output/会议纪要_<标题>_<日期>.md`` plus a validation report;
4. optionally render a DOCX with ``markdown_to_docx.py``.

If validation fails, nothing is copied and the draft stays where it is. If the
Markdown is saved but the DOCX render fails, the Markdown is kept and exit code
3 makes the partial result explicit.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    configure_stdio,
    sanitize_filename,
    write_json,
)
from markdown_to_docx import convert as convert_docx  # noqa: E402
from validate_minutes import validate_text  # noqa: E402

DATE_PATTERNS = [
    re.compile(r"^(\d{4})-(\d{2})-(\d{2})$"),
    re.compile(r"^(\d{4})/(\d{2})/(\d{2})$"),
    re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})$"),
    re.compile(r"^(\d{4})年(\d{1,2})月(\d{1,2})日$"),
]


def normalize_date(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    for pattern in DATE_PATTERNS:
        match = pattern.match(text)
        if match:
            year, month, day = (int(part) for part in match.groups())
            if not (1 <= month <= 12 and 1 <= day <= 31):
                raise ValueError(f"日期超出范围：{value}")
            return f"{year:04d}-{month:02d}-{day:02d}"
    raise ValueError(f"无法识别日期“{value}”；请用 YYYY-MM-DD。无法确定日期时请省略 --date，不要编造。")


def title_from_markdown(text: str) -> str | None:
    match = re.search(r"^#\s+(.+?)\s*$", text, re.M)
    if not match:
        return None
    title = match.group(1).strip()
    title = re.sub(r"^会议纪要\s*[:：]?\s*", "", title)
    return title or None


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("markdown", type=Path, help="草稿 Markdown")
    parser.add_argument("--title", default=None, help="会议标题（默认取一级标题）")
    parser.add_argument("--date", default=None, help="会议日期 YYYY-MM-DD；不确定时省略")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--docx", action="store_true", help="同时生成 DOCX")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖同名输出")
    parser.add_argument("--strict", action="store_true", help="校验警告也视为失败")
    args = parser.parse_args(argv)

    if not args.markdown.is_file():
        print(f"错误：草稿不存在：{args.markdown}", file=sys.stderr)
        return 2
    text = args.markdown.read_text(encoding="utf-8-sig")

    result = validate_text(text)
    print(f"校验草稿：错误 {len(result['errors'])}，警告 {len(result['warnings'])}")
    for error in result["errors"]:
        print(f"  ❌ {error}")
    for warning in result["warnings"]:
        print(f"  ⚠ {warning}")
    if result["errors"] or (args.strict and result["warnings"]):
        print("未保存到输出目录：请先修正校验问题。", file=sys.stderr)
        return 2

    try:
        date = normalize_date(args.date)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    title = (args.title or title_from_markdown(text) or "").strip()
    if not title:
        title = args.markdown.stem
    safe_title = sanitize_filename(title, fallback="会议纪要", max_length=60)
    stem = f"会议纪要_{safe_title}"
    if date:
        stem += f"_{date}"
    else:
        print("提示：未提供会议日期，文件名不含日期（不编造日期）。")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{stem}.md"
    if md_path.exists() and not args.overwrite:
        print(f"错误：输出文件已存在：{md_path}\n如需覆盖，请加 --overwrite。", file=sys.stderr)
        return 2

    try:
        md_path.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"错误：无法写入会议纪要：{exc}", file=sys.stderr)
        return 1

    validation_path = output_dir / f"{stem}.validation.json"
    write_json(
        validation_path,
        {
            **result,
            "file": str(md_path),
            "title": title,
            "date": date,
            "source_draft": str(args.markdown.resolve()),
        },
    )
    print(f"已保存 Markdown：{md_path}")
    print(f"校验报告：{validation_path}")

    if not args.docx:
        return 0

    docx_path = output_dir / f"{stem}.docx"
    if docx_path.exists() and not args.overwrite:
        print(f"错误：DOCX 已存在：{docx_path}（Markdown 已保存）。如需覆盖，请加 --overwrite。", file=sys.stderr)
        return 3
    try:
        info = convert_docx(text, docx_path, title=f"会议纪要：{title}")
    except Exception as exc:
        print(f"错误：Markdown 已保存，但 DOCX 生成失败：{exc}", file=sys.stderr)
        print(f"已保留：{md_path}", file=sys.stderr)
        return 3
    print(f"已生成 DOCX：{info['output']}（{info['headings']} 个标题 / {info['tables']} 个表格）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
