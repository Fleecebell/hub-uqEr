#!/usr/bin/env python3
"""Render a meeting-minutes Markdown file to a clean, formatted DOCX.

Supports the subset of Markdown the skill emits: ATX headings, paragraphs,
bullet/numbered lists, block quotes, fenced code, horizontal rules, inline
bold/italic/code, links, and pipe tables (with a bold, shaded, repeating header
row). Chinese fonts are set explicitly so the document looks right on Windows
and still renders elsewhere.

Missing python-docx is reported as a dependency error (exit 2); a partial or
failed render never overwrites an existing file.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import configure_stdio  # noqa: E402

CJK_FONT = "Microsoft YaHei"
LATIN_FONT = "Calibri"
CODE_FONT = "Consolas"

INLINE_RE = re.compile(
    r"(?P<bold>\*\*(?P<bold_text>.+?)\*\*)"
    r"|(?P<italic>(?<!\*)\*(?P<italic_text>[^*\n]+?)\*(?!\*))"
    r"|(?P<code>`(?P<code_text>[^`\n]+?)`)"
    r"|(?P<link>\[(?P<link_text>[^\]\n]+)\]\((?P<link_url>[^)\s]+)\))",
)


def is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2


def split_cells(line: str) -> list[str]:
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
            cells.append(current.strip())
            current = ""
        else:
            current += char
    cells.append(current.strip())
    return cells


def is_separator_row(row: list[str]) -> bool:
    non_empty = [cell for cell in row if cell]
    return bool(non_empty) and all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in non_empty)


def _set_run_font(run, *, name: str = LATIN_FONT, size=None, bold=None) -> None:
    from docx.oxml.ns import qn

    run.font.name = name
    if size is not None:
        run.font.size = size
    if bold is not None:
        run.bold = bold
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()
    fonts.set(qn("w:eastAsia"), CJK_FONT)
    fonts.set(qn("w:ascii"), name)
    fonts.set(qn("w:hAnsi"), name)


def add_inline(paragraph, text: str, *, bold: bool = False, size=None) -> None:
    """Render **bold**, *italic*, `code` and [text](url) inline."""
    position = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > position:
            run = paragraph.add_run(text[position:match.start()])
            _set_run_font(run, size=size, bold=bold or None)
        if match.group("bold"):
            run = paragraph.add_run(match.group("bold_text"))
            _set_run_font(run, size=size, bold=True)
        elif match.group("italic"):
            run = paragraph.add_run(match.group("italic_text"))
            _set_run_font(run, size=size, bold=bold or None)
            run.italic = True
        elif match.group("code"):
            run = paragraph.add_run(match.group("code_text"))
            _set_run_font(run, name=CODE_FONT, size=size, bold=bold or None)
        elif match.group("link"):
            label = match.group("link_text")
            url = match.group("link_url")
            run = paragraph.add_run(label if label == url else f"{label}（{url}）")
            _set_run_font(run, size=size, bold=bold or None)
            run.italic = True
        position = match.end()
    if position < len(text):
        run = paragraph.add_run(text[position:])
        _set_run_font(run, size=size, bold=bold or None)


def _style_fonts(document) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    normal = document.styles["Normal"]
    normal.font.name = LATIN_FONT
    normal.font.size = Pt(10.5)
    rpr = normal.element.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()
    fonts.set(qn("w:eastAsia"), CJK_FONT)
    fonts.set(qn("w:ascii"), LATIN_FONT)
    fonts.set(qn("w:hAnsi"), LATIN_FONT)
    for level in range(1, 5):
        try:
            style = document.styles[f"Heading {level}"]
        except KeyError:
            continue
        style.font.name = LATIN_FONT
        style.font.color.rgb = RGBColor(0x1F, 0x2A, 0x37)
        style_rpr = style.element.get_or_add_rPr()
        style_fonts = style_rpr.get_or_add_rFonts()
        style_fonts.set(qn("w:eastAsia"), CJK_FONT)
        style_fonts.set(qn("w:ascii"), LATIN_FONT)
        style_fonts.set(qn("w:hAnsi"), LATIN_FONT)


def _shade_cell(cell, hex_color: str = "E8EDF3") -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), hex_color)
    tc_pr.append(shading)


def _repeat_header(row) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def _add_page_number(document) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    footer = document.sections[0].footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    _set_run_font(run, size=None)


def _add_table(document, rows: list[list[str]]) -> None:
    from docx.shared import Pt

    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    table = document.add_table(rows=len(padded), cols=width)
    table.style = "Table Grid"
    table.autofit = True
    for row_index, row in enumerate(padded):
        if row_index == 0:
            _repeat_header(table.rows[0])
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(1)
            paragraph.paragraph_format.space_after = Pt(1)
            chunks = re.split(r"<br\s*/?>", value, flags=re.I)
            for chunk_index, chunk in enumerate(chunks):
                if chunk_index:
                    paragraph = cell.add_paragraph()
                    paragraph.paragraph_format.space_before = Pt(0)
                    paragraph.paragraph_format.space_after = Pt(0)
                add_inline(paragraph, chunk.replace("**", "").replace("`", ""), bold=row_index == 0, size=Pt(9))
            if row_index == 0:
                _shade_cell(cell)


def convert(markdown_text: str, output: Path, *, title: str | None = None) -> dict:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Inches, Pt
    except ImportError as exc:
        raise RuntimeError(
            "缺少 python-docx，无法生成 DOCX。请运行：python -m pip install python-docx"
        ) from exc

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    _style_fonts(document)

    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first_heading = next((re.match(r"^#\s+(.*\S)\s*$", line) for line in lines if re.match(r"^#\s+", line)), None)
    if title is None:
        title = first_heading.group(1) if first_heading else None
    if title:
        document.core_properties.title = title
        document.core_properties.author = "meeting-minutes skill"

    i = 0
    in_fence = False
    code_buffer: list[str] = []
    table_count = 0
    heading_count = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()

        if re.match(r"^\s*```", line):
            if in_fence:
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.space_after = Pt(2)
                for code_line in code_buffer:
                    run = paragraph.add_run(code_line)
                    _set_run_font(run, name=CODE_FONT, size=Pt(9))
                    run.add_break()
                code_buffer = []
                in_fence = False
            else:
                in_fence = True
            i += 1
            continue
        if in_fence:
            code_buffer.append(line)
            i += 1
            continue

        stripped = line.strip()
        if not stripped or re.fullmatch(r"[-*_]{3,}", stripped):
            i += 1
            continue

        if is_table_line(line):
            raw_rows: list[list[str]] = []
            while i < len(lines) and is_table_line(lines[i]):
                row = split_cells(lines[i])
                if not is_separator_row(row):
                    raw_rows.append(row)
                i += 1
            if raw_rows:
                _add_table(document, raw_rows)
                table_count += 1
                document.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

        heading = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if heading:
            level = min(len(heading.group(1)), 4)
            text = re.sub(r"\s+#+\s*$", "", heading.group(2))
            paragraph = document.add_heading(level=level)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_inline(paragraph, text)
            heading_count += 1
            i += 1
            continue

        bullet = re.match(r"^(\s*)[-*+]\s+(.*\S)\s*$", raw)
        if bullet:
            depth = len(bullet.group(1).expandtabs(2)) // 2
            paragraph = document.add_paragraph(style="List Bullet")
            if depth:
                paragraph.paragraph_format.left_indent = Inches(0.25 + 0.25 * depth)
            add_inline(paragraph, bullet.group(2))
            i += 1
            continue

        ordered = re.match(r"^(\s*)\d+[.)]\s+(.*\S)\s*$", raw)
        if ordered:
            depth = len(ordered.group(1).expandtabs(2)) // 2
            paragraph = document.add_paragraph(style="List Number")
            if depth:
                paragraph.paragraph_format.left_indent = Inches(0.25 + 0.25 * depth)
            add_inline(paragraph, ordered.group(2))
            i += 1
            continue

        if stripped.startswith(">"):
            paragraph = document.add_paragraph(style="Quote")
            add_inline(paragraph, re.sub(r"^>\s?", "", stripped))
            i += 1
            continue

        paragraph = document.add_paragraph()
        add_inline(paragraph, stripped)
        i += 1

    _add_page_number(document)
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output))
    return {
        "output": str(output),
        "headings": heading_count,
        "tables": table_count,
    }


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="会议纪要 Markdown 文件")
    parser.add_argument("--output", type=Path, help="输出 DOCX 路径（默认同名 .docx）")
    parser.add_argument("--title", default=None, help="覆盖文档标题（默认取第一个一级标题）")
    args = parser.parse_args(argv)
    if not args.input.is_file():
        print(f"错误：输入文件不存在：{args.input}", file=sys.stderr)
        return 2
    output = args.output or args.input.with_suffix(".docx")
    try:
        text = args.input.read_text(encoding="utf-8-sig")
    except OSError as exc:
        print(f"错误：无法读取 Markdown：{exc}", file=sys.stderr)
        return 2
    try:
        info = convert(text, output, title=args.title)
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"错误：生成 DOCX 失败：{exc}", file=sys.stderr)
        return 1
    print(
        f"已生成 DOCX：{info['output']}（{info['headings']} 个标题 / {info['tables']} 个表格）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
