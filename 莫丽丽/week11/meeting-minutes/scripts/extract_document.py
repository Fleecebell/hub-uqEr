#!/usr/bin/env python3
"""Extract meeting material from DOCX/DOC/Markdown/TXT/SRT/VTT into structured text.

Outputs:
  * clean UTF-8 text (headings, lists, tables and transcript timecodes preserved),
  * a JSON block map with paragraph/table/cue indices and heading paths, so the
    final minutes can cite a document location (for example ``p12 / h2``),
  * warnings for every degraded path (encoding guess, LibreOffice fallback,
    missing tables, images that were not OCR'd, malformed subtitle cues, ...).

Run ``python scripts/extract_document.py --help`` for details.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    DEFAULT_WORK_DIR,
    DependencyError,
    configure_stdio,
    load_config,
    resolve_tool,
    run_command,
    scratch_dir,
    write_json,
)
from transcript_formats import (  # noqa: E402
    format_cue,
    parse_plain_transcript,
    parse_srt,
    parse_vtt,
    summarize,
)

TEXT_EXTS = {".md", ".markdown", ".txt", ".text"}
TRANSCRIPT_EXTS = {".srt", ".vtt"}
DOCX_EXTS = {".docx", ".docm"}
DOC_EXTS = {".doc", ".dot"}
SUPPORTED_EXTS = DOCX_EXTS | DOC_EXTS | TEXT_EXTS | TRANSCRIPT_EXTS
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


@dataclass
class Block:
    index: int
    kind: str  # heading | paragraph | list | quote | code | table
    text: str
    level: int = 0
    heading_path: list[str] = field(default_factory=list)
    table: list[list[str]] | None = None

    def marker(self) -> str:
        if self.kind == "table":
            return f"[#T{self.index}]"
        level = f" h{self.level}" if self.kind == "heading" else ""
        return f"[#p{self.index}{level}]"


@dataclass
class Extraction:
    source: str
    source_type: str
    text: str
    blocks: list[Block]
    metadata: dict[str, Any]
    warnings: list[str]

    def to_dict(self, *, include_blocks: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source": self.source,
            "source_type": self.source_type,
            "char_count": len(self.text),
            "block_count": len(self.blocks),
            "table_count": sum(1 for b in self.blocks if b.kind == "table"),
            "heading_count": sum(1 for b in self.blocks if b.kind == "heading"),
            "metadata": self.metadata,
            "warnings": self.warnings,
        }
        if include_blocks:
            payload["blocks"] = [asdict(b) for b in self.blocks]
        return payload


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text_file(path: Path) -> tuple[str, str, list[str]]:
    """Decode a text file, returning (text, encoding, warnings)."""
    data = path.read_bytes()
    warnings: list[str] = []
    if not data:
        return "", "utf-8", ["文件为空（0 字节）"]
    if b"\x00" in data[:4096] and not (data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff")):
        warnings.append("文件包含 NUL 字节，可能是二进制文件或 UTF-16 文档，已按文本尽力解析")

    if data.startswith(b"\xef\xbb\xbf"):
        text = data.decode("utf-8-sig", errors="replace")
        warnings.append("检测到 UTF-8 BOM，已去除")
        return _normalize_newlines(text).lstrip("\ufeff"), "utf-8-sig", warnings
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        encoding = "utf-16-le" if data.startswith(b"\xff\xfe") else "utf-16-be"
        text = data.decode(encoding, errors="replace").lstrip("\ufeff")
        warnings.append(f"检测到 {encoding.upper()} BOM，已按 UTF-16 解码")
        return _normalize_newlines(text), encoding, warnings

    # UTF-16 without a BOM: many NUL bytes in alternating positions.
    sample = data[:4096]
    if len(sample) >= 16:
        even_nuls = sample[0::2].count(0)
        odd_nuls = sample[1::2].count(0)
        pairs = len(sample) // 2
        if odd_nuls > pairs * 0.3 and even_nuls < pairs * 0.1:
            text = data.decode("utf-16-le", errors="replace")
            warnings.append("文本疑似 UTF-16LE（无 BOM），已按 UTF-16LE 解码")
            return _normalize_newlines(text), "utf-16-le", warnings
        if even_nuls > pairs * 0.3 and odd_nuls < pairs * 0.1:
            text = data.decode("utf-16-be", errors="replace")
            warnings.append("文本疑似 UTF-16BE（无 BOM），已按 UTF-16BE 解码")
            return _normalize_newlines(text), "utf-16-be", warnings

    for encoding in ("utf-8", "gb18030", "big5", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding != "utf-8":
            warnings.append(
                f"文件不是有效 UTF-8，已按 {encoding} 解码；人名/数字如有异常请人工复核"
            )
        return _normalize_newlines(text), encoding, warnings
    text = data.decode("utf-8", errors="replace")
    warnings.append("无法确定文件编码，已用 UTF-8 + 替换字符解码；内容可能有误，请人工复核")
    return _normalize_newlines(text), "utf-8-replace", warnings


def _table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    def esc(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", "<br>").strip()

    lines = ["| " + " | ".join(esc(c) for c in padded[0]) + " |"]
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(esc(c) for c in row) + " |")
    return "\n".join(lines)


def _block_text(block: Block) -> str:
    if block.kind == "heading":
        return f"{'#' * max(1, min(block.level, 6))} {block.text}"
    if block.kind == "list":
        return f"- {block.text}"
    if block.kind == "quote":
        return f"> {block.text}"
    if block.kind == "code":
        return f"```\n{block.text}\n```"
    if block.kind == "table":
        return _table_to_markdown(block.table or [])
    return block.text


def render_text(blocks: list[Block], *, annotated: bool = False) -> str:
    parts: list[str] = []
    for idx, block in enumerate(blocks):
        body = _block_text(block)
        if not body.strip():
            continue
        previous = blocks[idx - 1] if idx else None
        separator = "\n" if previous and previous.kind == "list" and block.kind == "list" else "\n\n"
        prefix = f"{block.marker()} " if annotated else ""
        parts.append((separator if parts else "") + prefix + body)
    return "".join(parts).strip()


def _append_blocks(
    blocks: list[Block],
    kind: str,
    text: str,
    *,
    level: int = 0,
    heading_path: list[str] | None = None,
    table: list[list[str]] | None = None,
) -> None:
    clean = re.sub(r"[ \t]+", " ", text).strip()
    if not clean and kind != "table":
        return
    if kind == "table" and not table:
        return
    blocks.append(
        Block(
            index=len(blocks) + 1,
            kind=kind,
            text=clean,
            level=level,
            heading_path=list(heading_path or []),
            table=table,
        )
    )


def parse_markdown_blocks(text: str) -> list[Block]:
    """Parse Markdown/TXT into blocks while preserving headings and tables."""
    blocks: list[Block] = []
    heading_path: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        fence = re.match(r"^\s*```", line)
        if fence:
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not re.match(r"^\s*```", lines[i]):
                code_lines.append(lines[i])
                i += 1
            i += 1  # closing fence
            _append_blocks(blocks, "code", "\n".join(code_lines), heading_path=heading_path)
            continue

        heading = re.match(r"^(#{1,6})\s+(.*\S)\s*$", stripped)
        if heading:
            level = len(heading.group(1))
            title = re.sub(r"\s+#+\s*$", "", heading.group(2)).strip()
            heading_path = heading_path[: level - 1]
            while len(heading_path) < level - 1:
                heading_path.append("")
            heading_path.append(title)
            _append_blocks(blocks, "heading", title, level=level, heading_path=heading_path)
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2:
            raw_rows: list[list[str]] = []
            while i < len(lines):
                candidate = lines[i].strip()
                if not (candidate.startswith("|") and candidate.endswith("|")):
                    break
                cells = [cell.strip() for cell in candidate.strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in cells if cell):
                    raw_rows.append(cells)
                i += 1
            if raw_rows:
                _append_blocks(blocks, "table", "", heading_path=heading_path, table=raw_rows)
            continue

        list_match = re.match(r"^\s*(?:[-*+]|\d+[.)])\s+(.*\S)\s*$", line)
        if list_match:
            _append_blocks(blocks, "list", list_match.group(1), heading_path=heading_path)
            i += 1
            continue

        if stripped.startswith(">"):
            _append_blocks(blocks, "quote", re.sub(r"^>\s?", "", stripped), heading_path=heading_path)
            i += 1
            continue

        # Regular paragraph: gather until a blank line or a structural marker.
        para: list[str] = [line.strip()]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if not nxt.strip():
                break
            if re.match(r"^\s*(#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\|)", nxt) or re.match(r"^\s*```", nxt):
                break
            para.append(nxt.strip())
            i += 1
        _append_blocks(blocks, "paragraph", " ".join(para), heading_path=heading_path)
    return blocks


def _docx_paragraph_kind(paragraph: Any) -> tuple[str, int]:
    style_name = ""
    try:
        style_name = (paragraph.style.name or "").strip()
    except Exception:
        style_name = ""
    heading = re.match(r"^(?:Heading|标题)\s*(\d)$", style_name, re.I)
    if heading:
        return "heading", max(1, min(int(heading.group(1)), 6))
    if style_name.lower() in {"title", "subtitle"}:
        return "heading", 1 if style_name.lower() == "title" else 2
    ppr = getattr(paragraph._p, "pPr", None)
    if ppr is not None and getattr(ppr, "numPr", None) is not None:
        return "list", 0
    if "list" in style_name.lower() or "列表" in style_name:
        return "list", 0
    if style_name.lower().startswith("quote") or "引用" in style_name:
        return "quote", 0
    return "paragraph", 0


def extract_docx(path: Path) -> Extraction:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover - dependency check
        raise DependencyError(
            "缺少 python-docx，无法解析 DOCX。请运行：python -m pip install python-docx"
        ) from exc
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    warnings: list[str] = []
    try:
        document = Document(str(path))
    except Exception as exc:
        raise RuntimeError(
            f"无法打开 DOCX：{path.name}。文件可能损坏、加密或不是真正的 Word 文档（{exc}）"
        ) from exc

    blocks: list[Block] = []
    heading_path: list[str] = []
    image_count = 0
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            text = paragraph.text
            if not text.strip() and paragraph._p.findall(".//" + qn("w:drawing")):
                image_count += 1
            kind, level = _docx_paragraph_kind(paragraph)
            if kind == "heading":
                heading_path = heading_path[: level - 1]
                while len(heading_path) < level - 1:
                    heading_path.append("")
                heading_path.append(text.strip())
            _append_blocks(blocks, kind, text, level=level, heading_path=heading_path)
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            rows: list[list[str]] = []
            for row in table.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells]
                if any(cells):
                    rows.append(cells)
            if rows:
                _append_blocks(blocks, "table", "", heading_path=heading_path, table=rows)

    metadata: dict[str, Any] = {"format": "docx"}
    props = document.core_properties
    for key in ("title", "subject", "author", "last_modified_by", "created", "modified", "comments"):
        value = getattr(props, key, None)
        if value:
            metadata[key] = value.isoformat() if hasattr(value, "isoformat") else str(value)
    if image_count:
        metadata["image_count"] = image_count
        warnings.append(f"文档含 {image_count} 个图片/图形对象，脚本不做 OCR，图片内信息可能缺失")
    if not blocks:
        warnings.append("DOCX 中未提取到任何正文或表格；请确认文件内容不是扫描图片")

    text = render_text(blocks)
    return Extraction(str(path), "docx", text, blocks, metadata, warnings)


def _convert_legacy_doc(path: Path) -> tuple[Extraction, list[str]]:
    """Convert .doc via LibreOffice (preferred) or antiword, preserving structure."""
    config = load_config()
    warnings: list[str] = []
    attempts: list[str] = []

    soffice = resolve_tool("soffice", config=config)
    if soffice:
        outdir = scratch_dir("doc-convert")
        try:
            proc = run_command(
                [soffice, "--headless", "--norestore", "--convert-to", "docx",
                 "--outdir", str(outdir), str(path)],
                timeout=180,
                check=False,
            )
            converted = outdir / f"{path.stem}.docx"
            if proc.returncode == 0 and converted.exists():
                extraction = extract_docx(converted)
                warnings.append("旧版 .doc 已由 LibreOffice 转换为 DOCX 后解析")
                extraction.warnings = warnings + extraction.warnings
                extraction.source = str(path)
                extraction.metadata["converted_by"] = "libreoffice"
                return extraction, warnings
            detail = (proc.stderr or proc.stdout or "").strip()[-500:]
            attempts.append(f"LibreOffice 转换失败（退出码 {proc.returncode}）：{detail or '无输出'}")
        finally:
            for leftover in outdir.glob("*"):
                try:
                    leftover.unlink()
                except OSError:
                    pass
            try:
                outdir.rmdir()
            except OSError:
                pass
    else:
        attempts.append("未找到 LibreOffice/soffice")

    antiword = resolve_tool("antiword", config=config)
    if antiword:
        proc = run_command([antiword, str(path)], timeout=120, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            text = _normalize_newlines(proc.stdout)
            blocks = parse_markdown_blocks(text)
            warnings.append("旧版 .doc 由 antiword 提取为纯文本，标题层级与表格结构可能丢失")
            return (
                Extraction(str(path), "doc", text, blocks, {"format": "doc", "converted_by": "antiword"}, warnings),
                warnings,
            )
        attempts.append(f"antiword 失败（退出码 {proc.returncode}）")
    else:
        attempts.append("未找到 antiword")

    raise DependencyError(
        f"无法解析旧版 .doc：{path.name}。已尝试：{'；'.join(attempts)}。"
        "请安装 LibreOffice（推荐）或 antiword，或先手动另存为 .docx 后重试。"
    )


def _extract_rtf_text(data: bytes) -> str:
    """Best-effort RTF to text for .doc files that are actually RTF."""
    raw = data.decode("latin-1", errors="replace")
    raw = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), raw)
    raw = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) % 65536), raw)
    raw = re.sub(r"\\par[d]?\b", "\n", raw)
    raw = re.sub(r"\\tab\b", "\t", raw)
    raw = re.sub(r"\{\\\*[^{}]*\}", "", raw)
    raw = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", raw)
    raw = raw.replace("\\{", "{").replace("\\}", "}").replace("\\\\", "\\")
    raw = raw.replace("{", "").replace("}", "")
    return _normalize_newlines(raw).strip()


def _extract_html_text(data: bytes) -> str:
    from html.parser import HTMLParser

    class _Text(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.parts: list[str] = []

        def handle_data(self, data: str) -> None:
            self.parts.append(data)

        def handle_starttag(self, tag: str, attrs: Any) -> None:
            if tag in {"p", "br", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"}:
                self.parts.append("\n")

        def handle_endtag(self, tag: str) -> None:
            if tag in {"p", "div", "tr", "li", "table"}:
                self.parts.append("\n")

    parser = _Text()
    parser.feed(data.decode("utf-8", errors="replace"))
    text = "".join(parser.parts)
    return re.sub(r"\n{3,}", "\n\n", _normalize_newlines(text)).strip()


def _extract_binary_doc_fallback(path: Path, data: bytes) -> Extraction | None:
    """Handle files with a .doc extension that are really RTF/HTML/plain text."""
    head = data[:2048].lstrip()
    if head.startswith(b"{\\rtf"):
        text = _extract_rtf_text(data)
        if text:
            blocks = parse_markdown_blocks(text)
            return Extraction(
                str(path), "doc", text, blocks, {"format": "rtf", "fallback": True},
                ["该 .doc 实际是 RTF 格式，已用内置尽力解析；请人工复核内容完整性"],
            )
    lowered = head.lower()
    if lowered.startswith(b"<!doctype html") or lowered.startswith(b"<html") or b"mime-version" in lowered:
        text = _extract_html_text(data)
        if text:
            blocks = parse_markdown_blocks(text)
            return Extraction(
                str(path), "doc", text, blocks, {"format": "html", "fallback": True},
                ["该 .doc 实际是 HTML 格式，已去除标签提取文本；表格结构可能丢失"],
            )
    if data.startswith(b"PK\x03\x04"):
        # A docx renamed to .doc: parse as OOXML directly.
        extraction = _extract_docx_from_bytes(path, data)
        extraction.warnings.append("文件扩展名为 .doc，但内容实际是 DOCX（ZIP/OOXML），已按 DOCX 解析")
        return extraction
    return None


def _extract_docx_from_bytes(path: Path, data: bytes) -> Extraction:
    directory = scratch_dir("doc-convert")
    temp_path = directory / f"{path.stem}.renamed.docx"
    temp_path.write_bytes(data)
    try:
        extraction = extract_docx(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)
    extraction.source = str(path)
    return extraction


def extract_doc(path: Path) -> Extraction:
    data = path.read_bytes()
    if not data.startswith(OLE_MAGIC):
        fallback = _extract_binary_doc_fallback(path, data)
        if fallback is not None:
            return fallback
        raise RuntimeError(
            f"{path.name} 扩展名为 .doc，但内容既不是 OLE 复合文档，也不是可识别的 RTF/HTML/DOCX；"
            "文件可能损坏或加密。"
        )
    extraction, _ = _convert_legacy_doc(path)
    return extraction


def _extraction_from_parse(path: Path, parsed, encoding: str, warnings: list[str]) -> Extraction:
    """Build the common block/text representation for any transcript parse."""
    blocks: list[Block] = []
    if parsed.cues:
        blocks.append(Block(1, "heading", "转写内容", level=2, heading_path=["转写内容"]))
        for cue in parsed.cues:
            blocks.append(
                Block(
                    index=len(blocks) + 1,
                    kind="list",
                    text=format_cue(cue),
                    heading_path=["转写内容"],
                )
            )
    if not parsed.cues:
        warnings.append("转写稿中没有解析到可用片段；请确认文件不是空文件或损坏的导出。")
    if parsed.cues and parsed.timestamped == 0:
        warnings.append("转写稿没有时间戳，纪要来源只能引用片段序号，无法定位到录音时间。")
    if parsed.cues and parsed.speaker_labeled == 0:
        warnings.append("转写稿没有可识别的说话人标签；不要根据上下文推测真实姓名。")
    metadata = {
        "format": parsed.format,
        "encoding": encoding,
        "transcript": summarize(parsed),
    }
    return Extraction(str(path), parsed.format, render_text(blocks), blocks, metadata, warnings)


def extract_text(path: Path) -> Extraction:
    text, encoding, warnings = read_text_file(path)
    parsed = parse_plain_transcript(text)
    if parsed is not None:
        warnings.extend(parsed.warnings)
        return _extraction_from_parse(path, parsed, encoding, warnings)
    blocks = parse_markdown_blocks(text)
    if path.suffix.lower() in {".txt", ".text"} and not blocks:
        blocks = [Block(1, "paragraph", text.strip())] if text.strip() else []
    if not text.strip():
        warnings.append("文本文件没有任何可读内容")
    metadata = {"format": path.suffix.lower().lstrip("."), "encoding": encoding}
    return Extraction(str(path), path.suffix.lower().lstrip("."), text, blocks, metadata, warnings)


def extract_transcript(path: Path, fmt: str) -> Extraction:
    """Extract an SRT/VTT transcript while preserving cue timestamps."""
    text, encoding, warnings = read_text_file(path)
    parsed = parse_srt(text) if fmt == "srt" else parse_vtt(text)
    warnings.extend(parsed.warnings)
    return _extraction_from_parse(path, parsed, encoding, warnings)


def sniff_type(path: Path) -> tuple[str, list[str]]:
    """Detect the real input type from magic bytes, cross-checking the extension."""
    warnings: list[str] = []
    ext = path.suffix.lower()
    with path.open("rb") as handle:
        head = handle.read(8)
    detected: str | None = None
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
            if "word/document.xml" in names:
                detected = "docx"
            else:
                warnings.append("文件是 ZIP 但不是 Word 文档（缺少 word/document.xml）")
        except zipfile.BadZipFile:
            warnings.append("文件以 ZIP 头开始但无法解压，可能已损坏")
    elif head.startswith(OLE_MAGIC):
        detected = "doc"
    if detected is None:
        if ext in TEXT_EXTS:
            detected = ext.lstrip(".")
        elif ext in TRANSCRIPT_EXTS:
            detected = ext.lstrip(".")
        elif ext in DOCX_EXTS:
            detected = "docx"
        elif ext in DOC_EXTS:
            detected = "doc"
    if detected and ext:
        expected = {".docx": "docx", ".docm": "docx", ".doc": "doc", ".dot": "doc",
                    ".md": "md", ".markdown": "markdown", ".txt": "txt", ".text": "text",
                    ".srt": "srt", ".vtt": "vtt"}.get(ext)
        if expected and detected != expected:
            warnings.append(
                f"扩展名 {ext} 与文件实际类型 {detected.upper()} 不一致，已按实际类型处理"
            )
    return detected or "unknown", warnings


def extract(path: Path) -> Extraction:
    source_type, warnings = sniff_type(path)
    if source_type == "docx":
        extraction = extract_docx(path)
    elif source_type == "doc":
        extraction = extract_doc(path)
    elif source_type in {"md", "markdown", "txt", "text"}:
        extraction = extract_text(path)
    elif source_type in {"srt", "vtt"}:
        extraction = extract_transcript(path, source_type)
    else:
        raise RuntimeError(
            f"不支持的文件类型：{path.name}。支持 .docx/.doc/.md/.txt/.srt/.vtt；"
            "音频请用 scripts/transcribe_audio.py。"
        )
    extraction.warnings = warnings + extraction.warnings
    return extraction


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="DOCX/DOC/MD/TXT/SRT/VTT file")
    parser.add_argument("--output", type=Path, help="Clean text output path (default: .tmp/meeting-minutes/extracted/<stem>.txt)")
    parser.add_argument("--blocks-json", type=Path, help="Block map JSON output path")
    parser.add_argument("--annotate", action="store_true", help="Prefix blocks with [#p12]/[#T1] markers")
    parser.add_argument("--json", action="store_true", help="Print the extraction summary/block map as JSON to stdout")
    args = parser.parse_args(argv)

    source = args.input.expanduser()
    if not source.exists() or not source.is_file():
        print(f"错误：输入文件不存在：{source}", file=sys.stderr)
        return 2
    try:
        extraction = extract(source)
    except DependencyError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    output = args.output or DEFAULT_WORK_DIR / "extracted" / f"{source.stem}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    body = render_text(extraction.blocks, annotated=args.annotate)
    output.write_text(body + ("\n" if body else ""), encoding="utf-8")

    json_path = args.blocks_json or output.with_suffix(".blocks.json")
    payload = extraction.to_dict()
    payload["output_text"] = str(output)
    payload["annotated"] = bool(args.annotate)
    write_json(json_path, payload)

    for warning in extraction.warnings:
        print(f"警告：{warning}", file=sys.stderr)
    print(
        f"已提取 {source.name}（{extraction.source_type}）："
        f"{len(extraction.text)} 字符 / {len(extraction.blocks)} 块 / "
        f"{payload['table_count']} 个表格 / {payload['heading_count']} 个标题"
    )
    print(f"文本：{output}")
    print(f"结构：{json_path}")
    if args.json:
        import json

        print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not extraction.text.strip():
        print("错误：没有提取到任何文本内容。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
