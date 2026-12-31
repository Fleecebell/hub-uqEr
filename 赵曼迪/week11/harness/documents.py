"""需求文档 / Excel 模板的本地文本抽取。只用本地库，不上传文件。"""
from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


class DocumentError(ValueError):
    pass


def _decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode("utf-8", errors="replace")


def _docx_text(path: Path) -> str:
    """不依赖 python-docx：读 word/document.xml，段落换行、表格用 | 分列。"""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    body = root.find(".//w:body", ns)
    if body is None:
        return ""
    lines: list[str] = []
    for child in list(body):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = "".join(t.text or "" for t in child.findall(".//w:t", ns)).strip()
            if text:
                lines.append(text)
        elif tag == "tbl":
            for tr in child.findall("./w:tr", ns):
                cells = []
                for tc in tr.findall("./w:tc", ns):
                    cells.append(" ".join("".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                                          for p in tc.findall("./w:p", ns)).strip())
                if any(cells):
                    lines.append(" | ".join(cells))
            lines.append("")
    return "\n".join(lines).strip()


def _pdf_text(path: Path) -> tuple[str, int]:
    import fitz  # PyMuPDF
    doc = fitz.open(str(path))
    parts = []
    for i, page in enumerate(doc, 1):
        t = page.get_text("text").strip()
        if t:
            parts.append(f"\n--- 第 {i} 页 ---\n{t}")
    n = doc.page_count
    doc.close()
    return "".join(parts).strip(), n


def _xlsx_text(path: Path) -> tuple[str, list[str]]:
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True, data_only=True)
    parts = []
    names = []
    for ws in wb.worksheets:
        names.append(ws.title)
        parts.append(f"\n## 工作表：{ws.title}")
        for row in ws.iter_rows(min_row=1, max_row=300, max_col=40, values_only=True):
            vals = ["" if v is None else str(v).replace("\n", " / ").strip() for v in row]
            while vals and not vals[-1]:
                vals.pop()
            if any(vals):
                parts.append("\t".join(vals))
    wb.close()
    return "\n".join(parts).strip(), names


def extract_document(path: str | Path, ext: str | None = None,
                     max_chars: int = 30000) -> dict:
    path = Path(path)
    ext = (ext or path.suffix).lower()
    if not path.exists():
        raise DocumentError("文件不存在")
    meta: dict = {"doc_type": ext.lstrip("."), "text": "", "sheets": [], "pages": None, "truncated": False}
    if ext in (".txt", ".md", ".csv", ".json"):
        text = _decode_text(path.read_bytes())
    elif ext == ".docx":
        text = _docx_text(path)
    elif ext == ".pdf":
        text, pages = _pdf_text(path); meta["pages"] = pages
    elif ext == ".xlsx":
        text, names = _xlsx_text(path); meta["sheets"] = names
    else:
        raise DocumentError(f"不支持的文档类型 {ext}")
    meta["full_chars"] = len(text)
    if len(text) > max_chars:
        meta["text"] = text[:max_chars] + f"\n\n……（已截断，原文共 {len(text)} 字符，可用 read_attachment_text 分段读取）"
        meta["truncated"] = True
    else:
        meta["text"] = text
    return meta
