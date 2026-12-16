import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HEI = "黑体"
SONG = "宋体"
KAI = "楷体"
LATIN = "Times New Roman"


def set_font(run, cn=SONG, size=12, bold=False, latin=LATIN):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = latin
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.append(rFonts)
    rFonts.set(qn('w:ascii'), latin)
    rFonts.set(qn('w:hAnsi'), latin)
    rFonts.set(qn('w:eastAsia'), cn)


def para(container, text_runs, align="just", indent_chars=2, before=0, after=0,
         line=1.5, keep_next=False, size=12):
    p = container.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if line:
        pf.line_spacing = line
    if align == "center":
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.first_line_indent = Pt(0)
    elif align == "left":
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.first_line_indent = Pt(0)
    else:
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.first_line_indent = Pt(size * indent_chars)
    if keep_next:
        pf.keep_with_next = True
    for t, kw in text_runs:
        r = p.add_run(t)
        set_font(r, **kw)
    return p


def add_page_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement('w:fldSimple')
    fld.set(qn('w:instr'), 'PAGE')
    inner = OxmlElement('w:r')
    t = OxmlElement('w:t')
    t.text = "1"
    inner.append(t)
    fld.append(inner)
    p._p.append(fld)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn('w:tcBorders'))
    if borders is None:
        borders = OxmlElement('w:tcBorders')
        tcPr.append(borders)
    for side, sz in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        if sz is None:
            continue
        el = OxmlElement('w:' + side)
        el.set(qn('w:val'), 'single')
        el.set(qn('w:sz'), str(sz))
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), '000000')
        borders.append(el)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hexcolor)
    tcPr.append(shd)


def cell_margins(table, cm=0.19):
    tblPr = table._tbl.tblPr
    mar = OxmlElement('w:tblCellMar')
    for side in ('top', 'left', 'bottom', 'right'):
        el = OxmlElement('w:' + side)
        el.set(qn('w:w'), str(int(cm * 567)))
        el.set(qn('w:type'), 'dxa')
        mar.append(el)
    tblPr.append(mar)


def add_table(doc, caption, header, rows, txt_size):
    para(doc, [(caption, dict(cn=SONG, size=10.5))],
         align="center", before=6, after=4, line=1.0, size=10.5)
    n_cols = len(header)
    t = doc.add_table(rows=1 + len(rows), cols=n_cols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    t.style = 'Table Grid'
    cell_margins(t)

    def fill(row_idx, vals, is_head):
        for j, v in enumerate(vals):
            c = t.cell(row_idx, j)
            c.paragraphs[0]._element.getparent().remove(c.paragraphs[0]._element)
            p = c.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.0
            pf.first_line_indent = Pt(0)
            numeric = re.fullmatch(r'[0-9.,\-–—%]*', v.strip()) and any(ch.isdigit() for ch in v)
            if is_head or j == 0:
                pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif numeric:
                pf.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(v)
            set_font(r, cn=SONG, size=txt_size, bold=False)
            tcPr = c._tc.get_or_add_tcPr()
            va = OxmlElement('w:vAlign')
            va.set(qn('w:val'), 'center')
            tcPr.append(va)
            trPr = t.rows[row_idx]._tr.get_or_add_trPr()
            trPr.append(OxmlElement('w:cantSplit'))
            if is_head:
                trPr.append(OxmlElement('w:tblHeader'))

    fill(0, header, True)
    for i, row in enumerate(rows, start=1):
        fill(i, row, False)

    n_rows = 1 + len(rows)
    for i in range(n_rows):
        for j in range(n_cols):
            set_cell_borders(t.cell(i, j), top=4 if i == 0 else 2, bottom=4, left=4, right=4)
    for j in range(n_cols):
        shade(t.cell(0, j), "F2F2F2")
    para(doc, [("", dict(cn=SONG, size=6))], align="left", before=0, after=0, line=1.0, size=6)


INLINE = re.compile(r'\*\*(.+?)\*\*')


def rich(text):
    parts, pos = [], 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            parts.append((text[pos:m.start()], False))
        parts.append((m.group(1), True))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], False))
    return parts


def build(md_path, out_path, profile):
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_height = Cm(29.7)
    sec.page_width = Cm(21.0)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, attr, Cm(2.5))
    add_page_footer(sec)

    biz = profile == "business"
    lec = profile == "lecture"
    body_size = 12 if (biz or lec) else 10.5
    h1_size = 16 if biz else 14
    h2_size = 14 if biz else 12
    h3_size = 12
    tbl_size = 10.5

    base = doc.styles['Normal']
    base.font.name = LATIN
    base.font.size = Pt(body_size)
    base.element.rPr.rFonts.set(qn('w:eastAsia'), SONG)

    i = 0
    in_abs = False
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue

        if s.startswith("!ABS_LABEL:"):
            para(doc, [(s.split(":", 1)[1].strip(), dict(cn=HEI, size=10.5, bold=True))],
                 align="left", after=4, line=1.0, size=10.5, keep_next=True)
            in_abs = True
            i += 1
            continue

        if s.startswith("!KW_LABEL:"):
            in_abs = False
            kw = s.split(":", 1)[1].strip()
            j = i + 1
            content = lines[j].strip() if j < len(lines) else ""
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(8)
            pf.space_after = Pt(14)
            pf.line_spacing = 1.5
            pf.first_line_indent = Pt(0)
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            set_font(p.add_run(kw + "："), cn=HEI, size=10.5, bold=True)
            set_font(p.add_run(content), cn=SONG, size=10.5)
            i = j + 1
            continue

        if s.startswith("!NOTE:"):
            note = s.split(":", 1)[1].strip()
            para(doc, [(note, dict(cn=SONG, size=10.5))],
                 align="left", before=2, after=10, line=1.0, size=10.5)
            i += 1
            continue

        if s.startswith("!TABLE"):
            j = i + 1
            caption = lines[j].strip()
            j += 1
            header = [c.strip() for c in lines[j].strip().strip('|').split('|')]
            j += 1
            rows = []
            while j < len(lines) and lines[j].strip() and lines[j].strip() != "!END":
                row = [c.strip() for c in lines[j].strip().strip('|').split('|')]
                if row and set(row[0]) <= set('-:'):
                    j += 1
                    continue
                rows.append(row)
                j += 1
            add_table(doc, caption, header, rows, tbl_size)
            i = j + 1
            continue

        if s.startswith("# "):
            para(doc, [(s[2:].strip(), dict(cn=HEI, size=18, bold=True))],
                 align="center", before=0, after=18, line=1.0, size=18)
            i += 1
            continue

        if s.startswith("## "):
            text = s[3:].strip()
            if text.startswith("副题"):
                para(doc, [(text, dict(cn=KAI if biz else SONG, size=12))],
                     align="center", after=12, line=1.0, size=12)
            else:
                para(doc, [(text, dict(cn=HEI, size=h1_size, bold=True))],
                     align="left", before=14, after=6, line=1.5, size=h1_size, keep_next=True)
            i += 1
            continue

        if s.startswith("### "):
            text = s[4:].strip()
            para(doc, [(text, dict(cn=HEI, size=h2_size, bold=True))],
                 align="left", before=11, after=5, line=1.5, size=h2_size, keep_next=True)
            i += 1
            continue

        text = s.replace("`", "")
        align, indent = "just", 2
        if re.match(r'^(\d+\.|\[|表\d)', text):
            align, indent = "left", 0
        runs = []
        for t, bold in rich(text):
            runs.append((t, dict(cn=SONG, size=10.5 if in_abs else body_size, bold=bold)))
        if not runs:
            runs = [(" ", dict(cn=SONG, size=body_size))]
        para(doc, runs, align=align, indent_chars=indent, after=4 if lec else 0,
             line=1.5, size=10.5 if in_abs else body_size)
        i += 1

    doc.save(out_path)
    print("OK", out_path)


if __name__ == "__main__":
    build(r"D:\NLPEIGHT\homework\week8\实验报告.md",
          r"D:\NLPEIGHT\homework\week8\week8_文本匹配_实验报告.docx", "business")
