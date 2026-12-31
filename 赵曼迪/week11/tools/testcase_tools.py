"""需求文档→测试用例的专用工具：读模板结构、写按模板格式生成的新 xlsx。"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from openpyxl import load_workbook

import config
from harness.attachments import AttachmentStore

_attachments: AttachmentStore | None = None


def bind_attachment_store(store: AttachmentStore) -> None:
    global _attachments
    _attachments = store


def get_attachment_store() -> AttachmentStore:
    global _attachments
    if _attachments is None:
        _attachments = AttachmentStore(config.UPLOAD_DIR)
    return _attachments


def _fail(content: str, error_type: str = "param", data=None) -> dict:
    return {"ok": False, "content": content, "error_type": error_type, "data": data}


def _ok(content: str, data=None) -> dict:
    return {"ok": True, "content": content, "error_type": None, "data": data}


# English field key -> possible Chinese header aliases (exact match after whitespace strip)
FIELD_ALIASES = {
    "case_id": ["用例编号", "用例ID", "用例ID/编号", "编号"],
    "module": ["所属模块", "模块", "一级模块"],
    "feature": ["功能点", "测试项", "二级模块"],
    "title": ["用例标题", "测试标题", "用例名称", "标题"],
    "test_type": ["测试类型", "用例类型"],
    "priority": ["优先级", "等级", "用例等级"],
    "precondition": ["前置条件", "前提条件"],
    "test_data": ["测试数据", "测试输入"],
    "steps": ["操作步骤", "测试步骤", "步骤"],
    "expected": ["预期结果", "期望结果"],
    "requirement": ["需求来源", "需求追溯", "需求编号", "需求来源/追溯"],
    "note": ["备注", "说明"],
    "actual_result": ["实际结果"],
    "status": ["执行状态", "状态"],
}

COVERAGE_ALIASES = {
    "requirement_id": ["需求编号", "需求ID"],
    "summary": ["需求条款 / 业务规则摘要", "需求摘要", "需求内容", "规则摘要"],
    "case_ids": ["关联用例编号", "关联用例", "用例编号"],
    "status": ["覆盖状态", "状态"],
    "note": ["说明 / 待确认问题", "说明", "备注", "待确认问题"],
}


def _norm(text) -> str:
    return str(text or "").replace(" ", "").replace("\u3000", "").strip()


def _parse_dv_formula(dv) -> list[str]:
    try:
        f = str(dv.formula1 or "").strip().strip('"')
        return [x.strip() for x in f.split(",") if x.strip()]
    except Exception:
        return []


def _find_sheet(wb, preferred: str, header_keywords: list[str]):
    if preferred in wb.sheetnames:
        return wb[preferred]
    for ws in wb.worksheets:
        for row in ws.iter_rows(min_row=1, max_row=min(5, ws.max_row or 1), max_col=50, values_only=True):
            joined = " ".join(str(v) for v in row if v is not None)
            if any(k in joined for k in header_keywords):
                return ws
    return None


def _nonempty_rows(ws, max_col: int) -> int:
    n = 0
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=max_col, values_only=True):
        if any(v is not None and str(v).strip() for v in row):
            n += 1
    return n


def _default_template_path() -> Path:
    return config.ROOT / "templates" / "测试用例模板.xlsx"


def inspect_testcase_template(template_id: str = "") -> dict:
    """读模板结构。template_id 留空/default → 用 harness 自带的 templates\\测试用例模板.xlsx。"""
    tid = (template_id or "").strip()
    if tid.lower() in ("", "default", "默认", "默认模板"):
        path = _default_template_path()
        if not path.exists():
            return _fail(f"harness 默认模板不存在：{path}。请上传一个 .xlsx 模板。", "not_found")
        tid = "default"
        meta = {"id": "default", "ext": ".xlsx", "original_name": path.name}
    else:
        store = get_attachment_store()
        meta = store.get(tid)
        if not meta:
            return _fail("模板附件不存在。请上传 .xlsx 测试用例模板并用返回的 attachment_id；"
                         "或省略 template_id 使用 harness 默认模板。", "not_found")
        if meta.get("ext") != ".xlsx":
            return _fail("这看起来不是 Excel 模板；请上传 .xlsx 测试用例模板。", "param")
        path = store.root / f"{tid}{meta['ext']}"
    try:
        wb = load_workbook(str(path), data_only=False)
    except Exception as e:
        return _fail(f"无法读取 Excel 模板：{type(e).__name__}: {e}", "exec_error")
    ws = _find_sheet(wb, "测试用例", ["用例编号", "用例标题", "操作步骤"])
    if ws is None:
        wb.close()
        return _fail("Excel 中未找到测试用例表（应含'用例编号'、'用例标题'、'操作步骤'等表头）。")
    headers = [str(ws.cell(1, c).value).strip() for c in range(1, ws.max_column + 1)
               if ws.cell(1, c).value is not None]
    ncol = max(1, len(headers))
    dvs = {}
    for dv in ws.data_validations.dataValidation:
        opts = _parse_dv_formula(dv)
        if opts:
            dvs[str(dv.sqref)] = opts
    fields = {}
    for key, aliases in FIELD_ALIASES.items():
        for i, h in enumerate(headers, 1):
            if _norm(h) in {_norm(x) for x in aliases}:
                fields[key] = {"column": i, "header": h}
                break
    instructions = ""
    if "填写说明" in wb.sheetnames:
        ins = wb["填写说明"]
        parts = []
        for row in ins.iter_rows(min_row=1, max_row=min(ins.max_row, 80), max_col=8, values_only=True):
            vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
            if vals:
                parts.append(" | ".join(vals))
        instructions = "\n".join(parts)[:12000]
    coverage_sheet = "需求覆盖" if "需求覆盖" in wb.sheetnames else None
    info = {
        "template_id": tid, "filename": meta.get("original_name"), "sheets": wb.sheetnames,
        "test_sheet": ws.title, "headers": headers, "fields": fields,
        "existing_rows": _nonempty_rows(ws, ncol), "data_start_row": 2,
        "dropdowns": dvs, "coverage_sheet": coverage_sheet, "instructions": instructions,
        "write_tool": "write_testcase_file",
        "field_names": list(FIELD_ALIASES),
    }
    wb.close()
    return _ok("【测试用例模板结构】\n" + json.dumps(info, ensure_ascii=False, indent=2), info)


def _pick(mapping: dict, key: str, obj: dict):
    target = mapping.get(key)
    if not target:
        return None
    for alt in FIELD_ALIASES.get(key, [key]):
        if alt in obj and obj[alt] not in (None, ""):
            return obj[alt]
    return obj.get(key)


def _as_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return "\n".join(f"{i}) {str(x).strip()}" for i, x in enumerate(v, 1))
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v).strip()


def _resolve_output_dir(raw_dir: str) -> Path:
    """用户明确指定的本机目录均可；桌面/默认目录/相对路径给便捷解析。"""
    raw = (raw_dir or "").strip()
    if not raw or raw.lower() in {"default", "默认", "默认目录"}:
        return config.TESTCASE_OUTPUT_ROOT.resolve()
    if raw.lower() in {"桌面", "desktop"}:
        return (Path.home() / "Desktop").resolve()
    p = Path(os.path.expandvars(raw)).expanduser()
    if not p.is_absolute():
        p = config.ROOT / p
    return p.resolve()


def write_testcase_file(template_id: str = "", output_dir: str = "", filename: str = "",
                        cases: list | None = None, coverage: list | None = None) -> dict:
    """把 cases 写入模板副本。template_id 留空/default → harness 自带的 templates\\测试用例模板.xlsx。"""
    if not isinstance(cases, list) or not cases:
        return _fail("cases 必须是非空数组，每条含用例字段。")
    if len(cases) > 250:
        return _fail("一次最多写入 250 条用例；请拆分批次。")
    tid = (template_id or "").strip()
    if tid.lower() in ("", "default", "默认", "默认模板"):
        src = _default_template_path()
        if not src.exists():
            return _fail(f"harness 默认模板不存在：{src}。请上传一个 .xlsx 模板。", "not_found")
        tid = "default"
    else:
        store = get_attachment_store()
        meta = store.get(tid)
        if not meta or meta.get("ext") != ".xlsx":
            return _fail("template_id 不是有效的已上传 .xlsx 模板。请上传模板，或省略 template_id 使用 harness 默认模板。")
        src = store.root / f"{tid}{meta['ext']}"
    raw_dir = (output_dir or "").strip()
    dest_dir = _resolve_output_dir(raw_dir)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(str(filename or f"测试用例_{datetime.now().strftime('%Y%m%d_%H%M%S')}")).name
        stem = re.sub(r'[<>:"/\\|?*]', "_", stem).strip().rstrip(".")
        if not stem:
            stem = f"测试用例_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        if not stem.lower().endswith(".xlsx"):
            stem += ".xlsx"
        if not stem[:-5].strip():
            return _fail("filename 不能为空。")
        target = dest_dir / stem
        n = 1
        while target.exists():
            target = dest_dir / f"{stem[:-5]}_{n}.xlsx"; n += 1
        shutil.copyfile(src, target)
        wb = load_workbook(str(target))
        ws = _find_sheet(wb, "测试用例", ["用例编号", "用例标题", "操作步骤"])
        if ws is None:
            wb.close(); target.unlink(missing_ok=True)
            return _fail("模板中找到不测试用例工作表。")
        headers = [str(ws.cell(1, c).value).strip() if ws.cell(1, c).value is not None else ""
                   for c in range(1, ws.max_column + 1)]
        # locate header column for each generated field
        colmap = {}
        for key, aliases in FIELD_ALIASES.items():
            for i, h in enumerate(headers, 1):
                if _norm(h) in {_norm(x) for x in aliases}:
                    colmap[key] = i; break
        # start row: one after the last existing content row
        last = 1
        for r in range(2, ws.max_row + 1):
            if any(ws.cell(r, c).value not in (None, "") for c in range(1, max(1, ws.max_column) + 1)):
                last = r
        start = last + 1
        if start + len(cases) - 1 > max(300, ws.max_row):
            # still allow up to a reasonable limit; validations may not cover new rows but Excel accepts values
            pass
        written = 0
        errors = []
        for i, case in enumerate(cases, 1):
            if not isinstance(case, dict):
                errors.append(f"第 {i} 条不是对象"); continue
            title = _as_text(_pick(colmap, "title", case))
            steps = _as_text(_pick(colmap, "steps", case))
            expected = _as_text(_pick(colmap, "expected", case))
            if not title or not steps or not expected:
                errors.append(f"第 {i} 条缺 title/steps/expected"); continue
            vals = {
                "case_id": _as_text(_pick(colmap, "case_id", case)) or f"TC-{written+1:03d}",
                "module": _as_text(_pick(colmap, "module", case)),
                "feature": _as_text(_pick(colmap, "feature", case)),
                "title": title, "test_type": _as_text(_pick(colmap, "test_type", case)) or "功能测试",
                "priority": _as_text(_pick(colmap, "priority", case)) or "P2",
                "precondition": _as_text(_pick(colmap, "precondition", case)) or "无",
                "test_data": _as_text(_pick(colmap, "test_data", case)),
                "steps": steps, "expected": expected,
                "requirement": _as_text(_pick(colmap, "requirement", case)),
                "note": _as_text(_pick(colmap, "note", case)),
                "actual_result": _as_text(_pick(colmap, "actual_result", case)),
                "status": _as_text(_pick(colmap, "status", case)) or "待执行",
            }
            r = start + written
            for key, val in vals.items():
                if key in colmap:
                    ws.cell(r, colmap[key]).value = val
            if r > 300:
                # copy basic style from row 2 onto new cells for readability
                for c in range(1, ws.max_column + 1):
                    src_cell = ws.cell(2, c); dst_cell = ws.cell(r, c)
                    if src_cell.has_style:
                        dst_cell._style = src_cell._style
            written += 1
        cov_written = 0
        if coverage:
            cs = _find_sheet(wb, "需求覆盖", ["需求编号", "关联用例编号", "覆盖状态"])
            if cs is not None:
                ch = [str(cs.cell(1, c).value).strip() if cs.cell(1, c).value is not None else ""
                      for c in range(1, cs.max_column + 1)]
                cmap = {}
                for key, aliases in COVERAGE_ALIASES.items():
                    for i, h in enumerate(ch, 1):
                        if _norm(h) in {_norm(x) for x in aliases}:
                            cmap[key] = i; break
                lastc = 1
                for r in range(2, cs.max_row + 1):
                    if any(cs.cell(r, c).value not in (None, "") for c in range(1, max(1, cs.max_column) + 1)):
                        lastc = r
                for i, cov in enumerate(coverage, 1):
                    if not isinstance(cov, dict): continue
                    r = lastc + i
                    for key in COVERAGE_ALIASES:
                        v = cov.get(key)
                        if v is None:
                            for alt in COVERAGE_ALIASES[key]:
                                if alt in cov: v = cov[alt]; break
                        if key in cmap and v not in (None, ""):
                            cs.cell(r, cmap[key]).value = _as_text(v)
                    cov_written += 1
        wb.save(str(target))
        wb.close()
        # verify by reopening
        chk = load_workbook(str(target), read_only=True, data_only=True)
        cws = _find_sheet(chk, "测试用例", ["用例编号", "用例标题"])
        verify_rows = _nonempty_rows(cws, max(1, len(headers))) if cws is not None else -1
        chk.close()
        data = {"path": str(target), "cases_written": written, "coverage_written": cov_written,
                "template_id": tid, "unchanged_template": str(src), "total_nonempty_rows": verify_rows,
                "skipped": errors[:10]}
        if errors:
            return _ok(f"已生成 {target}：写入 {written} 条用例（跳过 {len(errors)} 条），需求覆盖 {cov_written} 行。\n"
                       f"跳过原因：{'; '.join(errors[:5])}", data)
        return _ok(f"已按模板生成测试用例文件：{target}\n写入 {written} 条用例、需求覆盖 {cov_written} 行；"
                   f"原模板未改动。", data)
    except Exception as e:
        return _fail(f"写入测试用例文件失败：{type(e).__name__}: {e}", "exec_error")


def read_attachment_text(attachment_id: str, start: int = 0, max_chars: int = 8000) -> dict:
    """读文档/OCR 文本片段（处理超长需求文档）。"""
    meta = get_attachment_store().get(attachment_id)
    if not meta:
        return _fail("附件不存在。", "not_found")
    text = meta.get("ocr_text") if meta.get("kind") == "image" else meta.get("text", "")
    text = text or ""
    try:
        start = max(0, int(start)); max_chars = max(1, min(int(max_chars), 18000))
    except Exception:
        return _fail("start/max_chars 要是整数。")
    part = text[start:start + max_chars]
    head = f"【附件文本片段｜{meta.get('original_name')}｜{start}:{start+len(part)} / 共 {len(text)} 字符】\n"
    return _ok(head + (part or "（这个位置之后没有文本了）"),
               {"id": attachment_id, "start": start, "end": start + len(part), "total": len(text)})
