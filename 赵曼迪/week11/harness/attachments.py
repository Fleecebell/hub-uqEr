"""图片附件预处理：本地上传保存 + RapidOCR 中文识别。

图片不是模型工具，也不发外部 API；识别出的文字冻结在当轮 user Turn 尾部。
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

import config
from .documents import extract_document

_ENGINE = None
_ENGINE_LOCK = threading.Lock()
_OCR_LOCK = threading.Lock()
_ID_RE = re.compile(r"^[a-f0-9]{16}$")


class AttachmentError(ValueError):
    pass


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _get_engine():
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR
                _ENGINE = RapidOCR()
    return _ENGINE


def _ocr_image(path: Path) -> tuple[list[dict], str, int]:
    """返回 (带坐标的行, 纯文本, 毫秒)。OCR 失败向上抛。"""
    import numpy as np
    t0 = time.perf_counter()
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    arr = np.array(im)
    with _OCR_LOCK:
        result, _elapse = _get_engine()(arr)
    lines = []
    for item in result or []:
        # RapidOCR: [四角坐标, 文本, 置信度]
        box, text, score = item[0], item[1], item[2]
        try:
            box = [[float(x), float(y)] for x, y in box]
        except Exception:
            box = []
        lines.append({"text": str(text), "score": round(float(score), 3), "box": box})
    text = "\n".join(x["text"] for x in lines)
    return lines, text, int((time.perf_counter() - t0) * 1000)


class AttachmentStore:
    def __init__(self, root: str | Path = config.UPLOAD_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, raw: bytes, original_name: str = "upload.png") -> dict:
        if not raw:
            raise AttachmentError("上传的文件是空文件。")
        safe_name = Path(str(original_name or "upload")).name[:120]
        hint = Path(safe_name).suffix.lower()
        aid = uuid.uuid4().hex[:16]
        if hint in config.ALLOWED_DOC_EXTS:
            if len(raw) > config.MAX_DOC_BYTES:
                raise AttachmentError(f"文档超过 {config.MAX_DOC_BYTES // (1024*1024)}MB 限制。")
            path = self.root / f"{aid}{hint}"
            path.write_bytes(raw)
            try:
                info = extract_document(path, hint)
            except Exception as e:
                try:
                    path.unlink()
                except OSError:
                    pass
                raise AttachmentError(f"文档解析失败：{type(e).__name__}: {e}") from e
            meta = {"id": aid, "kind": "document", "ext": hint, "original_name": safe_name,
                    "bytes": len(raw), "width": None, "height": None, "created_at": _now(),
                    "doc_type": info["doc_type"], "text": info["text"],
                    "full_chars": info.get("full_chars", len(info["text"])),
                    "truncated": info.get("truncated", False), "sheets": info.get("sheets", []),
                    "pages": info.get("pages"), "text_chars": len(info["text"]),
                    "ocr_status": "not_applicable", "ocr_text": "", "ocr_lines": [], "ocr_ms": 0, "error": ""}
            self._write_meta(meta)
            return meta
        if len(raw) > config.MAX_IMAGE_BYTES:
            raise AttachmentError(f"图片超过 {config.MAX_IMAGE_BYTES // (1024*1024)}MB 限制。")
        try:
            probe = Image.open(io.BytesIO(raw))
            fmt = (probe.format or "").upper()
            width, height = probe.size
            probe.verify()
        except Exception as e:
            raise AttachmentError(f"不是合法图片或文件损坏：{type(e).__name__}") from e
        ext = config.ALLOWED_IMAGE_FORMATS.get(fmt)
        if not ext:
            raise AttachmentError(f"不支持的图片格式 {fmt or '未知'}；支持 PNG / JPEG / WEBP / BMP。")
        if width <= 0 or height <= 0 or width * height > 30_000_000:
            raise AttachmentError("图片尺寸异常或超过 3000 万像素。")
        path = self.root / f"{aid}{ext}"
        path.write_bytes(raw)
        meta = {"id": aid, "kind": "image", "ext": ext, "original_name": safe_name,
                "bytes": len(raw), "width": width, "height": height,
                "created_at": _now(), "ocr_status": "pending", "ocr_text": "",
                "ocr_lines": [], "ocr_ms": 0, "error": ""}
        try:
            lines, text, ms = _ocr_image(path)
            meta.update({"ocr_status": "ok", "ocr_lines": lines, "ocr_text": text,
                         "ocr_ms": ms, "text_chars": len(text)})
        except Exception as e:
            meta.update({"ocr_status": "error", "error": f"{type(e).__name__}: {e}"})
        self._write_meta(meta)
        return meta

    def _meta_path(self, aid: str) -> Path:
        return self.root / f"{aid}.json"

    def _write_meta(self, meta: dict) -> None:
        self._meta_path(meta["id"]).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def get(self, aid: str) -> dict | None:
        if not isinstance(aid, str) or not _ID_RE.fullmatch(aid):
            return None
        p = self._meta_path(aid)
        if not p.exists():
            return None
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
            if not (self.root / f"{aid}{meta.get('ext', '')}").exists():
                return None
            return meta
        except Exception:
            return None

    def public(self, meta: dict) -> dict:
        """给前端/接口的元数据（不带服务器绝对路径）。"""
        out = {k: v for k, v in meta.items() if k not in ("ocr_lines", "text")} | {
            "ocr_line_count": len(meta.get("ocr_lines") or []),
            "text_chars": meta.get("text_chars", len(meta.get("ocr_text") or "")),
            "text_preview": (meta.get("ocr_text") if meta.get("kind") == "image"
                             else meta.get("text", ""))[:800],
            "image_url": f"/api/attachments/{meta['id']}/image" if meta.get("kind") == "image" else None}
        return out

    def context_text(self, meta: dict) -> str:
        """进入当轮 user 尾部的文字块。图片是 OCR，文档是本地抽取的全文/模板文本。"""
        if meta.get("kind") == "document":
            name = meta.get("original_name", "document")
            aid = meta.get("id")
            text = (meta.get("text") or "").strip()
            note = "文档由本地解析器提取（docx/pdf/xlsx 的格式可能简化，表格单元格以制表符/竖线分隔）。"
            if meta.get("truncated"):
                note += f" 原文共 {meta.get('full_chars',0)} 字符，此处为截断预览，可用 read_attachment_text 继续读。"
            return (f"【文档附件｜{name}｜id={aid}｜类型={meta.get('doc_type','')}】\n{note}\n"
                    + (text or "（没有提取到文本，可能是扫描件或不支持的内部结构。）"))
        head = (f"【图片附件 OCR｜{meta.get('original_name','image')}｜id={meta.get('id')}】\n"
                "以下为本地 OCR 自动识别文本，可能有错别字、漏字、顺序或表格对齐错误；"
                "涉及专有名词、数字、按钮名和范围时要以原图为准，无法确认时明确说不确定。")
        if meta.get("ocr_status") != "ok":
            return head + "\n（OCR 未能完成：" + str(meta.get("error") or "未知错误") + "）"
        text = (meta.get("ocr_text") or "").strip()
        if not text:
            return head + "\n（未识别到文字；可能是空白图、纯图形或清晰度不足。）"
        return head + "\n" + text
