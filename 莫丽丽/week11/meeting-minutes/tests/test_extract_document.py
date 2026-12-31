"""Document extraction tests: DOCX, MD, TXT encoding/BOM, DOC failure paths."""
from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

from helpers import SkillTestCase, make_docx, run_script

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from extract_document import extract, extract_text, parse_markdown_blocks, read_text_file, render_text  # noqa: E402
from _common import DEFAULT_WORK_DIR, DependencyError, resolve_tool  # noqa: E402


class TextExtractionTests(SkillTestCase):
    def test_utf8_bom_and_crlf(self) -> None:
        path = self.tmp / "议程.txt"
        path.write_bytes("\ufeff会议主题：预算评审\r\n主持人：李雷\r\n".encode("utf-8"))
        extraction = extract_text(path)
        self.assertEqual(extraction.text.rstrip("\n"), "会议主题：预算评审\n主持人：李雷")
        self.assertIn("BOM", " ".join(extraction.warnings))
        self.assertEqual(extraction.metadata["encoding"], "utf-8-sig")

    def test_gb18030_fallback_is_reported(self) -> None:
        path = self.tmp / "名单.txt"
        path.write_bytes("参会人：王强、赵敏\n".encode("gb18030"))
        extraction = extract_text(path)
        self.assertIn("王强", extraction.text)
        self.assertIn("gb18030", " ".join(extraction.warnings))

    def test_utf16_bom(self) -> None:
        path = self.tmp / "utf16.txt"
        path.write_bytes("会议目标：确认排期\n".encode("utf-16"))
        extraction = extract_text(path)
        self.assertIn("确认排期", extraction.text)
        self.assertIn("UTF-16", " ".join(extraction.warnings))

    def test_empty_text_file_warns(self) -> None:
        path = self.tmp / "empty.txt"
        path.write_bytes(b"")
        text, encoding, warnings = read_text_file(path)
        self.assertEqual(text, "")
        self.assertTrue(any("0 字节" in warning for warning in warnings))


class MarkdownStructureTests(SkillTestCase):
    def test_headings_lists_and_tables_preserved(self) -> None:
        markdown = (
            "# 会议材料\n\n"
            "## 3. 议程\n\n"
            "### 3.1 预算\n\n"
            "- 扩容预算 120 万\n"
            "- 测试资源 2 人月\n\n"
            "| 项目 | 金额 |\n|---|---|\n| 存储扩容 | 120 万 |\n| 测试 | 2 人月 |\n\n"
            "结论：下周确认。\n"
        )
        path = self.tmp / "材料.md"
        path.write_text(markdown, encoding="utf-8")
        extraction = extract(path)
        kinds = [block.kind for block in extraction.blocks]
        self.assertEqual(kinds.count("heading"), 3)
        self.assertEqual(kinds.count("list"), 2)
        self.assertEqual(kinds.count("table"), 1)
        table = next(block for block in extraction.blocks if block.kind == "table")
        self.assertEqual(table.table[1], ["存储扩容", "120 万"])
        rendered = render_text(extraction.blocks)
        self.assertIn("| 项目 | 金额 |", rendered)
        self.assertIn("### 3.1 预算", rendered)
        # The paragraph after the table must remain, and blank lines separate blocks.
        self.assertIn("\n\n结论：下周确认。", rendered)

    def test_annotated_markers(self) -> None:
        blocks = parse_markdown_blocks("# 标题\n\n正文\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
        rendered = render_text(blocks, annotated=True)
        self.assertIn("[#p1 h1] # 标题", rendered)
        self.assertIn("[#p2]", rendered)
        self.assertIn("[#T3]", rendered)


class DocxExtractionTests(SkillTestCase):
    def test_docx_headings_lists_tables_and_metadata(self) -> None:
        path = make_docx(self.tmp / "会议材料.docx")
        extraction = extract(path)
        self.assertEqual(extraction.source_type, "docx")
        kinds = [block.kind for block in extraction.blocks]
        self.assertIn("heading", kinds)
        self.assertIn("list", kinds)
        self.assertIn("table", kinds)
        table = next(block for block in extraction.blocks if block.kind == "table")
        self.assertEqual(table.table[0], ["项目", "金额"])
        self.assertIn("存储扩容", extraction.text)
        self.assertEqual(extraction.metadata.get("title"), "项目周会材料")
        self.assertFalse(any("图片" in warning for warning in extraction.warnings))

    def test_docx_mislabeled_as_doc_is_sniffed(self) -> None:
        source = make_docx(self.tmp / "真实.docx")
        mislabeled = self.tmp / "假旧版.doc"
        shutil.copyfile(source, mislabeled)
        extraction = extract(mislabeled)
        self.assertIn("DOCX", " ".join(extraction.warnings))
        self.assertIn("存储扩容", extraction.text)

    def test_corrupt_docx_reports_clear_error(self) -> None:
        path = self.tmp / "坏文件.docx"
        path.write_bytes(b"PK\x03\x04not really a zip")
        with self.assertRaises(RuntimeError) as ctx:
            extract(path)
        self.assertIn("无法", str(ctx.exception))


class FailurePathTests(SkillTestCase):
    def test_unsupported_extension(self) -> None:
        path = self.tmp / "notes.xyz"
        path.write_text("hello", encoding="utf-8")
        with self.assertRaises(RuntimeError) as ctx:
            extract(path)
        self.assertIn("不支持", str(ctx.exception))

    def test_missing_file_cli_returns_2(self) -> None:
        result = run_script("extract_document.py", str(self.tmp / "missing.docx"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("不存在", result.stderr)

    def test_legacy_doc_without_converter(self) -> None:
        if resolve_tool("soffice") or resolve_tool("antiword"):
            self.skipTest("LibreOffice/antiword is installed; the missing-converter path cannot be tested here.")
        path = self.tmp / "旧版.doc"
        path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 512)
        with self.assertRaises(DependencyError) as ctx:
            extract(path)
        message = str(ctx.exception)
        self.assertIn("LibreOffice", message)
        self.assertIn("antiword", message)

    def test_rtf_with_doc_extension_falls_back(self) -> None:
        path = self.tmp / "其实是RTF.doc"
        path.write_bytes(
            rb"{\rtf1\ansi\ansicpg936 {\fonttbl {\f0 SimSun;}}"
            rb"\f0 \u20250?\u35758?\u30446?\u26631?\par Second line\par}"
        )
        extraction = extract(path)
        self.assertIn("会议目标", extraction.text)
        self.assertIn("Second line", extraction.text)
        self.assertIn("RTF", " ".join(extraction.warnings))

    def test_html_with_doc_extension_falls_back(self) -> None:
        path = self.tmp / "其实是HTML.doc"
        path.write_bytes(
            "<!doctype html><html><body><h1>会议目标</h1><p>确认预算。</p></body></html>".encode("utf-8")
        )
        extraction = extract(path)
        self.assertIn("确认预算", extraction.text)
        self.assertIn("HTML", " ".join(extraction.warnings))

    def test_cli_extracts_and_writes_block_map(self) -> None:
        source = self.tmp / "议程.md"
        source.write_text("# 议程\n\n## 议题\n\n- 预算\n", encoding="utf-8")
        output = self.tmp / "out" / "agenda.txt"
        blocks = self.tmp / "out" / "agenda.blocks.json"
        result = run_script("extract_document.py", str(source), "--output", str(output), "--blocks-json", str(blocks))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(output.exists())
        payload = json.loads(blocks.read_text(encoding="utf-8"))
        self.assertEqual(payload["heading_count"], 2)
        self.assertEqual(payload["blocks"][0]["kind"], "heading")


if __name__ == "__main__":
    unittest.main(verbosity=2)
