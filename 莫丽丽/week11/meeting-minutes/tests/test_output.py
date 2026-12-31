"""DOCX rendering, validation-gated finalize, and output naming tests."""
from __future__ import annotations

import json
import sys
import unittest
import zipfile
from pathlib import Path

from helpers import SkillTestCase, read_json, run_script, valid_minutes_text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def _docx_available() -> bool:
    try:
        import docx  # noqa: F401
    except ImportError:
        return False
    return True


class DocxOutputTests(SkillTestCase):
    def setUp(self) -> None:
        super().setUp()
        if not _docx_available():
            self.skipTest("python-docx is not installed.")

    def test_markdown_to_docx_preserves_headings_and_tables(self) -> None:
        from extract_document import extract

        markdown = self.tmp / "minutes.md"
        markdown.write_text(valid_minutes_text(), encoding="utf-8")
        output = self.tmp / "minutes.docx"
        result = run_script("markdown_to_docx.py", str(markdown), "--output", str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(output.exists())
        extraction = extract(output)
        self.assertGreaterEqual(extraction.to_dict()["table_count"], 5)
        self.assertIn("会议基本信息", extraction.text)
        self.assertIn("王强", extraction.text)
        with zipfile.ZipFile(output) as archive:
            xml = archive.read("word/document.xml").decode("utf-8")
            styles = archive.read("word/styles.xml").decode("utf-8")
        self.assertIn("Table Grid", xml.replace("TableGrid", "Table Grid"))
        self.assertIn("tblHeader", xml)
        self.assertIn("Microsoft YaHei", styles + xml)

    def test_finalize_writes_named_files_and_validation(self) -> None:
        draft = self.tmp / "draft.md"
        draft.write_text(valid_minutes_text(), encoding="utf-8")
        output_dir = self.tmp / "output"
        result = run_script(
            "finalize_minutes.py", str(draft),
            "--title", "移动端 2.0 版本评审",
            "--date", "2026-10-14",
            "--output-dir", str(output_dir),
            "--docx",
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        markdown = output_dir / "会议纪要_移动端_2.0_版本评审_2026-10-14.md"
        docx = output_dir / "会议纪要_移动端_2.0_版本评审_2026-10-14.docx"
        validation = output_dir / "会议纪要_移动端_2.0_版本评审_2026-10-14.validation.json"
        self.assertTrue(markdown.exists())
        self.assertTrue(docx.exists())
        self.assertTrue(validation.exists())
        report = read_json(validation)
        self.assertTrue(report["ok"])
        self.assertEqual(report["date"], "2026-10-14")

    def test_finalize_without_date_does_not_invent_one(self) -> None:
        draft = self.tmp / "draft.md"
        draft.write_text(valid_minutes_text(), encoding="utf-8")
        output_dir = self.tmp / "output"
        result = run_script(
            "finalize_minutes.py", str(draft),
            "--title", "预算评审", "--output-dir", str(output_dir),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        files = list(output_dir.glob("*.md"))
        self.assertEqual(len(files), 1)
        self.assertRegex(files[0].name, r"^会议纪要_预算评审\.md$")
        self.assertNotRegex(files[0].name, r"\d{4}-\d{2}-\d{2}")
        self.assertIn("未提供会议日期", result.stdout)

    def test_finalize_rejects_invalid_draft_and_bad_date(self) -> None:
        broken = self.tmp / "broken.md"
        broken.write_text("# 会议纪要\n\n没有正文。\n", encoding="utf-8")
        output_dir = self.tmp / "output"
        result = run_script(
            "finalize_minutes.py", str(broken), "--date", "2026-10-14",
            "--output-dir", str(output_dir),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("未保存", result.stderr)
        self.assertFalse(list(output_dir.glob("*.md")) if output_dir.exists() else [])

        draft = self.tmp / "draft.md"
        draft.write_text(valid_minutes_text(), encoding="utf-8")
        result = run_script(
            "finalize_minutes.py", str(draft), "--date", "2026-13-40",
            "--output-dir", str(output_dir),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("日期", result.stderr)

    def test_finalize_refuses_to_overwrite_by_default(self) -> None:
        draft = self.tmp / "draft.md"
        draft.write_text(valid_minutes_text(), encoding="utf-8")
        output_dir = self.tmp / "output"
        args = [
            "finalize_minutes.py", str(draft),
            "--title", "重复会议", "--date", "2026-10-14",
            "--output-dir", str(output_dir),
        ]
        first = run_script(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        second = run_script(*args)
        self.assertEqual(second.returncode, 2)
        self.assertIn("已存在", second.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
