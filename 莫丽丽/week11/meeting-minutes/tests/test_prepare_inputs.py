"""Unified input inventory tests (documents + audio metadata)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from helpers import (
    SkillTestCase,
    ffmpeg_available,
    make_docx,
    read_json,
    run_script,
    write_wav,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


class PrepareInputsTests(SkillTestCase):
    def test_documents_and_audio_are_inventoried(self) -> None:
        docx = make_docx(self.tmp / "议程.docx")
        markdown = self.tmp / "会前材料.md"
        markdown.write_text("# 会前材料\n\n## 目标\n\n确认预算。\n", encoding="utf-8")
        inputs = [docx, markdown]
        if ffmpeg_available():
            inputs.append(write_wav(self.tmp / "录音.wav", seconds=70))

        work = self.tmp / "work"
        output_dir = self.tmp / "output"
        result = run_script(
            "prepare_inputs.py", *inputs,
            "--work-dir", str(work), "--output-dir", str(output_dir),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = read_json(work / "manifest.json")
        by_name = {source["name"]: source for source in manifest["sources"]}
        self.assertEqual(by_name["议程.docx"]["status"], "ok")
        self.assertGreaterEqual(by_name["议程.docx"]["table_count"], 1)
        self.assertEqual(by_name["会前材料.md"]["status"], "ok")
        if ffmpeg_available():
            audio = by_name["录音.wav"]
            self.assertEqual(audio["status"], "needs_transcription")
            self.assertIn("duration_seconds", audio)
            self.assertGreater(audio["duration_seconds"], 60)
            self.assertIn("transcribe_audio.py", audio["suggested_command"])

        sources = (work / "sources.md").read_text(encoding="utf-8")
        self.assertIn("存储扩容", sources)  # table content from DOCX is inlined
        self.assertIn("确认预算", sources)
        self.assertIn("识别后端状态", sources)

    def test_failed_document_is_recorded_but_other_inputs_continue(self) -> None:
        good = self.tmp / "议程.md"
        good.write_text("# 议程\n\n- 预算\n", encoding="utf-8")
        bad = self.tmp / "旧版.doc"
        bad.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 256)
        work = self.tmp / "work"
        result = run_script(
            "prepare_inputs.py", str(bad), str(good),
            "--work-dir", str(work), "--output-dir", str(self.tmp / "output"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)  # partial success is OK
        manifest = read_json(work / "manifest.json")
        by_name = {source["name"]: source for source in manifest["sources"]}
        self.assertEqual(by_name["旧版.doc"]["status"], "failed")
        self.assertIn("LibreOffice", by_name["旧版.doc"]["error"])
        self.assertEqual(by_name["议程.md"]["status"], "ok")
        self.assertEqual(manifest["stats"]["failed"], 1)
        sources = (work / "sources.md").read_text(encoding="utf-8")
        self.assertIn("读取失败", sources)

    def test_duplicate_content_is_warned(self) -> None:
        first = self.tmp / "材料A.txt"
        second = self.tmp / "材料B.txt"
        content = "会议目的：确认预算。\n"
        first.write_text(content, encoding="utf-8")
        second.write_text(content, encoding="utf-8")
        work = self.tmp / "work"
        result = run_script(
            "prepare_inputs.py", str(first), str(second),
            "--work-dir", str(work), "--output-dir", str(self.tmp / "output"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = read_json(work / "manifest.json")
        self.assertTrue(any("SHA-256 一致" in warning for warning in manifest["warnings"]))

    def test_unsupported_input_is_rejected(self) -> None:
        path = self.tmp / "notes.xyz"
        path.write_text("hello", encoding="utf-8")
        result = run_script(
            "prepare_inputs.py", str(path),
            "--work-dir", str(self.tmp / "work"), "--output-dir", str(self.tmp / "output"),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("没有找到可处理的文件", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
