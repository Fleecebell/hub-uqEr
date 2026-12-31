"""SRT/VTT transcript tests: timestamps, speaker tags, malformed cues, inventory."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from helpers import SkillTestCase, read_json, run_script

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from extract_document import extract  # noqa: E402
from transcript_formats import parse_plain_transcript, parse_srt, parse_vtt  # noqa: E402

SRT_SAMPLE = """1
00:00:01,000 --> 00:00:04,500
<v 主持人>大家好，今天讨论预算。

2
00:00:04,500 --> 00:00:08,000
王强：存储扩容需要 120 万。

3
00:00:08,000 --> 00:00:12,000
结论：下周确认预算。
"""

VTT_SAMPLE = """WEBVTT

NOTE 这是测试备注

00:01.000 --> 00:04.500
<v 李雷>先看议程。

00:04.500 --> 00:09.000
赵敏：测试资源要两周。
"""

PLAIN_SAMPLE = """1
说话人1
00:00:01
早上好，今天沟通 Offer。

2
说话人2
00:00:06
好的，请说明薪酬结构。
"""


class TranscriptParserTests(unittest.TestCase):
    def test_srt_parses_cues_speaker_and_times(self) -> None:
        parsed = parse_srt(SRT_SAMPLE)
        self.assertEqual(parsed.format, "srt")
        self.assertEqual(len(parsed.cues), 3)
        self.assertEqual(parsed.cues[0].speaker, "主持人")
        self.assertAlmostEqual(parsed.cues[0].start, 1.0, places=3)
        self.assertAlmostEqual(parsed.cues[0].end, 4.5, places=3)
        self.assertIn("预算", parsed.cues[0].text)
        self.assertEqual(parsed.timestamped, 3)

    def test_vtt_parses_short_timestamps_and_skips_notes(self) -> None:
        parsed = parse_vtt(VTT_SAMPLE)
        self.assertEqual(parsed.format, "vtt")
        self.assertEqual(len(parsed.cues), 2)
        self.assertEqual(parsed.cues[0].speaker, "李雷")
        self.assertAlmostEqual(parsed.cues[0].start, 1.0, places=3)
        self.assertAlmostEqual(parsed.cues[1].end, 9.0, places=3)
        self.assertFalse(any("NOTE" in cue.text for cue in parsed.cues))

    def test_malformed_timestamp_is_warned_not_crashed(self) -> None:
        parsed = parse_srt("1\nnot-a-time --> 00:00:02,000\n坏片段\n")
        self.assertEqual(parsed.cues, [])
        self.assertTrue(any("无法解析时间码" in warning for warning in parsed.warnings))

    def test_plain_txt_with_index_speaker_time_is_detected(self) -> None:
        parsed = parse_plain_transcript(PLAIN_SAMPLE)
        self.assertIsNotNone(parsed)
        self.assertEqual(len(parsed.cues), 2)
        self.assertEqual(parsed.cues[0].speaker, "说话人1")
        self.assertAlmostEqual(parsed.cues[0].start, 1.0, places=3)
        self.assertAlmostEqual(parsed.cues[0].end, 6.0, places=3)
        self.assertTrue(any("纯文本时间戳" in warning for warning in parsed.warnings))


class TranscriptExtractionTests(SkillTestCase):
    def test_plain_txt_transcript_keeps_timestamps_in_extraction(self) -> None:
        path = self.tmp / "通话记录.txt"
        path.write_text(PLAIN_SAMPLE, encoding="utf-8")
        extraction = extract(path)
        self.assertEqual(extraction.source_type, "txt")
        self.assertEqual(extraction.metadata["transcript"]["cue_count"], 2)
        self.assertIn("[00:00:01–00:00:06] 说话人1：早上好", extraction.text)
        self.assertIn("[00:00:06] 说话人2：好的", extraction.text)
        self.assertTrue(any("不是真实姓名" in warning for warning in extraction.warnings))

    def test_ordinary_notes_are_not_misdetected_as_cues(self) -> None:
        text = "# 议程\n\n- 预算\n- 排期\n\n普通段落。\n"
        self.assertIsNone(parse_plain_transcript(text))
        path = self.tmp / "notes.txt"
        path.write_text(text, encoding="utf-8")
        extraction = extract(path)
        self.assertIn("普通段落", extraction.text)
        self.assertNotIn("transcript", extraction.metadata)


    def test_srt_extraction_keeps_timestamped_lines(self) -> None:
        path = self.tmp / "会议.srt"
        path.write_text(SRT_SAMPLE, encoding="utf-8")
        extraction = extract(path)
        self.assertEqual(extraction.source_type, "srt")
        metadata = extraction.metadata["transcript"]
        self.assertEqual(metadata["cue_count"], 3)
        self.assertIn("[00:00:01", extraction.text)
        self.assertIn("主持人：大家好", extraction.text)
        self.assertIn("王强：存储扩容需要 120 万", extraction.text)
        self.assertEqual(extraction.to_dict()["table_count"], 0)

    def test_vtt_extraction_works_through_inventory(self) -> None:
        path = self.tmp / "会议.vtt"
        path.write_text(VTT_SAMPLE, encoding="utf-8")
        work = self.tmp / "work"
        result = run_script(
            "prepare_inputs.py", str(path),
            "--work-dir", str(work), "--output-dir", str(self.tmp / "output"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = read_json(work / "manifest.json")
        source = manifest["sources"][0]
        self.assertEqual(source["status"], "ok")
        self.assertEqual(source["metadata"]["transcript"]["cue_count"], 2)
        sources = (work / "sources.md").read_text(encoding="utf-8")
        self.assertIn("转写稿：VTT", sources)
        self.assertIn("李雷：先看议程", sources)
        self.assertIn("[00:00:01", sources)

    def test_cli_extracts_srt(self) -> None:
        path = self.tmp / "会议.srt"
        path.write_text(SRT_SAMPLE, encoding="utf-8")
        output = self.tmp / "out" / "transcript.txt"
        blocks = self.tmp / "out" / "transcript.blocks.json"
        result = run_script(
            "extract_document.py", str(path),
            "--output", str(output), "--blocks-json", str(blocks),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(output.exists())
        payload = json.loads(blocks.read_text(encoding="utf-8"))
        self.assertEqual(payload["source_type"], "srt")
        self.assertEqual(payload["metadata"]["transcript"]["timestamped_cues"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
