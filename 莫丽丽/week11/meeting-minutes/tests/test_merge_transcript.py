"""Transcript merge tests: overlap de-duplication, global time, failures."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from merge_transcript import merge_source, trim_overlap, write_markdown  # noqa: E402


def chunk(chunk_id: str, start: float, end: float, core_start: float, core_end: float, **kwargs):
    payload = {
        "chunk_id": chunk_id,
        "status": "ok",
        "chunk_start_seconds": start,
        "chunk_end_seconds": end,
        "core_start_seconds": core_start,
        "core_end_seconds": core_end,
        "start_time": "00:00:00",
        "end_time": "00:01:00",
        "text": "",
        "segments": [],
        "warnings": [],
    }
    payload.update(kwargs)
    return payload


def payload(chunks, **kwargs):
    data = {
        "source_file": "C:/meetings/会议.m4a",
        "source_name": "会议.m4a",
        "duration_seconds": 120,
        "duration_hms": "00:02:00",
        "backend": {"name": "command"},
        "complete": True,
        "chunks": chunks,
        "failed_chunks": [],
        "warnings": [],
    }
    data.update(kwargs)
    return data


class TrimOverlapTests(unittest.TestCase):
    def test_chinese_overlap(self) -> None:
        previous = "我们先讨论预算。下周给出存储扩容方案和预算"
        current = "存储扩容方案和预算，然后确认排期。"
        trimmed, removed = trim_overlap(previous, current)
        self.assertGreater(removed, 0)
        self.assertEqual(trimmed, "，然后确认排期。")

    def test_english_word_boundary(self) -> None:
        trimmed, removed = trim_overlap(
            "we will confirm the budget",
            "the budget next week",
        )
        self.assertGreater(removed, 0)
        self.assertEqual(trimmed, "next week")

    def test_no_short_false_positive(self) -> None:
        trimmed, removed = trim_overlap("讨论预算", "讨论预算并确认排期")
        self.assertEqual(removed, 0)
        self.assertEqual(trimmed, "讨论预算并确认排期")


class MergeSourceTests(unittest.TestCase):
    def test_overlap_segments_dropped_and_global_times_kept(self) -> None:
        merged = merge_source(payload([
            chunk("chunk_001", 0, 65, 0, 60, segments=[
                {"start": 0, "end": 4, "text": "会议开始。"},
                {"start": 56, "end": 64, "text": "边界重复短语，然后继续。"},
            ]),
            chunk("chunk_002", 55, 125, 60, 120, segments=[
                {"start": 55, "end": 60, "text": "边界重复短语，然后继续。"},
                {"start": 60, "end": 65, "text": "新增内容。"},
            ]),
        ]))
        texts = [segment["text"] for segment in merged["segments"]]
        self.assertEqual(texts, ["会议开始。", "边界重复短语，然后继续。", "新增内容。"])
        self.assertEqual(merged["segments"][1]["start"], 56)
        self.assertEqual(merged["segments"][2]["start"], 60)
        self.assertTrue(merged["complete"])
        self.assertGreater(merged["stats"]["removed_overlap_chars"], 0)

    def test_text_only_chunks_are_trimmed(self) -> None:
        merged = merge_source(payload([
            chunk("chunk_001", 0, 65, 0, 60, text="前半段讨论预算。下周给出存储扩容方案和预算"),
            chunk("chunk_002", 55, 125, 60, 120, text="存储扩容方案和预算，然后确认排期。"),
        ], backend={"name": "openai"}))
        self.assertEqual(len(merged["segments"]), 2)
        self.assertTrue(merged["segments"][1]["text"].endswith("然后确认排期。"))
        self.assertNotIn("存储扩容方案和预算，然后", merged["segments"][1]["text"])
        self.assertIn("。", merged["segments"][0]["text"])  # Chinese punctuation preserved

    def test_failed_chunk_is_reported_not_hidden(self) -> None:
        from helpers import cleanup, make_temp_dir

        merged = merge_source(payload([
            chunk("chunk_001", 0, 65, 0, 60, segments=[{"start": 0, "end": 4, "text": "开始。"}]),
            chunk("chunk_002", 55, 125, 60, 120, status="failed", error="后端超时"),
        ], complete=False))
        self.assertFalse(merged["complete"])
        self.assertEqual(len(merged["failed_chunks"]), 1)
        self.assertIn("后端超时", merged["failed_chunks"][0]["error"])
        directory = make_temp_dir("merged_md")
        try:
            output = directory / "merged.md"
            write_markdown(merged, output)
            text = output.read_text(encoding="utf-8")
            self.assertIn("失败片段", text)
            self.assertIn("后端超时", text)
        finally:
            cleanup(directory)

    def test_speaker_labels_keep_chunk_namespace(self) -> None:
        merged = merge_source(payload([
            chunk("chunk_001", 0, 65, 0, 60, segments=[
                {"start": 0, "end": 4, "text": "大家好。", "speaker": "chunk_001:A"},
            ]),
            chunk("chunk_002", 55, 125, 60, 120, segments=[
                {"start": 60, "end": 65, "text": "继续。", "speaker": "chunk_002:A"},
            ]),
        ]))
        speakers = [segment.get("speaker") for segment in merged["segments"]]
        self.assertEqual(speakers, ["chunk_001:A", "chunk_002:A"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
