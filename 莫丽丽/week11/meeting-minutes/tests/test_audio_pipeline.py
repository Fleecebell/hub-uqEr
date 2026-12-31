"""Long-audio pipeline integration tests using a deterministic local fake backend.

These tests exercise the real FFmpeg normalization, chunking and merge code
without any network access or external speech API. They are skipped when
FFmpeg/ffprobe are unavailable.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from helpers import (
    SkillTestCase,
    fake_command_template,
    read_json,
    require_audio_tools,
    run_script,
    write_wav,
)


class AudioPipelineTests(SkillTestCase):
    def setUp(self) -> None:
        super().setUp()
        require_audio_tools()
        self.wav = write_wav(self.tmp / "会议录音.wav", seconds=130)

    def transcribe(self, output_dir: Path, *extra: str, env_extra: dict[str, str] | None = None):
        return run_script(
            "transcribe_audio.py",
            str(self.wav),
            "--output-dir", str(output_dir),
            "--backend", "command",
            "--command-template", fake_command_template(),
            "--chunk-seconds", "60",
            "--overlap-seconds", "5",
            *extra,
            env_extra=env_extra,
        )

    def test_chunk_plan_covers_whole_recording_with_overlap(self) -> None:
        output = self.tmp / "plan"
        result = self.transcribe(output, "--plan-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = read_json(output / "plan.json")
        self.assertEqual(plan["chunk_count"], 3)
        self.assertEqual(plan["chunk_seconds"], 60)
        self.assertEqual(plan["overlap_seconds"], 5)
        chunks = plan["chunks"]
        self.assertEqual(chunks[0]["chunk_start_seconds"], 0)
        self.assertEqual(chunks[1]["chunk_start_seconds"], 55)  # 5 s overlap
        self.assertEqual(chunks[1]["core_start_seconds"], 60)
        self.assertEqual(chunks[2]["core_start_seconds"], 120)
        self.assertAlmostEqual(chunks[-1]["chunk_end_seconds"], 130, delta=0.5)
        self.assertFalse((output / "transcript.json").exists())

    def test_full_pipeline_with_fake_backend_and_merge(self) -> None:
        output = self.tmp / "out"
        result = self.transcribe(output)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        payload = read_json(output / "transcript.json")
        self.assertTrue(payload["complete"])
        self.assertEqual(len(payload["chunks"]), 3)
        self.assertEqual(payload["failed_chunks"], [])
        second = payload["chunks"][1]
        self.assertEqual(second["chunk_start_seconds"], 55)
        self.assertEqual(second["core_start_seconds"], 60)
        # Fake backend emits chunk-local times 0-9; they must be offset globally.
        self.assertGreaterEqual(second["segments"][0]["start"], 55)
        self.assertEqual(second["segments"][0]["local_start"], 0)
        transcript_md = (output / "transcript.md").read_text(encoding="utf-8")
        self.assertIn("chunk_003", transcript_md)
        self.assertIn("说话人标签", transcript_md)

        merged_path = output / "merged.json"
        merged_md = output / "merged.md"
        merge = run_script(
            "merge_transcript.py", str(output / "transcript.json"),
            "--output", str(merged_path), "--markdown", str(merged_md),
        )
        self.assertEqual(merge.returncode, 0, merge.stderr)
        merged = read_json(merged_path)
        self.assertTrue(merged["complete"])
        self.assertGreater(merged["stats"]["removed_overlap_chars"], 0)
        starts = [segment["start"] for segment in merged["sources"][0]["segments"]]
        self.assertEqual(starts, sorted(starts))
        self.assertTrue(merged_md.exists())

    def test_failed_chunk_is_recorded_and_exit_code_is_partial(self) -> None:
        output = self.tmp / "partial"
        result = self.transcribe(output, env_extra={"FAKE_ASR_FAIL": "chunk_002"})
        self.assertEqual(result.returncode, 3, result.stderr + result.stdout)
        payload = read_json(output / "transcript.json")
        self.assertFalse(payload["complete"])
        self.assertEqual(len(payload["failed_chunks"]), 1)
        self.assertEqual(payload["failed_chunks"][0]["chunk_id"], "chunk_002")
        self.assertIn("simulated backend failure", payload["failed_chunks"][0]["error"])
        transcript_md = (output / "transcript.md").read_text(encoding="utf-8")
        self.assertIn("本片段转写失败", transcript_md)
        self.assertIn("chunk_002", transcript_md)

    def test_missing_asr_backend_reports_clear_error(self) -> None:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            pass
        else:
            self.skipTest("faster-whisper is installed; the missing-dependency path cannot be tested.")
        output = self.tmp / "no-backend"
        result = run_script(
            "transcribe_audio.py", str(self.wav),
            "--output-dir", str(output),
            "--backend", "faster-whisper",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("faster-whisper", result.stderr)
        self.assertIn("不会假装转写成功", result.stderr)
        self.assertFalse((output / "transcript.json").exists())

    def test_invalid_audio_is_rejected(self) -> None:
        broken = self.tmp / "not-audio.mp3"
        broken.write_text("this is not audio", encoding="utf-8")
        output = self.tmp / "broken"
        result = run_script(
            "transcribe_audio.py", str(broken),
            "--output-dir", str(output), "--plan-only",
        )
        self.assertEqual(result.returncode, 2)
        self.assertTrue("错误" in result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
